# -*- coding: utf-8 -*-
"""给界面(Brainary「小脑」页)看的实时数据:现在生效的代价规格、机械臂的形状、走过的路径和规划器打算走的路径。

每个窗口(0.5 s)结束时写一次 /dev/shm/cost_layers_live.json(先写临时文件再改名,读的人不会读到半个文件)。
只读规划器的状态,不改任何东西;出任何错都吞掉 —— 界面数据不能影响控制。
控制循环里只做一件事:把这一刻的关节角和计划抄一份、叫醒后台线程(约 0.02 ms);算形状、抽稀路径、写文件(约 3 ms)都在后台线程里。
环境变量:COST_LIVE=0 关掉;COST_LIVE_PATH 改文件位置。

文件内容(米,基座系):
    spec        现在生效的代价规格(大模型写的项 + 程序追加的保护项,id 以 _ 开头的是保护项)、它从哪个时刻起生效
    rejected    最近一份被拒的规格和原因(被采用的新规格会把它清掉)
    fixed       不随规格变的硬限值(TCP 限速、关节速度 / 加速度比例、工作空间)
    frames      规格里用到的坐标系(物体、桌面…)的原点和朝向
    arm         机械臂此刻的形状:每个连杆的位姿(bodies,界面用它摆 FR3 的外观网格)、各关节的位置连成的折线(links)、法兰、TCP、
                两根手指的位置、夹爪开度
    recent      这个窗口里(0.5 s)每 0.1 s 的形状,界面按它放动画
    path        实测 TCP 走过的路径(整段,抽稀到约 300 个点);path_ref 是给执行器的参考
    plan        规划器此刻的计划:未来 0.5 s 的 TCP 路径(26 个点)
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

from .robot import mj_tcp

DEFAULT_PATH = "/dev/shm/cost_layers_live.json"
REAL_TABLE_Z = -0.0044                                                   # 真机桌面在基座系里的高度(规格里有 surface:table 坐标系时用它的)
CHAIN = ("fr3_link0", "fr3_link1", "fr3_link3", "fr3_link4", "fr3_link5", "fr3_link7")      # 折线的拐点:肩、上臂、肘、前臂、腕
# 界面用真实的 FR3 外观网格画机械臂(brainary/ui/fr3_mesh.json,顶点在各连杆的坐标系里):这里给出每个连杆此刻的位姿
MESH_BODIES = ("fr3_link0", "fr3_link1", "fr3_link2", "fr3_link3", "fr3_link4", "fr3_link5", "fr3_link6", "fr3_link7",
               "hand_hand", "hand_left_finger", "hand_right_finger")


def _plain(o):
    """numpy / torch 的数变成普通的列表和数,好写进 JSON。"""
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return np.round(o.astype(float), 5).tolist()
    if isinstance(o, (np.floating, np.integer)):
        return float(o)
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    try:
        return float(o)
    except Exception:                                                     # noqa: BLE001
        return str(o)


class LiveWriter:
    def __init__(self, loop, mode: str = "real", path: str | None = None):
        self.loop, self.mode = loop, mode
        self.path = Path(path or os.environ.get("COST_LIVE_PATH", DEFAULT_PATH))
        m = loop.m
        self.d = mujoco.MjData(m)                                         # 自己的一份数据,只用来算形状,不碰规划器和执行器的
        ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in CHAIN]
        self.chain = [i for i in ids if i >= 0]
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(m.nbody)]
        self.fingers = [i for i, n in enumerate(names) if "finger" in n][:2]
        self.mesh_bodies = [(n, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)) for n in MESH_BODIES]
        self.mesh_bodies = [(n, i) for n, i in self.mesh_bodies if i >= 0]
        self.spec, self.spec_t, self.spec_window, self.rejected, self._spec_key = None, None, None, None, None
        self.started, self.script = time.time(), Path(sys.argv[0]).name
        self._slot, self._wake, self._idle = None, threading.Event(), threading.Event()
        self._idle.set()
        threading.Thread(target=self._run, daemon=True).start()

    def shape(self, q, half_width: float | None = None) -> dict:
        """关节角 -> 折线(基座到腕)、法兰、TCP、两根手指的位置。"""
        m, d = self.loop.m, self.d
        d.qpos[:7] = q
        if m.nq >= 9 and half_width is not None:
            d.qpos[7:9] = half_width
        mujoco.mj_kinematics(m, d)
        p, R, _ = mj_tcp(m, d, self.loop.kin.site)
        return {"links": np.round(d.xpos[self.chain], 4).tolist(), "flange": np.round(d.site_xpos[self.loop.kin.site], 4).tolist(),
                "tcp": np.round(p, 4).tolist(), "R": np.round(R, 4).tolist(),
                "fingers": np.round(d.xpos[self.fingers], 4).tolist() if len(self.fingers) == 2 else None,
                # 每个连杆的位姿 [x, y, z, qw, qx, qy, qz]:界面拿它摆放 FR3 的外观网格
                "bodies": {n: np.round(np.concatenate([d.xpos[i], d.xquat[i]]), 5).tolist() for n, i in self.mesh_bodies}}

    def emit(self, spec, rec: dict) -> None:
        """控制循环在每个窗口结束时调:只抄下这一刻的状态,交给后台线程去写。上一份还没写完就直接换成新的(界面只要最新的)。"""
        try:
            lp = self.loop
            self._slot = (spec, dict(rec), lp.d.qpos[:7].copy(), float(lp.d.qpos[7]) if lp.m.nq >= 9 else None,
                          np.array(lp.exe.plan[1], dtype=float, copy=True), float(lp.t), len(lp.log["p"]))
            self._idle.clear()
            self._wake.set()
        except Exception:                                                 # noqa: BLE001  界面数据出错不能影响控制
            pass

    def flush(self, timeout: float = 0.3) -> None:
        """等后台线程把最后一份写完(运动结束时调,免得进程退出时丢掉最后一帧)。"""
        self._idle.wait(timeout)

    def _run(self) -> None:
        while True:
            self._wake.wait()
            self._wake.clear()
            slot, self._slot = self._slot, None
            try:
                if slot is not None:
                    self._write(*slot)
            except Exception:                                             # noqa: BLE001
                pass
            if self._slot is None:
                self._idle.set()

    def _write(self, spec, rec: dict, q_now, half, Q_plan, t_now: float, n: int) -> None:
        lp = self.loop
        if spec is not None:
            if rec.get("accepted"):
                new = _plain(spec)
                key = json.dumps(new, ensure_ascii=False, sort_keys=True)
                if key != self._spec_key:                                 # 同一份规格每个窗口都会再交一次:内容变了才算换了一份
                    self._spec_key, self.spec, self.spec_t, self.spec_window = key, new, t_now, int(rec.get("index", 0))
                self.rejected = None
            else:
                self.rejected = {"spec": _plain(spec), "reason": rec.get("reason"), "rejected_terms": _plain(rec.get("rejected_terms") or []), "t": t_now}
        L = lp.log                                                        # 只读前 n 个采样(主线程还在往后追加)
        arm = self.shape(q_now, half)
        g = {}
        try:
            g = lp.tcp_state().get("gripper") or {}
        except Exception:                                                 # noqa: BLE001
            g = {}
        arm.update({"q": np.round(q_now, 4).tolist(), "gripper_width": g.get("width"), "grasped": g.get("grasped"),
                    "speed": float(np.linalg.norm(L["v"][n - 1][:3])) if n else 0.0})
        recent = []
        if n:
            tail = np.asarray(L["t"][max(0, n - 400):n], dtype=float)      # 这个窗口里每 0.1 s 一帧(按时间戳找,记录的间隔真机和假桥接不一样)
            t_end, base = float(tail[-1]), n - len(tail)
            for back in (0.4, 0.3, 0.2, 0.1, 0.0):
                i = base + int(min(len(tail) - 1, np.searchsorted(tail, t_end - back)))
                recent.append({"dt": round(float(L["t"][i]) - t_end, 3), **self.shape(L["q"][i], half)})
        stride = max(1, n // 300)                                         # 整段路径抽稀到约 300 个点,一次性取整(逐点取整要慢十几倍)
        pick = lambda key: np.round(np.asarray(L[key][:n:stride] + [L[key][n - 1]], dtype=float), 4).tolist() if n else []
        plan = []
        try:
            Q = Q_plan
            for q in list(Q[::2]) + [Q[-1]]:                              # 26 个点隔一个取一个,再带上最后一个
                plan.append(self.shape(q, half)["tcp"])
        except Exception:                                                 # noqa: BLE001
            plan = []
        frames = {}
        for name, (R, p) in (getattr(lp, "extra_frames", None) or {}).items():
            frames[str(name)] = {"p": np.round(np.asarray(p, dtype=float), 4).tolist(), "R": np.round(np.asarray(R, dtype=float), 4).tolist()}
        F = getattr(lp, "F_filt", None)
        out = {"schema": "cost_layers_live_v1", "wall": time.time(), "started": self.started, "t": t_now, "pid": os.getpid(), "script": self.script,
               "mode": self.mode, "window": int(rec.get("index", 0)), "intent": (self.spec or {}).get("intent"),
               "spec": self.spec, "spec_t": self.spec_t, "spec_window": self.spec_window, "rejected": self.rejected,
               "holding_only": bool(self.spec is None), "fixed": _plain(lp.fixed or {}), "frames": frames,
               "arm": arm, "recent": recent, "path": pick("p"), "path_ref": pick("p_ref"), "plan": plan,
               "force": None if F is None else np.round(np.asarray(F, dtype=float), 2).tolist(), "contact": bool(getattr(lp.exe, "in_contact", False)),
               "table_z": (frames.get("surface:table") or {}).get("p", [0, 0, REAL_TABLE_Z])[2], "samples": n}
        tmp = self.path.with_suffix(".tmp%d" % os.getpid())
        tmp.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, self.path)


def attach(loop, mode: str = "real"):
    """给一个闭环挂上实时数据的输出;COST_LIVE=0 时不挂。出错返回 None(不影响控制)。"""
    if os.environ.get("COST_LIVE", "1") in ("0", "false", "False"):
        return None
    try:
        return LiveWriter(loop, mode)
    except Exception:                                                     # noqa: BLE001
        return None
