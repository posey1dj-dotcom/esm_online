# -*- coding: utf-8 -*-
"""原版 RoboTwin 2.0 场景上的闭环:规划器(和仿真、真机同一套代码)实时跑,关节参考逐物理步发给 robotwin_server.py(SAPIEN 里的原版环境)。

    规格(手写 / LLM)→ MPPI(50 Hz)→ q_ref、dq_ref(250 Hz,每个规划周期一次性发 5 步)→ 原版环境的关节位置驱动(刚度 1000、阻尼 200,原版的设置)
                                      实测 q / dq / 夹爪 / 各物体位姿 / 接触力 / 原版 check_success ←

和仿真版(sim.ClosedLoop)的差别(做法照真机版 real.RealLoop):
    · 没有力矩执行器、没有力轴:规格里带力轴(tcp_force 的 target 项)的会被拒绝。接触保护还在(接触力由 SAPIEN 的接触冲量算)。
    · self.d 只是原版环境里那台 Panda 的运动学镜像(FR3 和 Panda 的连杆尺寸一样,只是关节限位不同:限位取两者的交集)。
    · 时间是仿真时间:规划算多久,环境都等着。
    · 「基座系」是被控那台 Panda 的基座:x 朝前(RoboTwin 世界的 +y)、y 朝左(世界的 -x)、z 朝上;原点比桌面高 1 cm。
"""
from __future__ import annotations

import os
import subprocess
import time
from multiprocessing.connection import Client
from pathlib import Path

import mujoco
import numpy as np

from .robot import mj_tcp
from .sim import ClosedLoop, SpecRejected

ROBOTWIN_PATH = Path(os.environ.get("ROBOTWIN_PATH", "~/RoboTwin")).expanduser()
ROBOTWIN_PYTHON = Path(os.environ.get("ROBOTWIN_PYTHON", "~/miniconda3/envs/lawam_robotwin/bin/python")).expanduser()
SERVER = Path(__file__).resolve().parent.parent / "robotwin_server.py"
PANDA_DQ_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])   # panda.urdf 里的关节限速


def quat_R(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=float) / np.linalg.norm(q))
    return R.reshape(3, 3)


class RoboTwinServer:
    """起一个 robotwin_server.py 子进程(RoboTwin 的 Python 环境),用本机套接字收发。一个服务端可以连着跑很多局(setup 重复调)。"""

    def __init__(self, sock: str | Path, gpu: int | None = None, log: str | Path | None = None, arm_dis: float = 0.6, wait_s: float = 300.0):
        self.sock = str(Path(sock).resolve())
        if os.path.exists(self.sock):
            os.remove(self.sock)
        env = dict(os.environ, ROBOTWIN_PATH=str(ROBOTWIN_PATH), WARP_CACHE_PATH=str(ROBOTWIN_PATH / ".warp_cache"))
        env.pop("MUJOCO_GL", None)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        self._log = open(log, "w") if log else subprocess.DEVNULL
        self.proc = subprocess.Popen([str(ROBOTWIN_PYTHON), "-u", str(SERVER), "--socket", self.sock, "--arm-dis", str(arm_dis)], env=env,
                                     stdout=self._log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while not os.path.exists(self.sock):
            if self.proc.poll() is not None:
                raise RuntimeError(f"robotwin_server 起不来(退出码 {self.proc.returncode}),看日志 {log}")
            if time.time() - t0 > wait_s:
                self.proc.kill()
                raise RuntimeError(f"{wait_s:.0f} s 内 robotwin_server 没有就绪,看日志 {log}")
            time.sleep(0.2)
        self.conn = Client(self.sock, family="AF_UNIX", authkey=b"cost_layers")

    def call(self, **msg) -> dict:
        self.conn.send(msg)
        r = self.conn.recv()
        if not r.get("ok"):
            raise RuntimeError("robotwin_server 出错:\n" + r.get("error", "?"))
        return r

    def close(self) -> None:
        try:
            self.conn.send({"cmd": "close"})
            self.conn.recv()
            self.proc.wait(timeout=30)
        except Exception:                                              # noqa: BLE001
            self.proc.kill()
        if self._log is not subprocess.DEVNULL:
            self._log.close()


class RoboTwinLoop(ClosedLoop):
    def __init__(self, server: RoboTwinServer, arm: str, info: dict, **kw):
        self.srv, self.arm = server, arm
        a = info["arms"][arm]
        self.R_wb, self.p_wb = quat_R(a["base"][3:]), np.asarray(a["base"][:3], dtype=float)   # 被控手臂的基座在 RoboTwin 世界系下的位姿
        st = server.call(cmd="attach", arm=arm)
        q0 = np.asarray(st["arms"][arm]["q"], dtype=float)
        kw.setdefault("scene", {"table": False, "cubes": {}})          # 运动学镜像:机械臂 + 夹爪
        super().__init__(q_init=q0, **kw)
        self.dt_sim = float(info["dt"])
        self.m.opt.timestep = self.dt_sim                              # 镜像不做动力学;这个值只决定「一个规划周期几个物理步」和记录的时间间隔
        self.log_dt = self.dt_sim
        self.lim.q_min[:] = np.maximum(self.lim.q_min, np.asarray(a["q_min"], dtype=float))
        self.lim.q_max[:] = np.minimum(self.lim.q_max, np.asarray(a["q_max"], dtype=float))
        self.lim.dq_max = np.minimum(self.lim.dq_max, PANDA_DQ_MAX)
        self.mppi.dq_max = self.mppi._T(self.lim.dq_max)
        self.table_z = float(info["table_z"] - self.p_wb[2])           # 桌面在基座系下的高度
        # 固定项里的工作空间下界默认是基座系 z ≥ 2 cm(本项目的仿真里桌面在 z = 10 cm,等于没有地板);这里桌面在基座下面 1 cm,
        # 下界要跟着桌面走,同样留出余量(真碰到桌面由接触保护管)
        self.fixed = {**(self.fixed or {}), "workspace_lb": [0.15, -0.60, self.table_z - 0.03], "workspace_ub": [0.85, 0.60, 0.90]}
        self.world, self._grip_val = st, float(st["arms"][arm]["grip_val"])
        self._logd = mujoco.MjData(self.m)
        self.hits = {}                                                 # 上层清空之后累积的接触:对象名 -> 最大压力 N
        self._sync()
        self.exe.set_plan(0.0, np.tile(q0, (26, 1)), np.zeros((26, 7)))
        self.t = 0.0

    # ───────────────────────────────────────── 坐标换算
    def to_base(self, pose) -> tuple:
        """RoboTwin 世界系下的 [x, y, z, qw, qx, qy, qz] → 基座系下的 (R, p)。"""
        return self.R_wb.T @ quat_R(pose[3:]), self.R_wb.T @ (np.asarray(pose[:3], dtype=float) - self.p_wb)

    def actor_frames(self) -> dict:
        return {k: self.to_base(v) for k, v in self.world["actors"].items()}

    def kinematics_error(self) -> tuple:
        """镜像(FR3 模型)和原版环境(Panda)的夹爪本体位姿差多少:(米, 弧度)。两者运动学一致的话应该是 0。"""
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "hand_hand")
        R_s, p_s = self.to_base(self.world["arms"][self.arm]["hand"])
        R_m = self.d.xmat[b].reshape(3, 3)
        ang = float(np.arccos(np.clip((np.trace(R_m.T @ R_s) - 1.0) / 2.0, -1.0, 1.0)))
        return float(np.linalg.norm(self.d.xpos[b] - p_s)), ang

    # ───────────────────────────────────────── 覆盖仿真版和被控对象打交道的方法
    def _sync(self) -> None:
        a = self.world["arms"][self.arm]
        self.d.qpos[:7], self.d.qvel[:7] = a["q"], a["dq"]
        self.d.qpos[7:9] = np.clip(a["fingers"], 0.0, 0.04)
        mujoco.mj_forward(self.m, self.d)

    def _apply_gripper(self, g: dict) -> None:
        w = float(g["width"])                                          # 原版夹爪的指令是 0–1:0 = 合上并夹紧(手指目标 -1 cm),1 = 张开
        self._grip_val = 1.0 if w >= 0.075 else 0.0 if w <= 0.001 else float(np.clip((w / 2 + 0.01) / 0.06, 0.0, 1.0))

    def _install(self, comp, frames: dict, code_fn=None) -> None:   # 11-12:跟上 sim.py 10-27 加的 code_fn
        if comp.force_axis is not None:
            raise SpecRejected("这个场景(原版 RoboTwin)走的是关节位置接口,没有力控:规格里不能有力轴(tcp_force 的 target 项);力的上界(mode upper)可以写")
        super()._install(comp, frames, code_fn=code_fn)

    coupler = None                                                     # 双臂同步时由 DualCoupler 挂上:这一臂的参考不直接发服务端,交给它和另一臂一起发

    def _advance(self, steps: int, dt: float, wi: int) -> None:
        """走完一个规划周期:把这 20 ms 里每个物理步的关节参考一次发过去,原版环境走 5 步,状态收回来。"""
        refs = [self.exe.reference(self.t + (k + 1) * dt) for k in range(steps)]
        Q, DQ = [r[0].tolist() for r in refs], [r[1].tolist() for r in refs]
        if self.coupler is None:
            st = self.srv.call(cmd="step", Q=Q, DQ=DQ, grip=self._grip_val)
        else:
            st = self.coupler.exchange(self.arm, Q, DQ, self._grip_val)
        self._ingest(st, refs, steps, dt, wi)

    def _ingest(self, st: dict, refs: list, steps: int, dt: float, wi: int) -> None:
        """把服务端返回的这一周期的状态记进日志、同步镜像、做接触保护(单臂和双臂共用)。"""
        m, ld, L = self.m, self._logd, self.log
        for k in range(steps):
            q, dq = np.asarray(st["q_steps"][k], dtype=float), np.asarray(st["dq_steps"][k], dtype=float)
            F = self.R_wb.T @ np.asarray(st["F_steps"][k], dtype=float)
            self.F_filt = self.F_filt + min(1.0, dt / 0.01) * (F - self.F_filt)
            ld.qpos[:7] = q
            mujoco.mj_kinematics(m, ld); mujoco.mj_comPos(m, ld)
            p, R, J = mj_tcp(m, ld, self.kin.site)
            q_ref, dq_ref = refs[k]
            self.exe.ref.qpos[:7] = q_ref
            mujoco.mj_kinematics(m, self.exe.ref); mujoco.mj_comPos(m, self.exe.ref)
            p_ref = mj_tcp(m, self.exe.ref, self.kin.site)[0]
            fw = float(sum(st["finger_steps"][k]))
            L["t"].append(self.t); L["q"].append(q); L["dq"].append(dq); L["p"].append(p); L["R"].append(R); L["v"].append(J @ dq); L["tau"].append(np.zeros(7))
            L["q_ref"].append(q_ref); L["dq_ref"].append(dq_ref); L["p_ref"].append(p_ref); L["window"].append(wi); L["raw_rate"].append(0.0)
            L["qpos"].append(np.concatenate([q, st["finger_steps"][k]])); L["F"].append(self.F_filt.copy()); L["f_axis"].append(0.0)
            L["contact"].append(False); L["watch"].append(np.zeros(0)); L["grip"].append((fw, 0.0))
            self.t += dt
        self.world = st
        for k_, v_ in st["contacts"].items():
            self.hits[k_] = max(self.hits.get(k_, 0.0), float(v_))
        self._sync()
        self.exe.F_meas = self.F_filt
        # 接触保护(和仿真版 _advance 里的那一段相同,只是每个规划周期查一次):不是力轴、实测接触力却超过阈值 → 改为保持实测位置,并在那个方向上立一块挡板
        p_now = mj_tcp(m, self.d, self.kin.site)[0]
        f_mag = float(np.linalg.norm(self.F_filt))
        limit = self.cost_new.guard if (self.cost_new is not None and self.cost_new.guard is not None) else self.f_safe
        if self.exe.force is None and self.force_cfg is None and self._barrier is None and f_mag > limit:
            q_hold = self.d.qpos[:7].copy()
            self.exe.set_plan(self.t, np.tile(q_hold, (26, 1)), np.zeros((26, 7)), reset=True)
            self._pending.clear()
            self._barrier, self._reset_next = (p_now.copy(), self.F_filt / f_mag), True
            self.guard_trips.append({"t": self.t, "force": f_mag, "limit": limit, "window": wi})
        if self._barrier is not None and float((p_now - self._barrier[0]) @ self._barrier[1]) < -0.005:
            self._barrier = None

    def tcp_state(self) -> dict:
        a = self.world["arms"][self.arm]
        w = float(sum(a["fingers"]))
        tgt = -0.01 + float(a["grip_val"]) * 0.06                      # 原版夹爪是位置驱动:指令 0–1 对应每根手指的目标位置 -1 cm … 5 cm(行程 0–4 cm),刚度 1000 N/m
        force = 1000.0 * max(0.0, w / 2 - tgt) if w > 0.002 else 0.0   # 手指被东西挡着没走到目标:每根手指的夹持力 ≈ 刚度 × 差多少
        return {"force": self.F_filt.copy(), "contact": bool(np.linalg.norm(self.F_filt) > 3.0),
                "gripper": {"width": w, "force": float(force), "target_width": float(max(0.0, 2 * tgt))}}

    def hold(self, seconds: float) -> dict:
        """原地保持一段时间(不换规格),返回最后的状态。"""
        for _ in range(int(round(seconds / self.window))):
            self.step_window(None)
        return self.world


class DualCoupler:
    """双臂同步(2026-10-08):两套单臂的 RoboTwinLoop(各自的 MPPI、各自的运动学镜像)在两个线程里各跑自己的 step_window,
    每个规划周期(20 ms)两边都算完参考后在这里碰头,由一个线程把两臂的参考一起发给服务端的 step_dual,场景只步进一次,
    两边再各取自己那一份状态。两边的窗口长度、周期数必须一致(同一个 config 建的循环就一致)。
    另一臂的 TCP 位姿以 frame "tcp:other" 给到各自的循环(各自基座系),每个窗口由 update_other_frames() 刷新。"""

    def __init__(self, server: RoboTwinServer, left: RoboTwinLoop, right: RoboTwinLoop, timeout_s: float = 300.0):
        import threading
        self.srv, self.loops = server, {"left": left, "right": right}
        self._bar, self._box, self._res = threading.Barrier(2, timeout=timeout_s), {}, None
        for cl in self.loops.values():
            cl.coupler = self
        # torch.linalg 第一次调用是懒初始化,两个线程同时首次调用会报「lazy wrapper should be called at most once」:在主线程先各热一次
        import torch
        for cl in self.loops.values():
            dev = getattr(cl, "dev", "cpu")
            torch.linalg.det(torch.eye(6, device=dev)); torch.linalg.solve(torch.eye(6, device=dev), torch.ones(6, device=dev))
        self.update_other_frames()

    def exchange(self, arm: str, Q: list, DQ: list, grip: float) -> dict:
        import threading
        self._box[arm] = {"Q": Q, "DQ": DQ, "grip": grip}
        try:
            idx = self._bar.wait()
            if idx == 0:
                self._res = self.srv.call(cmd="step_dual", left=self._box["left"], right=self._box["right"])
            self._bar.wait()
        except threading.BrokenBarrierError as e:
            raise RuntimeError("双臂同步中断:另一只手臂的循环出错或超时") from e
        st = self._res
        out = {k: v for k, v in st.items() if k != "per_arm"}
        out.update(st["per_arm"][arm])
        return out

    def update_other_frames(self) -> None:
        """把另一臂的夹爪本体(panda_hand)位姿换到本臂基座系,登记成 frame tcp:other(位置 = 对方 TCP,姿态 = 对方工具姿态)。"""
        for arm, cl in self.loops.items():
            other = "right" if arm == "left" else "left"
            R_h, p_h = cl.to_base(cl.world["arms"][other]["hand"])    # 对方的 panda_hand 本体位姿(本臂基座系)
            b = mujoco.mj_name2id(cl.m, mujoco.mjtObj.mjOBJ_BODY, "hand_hand")
            off = cl.d.xmat[b].reshape(3, 3).T @ (cl.tcp()[0] - cl.d.xpos[b])   # 本臂镜像里 hand → TCP 的偏移(hand 坐标),两臂一样
            cl.extra_frames["tcp:other"] = (R_h, p_h + R_h @ off)

    def step_windows(self, spec_left, spec_right) -> dict:
        """两臂各跑一个窗口(spec 为 None = 沿用上一份)。任一边出错(规格被拒等)就让另一边的碰头失败并把异常抛出来。"""
        import threading
        res, errs = {}, {}

        def run(arm, spec):
            try:
                res[arm] = self.loops[arm].step_window(spec)
            except BaseException as e:                                 # noqa: BLE001
                errs[arm] = e
                self._bar.abort()

        ts = [threading.Thread(target=run, args=(a, s), daemon=True) for a, s in (("left", spec_left), ("right", spec_right))]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self._bar.reset()
        for cl in self.loops.values():
            cl.world = self._res if self._res is not None else cl.world
        self.update_other_frames()
        if errs:
            raise next(iter(errs.values()))
        return res


def make_robotwin_loop(server: RoboTwinServer, arm: str, info: dict, config: str = "tuned", **kw) -> RoboTwinLoop:
    """和 config.make_loop 一样的配置,只是被控对象换成原版 RoboTwin 环境里的一台 Panda。"""
    from .config import CONFIGS
    c = CONFIGS[config]
    mppi = {**c["mppi"], **(kw.pop("mppi_kwargs", None) or {})}
    exe = {**c["exe"], **(kw.pop("executor_kwargs", None) or {})}
    return RoboTwinLoop(server, arm, info, mppi_kwargs=mppi, executor_kwargs=exe, **{**c["loop"], **kw})
