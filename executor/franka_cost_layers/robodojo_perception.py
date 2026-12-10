# -*- coding: utf-8 -*-
"""RoboDojo 感知模式(2026-10-19)的场景跟踪:物体位姿从头部相机估计,不用仿真真值。

    评测端按需拍一帧(RGB + 深度 + 内外参)→ SceneTracker.update() → 常驻感知服务(brainary/real/perception_robodojo.py,envs/yolo 里跑:
    Gemini 列物体给框 → SAM2 分割 → 深度投到世界系)→ 和已有物体按三维位置配对,名字(id)一局里保持不变 → 给大脑的 world["objects"]

    · 被夹住的物体会被夹爪挡住,识别不可靠:夹住时 attach() 记下它相对 link6 的位姿,之后跟着 link6 走,识别结果不再覆盖它;松开时 detach()。
    · 一次识别里没看到的物体(被手臂挡住)保留上一次的位姿。
    · 评测端另外发来的真值(obs["truth"])只用来记感知误差,不进 world。
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import time
from multiprocessing.connection import Client
from pathlib import Path

import cv2
import numpy as np

BRAINARY = Path(__file__).resolve().parent.parent
PERCEPTION_PY = BRAINARY / "envs" / "yolo" / "bin" / "python"
PERCEPTION_SCRIPT = BRAINARY / "brainary" / "real" / "perception_robodojo.py"
SOCKET = "/tmp/brainary_robodojo_perception_{}.sock"
USD_TO_CV = np.diag([1.0, -1.0, -1.0])            # USD 相机系(-z 朝前、+y 朝上)→ OpenCV(+z 朝前、+y 朝下)
MATCH_DIST = 0.08                                 # 新识别结果和已有物体的中心相距多少以内算同一个(米)


def _quat_R(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / max(np.linalg.norm(q), 1e-9)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _R_quat(R) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = 0.25 * s
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


class PerceptionService:
    """起 / 连常驻感知服务(envs/yolo 的 python)。每个策略服务端进程一个;socket 名带 pid,两个评测同时跑也不打架。"""

    def __init__(self, log_path: Path | None = None, wait_s: float = 180.0, address: str | None = None, tag: str = ""):
        """address 给了 host:port 就连远端(边缘卡上跑的 perception_robodojo.py --serve host:port),不在本机起子进程。"""
        self.proc, self.remote = None, None
        if address:
            host, port = address.rsplit(":", 1)
            t0 = time.time()
            while True:
                try:
                    self.conn = Client((host, int(port)), family="AF_INET", authkey=b"brainary")
                    break
                except (ConnectionRefusedError, OSError) as e:
                    if time.time() - t0 > wait_s:
                        raise RuntimeError(f"{wait_s:.0f} s 内连不上远端感知服务 {address}:{e}") from e
                    time.sleep(1.0)
            self.remote = address
            return
        self.sock = SOCKET.format(f"{os.getpid()}{tag}")                # tag:同一进程起多个服务(多路相机并行)时区分
        if os.path.exists(self.sock):
            os.remove(self.sock)
        self._log = open(log_path, "a") if log_path else subprocess.DEVNULL
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)                                     # 策略服务端的 PYTHONPATH(XPolicyLab / RoboDojo)不要带进去
        self.proc = subprocess.Popen([str(PERCEPTION_PY), "-u", str(PERCEPTION_SCRIPT), "--serve", self.sock], env=env,
                                     stdout=self._log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while not os.path.exists(self.sock):
            if self.proc.poll() is not None:
                raise RuntimeError(f"感知服务起不来(退出码 {self.proc.returncode}),看日志 {log_path}")
            if time.time() - t0 > wait_s:
                self.proc.kill()
                raise RuntimeError(f"{wait_s:.0f} s 内感知服务没有就绪,看日志 {log_path}")
            time.sleep(0.2)
        self.conn = Client(self.sock, family="AF_UNIX", authkey=b"brainary")

    def perceive(self, req: dict) -> dict:
        self.conn.send(req)
        return self.conn.recv()

    def close(self) -> None:
        if self.proc is None:                                           # 远端服务不归这里关,断开连接就行
            try:
                self.conn.close()
            except Exception:                                           # noqa: BLE001
                pass
            return
        try:
            self.conn.send({"cmd": "close"}); self.conn.recv()
            self.proc.wait(timeout=20)
        except Exception:                                               # noqa: BLE001
            self.proc.kill()


class SceneTracker:
    def __init__(self, service: PerceptionService, frame_root: Path, model: str, table_z: float,
                 workspace=((-0.75, 0.75), (-0.65, 0.55)), timeout_s: float = 90.0, rgb_only: bool = False):
        self.svc, self.root, self.model, self.table_z, self.ws, self.timeout_s = service, Path(frame_root), model, float(table_z), workspace, timeout_s
        self.rgb_only = rgb_only                   # 官方口径:不用深度,位姿靠掩码视线交桌面(brainary/real/perception_robodojo.geometry_plane)
        self.objects: dict = {}                    # id -> {"pos", "quat", "bbox"(2×3), "name", "desc", "seen", "missed"}
        self.attached: dict = {}                   # id -> (arm, link6 系下的物体位姿 4×4)
        self.attach_pos: dict = {}                 # id -> 夹住那一刻的位置(没有手指反馈时用来核对:手走远了、它却还在原处 = 没夹起来)
        self.slipped: list = []                    # 核对出来没夹起来的 id(大脑读完清空)
        self.placed_on: dict = {}                  # id -> 它被放在哪个物体上(松开时记;几何法要知道支撑面高度)
        self.released: dict = {}                   # id -> 第几次识别时松开的(刚松开的东西可能落到了别处:之后出现的没配上的检测先认作它)
        self.n_updates = 0
        self.history: list = []                    # 每次识别:耗时、物体数、和真值的误差

    # ───────────────────────────────────────── 识别
    def _request(self, head: dict, d: Path) -> tuple:
        """一路相机的一帧 → (感知请求, OpenCV 约定的 T_world_cam, K)。"""
        d.mkdir(parents=True, exist_ok=True)
        live = head.get("rgb") is None                                    # 跨机:边缘卡自己采图识别(perceive_live),这里只给标定和桌面高度
        sc = int(getattr(self, "scale", 1) or 1)                        # 放大几倍再识别(10-23 离线对比:LIBERO 256² 放大 2 倍,检出率 0.74 → 0.86)
        K_used = np.asarray(head["K"], dtype=float).copy()
        if not live:
            rgb = np.asarray(head["rgb"], dtype=np.uint8)
            if sc > 1:
                rgb = cv2.resize(rgb, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
                K_used[:2] *= sc                                        # 内参跟着放大(主点、焦距都乘倍数),几何不变
            cv2.imwrite(str(d / "rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        no_depth = self.rgb_only or head.get("depth") is None            # 官方评测没有深度:几何法(掩码视线交桌面)
        if not no_depth and not live:
            depth = np.asarray(head["depth"], dtype=np.float32)
            if depth.ndim == 3:
                depth = depth[..., 0]
            depth = np.where(np.isfinite(depth) & (depth > 0) & (depth < 5.0), depth, 0.0).astype(np.float32)
            np.save(d / "depth.npy", depth)
        T = np.asarray(head["T_world_cam"], dtype=np.float64).copy()
        T[:3, :3] = T[:3, :3] @ USD_TO_CV
        req = {"cmd": "perceive_live" if live else "perceive", "frame_dir": str(d), "K": K_used.tolist(), "T_world_cam_cv": T.tolist(),
               "table_z": self.table_z, "workspace": {"x": list(self.ws[0]), "y": list(self.ws[1])}, "model": self.model, "timeout_s": self.timeout_s,
               "no_depth": bool(no_depth), "support_heights": sorted({round(z, 3) for z in self.support_z().values()})}
        if getattr(self, "hint", None):
            req["hint"] = self.hint                                     # 任务指令:识别时按指令里的叫法给物体命名
        return req, T, K_used

    def _ask(self, svc, req: dict) -> dict:
        rep = svc.perceive(req)
        if rep.get("ok") and not rep.get("objects") and any("pos" in v for v in self.objects.values()):
            rep = svc.perceive(req)                                      # Gemini 偶尔回空数组(10-20 第 6 / 9 帧):再问一次
        return rep

    def update(self, head: dict, truth: dict | None = None) -> dict:
        """head:一路相机 {"rgb", "K", "T_world_cam"(USD 约定), "depth"?};或 {"views": [(名字, 同样的 dict), …]} 多路同时识别
        (RoboTwin:头部 + 两只腕部相机,用 self.more_svcs 里另起的感知服务并行跑),按给的顺序依次并进场景(后并的位置覆盖先并的)。"""
        self.n_updates += 1
        d = self.root / f"{self.n_updates:03d}"
        views = head["views"] if "views" in head else [("head", head)]
        svcs = [self.svc] + list(getattr(self, "more_svcs", []) or [])
        jobs = [(name, *self._request(v, d if len(views) == 1 else d / name)) for name, v in views]
        t0 = time.time()
        reps = [None] * len(jobs)
        if len(jobs) == 1 or len(svcs) < len(jobs):
            for i, (_, req, _, _) in enumerate(jobs):
                reps[i] = self._ask(svcs[0], req)
        else:
            import threading
            def run(i):
                try:
                    reps[i] = self._ask(svcs[i], jobs[i][1])
                except Exception as e:                                   # noqa: BLE001
                    reps[i] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            ts = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(len(jobs))]
            for t_ in ts:
                t_.start()
            for t_ in ts:
                t_.join()
        rec = {"k": self.n_updates, "wall_s": round(time.time() - t0, 2), "ok": any(bool(r.get("ok")) for r in reps),
               "timing": [r.get("timing_s") for r in reps], "error": "; ".join(f"{j[0]}:{r.get('error')}" for j, r in zip(jobs, reps) if not r.get("ok")) or None,
               "dropped": [r.get("dropped") for r in reps], "perceived": [], "views": {}}
        for (name, req, T, K_), rep in zip(jobs, reps):
            if not rep.get("ok"):
                continue
            # 夹着的物体悬在空中,几何法会把它按「放在桌上」投得很远,可能被当成新物体登记:把它的已知位姿投到图像里,落在哪个识别框里就忽略那个
            T_cw = np.linalg.inv(T)
            held_px = []
            for k in self.attached:
                if k not in self.objects or "pos" not in self.objects[k]:
                    continue
                pc = T_cw[:3, :3] @ self.objects[k]["pos"] + T_cw[:3, 3]
                if pc[2] > 0.05:
                    held_px.append((K_[0, 0] * pc[0] / pc[2] + K_[0, 2], K_[1, 1] * pc[1] / pc[2] + K_[1, 2]))
            # 叠在别的物体上的:按已知位姿投到图像里,落在哪个识别框里,那个检测就用「支撑面 = 下面那个物体的顶面」的几何,并且直接配给它
            forced = {}
            for oid, z_sup in self.support_z().items():
                o_ = self.objects.get(oid)
                if o_ is None or "pos" not in o_ or oid in self.attached:
                    continue
                pc = T_cw[:3, :3] @ o_["pos"] + T_cw[:3, 3]
                if pc[2] <= 0.05:
                    continue
                u, v = K_[0, 0] * pc[0] / pc[2] + K_[0, 2], K_[1, 1] * pc[1] / pc[2] + K_[1, 2]
                for i, o in enumerate(rep["objects"]):
                    b = o.get("box_px")
                    alt = (o["geom"].get("alt") or {}).get(f"{z_sup:.3f}")
                    if b and alt and b[0] <= u <= b[2] and b[1] <= v <= b[3] and i not in forced:
                        o["geom"] = {**alt, "alt": None}
                        forced[i] = oid
                        break
            self._merge(rep["objects"], held_px, forced)
            rec["perceived"] += [o["id"] for o in rep["objects"]]
            rec["views"][name] = [o["id"] for o in rep["objects"]]
        rec["n_objects"] = len(self.objects)
        if truth:
            rec["truth_error"] = self.truth_error(truth)
        d.mkdir(parents=True, exist_ok=True)
        (d / "result.json").write_text(json.dumps({"reply": reps if len(reps) > 1 else reps[0], "record": rec}, ensure_ascii=False, indent=1,
                                                  default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
        self.history.append(rec)
        return rec

    def _merge(self, perceived: list, held_px: list | None = None, forced: dict | None = None) -> None:
        free = {k for k in self.objects if k not in self.attached}
        for k in self.objects:
            self.objects[k]["missed"] = self.objects[k].get("missed", 0) + (k in free)
        taken = set()
        forced = forced or {}
        order = sorted(range(len(perceived)), key=lambda i: (i not in forced, -perceived[i]["geom"]["size_m"][0] * perceived[i]["geom"]["size_m"][1]))   # 指定配对的先,其余大的先(托盘、碗)
        for i in order:
            o = perceived[i]
            if self._slip_check(o):
                continue
            b = o.get("box_px")
            if b and any(b[0] - 10 <= u <= b[2] + 10 and b[1] - 10 <= v <= b[3] + 10 for u, v in (held_px or [])):
                continue                                                # 这是夹在手里的那个
            g = o["geom"]
            zb = max(g["z_bottom_m"], self.table_z) if g["z_bottom_m"] - self.table_z < 0.01 else g["z_bottom_m"]
            zt = max(g["z_top_m"], zb + 0.005)
            L, W, H = max(g["size_m"][0], 0.01), max(g["size_m"][1], 0.01), zt - zb
            pos = np.array([g["center_xy_m"][0], g["center_xy_m"][1], (zb + zt) / 2])
            quat = np.asarray(g["quat_wxyz"], dtype=float) if g.get("posture") != "upright" else _R_quat(_yaw_R(g.get("yaw_deg", 0.0)))
            bbox = np.array([[-L / 2, -W / 2, -H / 2], [L / 2, W / 2, H / 2]])
            best, bd = None, MATCH_DIST
            if i in forced and forced[i] in free - taken:
                best = forced[i]
            else:
                for k in free - taken:
                    dist = float(np.linalg.norm(self.objects[k]["pos"][:2] - pos[:2]))
                    if dist < bd:
                        best, bd = k, dist
            attrs = o.get("attributes") or {}
            desc = "、".join(str(x) for x in (o.get("name_cn"), attrs.get("appearance"), attrs.get("material")) if x)
            if best is None:
                hit = self._near_attached(pos)
                if hit is not None:                                     # 夹着的东西:位姿由夹爪定,识别结果不用
                    continue
                # 刚松开(3 次识别以内)、这次又没配上的物体:可能是掉到了别处,30 cm 以内的新检测先认作它,不另起名字
                cand = [k for k, n in self.released.items() if self.n_updates - n <= 3 and k in free - taken
                        and np.linalg.norm(self.objects[k]["pos"][:2] - pos[:2]) < 0.30]
                if cand:
                    best = min(cand, key=lambda k: np.linalg.norm(self.objects[k]["pos"][:2] - pos[:2]))
                else:
                    best = self._new_id(o.get("id") or o.get("name_en") or "object")
                self.objects[best] = {"name": o.get("name_en") or best, "desc": desc}
            taken.add(best)
            self.objects[best].update({"pos": pos, "quat": quat, "bbox": bbox, "missed": 0, "receptacle": bool(o.get("is_receptacle")),
                                       "seen": self.n_updates, **({"desc": desc} if desc else {})})

    def _slip_check(self, o: dict) -> bool:
        """这个检测落在某个「夹着」的物体夹住时的位置上,而那个物体(跟着手)已经离开 6 cm 以上:它其实没被夹起来。
        把它放回检测到的位置、解除登记、记进 slipped。返回 True 表示这个检测已经用掉了。"""
        g = o["geom"]
        pos = np.array([g["center_xy_m"][0], g["center_xy_m"][1], (g["z_bottom_m"] + g["z_top_m"]) / 2])
        for oid in list(self.attached):
            p0 = self.attach_pos.get(oid)
            if p0 is None or oid not in self.objects:
                continue
            if np.linalg.norm(pos[:2] - p0[:2]) < MATCH_DIST * 0.6 and np.linalg.norm(self.objects[oid]["pos"] - p0) > 0.06:
                self.attached.pop(oid, None)
                self.objects[oid]["pos"] = np.where(np.isfinite(pos), pos, p0)
                self.objects[oid]["quat"] = np.asarray(self.objects[oid]["quat"], dtype=float)
                self.objects[oid]["missed"] = 0
                self.slipped.append(oid)
                return True
        return False

    def _near_attached(self, pos) -> str | None:
        for k in self.attached:
            if np.linalg.norm(self.objects[k]["pos"] - pos) < 0.10:
                return k
        return None

    def _new_id(self, stem: str) -> str:
        stem = "".join(c if c.isalnum() or c == "_" else "_" for c in str(stem).lower()).strip("_") or "object"
        if stem not in self.objects:
            return stem
        i = 2
        while f"{stem}_{i}" in self.objects:
            i += 1
        return f"{stem}_{i}"

    # ───────────────────────────────────────── 夹着的物体跟着夹爪走
    def attach(self, oid: str, arm: str, ee_pose_world) -> None:
        if oid not in self.objects:
            return
        self.placed_on.pop(oid, None)                                    # 又被拿起来了,不再算放在别的物体上
        T_ee = _pose_T(ee_pose_world)
        T_obj = _pose_T(np.concatenate([self.objects[oid]["pos"], self.objects[oid]["quat"]]))
        self.attached[oid] = (arm, np.linalg.inv(T_ee) @ T_obj)
        self.attach_pos[oid] = self.objects[oid]["pos"].copy()

    def detach(self, oid: str) -> None:
        self.attached.pop(oid, None)
        if oid not in self.objects:
            return
        self.released[oid] = self.n_updates
        # 松开时看它落在哪个物体的占地里、底面高于那个物体的底面:记为放在它上面(几何法把支撑面高度换成那个物体的顶面)
        o = self.objects[oid]
        zb = o["pos"][2] + o["bbox"][0][2]
        best = None
        for k, v in self.objects.items():
            if k == oid or "pos" not in v or k in self.attached:
                continue
            half = (v["bbox"][1][:2] - v["bbox"][0][:2]) / 2
            if np.all(np.abs(o["pos"][:2] - v["pos"][:2]) <= half + 0.04) and zb > v["pos"][2] + v["bbox"][0][2] + 0.005:   # 夹着时的位姿有几 cm 误差,余量放宽
                if best is None or v["pos"][2] > self.objects[best]["pos"][2]:
                    best = k
        if best is not None:
            self.placed_on[oid] = best
        else:
            self.placed_on.pop(oid, None)

    def support_z(self) -> dict:
        """name_en → 支撑面高度(米):放在别的物体上的,支撑面是那个物体的顶面。"""
        out = {}
        for oid, under in self.placed_on.items():
            v = self.objects.get(under)
            if v is not None and "pos" in v and oid in self.objects:
                out[str(self.objects[oid].get("name", oid))] = float(v["pos"][2] + v["bbox"][1][2])
        return out

    def follow(self, arms: dict) -> None:
        """arms[a]["ee_pose"]:link6 的世界位姿。夹着的物体跟过去。"""
        for oid, (arm, T_rel) in self.attached.items():
            T = _pose_T(arms[arm]["ee_pose"]) @ T_rel
            self.objects[oid]["pos"], self.objects[oid]["quat"] = T[:3, 3].copy(), _R_quat(T[:3, :3])

    def world_objects(self) -> dict:
        return {k: {"pos": v["pos"].copy(), "quat": v["quat"].copy(), "bbox": v["bbox"].copy(), "name": v.get("name", k), "desc": v.get("desc")}
                for k, v in self.objects.items() if "pos" in v}

    # ───────────────────────────────────────── 感知误差(只记日志)
    def truth_error(self, truth: dict) -> dict:
        objs = truth.get("objects") or {}
        out = {}
        for tk, t in objs.items():
            tp = np.asarray(t["pos"], dtype=float)
            if t.get("bbox") is not None:                              # 真值的 pos 是网格坐标系原点,换成包围盒中心再比
                b = np.asarray(t["bbox"], dtype=float).reshape(2, 3)
                tp = tp + _quat_R(t["quat"]) @ b.mean(0)
            best, bd = None, 1e9
            for k, v in self.objects.items():
                if "pos" in v and np.linalg.norm(v["pos"] - tp) < bd:
                    best, bd = k, float(np.linalg.norm(v["pos"] - tp))
            out[tk] = {"matched": best, "err_m": round(bd, 4), "err_xy_m": round(float(np.linalg.norm(self.objects[best]["pos"][:2] - tp[:2])), 4) if best else None}
        return out


def _yaw_R(yaw_deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _pose_T(pose) -> np.ndarray:
    p = np.asarray(pose, dtype=float)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _quat_R(p[3:7]), p[:3]
    return T
