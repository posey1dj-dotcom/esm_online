# -*- coding: utf-8 -*-
"""外部位姿(2026-10-21):让规划器跟踪 TCP 以外的位姿。两种用法,可以同时用:

  跟随目标  规格里的 frame 写 "ext:名字":目标写在这个外部坐标系下,规划器每个周期(不是每个窗口)按最新测量刷新它,
           并沿规划视野做匀速预测(补偿测量延迟和目标自己的运动)。
  被控对象  规格项里写 "body": "ext:名字":被控的不再是 TCP,而是外部测到的那个坐标系(夹着的物体尖、工具尖……)。
           规划器在线估计它相对 TCP 的位姿 T_tcp→body = TCP(测量时刻)⁻¹ · 外部测量,按 TCP · T_tcp→body 预测它会去哪。
           抓偏、在指间打滑、运动学误差都会被外部测量修正;被控体和目标由同一台相机测时,相机外参的误差在相对位姿里大部分抵消。

来源:
  UDP(视觉跟踪器、动捕、别的程序,≥ 30 Hz):每包一个 JSON
      {"name": "hole", "p": [x, y, z], "q": [qw, qx, qy, qz] | "R": 3×3 | "T": 4×4, "frame": "base", "age_s": 0.012, "valid": true}
      坐标在 FR3 基座系(frame 也可以是 hub 里登记过的别的坐标系名);age_s = 采集到发出经过的时间(发送方自己算,不用跨机对钟)。
  人工定义:hub.set_static("goal", R, p)(基座系),或 hub.set_relative("tip", "ext:pen", R_rel, p_rel)(相对另一个外部坐标系)。
  仿真 / 测试:hub.feed(name, R, p, t_meas) 直接喂。

时间:hub 自己的钟(默认 time.perf_counter);ClosedLoop 用 hub.now() 查询。仿真里把 hub.clock 换成仿真时间。
"""
from __future__ import annotations

import json
import math
import socket
import threading
import time
from dataclasses import dataclass, field

import numpy as np


def _rot_log(R: np.ndarray) -> np.ndarray:
    c = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    if th > math.pi - 1e-6:                                            # 接近 180°:从 R + I 的最大列取轴
        A = (R + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(A)))
        ax = A[:, i] / math.sqrt(max(A[i, i], 1e-12))
        return ax * th
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w * (th / (2.0 * math.sin(th)))


def _rot_exp(v: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def quat_to_R(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / max(float(np.linalg.norm(q)), 1e-12)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


@dataclass
class Track:
    """一个外部坐标系的状态(基座系)。"""
    name: str
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    p: np.ndarray = field(default_factory=lambda: np.zeros(3))
    v: np.ndarray = field(default_factory=lambda: np.zeros(3))         # 滤波后的线速度(m/s)
    w: np.ndarray = field(default_factory=lambda: np.zeros(3))         # 滤波后的角速度(rad/s,基座系)
    t: float = -1e9                                                     # 这次测量对应的时刻(hub 的钟)
    n: int = 0                                                          # 收到的有效测量数
    rejected: int = 0                                                   # 跳变被拒的测量数
    static: bool = False                                                # 人工定义的固定位姿:不过期
    parent: str | None = None                                           # 相对坐标系:相对哪个外部坐标系(set_relative)
    rel: tuple | None = None                                            # (R_rel, p_rel)
    history: list = field(default_factory=list)                         # 最近的 (t, R, p),给被控体估计找对应时刻用


class ExtPoseHub:
    """外部坐标系的集合。线程安全:UDP 线程写,规划器线程读。"""

    def __init__(self, max_age_s: float = 0.15, vel_tau_s: float = 0.08, jump_m: float = 0.05, jump_rad: float = 0.5,
                 max_predict_s: float = 0.6, clock=None, vel_window_s: float = 0.25, w_deadband: float = 0.05):
        self.max_age_s = max_age_s              # 超过这么久没有新测量:当作过期(目标停止外推,被控体估计不再更新)
        self.vel_tau_s = vel_tau_s              # 速度低通的时间常数
        self.jump_m, self.jump_rad = jump_m, jump_rad   # 相邻两次测量之间位置 / 姿态跳得比这还多(且比速度能解释的多):当成误检,丢掉
        self.max_predict_s = max_predict_s      # 外推最多这么远(规划视野 0.5 s + 延迟)
        # 速度用最近 vel_window_s 内的测量做最小二乘拟合(30 Hz、0.5 mm 噪声下,差分 + 低通的速度抖几 mm/s,外推 0.5 s 就是几 mm 的目标晃动);
        # 角速度低于 w_deadband(rad/s)当作不转:0.3° 的姿态噪声会估出假的角速度,外推出来的姿态目标反而抖
        self.vel_window_s, self.w_deadband = vel_window_s, w_deadband
        self.clock = clock or time.perf_counter
        self.tracks: dict[str, Track] = {}
        self.bodies: dict[str, "BodyEstimate"] = {}
        self._lock = threading.Lock()
        self._rx = None

    def now(self) -> float:
        return float(self.clock())

    # ───────────────────────────────────────── 写入
    def set_static(self, name: str, R, p) -> None:
        """人工定义的固定位姿(基座系)。"""
        with self._lock:
            self.tracks[name] = Track(name, np.asarray(R, float).copy(), np.asarray(p, float).copy(), t=self.now(), n=1, static=True)

    def set_relative(self, name: str, parent: str, R_rel, p_rel) -> None:
        """人工定义:固连在另一个外部坐标系上的坐标系(比如「物体尖往外 2 cm」);parent 不带 "ext:" 前缀。"""
        with self._lock:
            self.tracks[name] = Track(name, static=False, parent=parent, rel=(np.asarray(R_rel, float), np.asarray(p_rel, float)), n=1)

    def feed(self, name: str, R, p, t_meas: float | None = None) -> bool:
        """一次测量(基座系)。返回是否被采用。"""
        R, p = np.asarray(R, float), np.asarray(p, float)
        t_meas = self.now() if t_meas is None else float(t_meas)
        with self._lock:
            tr = self.tracks.get(name)
            if tr is None or tr.static or tr.parent is not None:
                tr = self.tracks[name] = Track(name)
            if tr.n > 0:
                dt = t_meas - tr.t
                if dt <= 0.0:
                    return False                                        # 乱序 / 重复包
                if dt < 0.5:                                            # 跳变门限:按当前速度外推之后还差得太远就丢
                    dp = np.linalg.norm(p - (tr.p + tr.v * dt))
                    dr = np.linalg.norm(_rot_log((_rot_exp(tr.w * dt) @ tr.R).T @ R))
                    if dp > self.jump_m or dr > self.jump_rad:
                        tr.rejected += 1
                        if tr.rejected < 5:                             # 连着 5 次都「跳」:说明真的换了位置,接受
                            return False
                    hist = [h for h in tr.history if h[0] >= t_meas - self.vel_window_s] + [(t_meas, R, p)]
                    if len(hist) >= 3:                                  # 最小二乘拟合:位置对时间的斜率;姿态取相对最新一帧的旋转向量
                        ts = np.array([h[0] for h in hist]) - t_meas
                        A = np.stack([ts, np.ones_like(ts)], 1)
                        tr.v = np.linalg.lstsq(A, np.array([h[2] for h in hist]), rcond=None)[0][0]
                        rv = np.array([_rot_log(h[1] @ R.T) for h in hist])
                        w = np.linalg.lstsq(A, rv, rcond=None)[0][0]
                        tr.w = w if np.linalg.norm(w) > self.w_deadband else np.zeros(3)
                    else:
                        a = min(1.0, dt / self.vel_tau_s)
                        tr.v = tr.v + a * ((p - tr.p) / dt - tr.v)
                else:                                                   # 很久没来了:速度清零重新估
                    tr.v, tr.w = np.zeros(3), np.zeros(3)
            tr.R, tr.p, tr.t, tr.n, tr.rejected = R.copy(), p.copy(), t_meas, tr.n + 1, 0
            tr.history = (tr.history + [(t_meas, R.copy(), p.copy())])[-200:]
            return True

    # ───────────────────────────────────────── 读出
    def age(self, name: str) -> float:
        tr = self.tracks.get(name)
        if tr is None:
            return float("inf")
        if tr.static:
            return 0.0
        if tr.parent is not None:
            return self.age(tr.parent)
        return self.now() - tr.t

    def pose(self, name: str, t_query: float | None = None):
        """name 在 t_query 时刻的位姿 (R, p, v, w, fresh)(基座系),匀速外推;过期时不外推、速度为 0。"""
        with self._lock:
            tr = self.tracks.get(name)
            if tr is None:
                raise KeyError(f"没有外部坐标系 {name}")
            if tr.parent is not None:
                Rp, pp, vp, wp, fresh = None, None, None, None, None
            else:
                tr = Track(tr.name, tr.R.copy(), tr.p.copy(), tr.v.copy(), tr.w.copy(), tr.t, tr.n, static=tr.static)
        if tr.parent is not None:                                       # 相对坐标系:父坐标系的位姿 · 固定的相对位姿
            Rp, pp, vp, wp, fresh = self.pose(tr.parent, t_query)
            Rr, pr = self.tracks[name].rel
            r = Rp @ pr
            return Rp @ Rr, pp + r, vp + np.cross(wp, r), wp, fresh
        if tr.static:
            return tr.R, tr.p, np.zeros(3), np.zeros(3), True
        t_query = self.now() if t_query is None else t_query
        fresh = (self.now() - tr.t) <= self.max_age_s
        if not fresh:
            return tr.R, tr.p, np.zeros(3), np.zeros(3), False
        dt = float(np.clip(t_query - tr.t, 0.0, self.max_predict_s))
        return _rot_exp(tr.w * dt) @ tr.R, tr.p + tr.v * dt, tr.v, tr.w, True

    def at(self, name: str, t: float):
        """name 在过去某时刻 t 的测量(最近的一条历史)。被控体估计用。"""
        tr = self.tracks.get(name)
        if tr is None or not tr.history:
            return None
        k = min(range(len(tr.history)), key=lambda i: abs(tr.history[i][0] - t))
        return tr.history[k]

    def frames(self) -> dict:
        """当前所有外部坐标系 {"ext:名字": (R, p)},给规格编译用(窗口开始时)。"""
        out = {}
        for n in list(self.tracks):
            try:
                R, p, *_ = self.pose(n)
                out["ext:" + n] = (R, p)
            except KeyError:
                pass
        return out

    def status(self) -> dict:
        return {n: {"age_s": round(self.age(n), 3), "n": tr.n, "static": tr.static, "parent": tr.parent,
                    "p": np.round(tr.p, 4).tolist(), "v": np.round(tr.v, 4).tolist()} for n, tr in self.tracks.items()}

    # ───────────────────────────────────────── UDP 接收
    def listen_udp(self, port: int = 5110, host: str = "0.0.0.0") -> None:
        """后台线程收 JSON 包(格式见文件头)。接收时刻减去包里的 age_s 当作测量时刻。"""
        if self._rx is not None:
            return
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        s.settimeout(0.2)
        self._rx = s

        def loop():
            while self._rx is not None:
                try:
                    data, _ = s.recvfrom(65536)
                except socket.timeout:
                    continue
                except OSError:
                    return
                t_rx = self.now()
                try:
                    msgs = json.loads(data.decode("utf-8"))
                    for m in (msgs if isinstance(msgs, list) else [msgs]):
                        self._ingest(m, t_rx)
                except Exception:                                       # noqa: BLE001  坏包丢掉,不影响别的
                    continue

        threading.Thread(target=loop, name="ext-pose-udp", daemon=True).start()

    def _ingest(self, m: dict, t_rx: float) -> None:
        if not m.get("valid", True) or "name" not in m:
            return
        if "T" in m:
            T = np.asarray(m["T"], float); R, p = T[:3, :3], T[:3, 3]
        else:
            p = np.asarray(m["p"], float)
            R = np.asarray(m["R"], float) if "R" in m else quat_to_R(m["q"]) if "q" in m else np.eye(3)
        fr = m.get("frame", "base")
        if fr not in ("base", None):                                     # 写在另一个外部坐标系下:换到基座系
            Rf, pf, *_ = self.pose(fr.split(":", 1)[-1], t_rx)
            R, p = Rf @ R, Rf @ p + pf
        self.feed(str(m["name"]), R, p, t_rx - float(m.get("age_s", 0.0)))

    def close(self) -> None:
        s, self._rx = self._rx, None
        if s is not None:
            s.close()


class BodyEstimate:
    """被控体相对 TCP 的位姿 T_tcp→body 的在线估计:每来一次外部测量,配上同一时刻的 TCP 位姿(运动学),
    得到一次 T_tcp→body 的观测,低通平均。被控体抓在手里之后应当是常量;慢慢变 = 在指间打滑,也会被跟上。"""

    def __init__(self, name: str, tau_s: float = 0.15):
        self.name, self.tau_s = name, tau_s
        self.R, self.p = np.eye(3), np.zeros(3)
        self.n, self.t_last = 0, -1e9
        self.resid_p, self.resid_r = 0.0, 0.0                           # 最近一次观测和估计的差(米 / 弧度),看抓得稳不稳

    def update(self, R_tcp, p_tcp, R_body, p_body, t: float) -> None:
        Rm = R_tcp.T @ R_body
        pm = R_tcp.T @ (p_body - p_tcp)
        if self.n == 0:
            self.R, self.p = Rm, pm
        else:
            self.resid_p = float(np.linalg.norm(pm - self.p))
            self.resid_r = float(np.linalg.norm(_rot_log(self.R.T @ Rm)))
            a = min(1.0, max(t - self.t_last, 1e-3) / self.tau_s)
            self.p = self.p + a * (pm - self.p)
            self.R = self.R @ _rot_exp(a * _rot_log(self.R.T @ Rm))
        self.n, self.t_last = self.n + 1, t
