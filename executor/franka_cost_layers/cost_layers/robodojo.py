# -*- coding: utf-8 -*-
"""RoboDojo(Isaac Sim 里的双臂 ARX X5)上的闭环(2026-10-19):规划器(和仿真、真机、RoboTwin 同一套代码)实时跑,
每个规划周期(40 ms,RoboDojo 的动作频率 25 Hz)把关节参考拼成一条 RoboDojo 动作交给评测端,评测端走一步把观测送回来。

    规格(LLM)→ MPPI(25 Hz,H = 12 × 40 ms)→ q_ref → RoboDojo take_action(关节位置目标,环境内部 10 个物理步插值过去)
                                              ← 实测 q / 手指开度 / 各物体位姿(评测端 deploy.py 附在观测里)

和 RoboTwin 版(robotwin_orig.RoboTwinLoop)的差别:
    · 机械臂是 6 轴的 ARX X5,运动学镜像从 RoboDojo 的 URDF 建(load_x5),TCP 取两指中心(link6 前方 14.5 cm,和 RoboDojo 的 gripper_bias 一致)。
    · 控制权在评测端:它调一次 get_action 我们才能走一步。所以两臂的循环各在自己的线程里跑 step_window,每个周期在 RoboDojoBridge 碰头,
      拼好动作放进 act_q 等 obs_q 里的下一帧;策略服务端(XPolicyLab 的 Model)在 get_action / update_obs 里收发这两个队列。
    · 没有力传感:接触力一律记 0,接触保护不起作用;夹没夹住按「指令合上、手指却停在 6 mm 以上」判断。
    · 夹爪是位置驱动的 0–1 指令(1 = 全开,每指 4.4 cm,两指相距 8.8 cm;0 = 合到 -1 cm,也就是夹紧)。
    · 「基座系」是被控那台 X5 的 base_link:x 朝桌子中央(RoboDojo 世界的 +y)、z 朝上;原点在桌面高度。
"""
from __future__ import annotations

import os
import queue
import threading
from pathlib import Path

import mujoco
import numpy as np

from .robot import Limits, mj_tcp
from .sim import ClosedLoop, SpecRejected

ROBODOJO_ROOT = Path(os.environ.get("ROBODOJO_ROOT", "~/RoboDojo")).expanduser()
X5_URDF = ROBODOJO_ROOT / "Assets" / "Robots" / "x5" / "X5A.urdf"
X5_TCP = 0.145                      # link6 原点 → 两指中心(沿 link6 x,米);指尖在 0.158,和 Franka Hand 一样指尖比 TCP 长约 1.3 cm
X5_FINGER_MAX = 0.044               # 每根手指的行程(米):两指相距最大 8.8 cm
X5_GRIP_LO, X5_GRIP_HI = -0.01, 0.044   # RoboDojo 的 gripper_scale:指令 0 → 手指目标 -1 cm(夹紧),1 → 4.4 cm(全开)
X5_HELD_MIN = 0.002                 # 合爪后两指间距大于这个(米)就算夹着东西(空夹会合到 0;碗壁 3 mm)
X5_SIGMA_DQ = 0.45                  # MPPI 采样噪声(rad/s):位置驱动的仿真里可以比 FR3 的 0.15 大。0.3 时实测 TCP 均速只有 70–95 mm/s,每局时间都不够用,10-20 提到 0.45
X5_TCP_SPEED_MAX = 0.8              # 自由空间 TCP 限速(m/s;FR3 默认 0.5)。RoboDojo 的时限是按遥操作定的,8–20 s 一局,慢了做不完
X5_SMOOTH_SIGMA = 0.1               # 相邻两步速度变化的尺度(rad/s):规划步长 40 ms 是 FR3 的两倍,按比例放宽(默认 0.05)
X5_DQ_MAX = 2.0                     # 关节限速(rad/s)。URDF 里写的 1000 没有意义;Isaac 里是位置驱动,这个值只管规划器迈多大步
X5_Q_LIM = np.array([[-3.1, 3.1], [0.0, 3.6], [-0.1, 3.3], [-1.6, 1.6], [-1.4, 1.4], [-3.1, 3.1]])   # 评测端没给限位时的保底(ARX X5 手册附近的值)
ARMS = ("left", "right")
_C45 = float(np.cos(np.pi / 4))


def quat_R(q) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, np.asarray(q, dtype=float) / np.linalg.norm(q))
    return R.reshape(3, 3)


def load_x5(q_min=None, q_max=None, dq_max=None, timestep: float = 0.04):
    """ARX X5 的运动学镜像(不做动力学):URDF + link6 上加一个 attachment_site(工具 z = link6 x 朝指尖,工具 y = link6 y 两指开合方向)。
    cost_layers.robot 里的 Kinematics / mj_tcp 读模型里的 numeric "tcp_offset"(site 系下 [0, 0, 0.145])当 TCP 偏移。返回 (m, d, Limits)。"""
    if not X5_URDF.exists():
        raise FileNotFoundError(f"找不到 X5 的 URDF:{X5_URDF}(先 bash scripts/init_assets.sh 下资产,或设 ROBODOJO_ROOT)")
    return load_arm_urdf(X5_URDF, X5_TCP, q_min, q_max, dq_max, timestep)


def load_arm_urdf(urdf: Path, tcp: float, q_min=None, q_max=None, dq_max=None, timestep: float = 0.04):
    """六轴 ARX 臂(base_link → link1…link6,joint1…joint6 + 两指 joint7/8)的运动学镜像;load_x5 和 RoboTwin 的 aloha-agilex(cost_layers.robotwin_xpl)共用。"""
    spec = mujoco.MjSpec.from_file(str(urdf))
    spec.compiler.meshdir = str(Path(urdf).parent)
    link6 = next(b for b in spec.bodies if b.name == "link6")
    link6.add_site(name="attachment_site", pos=[0.0, 0.0, 0.0], quat=[_C45, 0.0, _C45, 0.0])   # 绕 y 转 90°:site z = link6 x
    spec.add_numeric(name="tcp_offset", size=3, data=[0.0, 0.0, float(tcp)])
    spec.add_numeric(name="tcp_yaw", size=1, data=[0.0])
    m = spec.compile()
    m.opt.timestep = timestep
    d = mujoco.MjData(m)
    # URDF 和评测端给的限位是 ±10 rad(没有意义):不拦的话规划器会把肘关节绕到 5 rad 以外的分支去,之后 TCP 目标再也回不到开局位姿(10-20 实测)。取交集
    lo = np.maximum(np.asarray(q_min, dtype=float), X5_Q_LIM[:, 0]) if q_min is not None else X5_Q_LIM[:, 0].copy()
    hi = np.minimum(np.asarray(q_max, dtype=float), X5_Q_LIM[:, 1]) if q_max is not None else X5_Q_LIM[:, 1].copy()
    dq = np.minimum(np.asarray(dq_max, dtype=float), X5_DQ_MAX) if dq_max is not None else np.full(6, X5_DQ_MAX)
    lim = Limits(q_min=lo, q_max=hi, dq_max=dq, ddq_max=np.full(6, 10.0), tau_max=np.full(6, 50.0))
    mujoco.mj_forward(m, d)
    return m, d, lim


def grip_val_of_width(width: float, lo: float = X5_GRIP_LO, hi: float = X5_GRIP_HI) -> float:
    """目标开度(两指间距,米)→ 0–1 夹爪指令(lo / hi:指令 0 / 1 对应的手指目标)。0 = 夹紧(手指目标 -1 cm,碰到东西就停),≥ 7.5 cm 当全开。"""
    w = float(width)
    if w >= 0.075:
        return 1.0
    if w <= 0.004:
        return 0.0
    return float(np.clip((w / 2 - lo) / (hi - lo), 0.0, 1.0))


class BridgeStopped(RuntimeError):
    """评测端结束了这一局(reset / 进程退出),循环线程该退出了。"""


class RoboDojoBridge:
    """两臂的 RoboDojoLoop 各在自己的线程里跑 step_window(照 robotwin_orig.DualCoupler),每个规划周期在这里碰头:
    拼成一条 RoboDojo 动作放进 act_q,然后等 obs_q 里的下一帧观测(策略服务端的 get_action 取动作、update_obs 放观测)。
    另一臂的 TCP 位姿以 frame "tcp:other" 给到各自的循环,每个窗口由 update_other_frames() 刷新。"""

    def __init__(self, timeout_s: float = 900.0, arms: tuple = ARMS):
        self.arms = tuple(arms)                                          # 单臂评测(LIBERO)只有一项,碰头就只等自己
        self.act_q, self.obs_q = queue.Queue(), queue.Queue()
        self._bar, self._box, self._res = threading.Barrier(len(self.arms), timeout=timeout_s), {}, None
        self.loops: dict = {}
        self.stopped = False
        self.steps = 0
        self.history: list = []                                          # 每步的物体位置和夹爪指令(离线分析用)

    def attach(self, loops: dict) -> None:
        self.loops = loops
        for cl in loops.values():
            cl.bridge = self
        import torch                                                   # torch.linalg 懒初始化,两个线程同时首次调用会报错:主线程先热一次
        for cl in loops.values():
            dev = getattr(cl, "dev", "cpu")
            torch.linalg.det(torch.eye(6, device=dev)); torch.linalg.solve(torch.eye(6, device=dev), torch.ones(6, device=dev))
        self.update_other_frames()

    def stop(self) -> None:
        self.stopped = True
        self.obs_q.put(None)
        self._bar.abort()

    def exchange(self, arm: str, q: list, grip: float) -> dict:
        self._box[arm] = (q, grip)
        try:
            idx = self._bar.wait()
            if idx == 0:
                if self.stopped:
                    raise BridgeStopped("评测端已结束这一局")
                while True:                                              # 等大模型 / 拍照时评测端走过「原地保持」,队列里有旧帧:发动作之前先清掉
                    try:
                        if self.obs_q.get_nowait() is None:
                            raise BridgeStopped("评测端已结束这一局")
                    except queue.Empty:
                        break
                self.act_q.put(self.action(self._box))
                self._res = self.obs_q.get()
                self.steps += 1
                if self._res is not None:
                    self.history.append({"step": self._res.get("step", self.steps), "grip": [self._box[a][1] for a in self.arms],
                                         "objects": {n: list(o["pos"]) for n, o in (self._res.get("objects") or {}).items()}})
            self._bar.wait()
        except threading.BrokenBarrierError as e:
            raise BridgeStopped("双臂同步中断:另一只手臂的循环出错或评测端已结束") from e
        if self._res is None:
            raise BridgeStopped("评测端已结束这一局")
        return self._res

    @staticmethod
    def action(box: dict) -> dict:
        out = {}
        for a in box:
            q, g = box[a]
            out[f"{a}_arm_joint_state"] = np.asarray(q, dtype=np.float32)
            out[f"{a}_ee_joint_state"] = np.asarray([g], dtype=np.float32)
        return out

    def update_other_frames(self) -> None:
        if len(self.loops) != 2:
            return
        for arm, cl in self.loops.items():
            other = self.loops["right" if arm == "left" else "left"]
            p_o, R_o = other.tcp()
            p_w, R_w = other.R_wb @ p_o + other.p_wb, other.R_wb @ R_o   # 对方 TCP 换到世界系再换到本臂基座系
            cl.extra_frames["tcp:other"] = (cl.R_wb.T @ R_w, cl.R_wb.T @ (p_w - cl.p_wb))

    def step_windows(self, spec_left, spec_right=None, cycles: int | None = None, specs: dict | None = None) -> dict:
        """两臂各跑一个窗口(spec 为 None = 沿用上一份;cycles 给了就只走这么多个规划周期,大脑等停稳时用半个窗口细查)。
        任一边出错就让另一边的碰头失败并把异常抛出来。"""
        res, errs = {}, {}

        def run(arm, spec):
            try:
                res[arm] = self.loops[arm].step_window(spec, cycles_per_window=cycles)
            except BaseException as e:                                 # noqa: BLE001
                errs[arm] = e
                self._bar.abort()

        specs = specs if specs is not None else ({"left": spec_left, "right": spec_right} if len(self.arms) == 2 else {self.arms[0]: spec_left})
        ts = [threading.Thread(target=run, args=(a, specs.get(a)), daemon=True) for a in self.arms]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self._bar.reset()
        if errs:
            raise next(iter(errs.values()))
        self.update_other_frames()
        return res


class RoboDojoLoop(ClosedLoop):
    FINGER_MAX, GRIP_LO, GRIP_HI, HELD_MIN = X5_FINGER_MAX, X5_GRIP_LO, X5_GRIP_HI, X5_HELD_MIN   # 子类(RoboTwin 的 aloha-agilex)换成自己的
    H_SECONDS = 0.48                                                   # MPPI 视野(秒)
    EE_BODY = "link6"                                                  # 镜像里末端连杆的名字(核对运动学用)

    def arm_loader(self, a: dict):
        return lambda: load_x5(a.get("q_min"), a.get("q_max"), a.get("dq_max"), timestep=self.dt_sim)

    def __init__(self, arm: str, info: dict, **kw):
        self.arm, self.bridge = arm, None
        a = info["arms"][arm]
        self.R_wb, self.p_wb = quat_R(a["base"][3:]), np.asarray(a["base"][:3], dtype=float)   # 被控手臂的基座在 RoboDojo 世界系(env 原点)下的位姿
        self.dt_sim = float(info["dt"])
        q0 = np.asarray(info["obs"]["arms"][arm]["q"], dtype=float)
        loader = self.arm_loader(a)
        H = max(4, int(round(self.H_SECONDS / self.dt_sim)))
        kw["mppi_kwargs"] = {**(kw.get("mppi_kwargs") or {}), "dt": self.dt_sim, "H": H}
        kw["executor_kwargs"] = {**(kw.get("executor_kwargs") or {}), "dt_plan": self.dt_sim}
        kw.setdefault("window", H * self.dt_sim)
        super().__init__(q_init=q0, model_loader=loader, **kw)
        self.log_dt = self.dt_sim
        self.table_z = float(info["table_z"] - self.p_wb[2])           # 桌面在基座系下的高度(基座装在桌面上,约 0)
        # 固定项的工作空间按 X5 的臂展(约 0.6 m)来;下界跟着桌面走,留出余量
        self.fixed = {**(self.fixed or {}), "workspace_lb": [0.03, -0.70, self.table_z - 0.03], "workspace_ub": [0.75, 0.70, 0.80],
                      "manip_min": 0.002, "manip_sigma": 0.001, "tcp_speed_max": X5_TCP_SPEED_MAX, "smooth_sigma": X5_SMOOTH_SIGMA}
        self.world, self._grip_val = info["obs"], float(info["obs"]["arms"][arm]["grip_val"])
        self._logd = mujoco.MjData(self.m)
        self.has_hand = True                                           # 夹爪不在镜像里驱动,但上层要看 tcp_state()["gripper"]
        self._sync()
        self.exe.set_plan(0.0, np.tile(q0, (26, 1)), np.zeros((26, self.nq)))
        self.t = 0.0

    # ───────────────────────────────────────── 坐标换算
    def to_base(self, pose) -> tuple:
        """RoboDojo 世界系(env 原点)下的 [x, y, z, qw, qx, qy, qz] → 基座系下的 (R, p)。"""
        return self.R_wb.T @ quat_R(pose[3:]), self.R_wb.T @ (np.asarray(pose[:3], dtype=float) - self.p_wb)

    def to_world(self, p) -> np.ndarray:
        return self.R_wb @ np.asarray(p, dtype=float) + self.p_wb

    def kinematics_error(self) -> tuple:
        """镜像(URDF)和 Isaac 里的 link6 位姿差多少:(米, 弧度)。两者运动学一致的话应该接近 0。"""
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, self.EE_BODY)
        R_s, p_s = self.to_base(self.world["arms"][self.arm]["ee_pose"])
        R_m = self.d.xmat[b].reshape(3, 3)
        ang = float(np.arccos(np.clip((np.trace(R_m.T @ R_s) - 1.0) / 2.0, -1.0, 1.0)))
        return float(np.linalg.norm(self.d.xpos[b] - p_s)), ang

    # ───────────────────────────────────────── 覆盖仿真版和被控对象打交道的方法
    def _sync(self) -> None:
        a = self.world["arms"][self.arm]
        n = self.nq
        self.d.qpos[:n], self.d.qvel[:n] = a["q"], a["dq"]
        self.d.qpos[n:n + 2] = np.clip(a["fingers"], 0.0, self.FINGER_MAX)
        mujoco.mj_forward(self.m, self.d)

    def _apply_gripper(self, g: dict) -> None:
        self._grip_val = grip_val_of_width(g["width"], self.GRIP_LO, self.GRIP_HI)

    def _install(self, comp, frames: dict, code_fn=None) -> None:   # 11-12:跟上 sim.py 10-27 加的 code_fn
        if comp.force_axis is not None:
            raise SpecRejected("这个场景(RoboDojo)走的是关节位置接口,没有力控:规格里不能有力轴(tcp_force 的 target 项);力的上界(mode upper)可以写")
        super()._install(comp, frames, code_fn=code_fn)

    def _advance(self, steps: int, dt: float, wi: int) -> None:
        """走完一个规划周期(40 ms):把周期末端的关节参考当作 RoboDojo 的动作发出去(环境内部线性插值过去),收回新观测。"""
        q_ref, dq_ref = self.exe.reference(self.t + steps * dt)
        st = self.bridge.exchange(self.arm, q_ref.tolist(), self._grip_val)
        self._ingest(st, q_ref, dq_ref, steps * dt, wi)

    def _ingest(self, st: dict, q_ref: np.ndarray, dq_ref: np.ndarray, dt: float, wi: int) -> None:
        m, ld, L = self.m, self._logd, self.log
        a = st["arms"][self.arm]
        q, dq = np.asarray(a["q"], dtype=float), np.asarray(a["dq"], dtype=float)
        n = self.nq
        ld.qpos[:n] = q
        mujoco.mj_kinematics(m, ld); mujoco.mj_comPos(m, ld)
        p, R, J = mj_tcp(m, ld, self.kin.site)
        self.exe.ref.qpos[:n] = q_ref
        mujoco.mj_kinematics(m, self.exe.ref); mujoco.mj_comPos(m, self.exe.ref)
        p_ref = mj_tcp(m, self.exe.ref, self.kin.site)[0]
        fw = float(sum(a["fingers"]))
        L["t"].append(self.t); L["q"].append(q); L["dq"].append(dq); L["p"].append(p); L["R"].append(R); L["v"].append(J @ dq); L["tau"].append(np.zeros(n))
        L["q_ref"].append(q_ref); L["dq_ref"].append(dq_ref); L["p_ref"].append(p_ref); L["window"].append(wi); L["raw_rate"].append(0.0)
        L["qpos"].append(np.concatenate([q, a["fingers"]])); L["F"].append(np.zeros(3)); L["f_axis"].append(0.0)
        L["contact"].append(False); L["watch"].append(np.zeros(0)); L["grip"].append((fw, 0.0))
        self.t += dt
        self.world = st
        self._sync()

    def tcp_state(self) -> dict:
        a = self.world["arms"][self.arm]
        w = float(sum(a["fingers"]))
        tgt = max(0.0, 2.0 * (self._grip_val * (self.GRIP_HI - self.GRIP_LO) + self.GRIP_LO))   # 指令对应的两指间距
        force = 20.0 if (self._grip_val < 0.1 and w > self.HELD_MIN) else 0.0               # 指令合上、手指却被挡住 → 夹着东西(碗壁只有 3 mm 厚,阈值要小)
        return {"force": self.F_filt.copy(), "contact": False, "gripper": {"width": w, "force": force, "target_width": tgt}}

    def hold(self, seconds: float) -> dict:
        for _ in range(int(round(seconds / self.window))):
            self.step_window(None)
        return self.world


def make_robodojo_loop(arm: str, info: dict, config: str = "tuned", **kw) -> RoboDojoLoop:
    """和 config.make_loop 一样的配置,只是被控对象换成 RoboDojo 里的一台 ARX X5。"""
    from .config import CONFIGS
    c = CONFIGS[config]
    mppi = {**c["mppi"], "sigma_dq": X5_SIGMA_DQ, **(kw.pop("mppi_kwargs", None) or {})}
    exe = {**c["exe"], **(kw.pop("executor_kwargs", None) or {})}
    return RoboDojoLoop(arm, info, mppi_kwargs=mppi, executor_kwargs=exe, **{**c["loop"], **kw})
