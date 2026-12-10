# -*- coding: utf-8 -*-
"""闭环仿真:LLM 窗口(500 ms,这里用手写的 Cost Spec 代替 LLM)→ MPPI 规划(50 Hz)→ 力矩执行器(1 kHz)→ MuJoCo FR3。

执行器是设计文档 §7.2 的控制律:
    e = [p_ref - p ; log(R_ref Rᵀ)∨]        ė = J(q_ref) dq_ref - J(q) dq
    W = K_x e + D_x ė + n·(g_c·f_ff + W_I)   K_x:运动轴 k_trans / k_rot,力轴(沿 n)k_force;D_x = 2√K_x
    τ = Jᵀ W + (I - Jᵀ J#ᵀ)(K_n (q_ref - q) - D_n dq) + C(q, dq) dq        (+ 重力补偿:真机上由 Franka 自己加)
    之后逐关节限幅、限制变化率(1000 Nm/s,即每毫秒 1 Nm)。
力轴(第 3 层)只在规格里有 force 项时才有:n 是压入方向,f_ff 是规划器给的前馈力,g_c 是接触门控(没接触时前馈关掉),
W_I = k_I ∫(F_des - F_meas)dt 是小积分项(限幅 ±10 N)。
"""
from __future__ import annotations

import time

import mujoco
import numpy as np
import torch

from . import default_device
from .cost import CostModel, rotvec_to_matrix
from .mppi import MPPI
from .robot import HOME_Q, Kinematics, contact_wrench, grip_actuator, gripper_state, load_model, load_scene, mj_tcp, set_gripper
from .spec import compile_spec


def rot_log(R: np.ndarray) -> np.ndarray:
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.arccos(cos)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * (0.5 if ang < 1e-6 else ang / (2.0 * np.sin(ang)))


class SpecRejected(ValueError):
    """规格通过了格式校验,但按当前状态不能用。"""


def quat_wxyz(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).flatten())
    return q


def hold_spec(p, R, speed_max: float | None = None) -> dict:
    """保持当前位姿的规格。没有可用规格时的兜底,也是文档 §8.4 的降级规格(低权重保持 + 速度上限 0.05 m/s)。"""
    terms = [{"id": "hold_pos", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x", "y", "z"], "mode": "target",
              "target": [float(v) for v in p], "sigma": 0.005, "weight": 1},
             {"id": "hold_ori", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target",
              "target": quat_wxyz(R).tolist(), "sigma": 0.05, "weight": 1}]
    if speed_max is not None:
        terms.append({"id": "slow", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": speed_max, "sigma": 0.01, "penalty": "hard"})
    return {"intent": "保持当前位姿", "terms": terms}


class Executor:
    def __init__(self, m, d, site, limits, k_trans=1500.0, k_rot=100.0, k_null=10.0, dt_plan=0.02, null_damp_ref=False, d_scale=1.0,
                 k_force=200.0, k_int=2.0, int_limit=10.0, contact_on=3.0, contact_off=1.5, off_time=0.15):
        self.m, self.d, self.site, self.lim, self.dt_plan = m, d, site, limits, dt_plan
        self.k_trans, self.k_rot, self.d_scale = k_trans, k_rot, d_scale
        self.Kn, self.Dn = k_null, 2.0 * np.sqrt(k_null)
        # 文档的零空间阻尼是 -D_n·dq(对绝对速度)。null_damp_ref=True 改成 D_n·(dq_ref - dq):只阻尼偏离参考的那部分。
        self.null_damp_ref = null_damp_ref
        # 力轴(§7.3):刚度 k_force(N/m);积分增益 k_int(1/s)和限幅(N);接触判定:沿力轴的实测力超过 contact_on 持续 20 ms 算接触,
        # 低于 contact_off 持续 20 ms 算分离。
        self.k_force, self.k_int, self.int_limit, self.contact_on, self.contact_off = k_force, k_int, int_limit, contact_on, contact_off
        # off_time:文档是 20 ms。手臂一开始横向滑动,关节摩擦换向会让压力在几十毫秒里掉到接近 0 再回来,20 ms 就判分离会来回翻。
        self.off_time = off_time
        self.ref = mujoco.MjData(m)                    # 只用来算参考位姿和它的雅可比
        self.grav = mujoco.MjData(m)                   # 只用来算重力项
        self._g = np.zeros(m.nv)
        self.plan = None
        self.force = None                              # 当前计划的力轴:None 或 {"n": 压入方向, "F_des": 目标力或 None}
        self.F_meas = np.zeros(3)                      # 机器人对环境的力(基座系,已低通),由外面每毫秒写入
        self.in_contact, self.g_c, self.W_I, self._timer = False, 0.0, 0.0, 0.0
        self._n_last, self._blend = None, 0.0          # 力轴刚度的过渡:0 = 这根轴是运动轴刚度,1 = 力轴刚度;50 ms 走完,免得力矩跳变
        self._bump, self._bias, self._bias_left, self._tau_last = False, np.zeros(7), 0.0, np.zeros(7)
        self.tau_prev = np.zeros(7)
        self.raw_rate = 0.0
        self.mode = "hold"
        # 软轴(2026-10-11,写字力度三层改造的第 1 层,对应真机桥接的笛卡尔阻抗软模式):None 或 {"n_tool": 工具坐标下的单位向量, "k": N/m}
        # (或 "n":基座系向量)。这根轴上的刚度从 k_trans 降到 k,其余方向不变;笔压 = k × 指令压入深度,不再靠力读数闭环。
        # 和力轴不同:它不需要接触判定、不需要规划器的力前馈,纯粹把这根轴放软。沿笔杆轴放软时合力方向 ≈ 笔杆,和第 2 层「拖笔」自洽。
        self.soft = None
        # 关节摩擦前馈(2026-10-12):tau += friction_ff × 模型里的 dof_frictionloss × tanh(dq / friction_eps)。0 = 不补(原来的行为)。
        # 写字时查明:慢速行笔(5 mm/s)下规划器得把参考拉前 5–8 mm 才拖得动手臂,这 ~12 N 的横向弹簧力经关节干摩擦(1.1 Nm)折射出
        # ±1–2 N 的竖直分量(每 mm 横向滞后约 0.22 N),随行笔方向变,是软轴写字时笔压一笔一个样的主因;补掉大半之后滞后和折射都小了。
        self.friction_ff, self.friction_eps = 0.0, 0.02
        # 参考修正钩子(2026-10-12 晚,「每笔落笔探到力再走」):每拍把插值出来的 q_ref 交给它改一下再用(仿真里对应真机 real.py 的 _press_step)。None = 不改
        self.press_hook = None

    def set_plan(self, stamp: float, q_ref: np.ndarray, dq_ref: np.ndarray, f_ff: np.ndarray | None = None, force: dict | None = None,
                 reset: bool = False) -> None:
        """计划包(§7.1):stamp、q_ref / dq_ref 各 26 个点;有力轴时再带前馈力 f_ff(26 个点)和力轴的方向、目标力。
        reset:这份计划的参考是从实测位置重新起步的(和上一份不连续)。"""
        self.plan = (stamp, q_ref, dq_ref, f_ff)
        changed = (force is None) != (self.force is None)
        if force is None and self.force is not None:   # 力轴撤掉:门控和积分清零
            self.g_c, self.W_I, self.in_contact, self._timer = 0.0, 0.0, False, 0.0
        self.force = force
        if changed or reset:                           # 参考或力轴设置不连续:下一拍算出新旧任务力之差,100 ms 内线性放掉,免得力矩跳变
            self._bump = True

    def reference(self, t: float):
        """计划包在时刻 t 的三次 Hermite 插值。计划用完之后保持末端位置、速度为零(§7.4 的保持模式)。"""
        stamp, Q, DQ = self.plan[:3]
        s = (t - stamp) / self.dt_plan
        n = len(Q) - 1
        if s >= n:
            self.mode = "hold"
            return Q[-1].copy(), np.zeros(len(Q[-1]))
        self.mode = "track"
        i = int(max(np.floor(s), 0)); u = s - i; h = self.dt_plan
        h00, h10, h01, h11 = 2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2
        q = h00 * Q[i] + h10 * h * DQ[i] + h01 * Q[i + 1] + h11 * h * DQ[i + 1]
        dq = ((6 * u ** 2 - 6 * u) * Q[i] + (3 * u ** 2 - 4 * u + 1) * h * DQ[i] + (-6 * u ** 2 + 6 * u) * Q[i + 1]
              + (3 * u ** 2 - 2 * u) * h * DQ[i + 1]) / h
        return q, dq

    def ff(self, t: float) -> float:
        """前馈力在时刻 t 的线性插值;计划用完之后 100 ms 内降到 0(§7.4)。没有力轴时是 0。"""
        stamp, FF = self.plan[0], self.plan[3]
        if FF is None or FF.shape[-1] == 0:
            return 0.0
        s = (t - stamp) / self.dt_plan
        n = len(FF) - 1
        if s >= n:
            return float(FF[-1, 0]) * max(0.0, 1.0 - (s - n) * self.dt_plan / 0.1)
        i = int(max(np.floor(s), 0)); u = max(s - i, 0.0)
        return float((1 - u) * FF[i, 0] + u * FF[i + 1, 0])

    def gravity(self) -> np.ndarray:
        """当前位形下的重力项(机械臂 + 夹爪;夹着的物体不算,它是外力)。"""
        g = self.grav
        g.qpos[:] = self.d.qpos; g.qvel[:] = 0.0
        mujoco.mj_kinematics(self.m, g); mujoco.mj_comPos(self.m, g); mujoco.mj_comVel(self.m, g)
        mujoco.mj_rne(self.m, g, 0, self._g)
        return self._g[:7].copy()

    def torque(self, t: float):
        m, d, dt = self.m, self.d, self.m.opt.timestep
        q_ref, dq_ref = self.reference(t)
        if self.press_hook is not None:
            q_ref = self.press_hook(q_ref, dt)
        self.ref.qpos[:7] = q_ref
        mujoco.mj_kinematics(m, self.ref); mujoco.mj_comPos(m, self.ref)
        p_ref, R_ref, J_ref = mj_tcp(m, self.ref, self.site)
        p, R, J = mj_tcp(m, d, self.site)
        q, dq = d.qpos[:7].copy(), d.qvel[:7].copy()
        e = np.concatenate([p_ref - p, rot_log(R_ref @ R.T)])
        de = J_ref @ dq_ref - J @ dq
        Kt, Dt = self.k_trans * np.eye(3), self.d_scale * 2.0 * np.sqrt(self.k_trans) * np.eye(3)
        f_axis = 0.0
        if self.force is not None:
            self._n_last = self.force["n"]
        # 力轴只在【接触之后】才变软(文档是有力项就一直软)。没接触时用 200 N/m 的话,关节摩擦能让 TCP 落后参考 1–2 cm,
        # 靠近表面又慢又不准;保持运动轴刚度靠近,碰上之后 50 ms 内降到力轴刚度。
        soft = self.force is not None and self.in_contact
        self._blend = min(1.0, self._blend + dt / 0.05) if soft else max(0.0, self._blend - dt / 0.05)
        if self._blend > 0.0:                          # 沿 n 的刚度在 k_trans 和 k_force 之间按 _blend 过渡
            n = self._n_last
            P = np.outer(n, n)
            k_n = self.k_trans + self._blend * (self.k_force - self.k_trans)
            Kt = self.k_trans * (np.eye(3) - P) + k_n * P
            Dt = self.d_scale * 2.0 * (np.sqrt(self.k_trans) * (np.eye(3) - P) + np.sqrt(k_n) * P)
        if self.soft is not None and self._blend <= 0.0:          # 软轴(见 __init__):沿 n 的刚度换成 soft["k"]
            n_s = R @ np.asarray(self.soft["n_tool"], float) if "n_tool" in self.soft else np.asarray(self.soft["n"], float)
            n_s = n_s / max(np.linalg.norm(n_s), 1e-9)
            P = np.outer(n_s, n_s)
            k_s = float(self.soft["k"])
            Kt = self.k_trans * (np.eye(3) - P) + k_s * P
            Dt = self.d_scale * 2.0 * (np.sqrt(self.k_trans) * (np.eye(3) - P) + np.sqrt(k_s) * P)
        if self.force is not None:
            n = self.force["n"]
            Fn = float(n @ self.F_meas)
            want = (Fn < self.contact_off) if self.in_contact else (Fn > self.contact_on)        # 状态要翻转的条件持续 20 ms 才翻
            self._timer = self._timer + dt if want else 0.0
            if self._timer >= (self.off_time if self.in_contact else 0.02):   # 判接触 20 ms;判分离要更久,压力短暂掉到零不算
                self.in_contact, self._timer = not self.in_contact, 0.0
            self.g_c = min(1.0, self.g_c + dt / 0.05) if self.in_contact else max(0.0, self.g_c - dt / 0.1)   # 前馈门控:50 ms 放开,100 ms 关掉
            if self.in_contact and self.force["F_des"] is not None:
                self.W_I = float(np.clip(self.W_I + self.k_int * (self.force["F_des"] - Fn) * dt, -self.int_limit, self.int_limit))
            elif not self.in_contact:
                self.W_I *= max(0.0, 1.0 - dt / 0.1)
            f_axis = self.g_c * self.ff(t) + self.W_I
            F_task = Kt @ e[:3] + Dt @ de[:3] + n * f_axis
        else:
            F_task = Kt @ e[:3] + Dt @ de[:3]
        W = np.concatenate([F_task, self.k_rot * e[3:] + self.d_scale * 2.0 * np.sqrt(self.k_rot) * de[3:]])
        J_pinv = J.T @ np.linalg.inv(J @ J.T + 1e-9 * np.eye(6))
        N = np.eye(7) - J.T @ J_pinv.T
        g = self.gravity()
        coriolis = d.qfrc_bias[:7] - g
        dq_err = (dq_ref - dq) if self.null_damp_ref else -dq
        tau = J.T @ W + N @ (self.Kn * (q_ref - q) + self.Dn * dq_err) + coriolis
        if self.friction_ff > 0.0:
            tau = tau + self.friction_ff * m.dof_frictionloss[:7] * np.tanh(dq / self.friction_eps)
        if self._bump:                                 # 参考 / 力轴设置刚换:新旧指令力矩之差在 100 ms 内线性放掉
            self._bias, self._bias_left, self._bump = self._tau_last - tau, 0.1, False
        self._tau_last = tau.copy()
        if self._bias_left > 0.0:
            tau = tau + self._bias * (self._bias_left / 0.1)
            self._bias_left -= dt
        tau = np.clip(tau, -self.lim.tau_max, self.lim.tau_max)
        step = self.lim.dtau_max * dt
        self.raw_rate = float(np.abs(tau - self.tau_prev).max() / dt)   # 限幅之前想要的力矩变化率,Nm/s
        tau = np.clip(tau, self.tau_prev - step, self.tau_prev + step)
        self.tau_prev = tau
        self.f_axis = f_axis
        return tau + g, tau, (q_ref, dq_ref, p_ref, R_ref, p, R, J)


class ClosedLoop:
    """一次闭环仿真。schedule:每个窗口一份 Cost Spec(dict);None 表示这个窗口 LLM 没有给出新规格。"""

    def __init__(self, device=None, q_init=HOME_Q, delay_cycles=1, window=0.5, blend=0.05, fixed=None,
                 frames=None, mppi_kwargs=None, executor_kwargs=None, seed=0, offset_feedback=False, offset_tau=0.1, offset_gate=None,
                 predict_start=False, tiered=False, strict_terms=False, offset_lateral=False, offset_ori=False, offset_gate_w=0.1, scene=None,
                 model_loader=None):
        device = device or default_device()
        self.dev, self.window, self.blend, self.delay = device, window, blend, delay_cycles
        # predict_start(文档没有,默认关):计划要晚 delay 个周期才生效,规划起点就取旧计划在【生效时刻】的参考,
        # stamp 也记成生效时刻;配合 MPPI 的 pin_first,新旧计划在交接点位置、速度都连续。
        # tiered(文档没有,默认关):固定项的 hard 限值 > 规格里的 hard 项 > 其余代价,分三层严格优先(见 _cost_fn)。
        self.predict_start, self.tiered = predict_start, tiered
        # strict_terms(文档是 False:不合格的项单独丢掉,其余照用)。True:只要有一项不合格,整份都不用、沿用上一份。
        # LLM 在环时用 True:被丢掉的常常是约束项(限速、关节范围),剩下的驱动项照跑就等于没有约束。
        self.strict_terms = strict_terms
        # 跟踪偏差反馈(文档没有,默认关):把「实测 TCP 位置 - 参考 TCP 位置」低通之后加到规划器预测的位置上。
        # 文档的 rollout 假设「运动轴上实际 ≈ 参考」,执行器的稳态偏差规划器看不见;开了这个之后位置目标是对实测位置说的。
        # offset_gate(m/s):参考 TCP 速度高于它时不累积偏差、让它衰减回零 —— 运动中的偏差是跟踪滞后,不是稳态偏差,
        # 把它当成常值补进去会在到位时超调。None = 不设门限。
        self.offset_feedback, self.offset_tau, self.offset, self.offset_gate = offset_feedback, offset_tau, None, offset_gate
        # offset_lateral:超过门限时只丢掉【沿运动方向】的那部分偏差(那是跟踪滞后),垂直于运动方向的偏差照样补。
        #   不开的话,匀速直线运动时横向 2–3 mm 的偏差一直补不上。
        # offset_ori:姿态也做同样的补偿(实测姿态相对参考姿态的旋转,低通后左乘到规划器预测的姿态上);offset_gate_w 是角速度门限 rad/s。
        self.offset_lateral, self.offset_ori, self.offset_gate_w, self.offset_R = offset_lateral, offset_ori, offset_gate_w, None
        self._offset_rv = np.zeros(3)
        # scene:None = 只有机械臂(第 1、2 层的验证);dict = load_scene 的参数(夹爪 + 桌面 + 方块)。
        # model_loader:别的机械臂(ARX X5 等)的运动学镜像,() -> (m, d, Limits);给了它就不用 scene / FR3。
        if model_loader is not None:
            self.m, self.d, self.lim = model_loader()
        else:
            self.m, self.d, self.lim = load_scene(**scene) if scene is not None else load_model()
        self.has_hand = scene is not None and model_loader is None
        self.kin = Kinematics(self.m, device=device)
        self.nq = nq = self.kin.n                                             # 机械臂关节个数:FR3 7,ARX X5 6
        self.d.qpos[:nq] = q_init
        mujoco.mj_forward(self.m, self.d)
        # 第 3 层:force_cfg 是当前规格的力轴(spec.CompiledSpec.force_axis);est 是每个力轴 frame 的在线估计(§5.2);
        # F_filt 是机器人对环境的力(基座系,10 ms 低通),对应真机的 -O_F_ext_hat_K。
        self.force_cfg, self.est, self.F_filt, self.tau_ext, self._reset_next = None, {}, np.zeros(3), np.zeros(nq), False
        self.M_filt = np.zeros(3)                                             # 同一组接触力对 TCP 的力矩(基座系,10 ms 低通;真机对应 -O_F_ext_hat_K 的后三维)
        # 软轴(2026-10-11):soft_axis 基座系单位向量,或 soft_axis_tool 工具坐标下的单位向量(每个周期按实测姿态换到基座系)。
        # 这根轴上参考故意压在表面以下,规划器不把它当跟踪误差去补(真机软模式 / 仿真 Executor.soft 都用它)。
        self.soft_axis, self.soft_axis_tool = None, None
        # soft_expect(p_ref_tcp, R_ref) -> 基座系向量:软轴上【预期】的偏移(实际 − 参考;参考压进纸面多深,实际就被纸挡住多少)。
        # 给了它,软轴方向的跟踪偏差反馈不再整个去掉,而是扣掉预期偏移后照常补 —— 否则规划器在这根轴上是开环的,参考会带 2–3 mm 的偏差和 1–2 mm 的抖动,
        # 笔压跟着 ±1 N 地晃(10-12 仿真:参考笔尖深度 −1.5~−2.9 mm,计划 −4.6 mm,力和它的相关系数 −0.7~−0.86)。
        self.soft_expect = None
        self.grasp_point = None                                               # 工具坐标下的被控点(笔尖):给抓点力矩监控用(moment_monitor)
        # 笔压回路(2026-10-12 晚,仿真版,只做 probe 模式;见 press_on / _press_step;真机版在 real.py)
        self.press, self._press_d, self._pressd = None, 0.0, None
        self._was_in_contact = False
        # 接触保护(§7.2「外力超阈值时切换到保持模式」):这根轴不是力轴、实测接触力却超过 f_safe 时,执行器立刻改为保持实测位置,
        # 规划器从实测位置重新起步,并立一道挡板不许再往顶着的方向走,直到换了新规格。规格里写了 force_norm 上界就用它当阈值。
        self.f_safe, self._barrier, self.guard_trips = 15.0, None, []
        self.path_resume = False                                              # True:同一条折线重发时接着走(_resume_paths)
        # 力偏差反馈(及其低通时间);接触状态翻转时重置参考。低通取 0.2 s:取 0.05 s 时,力项的 sigma 写得很小(0.5 N)会让
        # 「实测力 → 规划 → 执行」这个环振荡起来(约 5 Hz,压力在 0 和 15 N 之间来回)。
        self.use_f_off, self.reset_on_flip, self.f_off_tau = True, True, 0.2
        self.search_depth = 0.03                                              # 没碰到表面时,最多比感知给的位置多往前找这么远(米)
        self.watch, self._watch_f = [], np.zeros(0)                           # 要单独记录接触力的几何体对(见 watch_contacts)
        self.gripper_cmd = None
        self.exe = Executor(self.m, self.d, self.kin.site, self.lim, **(executor_kwargs or {}))
        self.mppi = MPPI(self.kin, self.lim, device, window=window, seed=seed, **(mppi_kwargs or {}))
        self.fixed, self.extra_frames = fixed, dict(frames or {})
        self.paths = {}                                                       # 规格里能按名字引用的折线(spec.py 取舍 10),由上层填
        self.t = 0.0
        self.exe.set_plan(0.0, np.tile(self.d.qpos[:nq], (26, 1)), np.zeros((26, nq)))
        self._grip_id = grip_actuator(self.m) if self.has_hand else -1
        self.cost_new = self.cost_old = None
        self.log = {k: [] for k in ("t", "q", "dq", "p", "R", "v", "tau", "q_ref", "dq_ref", "p_ref", "window", "raw_rate",
                                    "qpos", "F", "M", "f_axis", "contact", "grip", "watch", "press_d")}
        self.plan_ms, self.windows, self.cycles, self.window_models = [], [], [], []
        self.arm_coll, self.coll_plan = None, None   # 双臂之间的碰撞代价(arm_collision.ArmCollision,双臂时挂上)
        # 2026-10-24 连杆层(link_geom.py):link_geom 给规格里 level="link" 的项求值;world 是规划器自带的世界障碍物代价(所有接口共用);
        # extra_costs 是别的附加代价 [(roll) -> (soft (K,), viol (K,))],viol 放最高层(见 _cost_fn)
        self.link_geom, self.world, self.extra_costs = None, None, []
        self.ext_hub = None                    # 外部位姿(ext_pose.ExtPoseHub,attach_ext 挂上):规格里的 ext:名字 坐标系 / body
        self.ext_log = []                  # 每个规划周期刷新外部位姿的记录(诊断用)
        self.ext_lead = 0.0                # 跟随移动目标时的自适应前瞻(秒):执行层落后参考多久,目标就多往前预测多久
        self.ext_lead_max = 0.3
        self.ext_lead_alpha = 0.02         # 前瞻估计的低通系数(每个规划周期);S9 诊断里 0.02 太慢,5 s 的笔画走完还没收敛
        self.log_dt = self.m.opt.timestep                                      # 记录的时间间隔
        self._pending, self._cycle = [], 0                                    # (生效的周期号, stamp, q_ref, dq_ref, f_ff, 力轴);已跑的规划周期数

    def _T(self, a):
        return torch.as_tensor(np.asarray(a, dtype=np.float64), device=self.dev, dtype=self.kin.dtype)

    def measured_roll(self, q_seq: np.ndarray, dq_seq: np.ndarray, tau0=0.0, F=None, n=None) -> dict:
        """把实测的一串 (q, dq) 拼成 rollout 的格式,用同一套求值代码算各项的实际值。q_seq (S,7),dq_seq (S,7)。
        F (S,3):同一时刻实测的机器人对环境的力;n:力轴的压入方向。给了就把实测力填进去(第 3 层的项、tau_ext 用)。"""
        q = self._T(np.concatenate([q_seq[:1], q_seq], 0))[None]             # 第 0 个是占位,取值时用的是 1..S
        dq = self._T(dq_seq)[None]
        p, R, J = self.kin.fk(q, jacobian=True)
        twist = (J[:, 1:] @ dq.unsqueeze(-1)).squeeze(-1)                     # 实测速度配实测位形的雅可比
        roll = {"q": q, "dq": dq, "ddq": torch.zeros_like(dq), "p": p, "R": R, "J": J, "twist": twist,
                "dq_prev": dq[0, 0], "tau0": tau0, "dt": self.mppi.dt, "window": self.window,
                "f_ff": torch.zeros(1, dq.shape[1], 0, device=self.dev, dtype=self.kin.dtype), "f_prev": torch.zeros(0, device=self.dev, dtype=self.kin.dtype)}
        if F is not None and n is not None:
            Fm, nn = self._T(F)[None], self._T(n)
            Fn = Fm @ nn
            roll.update({"F_n": torch.relu(Fn), "F_ext": Fn, "F_t": Fm - Fn[..., None] * nn, "F_axis": nn})
        return roll

    def watch_contacts(self, pairs) -> None:
        """另外记录几对几何体之间的法向接触力(N,10 ms 低通),只用于事后判定,比如「方块压桌面的力」。pairs: [(几何体名, 几何体名), …]。"""
        gid = lambda n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.watch = [tuple(sorted((gid(a), gid(b)))) for a, b in pairs]
        self._watch_f = np.zeros(len(self.watch))

    def _watch_step(self, dt: float) -> None:
        raw, w = np.zeros(len(self.watch)), np.zeros(6)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            key = tuple(sorted((c.geom1, c.geom2)))
            if key in self.watch:
                mujoco.mj_contactForce(self.m, self.d, i, w)
                raw[self.watch.index(key)] += w[0]
        self._watch_f = self._watch_f + (dt / 0.01) * (raw - self._watch_f)

    def tcp_state(self) -> dict:
        """给上层(LLM)看的接触和夹爪状态。"""
        out = {"force": self.F_filt.copy(), "moment": self.M_filt.copy(), "contact": bool(np.linalg.norm(self.F_filt) > 3.0)}
        if self.has_hand:
            out["gripper"] = gripper_state(self.m, self.d)
        return out

    # ───────────────────────────────────────── 外部位姿(2026-10-21,ext_pose.py / skills.py)
    def attach_ext(self, hub) -> None:
        """挂上外部位姿:规格里就能用 ext:名字 当坐标系(跟随目标)、用 "body": "ext:名字" 当被控对象。"""
        self.ext_hub = hub

    def _tcp_at(self, t_loop: float):
        """过去某时刻(本闭环的钟)的实测 TCP 位姿,取日志里最近的一条;日志还空时用现在的。"""
        L = self.log
        if not L["t"]:
            p_, R_ = self.tcp()                                               # tcp() 返回 (p, R)
            return R_, p_
        import bisect
        i = min(max(bisect.bisect_left(L["t"], t_loop), 0), len(L["t"]) - 1)
        if i > 0 and abs(L["t"][i - 1] - t_loop) < abs(L["t"][i] - t_loop):
            i -= 1
        return np.asarray(L["R"][i]), np.asarray(L["p"][i])

    def _ext_bodies_used(self, model) -> set:
        return {t.extra["body"] for t in model.terms if "body" in t.extra} if model is not None else set()

    def _update_bodies(self) -> None:
        """新来的外部测量配上同一时刻的 TCP 位姿,更新被控体相对 TCP 的估计。"""
        from .ext_pose import BodyEstimate
        hub = self.ext_hub
        off = hub.now() - self.t                                              # hub 的钟 - 本闭环的钟
        for name in list(hub.tracks):                                         # 所有有测量的外部坐标系都估(第一份引用它当 body 的规格才有估计可用;不当 body 用的不会被读)
            tr = hub.tracks.get(name)
            if tr is None or tr.static or tr.parent is not None:
                continue
            est = hub.bodies.setdefault(name, BodyEstimate(name))
            for t_m, R_m, p_m in [h for h in list(tr.history) if h[0] > est.t_last]:
                R_tcp, p_tcp = self._tcp_at(t_m - off)
                est.update(R_tcp, p_tcp, R_m, p_m, t_m)

    def _ext_into(self, model, t_query_loop: float) -> None:
        """把外部坐标系(预测到 t_query_loop 这一刻)和被控体估计写进代价模型。"""
        hub = self.ext_hub
        off = hub.now() - self.t
        for k in [k for k in model.frames if k.startswith("ext:")]:
            name = k.split(":", 1)[1]
            if name not in hub.tracks:
                continue
            R, p, v, w, fresh = hub.pose(name, t_query_loop + off + self.ext_lead)   # 多预测 ext_lead:执行层的滞后由参考超前来抵
            model.frames[k] = (self._T(R), self._T(p))
            if fresh and (np.linalg.norm(v) > 1e-4 or np.linalg.norm(w) > 1e-3):
                model.frame_vel[k] = (self._T(v), self._T(w))
            else:
                model.frame_vel.pop(k, None)
        for name in self._ext_bodies_used(model):
            est = hub.bodies.get(name)
            if est is None or est.n == 0:
                raise SpecRejected(f"还没测到外部坐标系 ext:{name} 相对 TCP 的位姿(被控体估计要先有测量)")
            model.bodies[name] = (self._T(est.R), self._T(est.p))

    def _refresh_ext(self, t_start: float) -> None:
        """每个规划周期:更新被控体估计,把外部坐标系预测到这次规划的起点,写进新旧两份代价模型。"""
        self._update_bodies()
        # 自适应前瞻:跟随的目标在动时,量「实测落后参考多少秒」(沿目标运动方向),低通。执行层(力矩 / 关节桥接)总有几十毫秒的跟踪滞后,
        # 跟踪偏差补偿(offset_feedback)故意不补沿运动方向那一分量(对静止目标会超调),所以移动目标要靠这里让参考超前
        L = self.log
        moving = [(k, vw) for k, vw in (self.cost_new.frame_vel.items() if self.cost_new is not None else []) if k.startswith("ext:")]
        if moving and L["p"]:
            k_mv, (v_f, w_f) = moving[0]
            # 用【TCP 所在点】的坐标系速度 v + w × (p − p_frame),不是原点速度:纸在原地转时原点不动,但笔尖下面的纸面在动,滞后照样要补(10-25 S9 转动题诊断)
            p_f = self.cost_new.frames[k_mv][1].cpu().numpy()
            v = v_f.cpu().numpy() + np.cross(w_f.cpu().numpy(), np.asarray(L["p"][-1]) - p_f)
            sp = float(np.linalg.norm(v))
            if sp > 0.01:
                lag = float((np.asarray(L["p_ref"][-1]) - np.asarray(L["p"][-1])) @ (v / sp)) / sp
                self.ext_lead = float(np.clip(self.ext_lead + self.ext_lead_alpha * (lag - self.ext_lead), 0.0, self.ext_lead_max))
        elif not moving:
            self.ext_lead *= 0.98
        for model in (self.cost_new, self.cost_old):
            if model is not None:
                try:
                    self._ext_into(model, t_start)
                except SpecRejected:
                    pass
        if self.cost_new is not None:
            used = [k for k in self.cost_new.frames if k.startswith("ext:")]
            self.ext_log.append({"t": self.t, **{k: round(self.ext_hub.age(k.split(':', 1)[1]), 4) for k in used}})
            self.ext_log = self.ext_log[-5000:]

    def _start_window(self, spec, index: int) -> None:
        p, R, _ = mj_tcp(self.m, self.d, self.kin.site)
        if self.ext_hub is not None:
            self._update_bodies()
        frames = {"base": (np.eye(3), np.zeros(3)), "tool": (R, p), **self.extra_frames, **(self.ext_hub.frames() if self.ext_hub is not None else {})}
        rec = {"index": index, "t": self.t, "accepted": False, "reason": None, "warnings": [], "rejected_terms": [], "notes": []}
        if spec is not None:
            code_fn = spec.get("code_fn")                                     # 2026-10-27 LLM→Code 行:大模型写的代价代码(可调用对象),不进编译器
            if code_fn is not None:
                spec = {k: v for k, v in spec.items() if k != "code_fn"}
            comp = compile_spec(spec, frames, self.lim, paths=self.paths)
            rec.update({"accepted": comp.ok, "reason": comp.reject_reason, "warnings": comp.warnings,
                        "rejected_terms": comp.rejected_terms, "notes": comp.notes, "intent": comp.intent})
            if comp.ok and not comp.terms and code_fn is None:
                rec.update({"accepted": False, "reason": "没有任何可用的第 1、2 层原子项"})
            elif comp.ok and self.strict_terms and comp.rejected_terms:
                rec.update({"accepted": False, "reason": f"有 {len(comp.rejected_terms)} 项不合格,整份不用"})
            elif comp.ok:
                try:
                    self._install(comp, frames, code_fn=code_fn)
                    if comp.gripper is not None and self.has_hand:           # 夹爪不进代价函数,规格被采用时直接执行
                        self._apply_gripper(comp.gripper)
                        self.gripper_cmd = rec["gripper"] = comp.gripper
                except SpecRejected as e:
                    rec.update({"accepted": False, "reason": str(e)})
                except Exception as e:                                        # 编译器没拦住的形状/类型问题:当作整份被拒
                    rec.update({"accepted": False, "reason": f"求值失败: {type(e).__name__}: {e}"})
        else:
            rec["reason"] = "这个窗口没有新规格"
        if self.cost_new is None:                                             # 还没有任何可用的规格:保持当前位姿
            self._install(compile_spec(hold_spec(p, R), frames, self.lim), frames)
            rec["fallback"] = "hold"
        self.windows.append(rec)
        self.window_models.append((self.cost_new, self.t_window))

    def _estimate(self, fa: dict) -> dict:
        """力轴 fa 的在线估计(§5.2)。第一次用到某个表面时,表面位置取感知给的 frame 原点;tool 的力轴没有先验,先当作前方 1 m 都没有东西。"""
        p = self.tcp()[0]
        n, key = fa["n"], fa["frame"]
        if key == "tool" or key not in self.est:
            if key == "tool":                                                 # n 每个窗口都可能变:接触着就按当前接触点重算,否则未知
                e = self.est.get(key, {"k_e": 2.0e4, "mu": 0.3})
                e["s_n"] = float(n @ p - (n @ self.F_filt) / e["k_e"]) if self.exe.in_contact else float(n @ p) + 1.0
            else:
                s_n = float(n @ fa["origin"])
                if fa.get("point") is not None:                               # 接触点不是 TCP(笔尖):表面位置换算到 TCP 该在的位置(工具轴垂直于表面时是常数偏移)
                    s_n -= float(n @ (self.tcp()[1] @ np.asarray(fa["point"], float)))
                e = {"s_n": s_n, "k_e": 2.0e4, "mu": 0.3}
            e["s0"], e["lost"] = e["s_n"], False
            e["buf"] = []
            self.est[key] = e
        return self.est[key]

    def _update_estimate(self, p_meas, v_meas, p_ref=None) -> None:
        """每个规划周期用实测的 TCP 位置和力更新表面位置、环境刚度、摩擦系数,并写进规划器的接触模型。"""
        fa = self.force_cfg
        if fa is None:
            return
        n, e = fa["n"], self.est[fa["frame"]]
        Fn, x = float(n @ self.F_filt), float(n @ p_meas)
        if self.exe.in_contact:
            e["buf"] = (e["buf"] + [(x, Fn)])[-50:]
            if len(e["buf"]) >= 10:
                xs, Fs = np.array(e["buf"]).T
                if xs.std() > 2e-4:                                           # 位移有足够变化才估刚度
                    slope = float(np.cov(xs, Fs)[0, 1] / xs.var())
                    if 3e3 < slope < 3e5:
                        e["k_e"] += 0.1 * (slope - e["k_e"])
            e["s_n"] += 0.3 * ((x - Fn / e["k_e"]) - e["s_n"])                # s = p_meas - (F_meas / k_e) n
            e["lost"] = False
            v_t = v_meas - (n @ v_meas) * n
            if np.linalg.norm(v_t) > 0.005 and Fn > 1.0:                      # 在滑动:摩擦系数 = 切向力 / 法向力
                F_t = self.F_filt - Fn * n
                e["mu"] += 0.05 * (float(np.clip(np.linalg.norm(F_t) / Fn, 0.05, 1.5)) - e["mu"])
        else:
            e["buf"] = []
            if x > e["s_n"]:                                                  # 已经走到以为是表面的位置还没碰到:表面至少在这么深
                e["s_n"] = x
            if fa["frame"] != "tool" and x > e["s0"] + self.search_depth:     # 比感知给的表面多走了 search_depth 还没碰到:不再往前找
                e["lost"] = True
        lag = 0.0 if (self.exe.in_contact or p_ref is None) else min(0.0, float(n @ (p_meas - p_ref)))
        if self.exe.in_contact and p_ref is not None:                         # 实测压力和「按当前参考 + 当前前馈」算出来的压力之差
            model = self.exe.k_force * (float(n @ p_ref) - e["s_n"]) + getattr(self.exe, "f_axis", 0.0)
            a = min(1.0, self.mppi.dt / self.f_off_tau) if (self.offset_feedback and self.use_f_off) else 0.0
            e["f_off"] = e.get("f_off", 0.0) + a * ((Fn - model) - e.get("f_off", 0.0))
        else:
            e["f_off"] = 0.0
        self.cost_new.set_contact(n, e["s_n"], e["k_e"], e["mu"], self.exe.k_force, self.exe.in_contact, lag=lag, search=not e["lost"],
                                  f_offset=e["f_off"])

    def _install(self, comp, frames: dict, code_fn=None) -> None:
        M = np.zeros((self.m.nv, self.m.nv))                                  # 质量矩阵:逐列用 mj_mulM 取,不依赖 MuJoCo 版本
        for i in range(self.m.nv):
            e, col = np.zeros(self.m.nv), np.zeros(self.m.nv)
            e[i] = 1.0; mujoco.mj_mulM(self.m, self.d, col, e); M[:, i] = col
        if self.path_resume and self.cost_new is not None:
            self._resume_paths(comp)
        model = CostModel(comp, frames, self.lim, self.dev, fixed=self.fixed, mass_matrix=M[:self.nq, :self.nq])
        if any(t.level == "link" for t in comp.terms) and self.link_geom is None:
            self.enable_link_geom()
        model.link_geom = self.link_geom
        model.code_fn = code_fn
        if code_fn is not None and hasattr(code_fn, "bind"):                      # 代价代码要知道窗口起点时刻和各坐标系(含外部坐标系的速度)
            code_fn.bind(model, self.t)
        if self.ext_hub is not None:                                              # 被控体估计、外部坐标系的速度要在试算之前填好
            self._ext_into(model, self.t)
        fa = comp.force_axis
        n = None if fa is None else fa["n"]
        if fa is not None:
            est = self._estimate(fa)
            model.set_contact(n, est["s_n"], est["k_e"], est["mu"], self.exe.k_force, self.exe.in_contact)
        roll = self.measured_roll(self.d.qpos[None, :self.nq].copy(), self.d.qvel[None, :self.nq].copy(), F=self.F_filt[None], n=n)
        model.capture_x0(roll)
        model.spec_cost(roll)                                                 # 试算一次,形状不对在这里就暴露
        if self.strict_terms:                                                 # 位置类的 hard 范围项:当前值必须已经在界内(允许超出 3σ 以内)
            zero = self._T([0.0])                                             # 速度、力的上界比当前值低是正常的「减速 / 卸力」要求,不拦
            for t in model.terms:
                if (t.kind == "deadzone" and t.penalty == "hard" and t.profile != "ramp_from_current"
                        and t.attr in ("pos", "pos_ball", "ori", "ori_cone", "q")):
                    x = model.x0[t.id]
                    z = float((model.residual(t, x[None, None, :], zero).abs() / t.sigma).max())
                    if z > 3.0:
                        raise SpecRejected(f"hard 项 {t.id} 的当前值 {np.round(x.cpu().numpy(), 4).tolist()} 已经在界外(超出 {z:.0f} 个 sigma)。"
                                           f"hard 的界必须包住当前值:检查界是不是以该量的目标值为中心、坐标系有没有用错")
        # —— 到这里规格确定采用。力轴变了的话:规划器的决策变量加 / 减力前馈那一维;
        #    力轴撤掉或换方向时,参考在原力轴上是「压进表面里」的,换回高刚度之前必须把参考拉回实测位置,否则会猛顶一下。
        old = self.force_cfg
        if old is not None and (fa is None or float(old["n"] @ fa["n"]) < 0.99):
            self._reset_next = True
        self.mppi.set_force_dims(0 if fa is None else 1, f_now=[self.exe.ff(self.t)])
        self.force_cfg = fa
        if fa is not None:
            self._barrier = None                                              # 改用力控了:挡板撤掉。否则挡板一直留到接触松开为止
        self.cost_old, self.cost_new, self.t_window = self.cost_new, model, self.t

    def _resume_paths(self, comp) -> None:
        """新规格里的 path 项和上一份已装的同一条折线(坐标系、分量、被控点、速度、加速度一致,路点相同或是它的后缀)→ 沿用旧的时间表接着走,
        不再把当前位置接在最前面从头配时。改了规格里别的项、或删掉已走完的路点时,路径不会每次重发都从头走。"""
        old = [t for t in self.cost_new.terms if "path_raw" in t.extra and "path_t" in t.extra]
        if not old:
            return
        el = self.t - self.t_window
        for t in comp.terms:
            r = t.extra.get("path_raw")
            if r is None:
                continue
            for o in old:
                ro = o.extra["path_raw"]
                n, m = len(r["wp"]), len(ro["wp"])
                if (ro["frame"], ro["idx"], ro["point"], ro["acc"]) != (r["frame"], r["idx"], r["point"], r["acc"]) or n > m:
                    continue
                if not (np.allclose(ro["wp"][m - n:], r["wp"], atol=1e-4) and np.allclose(ro["spd"][m - n:], r["spd"], atol=1e-6)):
                    continue
                t.extra.update({"path_t": np.asarray(o.extra["path_t"]) - el, "path_x": np.asarray(o.extra["path_x"]),
                                "path_T": float(o.extra["path_T"]) - el, "path_raw": {**r, "wp": ro["wp"], "spd": ro["spd"]}})
                t.target = np.asarray(ro["wp"][-1], float).copy()
                break

    def enable_link_geom(self) -> None:
        if self.link_geom is None:
            from .link_geom import LinkGeom
            self.link_geom = LinkGeom(self.kin, self.m)

    def set_obstacles(self, boxes: list, margin: float = 0.01) -> None:
        """规划器自带的世界障碍物(基座系长方体列表,见 link_geom.WorldObstacles),所有接口共用。空列表 = 关掉。"""
        from .link_geom import WorldObstacles
        self.enable_link_geom()
        self.world = WorldObstacles(self.link_geom, boxes, margin=margin) if boxes else None

    def _cost_fn(self, roll: dict) -> torch.Tensor:
        C = self.arm_coll.cost(roll) if self.arm_coll is not None else None   # 先算:_cost_fn_spec 会就地改 roll 的 p / R(偏移补偿)
        extras = [f(roll) for f in self.extra_costs]
        if self.world is not None and hasattr(self.world, "cost"):   # 11-12:RoboDojo / LIBERO / RoboTwin 的子类把评测观测(dict)也存在 self.world 里,那不是障碍物层
            extras.append(self.world.cost(roll))
        S = self._cost_fn_spec(roll)
        for soft, viol in extras:
            S = S + soft
            S = S + (S.max() - S.min() + 1.0) * viol
        if C is None:
            return S
        if self.tiered:                                                       # 分层时臂间碰撞放最高层:有穿透的样本一律比没穿透的差
            return S + (S.max() - S.min() + 1.0) * C
        return S + C

    def _cost_fn_spec(self, roll: dict) -> torch.Tensor:
        tau0 = roll["tau0"]
        if self.offset is not None:
            roll["p"] = roll["p"] + self.offset
        if self.offset_R is not None:
            roll["R"] = self.offset_R @ roll["R"]
        roll = self.cost_new.apply_contact(roll)                              # 有力轴时:预测接触力,并把 p 换成实际位置
        a = tau0 / self.blend if (self.cost_old is not None and tau0 < self.blend) else None   # 窗口切换:50 ms 内新旧代价线性混合
        if not self.tiered:
            new = self.cost_new.spec_cost(roll)
            if a is not None:
                new = a * new + (1.0 - a) * self.cost_old.spec_cost(roll)
            return new + self.cost_new.fixed_cost(roll)
        # 分层:任何一条样本只要 hard 违反量更小就一定更优,不管其余代价差多少。做法是把上一层的系数取成
        # 「下一层代价在这批样本里的极差 + 1」,ESS 选温度会自动适应量级。
        soft, viol = self.cost_new.spec_cost(roll, split=True)
        if a is not None:
            s0, v0 = self.cost_old.spec_cost(roll, split=True)
            soft, viol = a * soft + (1.0 - a) * s0, a * viol + (1.0 - a) * v0
        f_soft, f_viol = self.cost_new.fixed_cost(roll, split=True)
        S = soft + f_soft
        S = S + (S.max() - S.min() + 1.0) * viol
        return S + (S.max() - S.min() + 1.0) * f_viol

    def run(self, schedule: list, cycles_per_window: int | None = None) -> dict:
        """依次跑完 schedule 里的每个窗口,返回到目前为止的全部记录。可以多次调用,状态接着上一次。"""
        for spec in schedule:
            self.step_window(spec, cycles_per_window)
        return self.arrays()

    def arrays(self) -> dict:
        return {k: np.asarray(v) for k, v in self.log.items()}

    def _press_shift(self) -> np.ndarray:
        """规划器之外加在指令上的位移(基座系):笔压回路沿 n 压的偏移(正 = 更深)。"""
        n_ = self.press["n"] if self.press is not None else np.array([0.0, 0.0, -1.0])
        return n_ * self._press_d

    def press_on(self, n, point, z_on: float, F_des: float, F_touch: float = 0.8, settle: float = 1.0, d_max: float = 0.004, k: float | None = None,
                 k_env: float | None = None, rate: float = 0.003, z_off: float | None = None, probe_lim: float = 0.012, track_gain: float = 0.0,
                 hold_ref: bool = True) -> None:
        """「每笔落笔探到力再走」的仿真实现(和 real.py 的 mode="probe" 同一套逻辑,用仿真里的真实接触力):
        路径把每一笔的落笔段参考压到纸面以下几毫米、慢落;被控点 point(笔尖,工具坐标)的【参考】高度低于 z_on 起开始盯沿 n 的力,
        过 F_touch 的那一刻记接触高度 z_contact = 指令笔尖高度;之后这一笔里指令笔尖 = z_contact − d_press,d_press 在头 settle 秒里按 k·(F_des − F) 调(0…d_max),
        然后冻住(track_gain > 0 时行笔中继续按 track_gain × k 的增益微调);参考继续下压 / 沿笔画起伏都被偏移 d 抵消(|d| ≤ probe_lim)。
        参考高过 z_off 算抬笔,偏移以 5 mm/s 退回 0,下一笔重新探。没探到力的笔记 miss。
        k:增益 m/s 每 N;默认按 k_env(接触刚度 N/m,没有就按 4 N/mm)取 0.3 / (k_env × 0.1 s)。"""
        ke = 4.0e3 if (k_env is None or not np.isfinite(k_env)) else float(np.clip(k_env, 5.0e2, 6.0e4))
        gain = float(np.clip(0.3 / (ke * 0.10), 5.0e-5, 5.0e-3)) if k is None else float(k)
        n = np.asarray(n, dtype=float); n = n / np.linalg.norm(n)
        if self._pressd is None:
            self._pressd = mujoco.MjData(self.m)
        self.press = {"n": n, "point": np.asarray(point, dtype=float), "z_on": float(z_on), "z_off": float(z_on if z_off is None else max(z_off, z_on)),
                      "F_des": float(F_des), "F_touch": float(F_touch), "settle": float(settle), "d_max": float(d_max), "k": gain, "rate": float(rate),
                      "probe_lim": float(probe_lim), "track_gain": float(track_gain), "hold_ref": bool(hold_ref),
                      "active": False, "contact": False, "z_contact": None, "d_press": 0.0, "t_down": 0.0, "t_active": 0.0,
                      "F_sum": 0.0, "n_sum": 0, "n_hi": 0, "d_peak": 0.0, "stroke_F": [], "strokes": [], "n_contact": 0, "n_miss": 0}
        self.exe.press_hook = self._press_step

    def press_off(self) -> dict | None:
        pr, self.press = self.press, None
        self.exe.press_hook = None
        if pr is None:
            return None
        n_ = max(1, pr["n_sum"])
        return {"d_final_mm": self._press_d * 1000, "active_s": pr["t_active"], "F_mean_n": (pr["F_sum"] / pr["n_sum"]) if pr["n_sum"] else None, "F_des_n": pr["F_des"],
                "d_peak_mm": pr["d_peak"] * 1000, "at_max_frac": pr["n_hi"] / n_, "strokes": pr["strokes"], "n_contact": pr["n_contact"], "n_miss": pr["n_miss"], "mode": "probe"}

    def _press_step(self, q_ref: np.ndarray, dt: float) -> np.ndarray:
        """执行器每拍(1 kHz)调一次:按 press_on 的规则调偏移 d,再把 d 沿 n 折成关节量加到参考上。"""
        pr, d = self.press, self._press_d
        pd_ = self._pressd
        pd_.qpos[:7] = q_ref
        mujoco.mj_kinematics(self.m, pd_); mujoco.mj_comPos(self.m, pd_)
        p_ref, R_ref, J = mj_tcp(self.m, pd_, self.kin.site)
        if pr is None or self._barrier is not None:
            d += float(np.clip(-d, -0.005 * dt, 0.005 * dt))
        else:
            n = pr["n"]
            z_ref = float((p_ref + R_ref @ pr["point"])[2])
            active = z_ref <= (pr["z_off"] if pr["active"] else pr["z_on"])
            if pr.get("lifting"):                                            # 抬笔判定已触发:笔尖真的离纸(沿 n 的力 < F_touch/2 持续 50 ms)才解除;不看高度(接触点比名义纸面高时悬空够不到高度条件)
                pr["t_free"] = pr.get("t_free", 0.0) + dt if float(n @ self.F_filt) < 0.5 * pr["F_touch"] else 0.0
                if pr["t_free"] >= 0.05:
                    pr["lifting"], pr["t_free"] = False, 0.0
                else:
                    active = False
            elif active and pr["active"] and pr["contact"] and pr["z_contact"] is not None and z_ref > pr["z_contact"] + pr.get("lift_mm", 0.008):   # 参考抬离接触高度 lift_mm(默认 8 mm)= 抬笔;5 mm 时参考落后时间表的那一截笔尾被切掉(oracle8 覆盖 94%)
                active, pr["lifting"] = False, True                                               # 参考抬离接触高度 2 mm 以上 = 抬笔(gemini4:悬空 10 mm 参考没过 z_off,hold_ref 把笔按在纸上拖着走,峰值 13 N)
            if active:
                Fn = float(n @ self.F_filt)
                if not pr["active"]:                                         # 新的一笔
                    pr["t_down"], pr["stroke_F"], pr["contact"], pr["z_contact"], pr["d_press"] = 0.0, [], False, None, 0.0
                if not pr["contact"]:
                    d += float(np.clip(-d, -0.005 * dt, 0.005 * dt))
                    if Fn >= pr["F_touch"]:
                        pr["contact"], pr["z_contact"], pr["t_down"] = True, z_ref - d, 0.0
                        pr["n_contact"] += 1
                        pr["strokes"].append({"t": self.t, "z_contact": pr["z_contact"], "F_touch_n": Fn, "d_mm": 0.0, "F_n": Fn})
                else:
                    pr["t_down"] += dt
                    pr["stroke_F"].append(Fn)
                    g = pr["k"] if pr["t_down"] < pr["settle"] else pr["k"] * pr["track_gain"]
                    if g > 0.0:
                        pr["d_press"] = float(np.clip(pr["d_press"] + float(np.clip(g * (pr["F_des"] - Fn), -pr["rate"], pr["rate"])) * dt, -pr["d_max"], pr["d_max"]))   # 允许退让:参考领先实际几毫米时接触那一刻已经带着预压
                        pr["strokes"][-1].update({"d_mm": pr["d_press"] * 1000, "F_n": Fn})
                    want = ((z_ref - pr["z_contact"]) if pr["hold_ref"] else 0.0) + pr["d_press"]
                    want = float(np.clip(want, -pr["probe_lim"], pr["probe_lim"]))
                    d += float(np.clip(want - d, -0.02 * dt, 0.02 * dt))
                    pr["t_active"] += dt; pr["F_sum"] += Fn; pr["n_sum"] += 1
                    pr["n_hi"] += int(abs(pr["d_press"]) >= pr["d_max"] - 1e-6)
                    pr["d_peak"] = max(pr["d_peak"], pr["d_press"])
                pr["active"] = True
            else:
                if pr["active"]:
                    if not pr["contact"]:
                        pr["n_miss"] += 1
                        pr["strokes"].append({"t": self.t, "z_contact": None, "F_touch_n": None, "d_mm": 0.0, "F_n": 0.0, "miss": True})
                    elif pr["stroke_F"]:
                        pr["strokes"][-1]["F_mean_n"] = float(np.mean(pr["stroke_F"]))
                pr["active"] = False
                d += float(np.clip(-d, -0.005 * dt, 0.005 * dt))
        self._press_d = d
        if abs(d) < 1e-7:
            self._press_d = 0.0
            return q_ref
        n_ = pr["n"] if pr is not None else np.array([0.0, 0.0, -1.0])
        J6 = J[:, :7]
        dq = J6.T @ np.linalg.solve(J6 @ J6.T + 1e-6 * np.eye(6), np.concatenate([n_ * d, np.zeros(3)]))
        return q_ref + dq

    def tcp(self):
        """此刻实测的 TCP 位置和姿态(基座系)。"""
        return mj_tcp(self.m, self.d, self.kin.site)[:2]

    def step_window(self, spec, cycles_per_window: int | None = None) -> dict:
        """跑一个窗口。spec = None 表示这个窗口没有新规格(沿用上一份)。返回这个窗口的校验记录。"""
        dt_plan, dt = self.mppi.dt, self.m.opt.timestep
        n_cyc = cycles_per_window or int(round(self.window / dt_plan))
        steps = int(round(dt_plan / dt))
        pending, cycle = self._pending, self._cycle
        wi = len(self.windows)
        self._start_window(spec, wi)

        def deliver():
            while pending and pending[0][0] <= cycle:                     # 计划晚 delay 个周期才到执行器手里
                _, stamp, Q, DQ, FF, force, rst = pending.pop(0)
                self.exe.set_plan(stamp, Q, DQ, FF, force, reset=rst)

        for _ in range(n_cyc):
            self._sync()
            deliver()
            fa = self.force_cfg
            n = None if fa is None else fa["n"]
            p_meas, R_meas, J_meas = mj_tcp(self.m, self.d, self.kin.site)
            if n is None:                                                 # 软轴(真机软模式 / 仿真 Executor.soft):这根轴上参考故意压在表面里几毫米,不当成跟踪误差
                n = self.soft_axis if self.soft_axis is not None else (R_meas @ np.asarray(self.soft_axis_tool, float) if self.soft_axis_tool is not None else None)
                if n is not None:
                    n = n / max(np.linalg.norm(n), 1e-9)
            off_axis = (lambda v: v - (v @ n) * n) if n is not None else (lambda v: v)   # 去掉沿力轴的分量:那根轴上参考本来就压在表面里
            t_start = self.t + (self.delay * dt_plan if self.predict_start else 0.0)
            q_ref0, dq_prev = self.exe.reference(t_start)
            q_now, dq_now = self.exe.reference(self.t)
            self.exe.ref.qpos[:self.nq] = q_now
            mujoco.mj_kinematics(self.m, self.exe.ref); mujoco.mj_comPos(self.m, self.exe.ref)
            p_ref0, R_ref0, J_ref0 = mj_tcp(self.m, self.exe.ref, self.kin.site)
            # 漂移检查(§8.2):运动轴上参考与实测差 2 cm 以上就把参考重置为实测;力轴刚撤掉时也重置一次
            # 刚碰上表面的那个周期也重置:碰上之前参考为了带动落后的 TCP 已经压到表面下面好几厘米,不拉回来的话一接触就是 k_r × 这段距离的力
            # 刚脱离的那个周期同理:参考还压在表面下面,而这根轴马上要回到高刚度。
            flipped = self.exe.in_contact != self._was_in_contact
            self._was_in_contact = self.exe.in_contact
            expect = None
            if n is not None and fa is None and self.soft_expect is not None:        # 软轴 + 已知预期偏移:这根轴不再排除,只扣掉预期的那一段
                expect = np.asarray(self.soft_expect(p_ref0 + self._press_shift(), R_ref0), dtype=float)
                off_axis = lambda v: v
            dev0 = p_ref0 - p_meas + (expect if expect is not None else 0.0)
            reset = bool(np.linalg.norm(off_axis(dev0)) > 0.02) or self._reset_next or (flipped and fa is not None and self.reset_on_flip)
            self._reset_next = False
            if reset:
                q_ref0, dq_prev = self.d.qpos[:self.nq].copy(), self.d.qvel[:self.nq].copy()
            if self.offset_feedback:
                a = min(1.0, dt_plan / max(self.offset_tau, 1e-6))
                twist_ref = J_ref0[:, :self.nq] @ dq_now

                def gated(raw, vel, gate):
                    """参考速度超过门限时:offset_lateral 开着就只去掉沿速度方向的分量,否则整个清零。"""
                    speed = np.linalg.norm(vel)
                    if reset:
                        return np.zeros(3)
                    if gate is None or speed <= gate:
                        return raw
                    u = vel / speed
                    return raw - (raw @ u) * u if self.offset_lateral else np.zeros(3)

                # 真机的笔压闭环(real.py press_on)在规划器之外沿法向加了偏移:实测里的这一段不是跟踪误差,扣掉,否则规划器会把参考反向抬高把它抵消掉(10-07 空跑实测如此)
                raw = off_axis(gated(p_meas - p_ref0 - self._press_shift() - (expect if expect is not None else 0.0), twist_ref[:3], self.offset_gate))
                prev = np.zeros(3) if self.offset is None else off_axis(self.offset.cpu().numpy())
                self.offset = self._T(prev + a * (raw - prev))
                if self.offset_ori:
                    raw = gated(rot_log(R_meas @ R_ref0.T), twist_ref[3:], self.offset_gate_w)
                    self._offset_rv = self._offset_rv + a * (raw - self._offset_rv)
                    self.offset_R = self._T(rotvec_to_matrix(self._offset_rv))
            self.cost_new.barrier = None if self._barrier is None else (self._T(self._barrier[0]), self._T(self._barrier[1]))
            self._update_estimate(p_meas, J_meas[:3] @ self.d.qvel[:self.nq], p_ref0)
            u_prev = np.concatenate([dq_prev, [self.exe.ff(t_start)]]) if self.mppi.n_f else dq_prev
            if self.dev != "cpu":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if self.ext_hub is not None:                                          # 外部位姿每个周期刷新(不等窗口):跟随目标 / 被控体估计
                self._refresh_ext(t_start)
            if self.arm_coll is not None:                                     # 双臂:取另一只手最近的计划,算它的球(arm_collision.py)
                self.arm_coll.prepare(self.mppi.H + 1, t_start)
            plan = self.mppi.plan(q_ref0, u_prev, self._cost_fn, tau0=t_start - self.t_window)
            self.coll_plan = (plan["q_ref"], t_start)                         # 给另一只手的碰撞代价用
            if self.dev != "cpu":
                torch.cuda.synchronize()
            self.plan_ms.append((time.perf_counter() - t0) * 1e3)
            self.cycles.append({"t": self.t, "window": wi, **self.mppi.last, "reset": reset})
            force = None if fa is None else {"n": n, "F_des": fa["F_des"]}
            pending.append((cycle + self.delay, t_start, plan["q_ref"], plan["dq_ref"], plan["f_ff"], force, reset))
            deliver()                                                         # delay = 0:当场生效
            self._advance(steps, dt, wi)
            cycle += 1
        self._cycle = cycle
        self.windows[-1]["guard"] = [g for g in self.guard_trips if g["window"] == wi]
        self.windows[-1]["barrier"] = self._barrier is not None
        live = getattr(self, "live", None)                                    # 给界面的实时数据(cost_layers/live.py);没挂就什么都不做
        if live is not None:
            live.emit(spec, self.windows[-1])
        return self.windows[-1]

    # ───────────────────────────────────────── 和「被控对象」打交道的三个方法;真机版(real.RealLoop)覆盖它们
    def _sync(self) -> None:
        """每个规划周期开始时把实测状态同步进 self.d。仿真里状态本来就在 self.d,什么都不用做。"""

    def _apply_gripper(self, g: dict) -> None:
        set_gripper(self.m, self.d, g["width"], g["force"])

    def _advance(self, steps: int, dt: float, wi: int) -> None:
        """走完一个规划周期(20 ms):仿真里是 1 kHz 的力矩环 + 物理步进。"""
        pending = self._pending
        for _ in range(steps):
            p_now = mj_tcp(self.m, self.d, self.kin.site)[0]
            if self.d.ncon:                                               # 机器人对环境的力:接触力求和,10 ms 低通
                F_raw, M_raw, tau_ext = contact_wrench(self.m, self.d, p_now)
            else:
                F_raw, M_raw, tau_ext = np.zeros(3), np.zeros(3), np.zeros(7)
            self.F_filt = self.F_filt + (dt / 0.01) * (F_raw - self.F_filt)
            self.M_filt = self.M_filt + (dt / 0.01) * (M_raw - self.M_filt)
            self.tau_ext = self.tau_ext + (dt / 0.01) * (tau_ext - self.tau_ext)
            self.exe.F_meas = self.F_filt
            f_mag = float(np.linalg.norm(self.F_filt))
            limit = self.cost_new.guard if self.cost_new.guard is not None else self.f_safe
            if self.exe.force is None and self.force_cfg is None and self._barrier is None and f_mag > limit:
                q_hold = self.d.qpos[:7].copy()                           # 接触保护:原地保持,丢掉还没送到的计划,下个周期从实测重新规划
                self.exe.set_plan(self.t, np.tile(q_hold, (26, 1)), np.zeros((26, 7)), reset=True)
                pending.clear()
                self._barrier, self._reset_next = (p_now.copy(), self.F_filt / f_mag), True
                self.guard_trips.append({"t": self.t, "force": f_mag, "limit": limit, "window": wi})
            if self._barrier is not None and float((p_now - self._barrier[0]) @ self._barrier[1]) < -0.005:
                self._barrier = None                                      # 往回退开 5 mm 之后挡板才撤(停住之后接触力本来就很小,不能拿力来判断)
            tau_total, tau_user, (q_ref, dq_ref, p_ref, R_ref, p, R, J) = self.exe.torque(self.t)
            self.d.qfrc_applied[:7] = tau_total
            L = self.log
            L["t"].append(self.t); L["q"].append(self.d.qpos[:7].copy()); L["dq"].append(self.d.qvel[:7].copy())
            L["p"].append(p); L["R"].append(R); L["v"].append(J @ self.d.qvel[:7]); L["tau"].append(tau_user.copy())
            L["q_ref"].append(q_ref); L["dq_ref"].append(dq_ref); L["p_ref"].append(p_ref); L["window"].append(wi)
            L["raw_rate"].append(self.exe.raw_rate)
            L["qpos"].append(self.d.qpos.copy()); L["F"].append(self.F_filt.copy()); L["M"].append(self.M_filt.copy()); L["f_axis"].append(getattr(self.exe, "f_axis", 0.0))
            L["contact"].append(self.exe.in_contact)
            L["press_d"].append(self._press_d)
            if self.watch:
                self._watch_step(dt)
            L["watch"].append(self._watch_f.copy())
            L["grip"].append((self.d.qpos[7] + self.d.qpos[8], max(0.0, -self.d.actuator_force[self._grip_id]) / 2.0) if self.has_hand else (0.0, 0.0))
            mujoco.mj_step(self.m, self.d)
            self.t += dt

    def term_report(self, log: dict, wi: int) -> list:
        """第 wi 个窗口里每个原子项的达成情况(§8.5 反馈给 LLM 的内容):窗口末端的取值和残差、范围项出界的时间占比。
        用实测状态(50 Hz 取样)和规划器同一套求值代码算。"""
        model, t_w = self.window_models[wi]
        every = max(1, int(round(0.02 / self.log_dt)))
        idx = np.where(log["window"] == wi)[0][every - 1::every]
        n = None if model.contact is None else model.contact["n"].cpu().numpy()
        roll = self.measured_roll(log["q"][idx], log["dq"][idx], F=log["F"][idx], n=n)
        times = self._T(log["t"][idx] - t_w + self.m.opt.timestep)
        roll["times"] = times                                                  # 沿路径变的姿态项按实测时刻取目标(cost.value)
        out = []
        for t in model.terms:
            x = model.value(t, roll)
            r = model.residual(t, x, times)[0]
            out.append({"id": t.id, "level": t.level, "attr": t.attr, "kind": t.kind, "sigma": t.sigma,
                        "value_end": x[0, -1].cpu().numpy().round(5).tolist(), "residual_end": r[-1].cpu().numpy().round(5).tolist(),
                        "residual_end_sigma": float((r[-1] / t.sigma).norm()),
                        "violation_frac": float((r.abs().amax(-1) > 1e-6).float().mean()) if t.kind == "deadzone" else None,
                        "residual_max": float(r.abs().max())})
        if getattr(model, "code_fn", None) is not None:                       # 代价代码:各分项在实测轨迹上的值(窗口末端 / 窗口内均值)
            if model.contact is not None:
                roll = model.apply_contact(roll) if "F_n" not in roll else roll
            try:
                _, comps = model.code_fn(roll, times)
                for name, v in comps.items():
                    v = v[0]
                    out.append({"id": f"code:{name}", "code": True, "value_end": float(v[-1]), "value_mean": float(v.mean())})
            except Exception as e:                                             # noqa: BLE001
                out.append({"id": "code:error", "code": True, "error": f"{type(e).__name__}: {e}"[:200]})
        return out


def moment_monitor(F: np.ndarray, M: np.ndarray, R: np.ndarray, point) -> dict:
    """抓点力矩监控(2026-10-11,第 3 层「作用力与反作用力」):F、M 是机器人对环境的力和它对 TCP 的力矩(基座系);point 是笔尖在工具坐标下的位置。
    笔尖受的力全部经笔杆传到抓点:它对抓点的力矩 M_pred = r × F(r = R·point)。笔在指间转开时夹爪传不了这么大的力矩,实测 M 会比 M_pred 小;
    返回 {"pred": 预测力矩的模, "meas": 实测力矩的模, "ratio": meas/pred(≈1 正常,明显 < 1 说明在打滑或者读数不可信), "lever": 力臂系数 |r × F̂|(米)}。
    真机上 O_F_ext_hat_K 的力矩通道噪声约 0.3–0.5 Nm,笔的力矩只有 0.02–0.08 Nm,所以 ratio 只能当趋势看,不能当硬判据。"""
    r = np.asarray(R, float) @ np.asarray(point, float)
    f = float(np.linalg.norm(F))
    pred = np.cross(r, F)
    return {"pred": float(np.linalg.norm(pred)), "meas": float(np.linalg.norm(M)), "ratio": float(np.linalg.norm(M) / max(np.linalg.norm(pred), 1e-3)) if f > 0.5 else float("nan"),
            "lever": float(np.linalg.norm(np.cross(r, F / f))) if f > 0.5 else float("nan")}
