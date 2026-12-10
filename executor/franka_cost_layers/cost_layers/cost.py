# -*- coding: utf-8 -*-
"""把编译好的 Cost Spec 变成能在 GPU 上对一批候选轨迹求值的代价函数 —— 设计文档 §2、§3.1、§4.1、§5.1、§6.1。

一批 rollout(K 条样本,时域 H 步)的张量:
    q     (K, H+1, n)   参考关节角(n 个关节:FR3 7、ARX X5 6),q[:, 0] 是规划起点
    dq    (K, H, n)     每一步的参考关节速度(决策变量)
    ddq   (K, H, n)     相邻两步速度的差分 / dt(第 0 步对的是规划前正在执行的速度)
    p, R  (K, H+1, …)   TCP 位姿;J (K, H+1, 6, n) 基座系几何雅可比
    twist (K, H, 6)     J(q_t) · dq_t
位置类的量在第 t 步的代价取【走完这一步之后】的状态 q[:, t+1]:q[:, 0] 是给定的,对它算代价不区分任何样本。
(文档 §2 的求和写的是 x_t,t=0..H-1;这里等价于把下标整体后移一步。)

有力轴时(第 3 层),求值之前先过一遍接触模型 apply_contact(§5.1 的串联弹簧):
    f_ff  (K, H, 1)     力轴上的前馈力(决策变量)
    δ_ref = n·p_ref - s_n(参考压进表面的深度),u = k_r·δ_ref + g·f_ff
    F_n   = k_e·u / (k_r + k_e)(u > 0,接触)或 0(分离);p 沿 n 方向换成实际位置(压不进去的那部分留在表面)
    F_t   = μ·F_n·(切向速度方向)             机器人对环境的切向力(拖着走时的摩擦)
  g 是「前馈有没有生效」:执行器只在接触之后才放开前馈(§5.4 的门控),所以现在没接触时,只有参考自己压到表面(δ_ref > 0)之后 g 才是 1。
  target / 下界用的是 F_ext:接触时等于 F_n,分离时取 u(负的,离表面越远越负)。这样没接触时力目标也有梯度,会把参考往表面带;
  文档的模型分离时 F̂ = 0,代价对「再靠近一点」没有反应(见报告)。

单项代价  c = π · w · ρ(r / σ)      ρ: quadratic = z²;huber = z²/2 (|z|<=1) 否则 |z| - 1/2;hard = 10 z² + 100·1[z != 0]
"""
from __future__ import annotations

import numpy as np
import torch

from .robot import so3_log

# 固定项的默认参数(§6.1)。文档只给了一部分数值,其余(各项的 σ、可操作度下限)是这里补的起步值。
FIXED = {
    "pi": 100.0,
    "q_margin": 0.1, "q_sigma": 0.05,                 # 关节限位向内收 0.1 rad
    "dq_frac": 0.8, "dq_sigma": 0.1,                  # 速度、加速度限值取数据手册的 80%
    "ddq_frac": 0.8, "ddq_sigma": 1.0,
    "smooth_sigma": 0.05, "smooth_pi": 100.0,         # 控制平滑 ‖dq_t - dq_{t-1}‖² / σ²
    "workspace_lb": [0.15, -0.60, 0.02], "workspace_ub": [0.85, 0.60, 0.90], "ws_sigma": 0.01,
    "manip_min": 0.03, "manip_sigma": 0.01,           # 可操作度下限 m0
    "tcp_speed_max": 0.5, "speed_sigma": 0.01,        # 自由空间 TCP 速度上限
    "self_collision": False,                          # 连杆球体模型没有实现(见报告)
    "terminal_scale": 1.0,                            # terminal 项的倍数。文档没有;running 项一个时域累加 25 次,terminal 只算 1 次
    "tcp_speed_contact": 0.1,                         # 有力轴(接触任务)时的 TCP 速度上限
    "approach_speed": 0.02,                           # 还没接触时,沿力轴朝表面靠近的速度上限(§5.4「限制力轴速度」;碰上去的冲击力和它成正比)
    "ff_smooth_sigma": 2.0,                           # 力前馈相邻两步的变化,N
}


def rho(z: torch.Tensor, kind: str) -> torch.Tensor:
    if kind == "quadratic":
        return z * z
    if kind == "huber":
        a = z.abs()
        return torch.where(a <= 1.0, 0.5 * z * z, a - 0.5)
    return 10.0 * z * z + 100.0 * (z != 0).to(z.dtype)            # hard


def so3_exp(v: torch.Tensor) -> torch.Tensor:
    """旋转向量 → 旋转矩阵(torch,批量 (...,3) → (...,3,3),Rodrigues)。"""
    ang = v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    k = v / ang
    K = torch.zeros(v.shape[:-1] + (3, 3), device=v.device, dtype=v.dtype)
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0], K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 2], k[..., 1], k[..., 2], -k[..., 0], -k[..., 1], k[..., 0]
    s, c = torch.sin(ang)[..., None], (1.0 - torch.cos(ang))[..., None]
    return torch.eye(3, device=v.device, dtype=v.dtype) + s * K + c * (K @ K)


def rotvec_to_matrix(v: np.ndarray) -> np.ndarray:
    ang = np.linalg.norm(v)
    if ang < 1e-12:
        return np.eye(3)
    k = v / ang
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)


class CostModel:
    """一份 Cost Spec 的求值器。frames: {名字: (R 3x3, p 3)},窗口开始时冻结。"""

    def __init__(self, compiled, frames: dict, limits, device, dtype=torch.float32, fixed: dict | None = None,
                 mass_matrix: np.ndarray | None = None):
        self.dev, self.dt_ = device, dtype
        T = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=device, dtype=dtype)
        self.T = T
        self.terms = compiled.terms
        self.frames = {k: (T(R), T(p)) for k, (R, p) in frames.items()}
        # 2026-10-21 外部位姿(ext_pose.py):规划器每个周期改写下面两个表,不用等下一个窗口
        self.frame_vel = {}                                          # {"ext:名字": (v, w)} 这个坐标系的线 / 角速度,rollout 沿视野匀速外推
        self.bodies = {}                                             # {名字: (R_b, p_b)} 被控体相对 TCP 的位姿(在线估计)
        self.fixed = {**FIXED, **(fixed or {})}
        self.lim = {"q_min": T(limits.q_min), "q_max": T(limits.q_max), "dq_max": T(limits.dq_max), "ddq_max": T(limits.ddq_max)}
        self.M0 = None if mass_matrix is None else T(mass_matrix)   # 窗口开始时冻结的质量矩阵(tau_act 用)
        self.x0 = {}                                                 # 各项在窗口开始时的实测值(ramp_from_current 的起点)
        self.contact = None                                          # 力轴的接触模型参数,见 set_contact
        self.barrier = None                                          # 接触保护触发后的挡板:(触发时的 TCP 位置, 顶着的方向),见 sim.ClosedLoop
        self.link_geom = None                                        # 连杆层几何(link_geom.LinkGeom),有 level="link" 的项时由 sim.ClosedLoop 挂上
        self.code_fn = None                                          # 2026-10-27 大模型写的代价代码(flexbench LLM→Code 行):code_fn(roll, times) -> (总代价 (K,), {分项: (K, H)})
        guards = [float(np.min(t.ub)) for t in self.terms if t.level == "tcp_force" and t.attr == "force_norm" and t.ub is not None]
        self.guard = min(guards) if guards else None                 # 规格里写了 force_norm 上界:拿它当这个窗口的保护阈值
        self._c = {}
        for t in self.terms:
            c = {"idx": torch.as_tensor(t.idx, device=device)}
            for k in ("target", "lb", "ub"):
                v = getattr(t, k)
                c[k] = None if v is None else T(v)
            if "R_target_rotvec" in t.extra:
                c["R_tgt"] = T(rotvec_to_matrix(t.extra["R_target_rotvec"]))
            for k in ("ref_axis", "tool_axis", "center", "point", "path_t", "path_x", "path_rot", "R0"):
                if k in t.extra:
                    c[k] = T(t.extra[k])
            if "mu" in t.extra:
                c["mu"] = float(t.extra["mu"])
            if "body" in t.extra:
                c["body"] = t.extra["body"]
            if "link" in t.extra:                                    # 连杆层的几何参数 → 张量
                g = t.extra["link"]
                lg = {"part": g["part"]}
                if t.attr == "clear_box":
                    lg.update({"center": T(g["center"]), "half": T(g["half"]), "R": T(g["R"])})
                elif t.attr == "clear_cone":
                    from .link_geom import cone_params
                    lg.update(cone_params(g["apex"], g["look"], g["half_deg"], T))
                elif t.attr == "part_pos":
                    lg["axis"] = int(g["axis"])
                elif t.attr == "joint_pos":
                    lg.update({"axis": int(g["axis"]), "joint": int(g["joint"])})
                c["link"] = lg
            self._c[t.id] = c

    # ───────────────────────────────────────── 第 3 层:接触模型
    def set_contact(self, n, s_n: float, k_e: float, mu: float, k_r: float, in_contact: bool, lag: float = 0.0, search: bool = True,
                    f_offset: float = 0.0) -> None:
        """力轴的参数,每个规划周期由在线估计更新:n 压入方向(基座系),s_n = n·(表面上一点),k_e 环境刚度,mu 摩擦系数,
        k_r 执行器在这根轴上的刚度,in_contact 现在是不是已经接触(决定前馈有没有生效)。
        lag:还没接触时,实测 TCP 沿 n 落后参考多少(米,落后为负)。力轴刚度低,关节摩擦能让实际位置落后参考 1–2 cm;
        不算上它,规划器会以为参考一压进表面就有力了,实际上 TCP 还悬在表面上方。"""
        # search:False 表示已经比感知给的表面位置多走了一段还没碰到(表面丢了):这时分离状态下的力按 0 算,不再把参考往前带。
        # f_offset:接触中「实测压力 - 按当前参考算出来的压力」(低通)。关节摩擦会把一部分力卡在里面,模型算不出来;
        #   加上它,力目标和力上界就是对实测的力说的(和运动轴上的跟踪偏差反馈是同一个做法)。
        self.contact = {"n": self.T(n), "s_n": float(s_n), "k_e": float(k_e), "mu": float(mu), "k_r": float(k_r), "in_contact": bool(in_contact),
                        "lag": float(lag), "search": bool(search), "f_offset": float(f_offset)}

    def apply_contact(self, roll: dict) -> dict:
        """在 rollout 上套接触模型:写入 F_n / F_ext / F_t,并把 p 沿力轴方向换成实际位置。没有力轴时原样返回。"""
        c = self.contact
        if c is None or "F_n" in roll:
            return roll
        n, k_r, k_e = c["n"], c["k_r"], c["k_e"]
        p = roll["p"]
        d_ref = p[:, 1:] @ n - c["s_n"]                              # (K, H)
        f = roll["f_ff"][..., 0] if roll["f_ff"].shape[-1] else torch.zeros_like(d_ref)
        if not c["in_contact"]:                                      # 还没接触:按实测的落后量平移;压到表面之后前馈才算数
            d_ref = d_ref + c["lag"]
            f = f * torch.cummax((d_ref > 0).to(f.dtype), dim=1).values
        u = k_r * d_ref + f
        if c["in_contact"]:
            u = u + c["f_offset"]
        F_n = torch.relu(u) * (k_e / (k_r + k_e))
        d_act = torch.where(u > 0, u / (k_r + k_e), d_ref + f / k_r)
        v = roll["twist"][..., :3]
        v_t = v - (v @ n)[..., None] * n
        out = dict(roll)
        out["p"] = torch.cat([p[:, :1], p[:, 1:] - (d_ref - d_act)[..., None] * n], 1)
        out["F_n"], out["F_ext"] = F_n, (torch.where(u > 0, F_n, u) if c["search"] else F_n)
        out["F_t"] = c["mu"] * F_n[..., None] * v_t / (v_t.norm(dim=-1, keepdim=True) + 0.002)
        return out

    def _force_on_env(self, roll: dict):
        """机器人对环境的合力 (K, H, 3),基座系;没有接触模型时是 None。"""
        if "F_n" not in roll:
            return None
        n = self.contact["n"] if self.contact is not None else roll["F_axis"]
        return roll["F_n"][..., None] * n + roll["F_t"]

    # ───────────────────────────────────────── 每个属性在 rollout 上的取值 (K, H, 分量数)
    def value(self, t, roll: dict) -> torch.Tensor:
        c = self._c[t.id]
        idx = c["idx"]
        if t.level == "link":                                         # 连杆层:点模型挂在各连杆上,一个周期里算一次球心、各项复用
            if self.link_geom is None:
                raise RuntimeError("规格里有连杆层的项,但闭环没有挂 link_geom")
            g = c["link"]
            if t.attr == "joint_pos":                                 # 关节轴心坐标:直接走运动学(连杆坐标系原点就是关节轴心),不用点模型
                return self.link_geom.roll_joint_pos(roll, g).unsqueeze(-1)
            H = roll["dq"].shape[1]
            if roll.get("pred") or roll["q"].shape[1] - 1 >= 2 * self.link_geom.stride:     # 规划器的 rollout:抽步算、按部位归约(见 link_geom.value_roll)
                return self.link_geom.value_roll(t.attr, g["part"], roll, g, H).unsqueeze(-1)
            return self.link_geom.value(t.attr, g["part"], self.link_geom.centers(roll["q"][:, 1:]), g).unsqueeze(-1)
        if t.level == "joint":
            if t.attr == "q":
                return roll["q"][:, 1:, idx]
            if t.attr == "dq":
                return roll["dq"][:, :, idx]
            F = self._force_on_env(roll)                          # 环境对机器人的力 = -F,折到关节上:τ̂_ext = Jᵀ(-F)
            tau_ext = None if F is None else -(roll["J"][:, 1:, :3, :].transpose(-1, -2) @ F.unsqueeze(-1)).squeeze(-1)
            if t.attr == "tau_act":                              # τ̂_act = M(q) q̈ - τ̂_ext(电机要顶住外力)
                tau = torch.zeros_like(roll["dq"]) if self.M0 is None else roll["ddq"] @ self.M0.T
                return (tau if tau_ext is None else tau - tau_ext)[:, :, idx]
            return (torch.zeros_like(roll["dq"]) if tau_ext is None else tau_ext)[:, :, idx]      # tau_ext
        if t.level == "tcp_force" and t.attr == "grasp_lever":
            # 2026-10-11 抓点力臂系数(米):r = R·point(抓点 → 笔尖,基座系);纸对笔尖的合力方向 f̂ ∝ ẑ_surface − μ·v̂_t(摩擦反着切向运动);|r × f̂|。
            # 为零时合力穿过抓点,笔在指间没有转动的趋势(第 2 层「拖笔」的代价函数写法:由规划器自己选倾斜方位)。
            Rf, _ = self.frames[t.frame]
            r = roll["R"][:, 1:] @ c["point"]
            z = Rf[:, 2]
            v = roll["twist"][..., :3]
            v_t = v - (v @ z)[..., None] * z
            f = z - c["mu"] * v_t / (v_t.norm(dim=-1, keepdim=True) + 0.002)
            f = f / f.norm(dim=-1, keepdim=True)
            return torch.linalg.cross(r, f, dim=-1).norm(dim=-1, keepdim=True)
        if t.level == "tcp_force":
            K, H = roll["dq"].shape[:2]
            if "F_n" not in roll or t.attr == "torque":           # 没有接触模型(这个窗口没有力轴) / 力矩没有预测模型
                return torch.zeros(K, H, len(t.idx), device=self.dev, dtype=self.dt_)
            Rf, _ = self.frames[t.frame]
            F_t = roll["F_t"]
            if t.attr == "force":                                 # x、y:切向力在 frame 下的分量;z:压力(分离时为负,见文件头)
                Ff = F_t @ Rf
                return torch.stack([Ff[..., 0], Ff[..., 1], roll["F_ext"]], -1)[..., idx]
            if t.attr == "force_norm":
                return torch.sqrt(roll["F_n"] ** 2 + (F_t ** 2).sum(-1)).unsqueeze(-1)
            return (F_t.norm(dim=-1) / (roll["F_n"] + 0.5)).unsqueeze(-1)                         # friction_ratio
        Rf, pf = self.frames[t.frame]
        p, R = roll["p"][:, 1:], roll["R"][:, 1:]
        vf = None
        if t.frame in self.frame_vel and roll.get("pred") and "path_rot" not in c:   # 外部坐标系在动:沿规划视野匀速外推(第 k 步在刷新时刻之后 k·dt)
            vf, wf = self.frame_vel[t.frame]
            H = p.shape[1]
            tk = roll["dt"] * torch.arange(1, H + 1, device=self.dev, dtype=self.dt_)
            pf = pf + tk[:, None] * vf                              # (H, 3)
            Rf = so3_exp(tk[:, None] * wf) @ Rf                     # (H, 3, 3)
        if "body" in c:                                           # 被控的是外部测到的物体:TCP · T_tcp→body(在线估计)
            Rb, pb = self.bodies[c["body"]]
            r = R @ pb
            p = p + r
            if t.attr == "lin_vel":
                v_tcp, w_tcp = roll["twist"][..., :3], roll["twist"][..., 3:]
                v_b = v_tcp + torch.linalg.cross(w_tcp, r, dim=-1)
                return ((v_b - (vf if vf is not None else 0.0)) @ Rf if Rf.dim() == 2 else ((v_b - vf)[..., None, :] @ Rf).squeeze(-2))[..., idx]
            R = R @ Rb
        if "point" in c:                                          # 被控点不是 TCP:固连在工具上的另一个点(spec.py 取舍 9)
            p = p + R @ c["point"]
        if t.attr in ("pos", "pos_ball"):
            x = (p - pf) @ Rf if Rf.dim() == 2 else ((p - pf)[..., None, :] @ Rf).squeeze(-2)
            return x[..., idx] if t.attr == "pos" else (x - c["center"]).norm(dim=-1, keepdim=True)
        if t.attr == "ori":
            if "path_rot" in c:                                   # 姿态沿路径变:目标 = Rf·Exp(r(t))·Rfᵀ·R0,r(t) 按窗口内时刻在配好时间的表上取
                pt, pr = c["path_t"], c["path_rot"]
                H = roll["dq"].shape[1]
                times = roll["times"] if "times" in roll else roll["tau0"] + roll["dt"] * torch.arange(1, H + 1, device=self.dev, dtype=self.dt_)
                tt = torch.as_tensor(times, device=self.dev, dtype=self.dt_).clamp(pt[0], pt[-1])
                i = torch.searchsorted(pt, tt.contiguous(), right=True).clamp(1, len(pt) - 1)
                u = ((tt - pt[i - 1]) / (pt[i] - pt[i - 1]).clamp_min(1e-9)).unsqueeze(-1)
                r_t = pr[i - 1] + u * (pr[i] - pr[i - 1])              # (S, 3)
                R_tgt = Rf @ so3_exp(r_t) @ Rf.T @ c["R0"]              # (S, 3, 3)
                return so3_log(R_tgt.transpose(-1, -2)[None] @ R)[..., idx]
            Rt = Rf.transpose(-1, -2) @ R
            if "R_tgt" in c:
                Rt = c["R_tgt"].T @ Rt
            return so3_log(Rt)[..., idx]
        if t.attr == "ori_cone":
            a_tool = (Rf.transpose(-1, -2) @ R) @ c["tool_axis"]
            return torch.acos((a_tool @ c["ref_axis"]).clamp(-1.0, 1.0)).unsqueeze(-1)
        v, w = roll["twist"][..., :3], roll["twist"][..., 3:]
        if vf is not None:                                        # 在动的坐标系里的速度:相对它的速度
            v, w = v - vf, w - wf
            if t.attr == "lin_vel":
                return ((v[..., None, :] @ Rf).squeeze(-2))[..., idx]
            if t.attr == "ang_vel":
                return ((w[..., None, :] @ Rf).squeeze(-2))[..., idx]
        if t.attr == "lin_vel":
            return (v @ Rf)[..., idx]
        if t.attr == "ang_vel":
            return (w @ Rf)[..., idx]
        return v.norm(dim=-1, keepdim=True)                       # speed

    def capture_x0(self, roll_meas: dict) -> None:
        """窗口开始时调用:roll_meas 是用实测状态拼出来的单样本、单步 rollout。"""
        for t in self.terms:
            self.x0[t.id] = self.value(t, roll_meas)[0, 0].clone()

    @staticmethod
    def _smooth(tau: torch.Tensor) -> torch.Tensor:
        tau = tau.clamp(0.0, 1.0)
        return 3 * tau * tau - 2 * tau ** 3

    def residual(self, t, x: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        """x (K, S, nd),times (S,) 是各状态在窗口内的时刻。"""
        c = self._c[t.id]
        ramp = t.profile == "ramp_from_current" and t.id in self.x0
        s = self._smooth(times / max(t.t_ramp, 1e-6))[None, :, None] if ramp else None
        if t.kind == "target":
            if "path_t" in c and "path_x" in c:                   # 目标沿折线走(spec.py 取舍 10):按窗口内的时刻在配好时间的折线上取点
                pt, px = c["path_t"], c["path_x"]
                tt = torch.as_tensor(times, device=self.dev, dtype=self.dt_).clamp(pt[0], pt[-1])
                i = torch.searchsorted(pt, tt.contiguous(), right=True).clamp(1, len(pt) - 1)
                u = ((tt - pt[i - 1]) / (pt[i] - pt[i - 1]).clamp_min(1e-9)).unsqueeze(-1)
                return x - (px[i - 1] + u * (px[i] - px[i - 1]))[None]
            goal = c["target"]
            if ramp:
                goal = self.x0[t.id] + s * (goal - self.x0[t.id])
            return x - goal
        r = torch.zeros_like(x)
        if c["ub"] is not None:
            ub = c["ub"]
            if ramp:                                            # 起点已经出界时,界从当前值平滑收到 ub
                start = torch.maximum(ub, self.x0[t.id]); ub = start + s * (ub - start)
            r = r + torch.relu(x - ub)
        if c["lb"] is not None:
            lb = c["lb"]
            if ramp:
                start = torch.minimum(lb, self.x0[t.id]); lb = start + s * (lb - start)
            r = r + torch.relu(lb - x)
        return r

    def spec_cost(self, roll: dict, breakdown: dict | None = None, split: bool = False):
        """LLM 给的原子项的总代价 (K,)。split=True 时返回 (非 hard 项的代价, hard 项的违反量):
        违反量 = Σ (0.1·z² + 1[z≠0]),不带档位和权重,给分层加权用(见 sim.ClosedLoop._cost_fn)。"""
        K, H = roll["dq"].shape[:2]
        times = roll["tau0"] + roll["dt"] * torch.arange(1, H + 1, device=self.dev, dtype=self.dt_)
        total = torch.zeros(K, device=self.dev, dtype=self.dt_)
        viol = torch.zeros(K, device=self.dev, dtype=self.dt_)
        for t in self.terms:
            x = self.value(t, roll)
            c = rho(self.residual(t, x, times) / t.sigma, t.penalty).sum(-1)                  # (K, H)
            if t.timing == "terminal":                         # 只算窗口末端那一个状态(见 mppi / 报告里的说明)
                j = int(min(max(round((roll["window"] - roll["tau0"]) / roll["dt"]), 1), H)) - 1
                c = c[:, j] * self.fixed["terminal_scale"]
            else:
                c = c.sum(-1)
            if split and t.penalty == "hard":
                viol = viol + c / 100.0
            else:
                total = total + t.gain * c
            if breakdown is not None:
                breakdown[t.id] = t.gain * c
        if self.code_fn is not None:                                  # 代价代码看到的 rollout 和原子项相同(偏移补偿、接触模型之后),全软
            c, _ = self.code_fn(roll, times)
            total = total + c
            if breakdown is not None:
                breakdown["code"] = c
        return (total, viol) if split else total

    def fixed_cost(self, roll: dict, breakdown: dict | None = None, split: bool = False):
        """固定项(§6.1):LLM 看不到也关不掉。split=True 时返回 (平滑 + 奇异, 各 hard 限值的违反量)。"""
        f, lim = self.fixed, self.lim
        q, dq, ddq = roll["q"][:, 1:], roll["dq"], roll["ddq"]
        dz = lambda x, lo, hi: torch.relu(x - hi) + torch.relu(lo - x)
        hard = {
            "fix/q_limit": rho(dz(q, lim["q_min"] + f["q_margin"], lim["q_max"] - f["q_margin"]) / f["q_sigma"], "hard").sum((-1, -2)),
            "fix/dq_limit": rho(torch.relu(dq.abs() - f["dq_frac"] * lim["dq_max"]) / f["dq_sigma"], "hard").sum((-1, -2)),
            "fix/ddq_limit": rho(torch.relu(ddq.abs() - f["ddq_frac"] * lim["ddq_max"]) / f["ddq_sigma"], "hard").sum((-1, -2)),
        }
        prev = torch.cat([roll["dq_prev"][None, None, :].expand(dq.shape[0], 1, dq.shape[-1]), dq[:, :-1]], 1)
        soft = {"fix/smooth": (f["smooth_pi"] / f["pi"]) * (((dq - prev) / f["smooth_sigma"]) ** 2).sum((-1, -2))}
        p = roll["p"][:, 1:]
        hard["fix/workspace"] = rho(dz(p, self.T(f["workspace_lb"]), self.T(f["workspace_ub"])) / f["ws_sigma"], "hard").sum((-1, -2))
        J = roll["J"][:, 1:]
        manip = torch.sqrt(torch.linalg.det(J @ J.transpose(-1, -2)).clamp_min(0.0))
        soft["fix/singularity"] = ((torch.relu(f["manip_min"] - manip) / f["manip_sigma"]) ** 2).sum(-1)
        speed = roll["twist"][..., :3].norm(dim=-1)
        v_max = f["tcp_speed_contact"] if self.contact is not None else f["tcp_speed_max"]
        hard["fix/tcp_speed"] = rho(torch.relu(speed - v_max) / f["speed_sigma"], "hard").sum(-1)
        if self.barrier is not None:                               # 不许比触发保护时的位置更往里
            pb, db = self.barrier
            hard["fix/barrier"] = rho(torch.relu((p - pb) @ db) / 0.002, "hard").sum(-1)
        if self.contact is not None and not self.contact["in_contact"]:
            v_n = roll["twist"][..., :3] @ self.contact["n"]
            hard["fix/approach"] = rho(torch.relu(v_n - f["approach_speed"]) / f["speed_sigma"], "hard").sum(-1)
            if not self.contact["search"]:                         # 表面丢了:沿力轴停住,等上层换规格
                soft["fix/lost_hold"] = ((v_n / f["speed_sigma"]) ** 2).sum(-1)
        if roll["f_ff"].shape[-1]:
            ff = roll["f_ff"]
            ff_prev = torch.cat([roll["f_prev"][None, None, :].expand(ff.shape[0], 1, -1), ff[:, :-1]], 1)
            soft["fix/ff_smooth"] = (f["smooth_pi"] / f["pi"]) * (((ff - ff_prev) / f["ff_smooth_sigma"]) ** 2).sum((-1, -2))
        if breakdown is not None:
            breakdown.update({k: f["pi"] * v for k, v in {**soft, **hard}.items()})
        s_soft, s_hard = f["pi"] * sum(soft.values()), sum(hard.values())
        return (s_soft, s_hard / 100.0) if split else s_soft + f["pi"] * s_hard
