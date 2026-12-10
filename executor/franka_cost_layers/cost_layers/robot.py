# -*- coding: utf-8 -*-
"""FR3 的仿真模型、硬件限位和批量运动学。

批量 FK / 雅可比的链参数直接从 MuJoCo 模型里读(各连杆相对父连杆的位姿 + 关节轴),不另抄一份 DH 表:
设计文档 §4.2 要求"规划器内部统一用自己的 FK,保证 rollout 与初值一致",这里更进一步,保证它和仿真器
本身也一致(run_validation 的第 0 项测试核对两者的误差)。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch

import os  # noqa: E402

_ASSETS = Path(os.environ.get("BRAINARY_RCS_ASSETS", "/home/zhangbanghai/brainary/third_party/rcs_assets"))   # 边缘卡上的假桥接用自己那份(2026-10-21)
FR3_XML = _ASSETS / "robots/fr3/fr3.xml"
HAND_XML = _ASSETS / "grippers/franka_hand/franka_hand.xml"
TCP_OFFSET = np.array([0.0, 0.0, 0.1034])        # 法兰 -> TCP(Franka Hand 指尖中心),米
HOME_Q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])   # Franka 常用的 ready 位


@dataclass
class Limits:
    """硬件限位。q 取自仿真模型;其余是 FR3 数据手册上的数值,这里凭记忆填写,上真机前必须对照手册核对。"""
    q_min: np.ndarray
    q_max: np.ndarray
    dq_max: np.ndarray = None
    ddq_max: np.ndarray = None
    tau_max: np.ndarray = None
    dtau_max: float = 1000.0                       # Nm/s

    def __post_init__(self):
        self.dq_max = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26]) if self.dq_max is None else self.dq_max
        self.ddq_max = np.full(7, 10.0) if self.ddq_max is None else self.ddq_max
        self.tau_max = np.array([87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0]) if self.tau_max is None else self.tau_max


def load_model(timestep: float = 0.001):
    """载入 FR3,1 kHz 步长。模型自带的位置执行器关掉:验证用的是自己实现的力矩控制(data.qfrc_applied)。"""
    m = mujoco.MjModel.from_xml_path(str(FR3_XML))
    m.opt.timestep = timestep
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m.actuator_gainprm[:] = 0.0
    m.actuator_biasprm[:] = 0.0
    d = mujoco.MjData(m)
    return m, d, Limits(q_min=m.jnt_range[:7, 0].copy(), q_max=m.jnt_range[:7, 1].copy())


TABLE_Z = 0.10                                    # 桌面高度(基座系),米
GRIP_KP, GRIP_KD = 5000.0, 60.0                   # 夹爪开合的位置环(作用在两指平均位移上)


def load_scene(cubes: dict | None = None, table: bool = True, visual: bool = False, timestep: float = 0.001, wrist_camera: bool = False,
               customize=None):
    """FR3 + Franka Hand + 桌面 + 若干方块。cubes: {名字: {"pos": [x,y,z], "half": 0.02, "yaw": 0.0, "mass": 0.06, "rgba": [...]}}。
    visual=True 时再加地面、天空和灯(只影响渲染)。customize(spec):编译之前往场景里加别的东西(比如一支笔)。返回 (m, d, Limits)。

    和 load_model 的差别:
      · 机械臂末端装了夹爪,TCP 坐标系取夹爪坐标系(z 轴朝指尖,y 轴是两指开合方向),原点在两指尖中间;
        法兰上的 attachment_site 和它差一个绕 z 的 -45°,记在模型的 numeric "tcp_yaw" 里,mj_tcp / Kinematics 会读。
      · 夹爪执行器改成「目标开度 + 最大夹持力」:ctrl = 两指平均位移(米,0–0.04),力的上限用 set_gripper 设。
      · 模型自带的重力补偿(gravcomp)关掉,统一由执行器按 qfrc_bias 补(真机上是 Franka 自己补)。"""
    spec = mujoco.MjSpec.from_file(str(FR3_XML))
    hand = mujoco.MjSpec.from_file(str(HAND_XML))
    spec.attach(hand, site=spec.site("attachment_site"), prefix="hand_")
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0
    spec.add_numeric(name="tcp_yaw", size=1, data=[-np.pi / 4])
    if table:
        spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.30, 0.45, TABLE_Z / 2], pos=[0.55, 0.0, TABLE_Z / 2],
                                rgba=[0.55, 0.42, 0.30, 1.0], friction=[0.3, 0.005, 0.0001], priority=1)   # priority=1:和桌面接触时用桌面的摩擦系数
                                # (夹爪指尖垫的摩擦系数是 2,MuJoCo 默认取两者较大的;拿指尖在桌面上拖,摩擦力会是压力的两倍)
    for name, c in (cubes or {}).items():
        h = float(c.get("half", 0.02))
        yaw = float(c.get("yaw", 0.0))
        if c.get("static"):                            # 固定在世界里的长方体(架子、挡板):不参与动力学,只挡视线和碰撞
            spec.worldbody.add_geom(name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(c["size"]) if c.get("size") is not None else [h, h, h],
                                    pos=list(c["pos"]), quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], rgba=list(c.get("rgba", [0.6, 0.6, 0.6, 1.0])))
            continue
        body = spec.worldbody.add_body(name=name, pos=list(c["pos"]), quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        body.add_freejoint(name=f"{name}_joint")
        body.add_geom(name=f"{name}_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(c["size"]) if c.get("size") is not None else [h, h, h],   # size:三个半边长(长方体)
                      mass=float(c.get("mass", 0.06)),
                      rgba=list(c.get("rgba", [0.85, 0.15, 0.15, 1.0])), friction=[1.0, 0.01, 0.0001], solref=[0.004, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2.0])
    if wrist_camera:                                   # 腕部相机(主动感知的仿真用):装在夹爪侧面,光轴沿工具 z 轴朝前,竖直视场 58°
        hand_body = next(b for b in spec.bodies if b.name.startswith("hand_") and b.parent.name == spec.site("attachment_site").parent.name)
        hand_body.add_camera(name="wrist", pos=[0.075, 0.0, 0.035], quat=[0.0, 1.0, 0.0, 0.0], fovy=58.0)
    if visual:
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720
        spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.45, 0.45, 0.45], [0.55, 0.55, 0.55]
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, width=256, height=1536,
                         rgb1=[0.62, 0.70, 0.80], rgb2=[0.16, 0.19, 0.25])
        spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=512, height=512,
                         rgb1=[0.86, 0.87, 0.89], rgb2=[0.78, 0.79, 0.82])
        mat = spec.add_material(name="grid", texrepeat=[8, 8], reflectance=0.05)
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2.0, 2.0, 0.05], material="grid", contype=0, conaffinity=0)
        spec.worldbody.add_light(pos=[0.6, -0.8, 1.8], dir=[-0.2, 0.4, -1.0], diffuse=[0.5, 0.5, 0.5], castshadow=True)
    if customize is not None:
        customize(spec)
    m = spec.compile()
    m.opt.timestep = timestep
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m.body_gravcomp[:] = 0.0
    for i in range(m.nu):                                              # 机械臂的 7 个执行器关掉;夹爪的改成位置环
        if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) == "hand_hand_actuator":
            m.actuator_gainprm[i, :3] = [GRIP_KP, 0.0, 0.0]
            m.actuator_biasprm[i, :3] = [0.0, -GRIP_KP, -GRIP_KD]
            m.actuator_ctrlrange[i] = [0.0, 0.04]
            m.actuator_forcerange[i] = [-40.0, 40.0]
        else:
            m.actuator_gainprm[i] = 0.0
            m.actuator_biasprm[i] = 0.0
    d = mujoco.MjData(m)
    d.qpos[:7] = HOME_Q
    d.qpos[7:9] = 0.04
    d.ctrl[grip_actuator(m)] = 0.04
    mujoco.mj_forward(m, d)
    return m, d, Limits(q_min=m.jnt_range[:7, 0].copy(), q_max=m.jnt_range[:7, 1].copy())


def grip_actuator(m) -> int:
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "hand_hand_actuator")


def set_gripper(m, d, width: float, force: float = 20.0) -> None:
    """目标开度 width(两指间距,0–0.08 m)和每根手指的最大夹持力 force(N)。相当于 Franka Hand 的 move / grasp。"""
    a = grip_actuator(m)
    f = float(np.clip(force, 1.0, 70.0))
    m.actuator_forcerange[a] = [-2.0 * f, 2.0 * f]                     # 执行器作用在两指的平均位移上,每根手指分到一半
    d.ctrl[a] = float(np.clip(width, 0.0, 0.08)) / 2.0


def gripper_state(m, d) -> dict:
    """实测开度(m)和夹持力(N,每根手指;张开或没夹到东西时接近 0)。"""
    a = grip_actuator(m)
    return {"width": float(d.qpos[7] + d.qpos[8]), "force": float(max(0.0, -d.actuator_force[a]) / 2.0), "target_width": float(d.ctrl[a] * 2.0)}


_ROBOT_GEOMS = {}


def contact_wrench(m, d, tcp_pos: np.ndarray):
    """机械臂(含夹爪)和外界之间的接触合力。返回 (F, M, tau_ext):
        F   机器人【对环境】施加的力,基座系,N(真机上对应 -O_F_ext_hat_K)
        M   同一组力对 TCP 的力矩,基座系,Nm
        tau_ext  环境对机器人的力折算到 7 个关节上的力矩(对应 tau_ext_hat_filtered),Nm
    夹爪夹着物体时,两根手指上的夹持力大小相等方向相反,加起来抵消,剩下的就是物体传过来的外力。"""
    key = (id(m), int(m.ngeom))                                          # 2026-10-25:同一进程连跑多局时 id(m) 会被回收复用,再按几何体数区分
    if key not in _ROBOT_GEOMS:
        root = m.body_rootid[m.site_bodyid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")]]
        _ROBOT_GEOMS[key] = m.body_rootid[m.geom_bodyid] == root
    robot = _ROBOT_GEOMS[key]
    F, M, qfrc = np.zeros(3), np.zeros(3), np.zeros(m.nv)
    w = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        r1, r2 = robot[c.geom1], robot[c.geom2]
        if r1 == r2:
            continue
        mujoco.mj_contactForce(m, d, i, w)
        f_on_2 = c.frame.reshape(3, 3).T @ w[:3]                         # 接触系 -> 基座系:geom1 作用在 geom2 上的力
        f_env_on_robot = f_on_2 if r2 else -f_on_2
        body = m.geom_bodyid[c.geom2 if r2 else c.geom1]
        mujoco.mj_applyFT(m, d, f_env_on_robot, np.zeros(3), c.pos, body, qfrc)
        F -= f_env_on_robot
        M -= np.cross(c.pos - tcp_pos, f_env_on_robot)
    return F, M, qfrc[:7].copy()


_SELF_MASKS = {}


def self_contact_dist(m, d) -> float:
    """机械臂自身接触(连杆对连杆、连杆对手 / 手指)里最近的一对的有符号距离(米,< 0 = 穿进去;没有接触返回 inf)。
    手、两根手指之间的接触不算(都挂在 attachment_site 所在连杆之下,夹爪合上时两指本来就贴着)。只读 d.contact,调用前要 mj_forward。
    2026-10-26 补:出题(QSolver)和可行性(Feasibility.mj_collides)原来都不查自碰撞,S8 有 19 题的起始位形连杆互相嵌着。"""
    key = (id(m), int(m.ngeom))
    if key not in _SELF_MASKS:
        sb = m.site_bodyid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")]

        def below(b: int) -> bool:
            while b not in (0, sb):
                b = int(m.body_parentid[b])
            return b == sb

        bodies = m.geom_bodyid
        _SELF_MASKS[key] = (m.body_rootid[bodies] == m.body_rootid[sb], np.array([int(b) != sb and below(int(b)) for b in bodies]))
    robot, hand = _SELF_MASKS[key]
    best = np.inf
    for i in range(d.ncon):
        c = d.contact[i]
        if robot[c.geom1] and robot[c.geom2] and not (hand[c.geom1] and hand[c.geom2]):
            best = min(best, float(c.dist))
    return best


def _tcp_yaw(m) -> float:
    key = (id(m), int(m.nnumeric), int(m.ngeom))
    if key not in _TCP_YAW:
        i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, "tcp_yaw")
        _TCP_YAW[key] = float(m.numeric_data[m.numeric_adr[i]]) if i >= 0 else 0.0
    return _TCP_YAW[key]


_TCP_YAW = {}


def _tcp_offset(m) -> np.ndarray:
    """法兰 -> TCP 的偏移(法兰系,米)。模型里有 numeric "tcp_offset"(ARX X5 等别的机械臂)就用它,没有就是 FR3 + Franka Hand 的 TCP_OFFSET。"""
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, "tcp_offset")
    return m.numeric_data[m.numeric_adr[i]:m.numeric_adr[i] + 3].copy() if i >= 0 else TCP_OFFSET.copy()


def arm_dofs(m) -> int:
    """attachment_site 之前(含)的关节个数:FR3 7,ARX X5 6。约定机械臂关节排在 qpos / qvel 的最前面。"""
    b, n = m.site_bodyid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")], 0
    while b != 0:
        n += int(m.body_jntnum[b])
        b = m.body_parentid[b]
    return n


def _rz(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


class Kinematics:
    """n 关节串联链的批量 FK 和几何雅可比(torch)。q: (..., n);FR3 n = 7,ARX X5 n = 6。"""

    def __init__(self, m: mujoco.MjModel, device="cpu", dtype=torch.float32):
        self.device, self.dtype = device, dtype
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        chain = []                                   # 从末端连杆往上走到 world
        b = m.site_bodyid[site]
        while b != 0:
            chain.append(b)
            b = m.body_parentid[b]
        chain.reverse()
        T_fix, axes = [], []                         # 每个带关节的连杆:进入关节之前的固定变换、关节轴(连杆系)
        pre = np.eye(4)
        for b in chain:
            T = np.eye(4)
            R = np.zeros(9); mujoco.mju_quat2Mat(R, m.body_quat[b]); T[:3, :3] = R.reshape(3, 3); T[:3, 3] = m.body_pos[b]
            pre = pre @ T
            if m.body_jntnum[b] == 1:
                j = m.body_jntadr[b]
                assert np.allclose(m.jnt_pos[j], 0.0), "关节不在连杆原点,这个简化 FK 不适用"
                T_fix.append(pre.copy()); axes.append(m.jnt_axis[j].copy()); pre = np.eye(4)
        self.n = n = len(axes)
        T_tcp = np.eye(4)
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.site_quat[site]); T_tcp[:3, :3] = R.reshape(3, 3); T_tcp[:3, 3] = m.site_pos[site]
        T_tool = np.eye(4); T_tool[:3, 3] = _tcp_offset(m); T_tool[:3, :3] = _rz(_tcp_yaw(m))
        t = lambda a: torch.as_tensor(np.asarray(a), device=device, dtype=dtype)
        self.T_fix = t(np.stack(T_fix))              # (n, 4, 4)
        self.axes = t(np.stack(axes))                # (n, 3)
        self.T_tcp = t(pre @ T_tcp @ T_tool)         # 末端连杆 -> TCP
        self.site, self.model = site, m
        ax = np.stack(axes)
        Kmat = np.zeros((n, 3, 3))
        Kmat[:, 0, 1], Kmat[:, 0, 2], Kmat[:, 1, 0] = -ax[:, 2], ax[:, 1], ax[:, 2]
        Kmat[:, 1, 2], Kmat[:, 2, 0], Kmat[:, 2, 1] = -ax[:, 0], -ax[:, 1], ax[:, 0]
        self._K, self._K2, self._eye3 = t(Kmat), t(Kmat @ Kmat), torch.eye(3, device=device, dtype=dtype)
        self._Rfix, self._pfix = self.T_fix[:, :3, :3].contiguous(), self.T_fix[:, :3, 3].contiguous()

    def link_frames(self, q: torch.Tensor):
        """各带关节连杆(link1..link n)的坐标系,基座系:返回 R (..., n, 3, 3)、p (..., n, 3)。臂间碰撞的球挂在这些坐标系上(2026-10-21)。"""
        s, c = torch.sin(q)[..., None, None], torch.cos(q)[..., None, None]
        A = self._Rfix @ (self._eye3 + s * self._K + (1.0 - c) * self._K2)
        R = A[..., 0, :, :]
        p = self._pfix[0].expand(*q.shape[:-1], 3)
        Rs, ps = [R], [p]
        for i in range(1, self.n):
            p = p + (R @ self._pfix[i])
            R = R @ A[..., i, :, :]
            Rs.append(R); ps.append(p)
        return torch.stack(Rs, -3), torch.stack(ps, -2)

    def fk(self, q: torch.Tensor, jacobian: bool = False, origins: bool = False):
        """返回 TCP 位置 p (...,3)、姿态 R (...,3,3);jacobian=True 时再返回基座系下的几何雅可比 J (...,6,n),
        行顺序 [线速度; 角速度]。
        写法上尽量少用算子:7 个关节的旋转一次算完(罗德里格斯公式),再连乘 7 次 4x4。这台机器 CPU 慢,
        GPU 上每个小算子的调度开销约 0.05 ms,算子个数比批量大小更影响耗时(逐关节写法 3.9 ms,这样写约 1 ms)。"""
        s, c = torch.sin(q)[..., None, None], torch.cos(q)[..., None, None]            # (..., n, 1, 1)
        Rj = self._eye3 + s * self._K + (1.0 - c) * self._K2                            # (..., n, 3, 3) 各关节自身的转动
        A = self._Rfix @ Rj                                                             # 固定变换的旋转 × 关节转动
        R = A[..., 0, :, :]
        p = self._pfix[0].expand(*q.shape[:-1], 3)
        origins_l, zs = [p], [self._Rfix[0] @ self.axes[0]]                               # 第 1 个关节在基座系下的原点和轴
        zs[0] = zs[0].expand(*q.shape[:-1], 3)
        for i in range(1, self.n):
            p = p + (R @ self._pfix[i])
            if jacobian:
                origins_l.append(p); zs.append((R @ self._Rfix[i]) @ self.axes[i])
            R = R @ A[..., i, :, :]
        p = p + (R @ self.T_tcp[:3, 3])
        R = R @ self.T_tcp[:3, :3]
        if not jacobian:
            return p, R
        O, Z = torch.stack(origins_l, -2), torch.stack(zs, -2)         # (..., n, 3)
        Jv = torch.cross(Z, p[..., None, :] - O, dim=-1)                 # (..., n, 3)
        J = torch.cat([Jv, Z], dim=-1).transpose(-1, -2)                 # (..., 6, n)
        return (p, R, J, O) if origins else (p, R, J)                    # origins:各关节原点(基座系),臂间碰撞用(2026-10-21)


def mj_tcp(m, d, site):
    """仿真器里的 TCP 位姿和 6×n 雅可比(numpy),用于执行器和核对。"""
    R = d.site_xmat[site].reshape(3, 3)
    p = d.site_xpos[site] + R @ _tcp_offset(m)
    Jp, Jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jac(m, d, Jp, Jr, p, m.site_bodyid[site])
    yaw = _tcp_yaw(m)
    n = arm_dofs(m)
    return p.copy(), (R @ _rz(yaw) if yaw else R.copy()), np.vstack([Jp[:, :n], Jr[:, :n]])


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """旋转矩阵 -> 旋转向量,(...,3,3) -> (...,3)。小角度用一阶近似,避免除零。"""
    tr = (R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]).clamp(-1.0, 3.0)
    cos = ((tr - 1.0) / 2.0).clamp(-1.0, 1.0)
    ang = torch.acos(cos)
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    k = torch.where(ang > 1e-4, ang / (2.0 * torch.sin(ang).clamp_min(1e-9)), torch.full_like(ang, 0.5))
    return v * k[..., None]
