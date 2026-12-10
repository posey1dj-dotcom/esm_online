# -*- coding: utf-8 -*-
"""双臂之间的碰撞代价(2026-10-21)。

两只手各跑自己的 MPPI,原来彼此只知道对方 TCP 的一个点(tcp:other),连杆、手掌、手指互相不知道,所以会撞在一起。
这里用 CuRobo 的 Franka 碰撞球模型(content/configs/robot/spheres/franka_mesh.yml,球挂在 URDF 各连杆的坐标系上;
本项目 FR3 镜像的连杆坐标系和 URDF 一致,手 = link7 沿 z 0.107 m、绕 z 转 -45°,手指 = 手沿 z 0.0584 m、沿 ±y 开合)。
只用它的球,不调 CuRobo 的库(规划器的 Python 环境里没有 CuRobo),距离自己算。
手里拿着的东西也用球表示、挂在 TCP 上(同 CuRobo 的 attached_object):loop.coll_attached = (TCP 坐标下的球心 (n, 3), 半径 (n,))。
两只手各自拿着的东西之间不算碰撞(扫码、插拔就是要让它们靠近),它们和对方手臂之间照算。

每个规划周期:
  - prepare():取另一只手「最近一次规划好的未来轨迹」(没有就用它此刻的关节角),算出它的球心,换到本臂基座系;
    再剔掉两边离得远的球(整个视野里离对方任何球的表面都超过 CULL_M 的不算);
  - cost(roll):本臂每条采样轨迹上留下的球和对方同一时刻留下的球,穿透(球心距 < 半径和 + margin)的部分按 (穿透 / 1 cm)² × weight 计,
    每隔 STRIDE 个时间点算一次,求和。分层代价时放在最高层(sim._cost_fn):有穿透的样本一律比没穿透的差。
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import yaml

SPHERES_YML = Path(os.environ.get("CUROBO_FRANKA_SPHERES", Path.home() / "RoboTwin/envs/curobo/src/curobo/content/configs/robot/spheres/franka_mesh.yml"))
LINKS = ["panda_link2", "panda_link3", "panda_link4", "panda_link5", "panda_link6", "panda_link7", "panda_hand", "panda_leftfinger", "panda_rightfinger"]
CULL_M = 0.15                       # 视野 0.5 s 里手最多走 ~15 cm:离对方所有球表面都超过这么远的球不参与计算
STRIDE = 2                          # 碰撞每隔几个时间点算一次


def _rz(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


R_HAND, P_HAND = _rz(-np.pi / 4), np.array([0.0, 0.0, 0.107])                  # link7 → 手(URDF panda_joint8 + panda_hand_joint)


def load_spheres(path: Path = SPHERES_YML) -> list:
    """[(连杆名, 球心(该连杆坐标系), 半径)]。"""
    data = yaml.safe_load(open(path))["collision_spheres"]
    return [(ln, np.asarray(s["center"], dtype=float), float(s["radius"])) for ln in LINKS for s in data[ln] if float(s["radius"]) > 0]


_SPHERES = None


def sphere_set(loop, half_open: float) -> tuple:
    """这只手的全部球:(挂在哪节连杆 0..6, 球心(那节连杆坐标系), 半径, 是不是手里的东西)。手、手指、手里的东西都换到 link7 坐标系。"""
    global _SPHERES
    if _SPHERES is None:
        _SPHERES = load_spheres()
    li, ctr, rad, obj = [], [], [], []
    for ln, c, r in _SPHERES:
        if ln.startswith("panda_link"):
            li.append(int(ln[-1]) - 1); ctr.append(c)
        else:
            off = {"panda_hand": np.zeros(3), "panda_leftfinger": np.array([0.0, half_open, 0.0584]), "panda_rightfinger": np.array([0.0, -half_open, 0.0584])}[ln]
            li.append(6); ctr.append(P_HAND + R_HAND @ (c + off))
        rad.append(r); obj.append(False)
    att = getattr(loop, "coll_attached", None)
    if att is not None:                                                         # 手里的东西:TCP 坐标 → link7 坐标(TCP = link7 · kin.T_tcp)
        T = loop.kin.T_tcp.detach().cpu().numpy().astype(float)
        for c, r in zip(*att):
            li.append(6); ctr.append(T[:3, :3] @ np.asarray(c, float) + T[:3, 3]); rad.append(float(r)); obj.append(True)
    order = np.argsort(li, kind="stable")                                       # 按连杆排好,算球心时一节连杆一次矩阵乘
    return (np.asarray(li)[order], np.asarray(ctr)[order], np.asarray(rad)[order], np.asarray(obj)[order])


def grip_half(loop) -> float:
    try:
        return float(np.clip(loop.tcp_state()["gripper"]["width"] / 2.0, 0.0, 0.04))
    except Exception:                                                           # noqa: BLE001
        return 0.04


def box_spheres(T_tcp_obj: np.ndarray, lo: np.ndarray, hi: np.ndarray, pad: float = 0.005) -> tuple:
    """物体包围盒(物体坐标系下 lo / hi)→ 一串球(TCP 坐标下):沿最长边排,半径取另外两边里较长那条的一半(盖住截面),相邻球心间距 = 半径。"""
    ext, mid = hi - lo, (hi + lo) / 2
    ax = int(np.argmax(ext))
    others = [i for i in range(3) if i != ax]
    r = float(np.linalg.norm(ext[others]) / 2) + pad                             # 截面的外接圆
    n = max(1, int(np.ceil((ext[ax] - 2 * r) / r)) + 1) if ext[ax] > 2 * r else 1
    ts = np.linspace(lo[ax] + min(r, ext[ax] / 2), hi[ax] - min(r, ext[ax] / 2), n)
    pts = np.tile(mid, (n, 1)); pts[:, ax] = ts
    R, p = T_tcp_obj[:3, :3], T_tcp_obj[:3, 3]
    return pts @ R.T + p, np.full(n, r)


class ArmCollision:
    def __init__(self, me, other, margin: float = 0.02, weight: float = 1.0, scale: float = 0.01):
        self.me, self.other = me, other
        self.margin, self.weight, self.scale = margin, weight, scale
        dev, dt = me.dev, me.kin.dtype
        self._T = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=dev, dtype=dt)
        self.Q = None                                                                # 对方留下的球心 (H1, Mo, 3),本臂基座系
        self.min_dist = []                                                           # 每个周期:此刻两只手(含手里的东西)最近的球面距离(m),负数 = 穿透
        self.n_active = []                                                           # 每个周期两边各留下几个球

    def _set(self, loop) -> dict:
        li, ctr, rad, obj = sphere_set(loop, grip_half(loop))
        groups, s = [], 0
        for L in np.unique(li):
            n = int((li == L).sum()); groups.append((int(L), s, s + n)); s += n
        return {"li": li, "ctr": self._T(ctr), "rad": self._T(rad), "obj": torch.as_tensor(obj, device=self.me.dev), "groups": groups, "n": len(rad)}

    @staticmethod
    def _centers(kin, q: torch.Tensor, S: dict, sel=None) -> torch.Tensor:
        """q (..., 7) → 球心 (..., M, 3),基座系。sel = 只算这些球(必须按连杆排好序的子集,用 _subset 生成)。"""
        R, p = kin.link_frames(q)
        S_ = S if sel is None else sel
        out = [p[..., L, None, :] + torch.einsum("...ij,mj->...mi", R[..., L, :, :], S_["ctr"][a:b]) for L, a, b in S_["groups"]]
        return torch.cat(out, -2)

    def _subset(self, S: dict, keep: torch.Tensor) -> dict:
        idx = torch.nonzero(keep).flatten().cpu().numpy()
        li = S["li"][idx]
        groups, s = [], 0
        for L in np.unique(li):
            n = int((li == L).sum()); groups.append((int(L), s, s + n)); s += n
        it = torch.as_tensor(idx, device=self.me.dev)
        return {"li": li, "ctr": S["ctr"][it], "rad": S["rad"][it], "obj": S["obj"][it], "groups": groups, "n": len(idx)}

    def _to_me(self, x: torch.Tensor) -> torch.Tensor:
        o, m = self.other, self.me
        return x @ self._T(m.R_wb.T @ o.R_wb).T + self._T(m.R_wb.T @ (o.p_wb - m.p_wb))

    def _rsum(self, A: dict, B: dict) -> torch.Tensor:
        r = A["rad"][:, None] + B["rad"][None, :] + self.margin
        both_obj = A["obj"][:, None] & B["obj"][None, :]                             # 两只手各自拿的东西之间:不算
        return torch.where(both_obj, torch.full_like(r, -1.0), r)

    @torch.no_grad()
    def prepare(self, H1: int, t_now: float) -> None:
        """每次 mppi.plan 之前调一次。H1 = 视野点数(H + 1),t_now = 这次计划的起点时刻。"""
        o, me = self.other, self.me
        plan = getattr(o, "coll_plan", None)
        if plan is not None:
            Qo, t_o = plan
            k0 = int(round((t_now - t_o) / me.mppi.dt))
            q = Qo[np.clip(np.arange(H1) + max(k0, 0), 0, len(Qo) - 1)]
        else:
            q = np.tile(np.asarray(o.d.qpos[:7], dtype=float), (H1, 1))
        So, Sm = self._set(o), self._set(me)
        Qall = self._to_me(self._centers(o.kin, self._T(q[::STRIDE]), So))           # (Hs, No, 3)
        mine = me.coll_plan[0] if me.coll_plan is not None else np.asarray(me.d.qpos[:7], dtype=float)[None]
        Pall = self._centers(me.kin, self._T(mine), Sm)                               # (Hm, Nm, 3)
        gap = torch.cdist(Pall.reshape(-1, 3), Qall.reshape(-1, 3)).reshape(Pall.shape[0], Sm["n"], Qall.shape[0], So["n"])
        rs = self._rsum(Sm, So)                                                       # (Nm, No);两边都是物体的对是 -1
        near = (gap - (rs[None, :, None, :] - self.margin)) < CULL_M
        near = near & (rs >= 0)[None, :, None, :]
        keep_m, keep_o = near.any(2).any(0).any(-1), near.any(2).any(0).any(0)
        if keep_m.any() and keep_o.any():
            self.Sm, so = self._subset(Sm, keep_m), self._subset(So, keep_o)
            self.Q, self.rsum = Qall[:, keep_o], self._rsum(self.Sm, so)
        else:
            self.Q = None
        self.n_active.append((int(keep_m.sum()), int(keep_o.sum())))
        # 此刻的最近距离(两边的实测关节角)
        P0 = self._centers(me.kin, self._T(np.asarray(me.d.qpos[:7], dtype=float)), Sm)
        Q0 = self._to_me(self._centers(o.kin, self._T(np.asarray(o.d.qpos[:7], dtype=float)), So))
        d = torch.cdist(P0, Q0) - (rs - self.margin)
        d = torch.where(rs >= 0, d, torch.full_like(d, 9.0))
        self.min_dist.append(float(d.min()))

    def cost(self, roll: dict) -> torch.Tensor:
        """(K,) 代价。roll 要有 q(K, H1, 7)。"""
        q = roll["q"]
        if self.Q is None:
            return torch.zeros(q.shape[0], device=q.device, dtype=q.dtype)
        P = self._centers(self.me.kin, q[:, ::STRIDE], self.Sm)                      # (K, Hs, Ms, 3)
        Q = self.Q[:P.shape[1]]
        d = (P[..., :, None, :] - Q[None, :, None, :, :]).pow(2).sum(-1).clamp_min(1e-12).sqrt()   # (K, Hs, Ms, Mo);广播比 cdist 快
        pen = torch.relu(self.rsum - d) / self.scale
        return self.weight * STRIDE * (pen * pen).sum((1, 2, 3))
