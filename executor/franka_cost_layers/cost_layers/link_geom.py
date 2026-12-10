# -*- coding: utf-8 -*-
"""连杆层几何(2026-10-24,从 sim_wipe_shelf.LinkGeom 搬进核心代码):FR3 碰撞网格上的点挂在各连杆上,按部位算
最高点 / 离长方体的间隙 / 离视线锥的间隙 / 部位形心坐标。两处用它:
  · cost.CostModel 求 level="link" 的原子项(规格里写的位形级要求,只有我们的接口能写);
  · WorldObstacles:规划器自带的世界障碍物代价(场景里的箱子、架板),所有接口共用,相当于 cuRobo 的世界模型。
q (..., n) → 点中心 (..., M, 3)。"""
from __future__ import annotations

import math

import mujoco
import os
import numpy as np
import torch

# 部位 → 连杆号(0 起,link1 = 0)。link1/2 在基座正上方,哪一项都用不到。手、手指算在 link7 上。
PARTS = {"upper_arm": (2,), "elbow": (3,), "forearm": (4,), "wrist": (5, 6), "arm": (2, 3, 4, 5, 6)}


def mesh_points(m, spacing: float = 0.025, pad: float = 0.015):
    """FR3 自己的碰撞网格(contype ≠ 0)→ 每节连杆坐标系下的一串表面点:按面积在三角面上撒点,再按 spacing 的体素去重。
    点间距 2.5 cm、半径 pad 1.5 cm,点模型偏保守。返回 (连杆号 0..6, 点 (M, 3), 半径 (M,))。"""
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    rng = np.random.default_rng(0)
    link_of = {f"fr3_link{i}": i - 1 for i in range(1, 8)}
    li, pts = [], []
    for g in range(m.ngeom):
        if m.geom_contype[g] == 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        bn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
        L = link_of.get(bn, 6 if ("hand" in bn or "finger" in bn) else None)
        if L is None:
            continue
        mid = m.geom_dataid[g]
        V = np.array(m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]], dtype=float)
        F = np.array(m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]])
        A, B, Cc = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        area = 0.5 * np.linalg.norm(np.cross(B - A, Cc - A), axis=1)
        n = int(area.sum() / (spacing / 4) ** 2) + 50
        k = rng.choice(len(F), n, p=area / area.sum())
        u, v = rng.random((2, n)); flip = u + v > 1; u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        P = np.concatenate([V, A[k] + u[:, None] * (B[k] - A[k]) + v[:, None] * (Cc[k] - A[k])])
        P = P[np.unique(np.floor(P / spacing).astype(int), axis=0, return_index=True)[1]]
        Pw = P @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        b = m.body(f"fr3_link{L + 1}").id
        pts.append((Pw - d.xpos[b]) @ d.xmat[b].reshape(3, 3)); li += [L] * len(P)
    return np.asarray(li), np.concatenate(pts), np.full(len(li), pad)




def _box_clear_eager(v: torch.Tensor, half: torch.Tensor, rad: torch.Tensor) -> torch.Tensor:
    """点到长方体表面的有符号距离再减点半径:v 是点在长方体坐标下的位置 (..., 3)。"""
    d = v.abs() - half
    return d.clamp_min(0).norm(dim=-1) + d.amax(-1).clamp_max(0) - rad


try:                                                                              # 6 个逐元素核融合成 1 个:规划周期里这一段占 GPU 时间约一半,融合后快 8 倍(10-25 剖析 bench_fuse.py)
    _box_clear_fused = torch.compile(_box_clear_eager, dynamic=False) if os.environ.get("LINK_GEOM_NO_COMPILE") is None else _box_clear_eager
except Exception:                                                                 # noqa: BLE001 —— 没有 triton / 老版本 torch:退回逐元素实现,结果一样
    _box_clear_fused = _box_clear_eager

def _geom_key(a):
    """几何参数的缓存键:张量按 (data_ptr, shape) 标识 —— 同一窗口里长方体 / 视线锥的参数张量不变,不用拷回 CPU 取值(那是一次 GPU 同步);非张量按取值四舍五入。"""
    if a is None:
        return None
    if torch.is_tensor(a):
        return (a.data_ptr(), tuple(a.shape))
    return tuple(np.round(np.asarray(a, dtype=np.float64), 4).ravel().tolist())

class LinkGeom:
    """连杆点模型 + 几何量。所有返回都是 (...,),对点取 min / max / mean。"""

    def __init__(self, kin, m, spacing: float = 0.035, pad: float = 0.02, stride: int = 2):
        """spacing 3.5 cm / pad 2 cm(2026-10-24:原 2.5 cm / 1.5 cm 有 1001 个点,规划一次 80 ms;改后约一半);stride:rollout 上每几步算一次。"""
        self.stride = stride
        li, ctr, rad = mesh_points(m, spacing, pad)
        keep = li >= 2
        li, ctr, rad = li[keep], ctr[keep], rad[keep]
        order = np.argsort(li, kind="stable")
        li, ctr, rad = li[order], ctr[order], rad[order]
        T = lambda a: torch.as_tensor(np.asarray(a, dtype=np.float64), device=kin.device, dtype=kin.dtype)
        self.kin, self.T, self.dev, self.dtype = kin, T, kin.device, kin.dtype
        self.li, self.ctr, self.rad = li, T(ctr), T(rad)
        self.groups = [(int(L), int(np.searchsorted(li, L)), int(np.searchsorted(li, L, side="right"))) for L in np.unique(li)]
        self.sel = {k: torch.as_tensor(np.isin(li, v), device=kin.device) for k, v in PARTS.items()}
        self.M = len(li)

    def centers(self, q: torch.Tensor) -> torch.Tensor:
        R, p = self.kin.link_frames(q)
        out = [p[..., L, None, :] + torch.einsum("...ij,mj->...mi", R[..., L, :, :], self.ctr[a:b]) for L, a, b in self.groups]
        return torch.cat(out, -2)

    # ───────── rollout 上的求值(2026-10-24 重写:按 stride 抽步算、按几何体缓存逐点距离、按部位做掩码归约 —— 原来每项各自 gather 一遍点,5 个连杆项 65 ms)
    def strided_centers(self, roll: dict) -> torch.Tensor:
        """rollout 上每 stride 步的球心 (K, Hs, M, 3),挂在 roll 上同一周期复用。"""
        if "_link_Cs" not in roll:
            roll["_link_Cs"] = self.centers(roll["q"][:, 1::self.stride])
        return roll["_link_Cs"]

    def roll_centers(self, roll: dict) -> torch.Tensor:
        """(K, H, M, 3):抽步算完复制回 H 步(只给还没改成按步归约的老调用用)。"""
        if "_link_C" not in roll:
            H = roll["q"].shape[1] - 1
            Cs = self.strided_centers(roll)
            roll["_link_C"] = Cs.repeat_interleave(self.stride, dim=1)[:, :H] if self.stride > 1 else Cs
        return roll["_link_C"]

    def expand(self, x_s: torch.Tensor, H: int) -> torch.Tensor:
        """(K, Hs) → (K, H)。"""
        return x_s.repeat_interleave(self.stride, dim=1)[:, :H] if self.stride > 1 else x_s

    def point_box_clear(self, roll: dict, center, half, R=None) -> torch.Tensor:
        """全部点离长方体表面的距离 (K, Hs, M)(已减去点半径),按长方体几何缓存。"""
        key = ("box", _geom_key(center), _geom_key(half), _geom_key(R))                # 缓存键不许同步 GPU(原来每次 .cpu() 一次,一个规划周期 24 次同步,8 进程争卡时占了六成时间,10-25 剖析)
        cache = roll.setdefault("_lg_cache", {})
        if key not in cache:
            v = self.strided_centers(roll) - center
            if R is not None:
                v = v @ R
            cache[key] = _box_clear_fused(v, half, self.rad)
        return cache[key]

    def point_cone_clear(self, roll: dict, apex, axis, length, tan_half) -> torch.Tensor:
        key = ("cone", _geom_key(apex), _geom_key(axis), float(length), float(tan_half))
        cache = roll.setdefault("_lg_cache", {})
        if key not in cache:
            v = self.strided_centers(roll) - apex
            s = v @ axis
            perp = (v - s[..., None] * axis).norm(dim=-1)
            clear = perp - s.clamp_min(0) * tan_half - self.rad
            inside = (s > 0) & (s < length)
            cache[key] = torch.where(inside, clear, torch.full_like(clear, 1.0))
        return cache[key]

    def part_min(self, x: torch.Tensor, part: str) -> torch.Tensor:
        """(K, Hs, M) → 部位内最小 (K, Hs)。"""
        return torch.where(self.sel[part], x, torch.full_like(x, 1e9)).amin(-1)

    def value_roll(self, attr: str, part: str, roll: dict, g: dict, H: int) -> torch.Tensor:
        """规划器用:(K, H)。"""
        if attr == "clear_box":
            x = self.part_min(self.point_box_clear(roll, g["center"], g["half"], g.get("R")), part)
        elif attr == "clear_cone":
            x = self.part_min(self.point_cone_clear(roll, g["apex"], g["axis"], g["length"], g["tan"]), part)
        elif attr == "part_pos":
            C = self.strided_centers(roll)
            s = self.sel[part]
            x = C[..., s, int(g["axis"])].mean(-1)
        else:
            C = self.strided_centers(roll)
            s = self.sel[part]
            x = (C[..., s, 2] + self.rad[s]).amax(-1)
        return self.expand(x, H)

    def roll_joint_pos(self, roll: dict, g: dict) -> torch.Tensor:
        """rollout 上关节轴心的坐标 (K, H):和别的连杆项一样每 stride 步算一次,同一周期所有 joint_pos 项共用一次运动学
        (2026-10-29:两条 joint_pos 项各算一遍全步长运动学时,K=512 的规划周期多了 2.4 ms,超过 20 ms)。"""
        if "_joint_ps" not in roll:
            roll["_joint_ps"] = self.kin.link_frames(roll["q"][:, 1::self.stride])[1]
        return self.expand(roll["_joint_ps"][..., int(g["joint"]), int(g["axis"])], roll["q"].shape[1] - 1)

    def joint_pos(self, q: torch.Tensor, g: dict) -> torch.Tensor:
        """关节 g["joint"](0 起)的轴心在基座系下的 g["axis"] 坐标 (...,)。FR3 模型里关节都在连杆坐标系原点上(2026-10-28 核对过 xanchor)。"""
        _, p = self.kin.link_frames(q)
        return p[..., int(g["joint"]), int(g["axis"])]

    def part(self, C: torch.Tensor, name: str):
        s = self.sel[name]
        return C[..., s, :], self.rad[s]

    # —— 几何量:C (..., M', 3),r (M',) → (...,)
    @staticmethod
    def box_clear(C, r, center, half, R=None):
        """离长方体表面的最小距离(进去为负)。R:长方体的姿态(基座系),None = 轴对齐。"""
        v = C - center
        if R is not None:
            v = v @ R                                     # 换到长方体坐标
        d = v.abs() - half
        out = d.clamp_min(0).norm(dim=-1) + d.amax(-1).clamp_max(0)
        return (out - r).amin(-1)

    @staticmethod
    def cone_clear(C, r, apex, axis, length, tan_half):
        """离视线锥(顶点 apex、轴 axis、长 length、半角 tan)的最小距离,进去为负;锥之外的点不算(取 1 m)。"""
        v = C - apex
        s = v @ axis
        perp = (v - s[..., None] * axis).norm(dim=-1)
        clear = perp - s.clamp_min(0) * tan_half - r
        inside = (s > 0) & (s < length)
        return torch.where(inside, clear, torch.full_like(clear, 1.0)).amin(-1)

    @staticmethod
    def part_pos(C, r, axis_idx: int):
        return C[..., axis_idx].mean(-1)

    @staticmethod
    def part_top(C, r):
        return (C[..., 2] + r).amax(-1)

    def value(self, attr: str, part: str, C: torch.Tensor, g: dict) -> torch.Tensor:
        """g:编译好的几何参数(张量)。"""
        Cp, r = self.part(C, part)
        if attr == "clear_box":
            return self.box_clear(Cp, r, g["center"], g["half"], g.get("R"))
        if attr == "clear_cone":
            return self.cone_clear(Cp, r, g["apex"], g["axis"], g["length"], g["tan"])
        if attr == "part_pos":
            return self.part_pos(Cp, r, int(g["axis"]))
        return self.part_top(Cp, r)


def cone_params(apex, look, half_deg: float, T) -> dict:
    apex, look = np.asarray(apex, float), np.asarray(look, float)
    a = look - apex
    return {"apex": T(apex), "axis": T(a / np.linalg.norm(a)), "length": float(np.linalg.norm(a)), "tan": math.tan(math.radians(half_deg))}


class WorldObstacles:
    """规划器自带的世界障碍物代价(所有接口共用):场景里的静态长方体,全臂点离它们至少 margin。
    放在分层代价的最高层(有穿透的样本一律比没穿透的差),等价于 cuRobo 世界模型里的 cuboid 碰撞。
    boxes: [{"name", "center", "half", "R"(可选 3×3)}](基座系)。"""

    def __init__(self, geom: LinkGeom, boxes: list, margin: float = 0.01, sigma: float = 0.005, stride: int | None = None):
        self.geom, self.margin, self.sigma, self.stride = geom, margin, sigma, geom.stride
        T = geom.T
        self.boxes = [{"name": b.get("name", f"box{i}"), "center": T(b["center"]), "half": T(b["half"]), "R": None if b.get("R") is None else T(b["R"])} for i, b in enumerate(boxes)]
        self.last_min = None

    def cost(self, roll: dict):
        """返回 (soft (K,), viol (K,)):soft 恒 0,viol 是穿透量(按 cost.rho 的 hard 口径 /100)。"""
        if not self.boxes:
            z = torch.zeros(roll["dq"].shape[0], device=self.geom.dev, dtype=self.geom.dtype)
            return z, z
        g = self.geom
        viol = None
        for b in self.boxes:
            clear = g.part_min(g.point_box_clear(roll, b["center"], b["half"], b["R"]), "arm")          # (K, Hs)
            z = torch.relu(self.margin - clear) / self.sigma
            v = g.stride * (0.1 * z * z + (z > 0).to(z.dtype)).sum(-1)
            viol = v if viol is None else viol + v
        return torch.zeros_like(viol), viol

    def measured_clearance(self, q: np.ndarray) -> dict:
        """事后评价:实测关节角 (S, n) → 每个障碍物的最小间隙序列 (S,)。"""
        with torch.no_grad():
            C = self.geom.centers(self.geom.T(q))
            Cp, r = self.geom.part(C, "arm")
            return {b["name"]: LinkGeom.box_clear(Cp, r, b["center"], b["half"], b["R"]).cpu().numpy() for b in self.boxes}
