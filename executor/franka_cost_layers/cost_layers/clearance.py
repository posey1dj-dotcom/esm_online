"""手臂本体(腕部连杆、夹爪本体)离桌面的高度。2026-10-13 真机 14:50:夹着笔换位形时夹爪本体压到桌面(13 N → 机器人碰撞反射),
当时的安全模型只有笔两头、腕部相机盒、TCP,没有手臂本体。这里按机器人碰撞 / 外形网格的凸包顶点算各连杆最低点。"""
from __future__ import annotations

import mujoco
import numpy as np

WRIST_BODIES = ("fr3_link5", "fr3_link6", "fr3_link7", "hand")           # 名字里含这些的 body(手指不算:它们本来就在 TCP 旁边,由 TCP / 笔的下界管)


class BodyClearance:
    def __init__(self, m, bodies=WRIST_BODIES):
        self.m, self.d = m, mujoco.MjData(m)
        self.geoms = []                                                    # (body 名, geom id, 局部顶点 (n,3))
        for g in range(m.ngeom):
            b = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]) or ""
            key = next((k for k in bodies if k in b and "finger" not in b), None)
            if key is None:
                continue
            ty, s = m.geom_type[g], m.geom_size[g]
            if ty == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]; a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
                V = np.array(m.mesh_vert[a:a + n], dtype=float)
                try:
                    from scipy.spatial import ConvexHull
                    V = V[ConvexHull(V).vertices]
                except Exception:
                    pass
                if len(V) > 60:                                           # 再稀一点:每个方向取最远的点
                    rng = np.random.default_rng(0); D = rng.normal(size=(60, 3)); D /= np.linalg.norm(D, axis=1, keepdims=True)
                    V = V[np.unique((V @ D.T).argmax(axis=0))]
            elif ty == mujoco.mjtGeom.mjGEOM_BOX:
                V = np.array([[sx * s[0], sy * s[1], sz * s[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
            else:                                                          # 球 / 胶囊 / 圆柱:按包围盒的角点(偏保守)
                r, h = float(s[0]), (float(s[1]) if ty != mujoco.mjtGeom.mjGEOM_SPHERE else 0.0)
                V = np.array([[sx * r, sy * r, sz * (h + (r if ty != mujoco.mjtGeom.mjGEOM_CYLINDER else 0.0))] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)
            self.geoms.append((key, g, V))

    def lows(self, q, d=None) -> dict:
        """各连杆最低点的基座系 z。d:已经按 q 算好运动学的 MjData(省一次正运动学);不给就用自己的。"""
        if d is None:
            d = self.d
            d.qpos[:7] = np.asarray(q, dtype=float)[:7]
            mujoco.mj_kinematics(self.m, d)
        out: dict = {}
        for key, g, V in self.geoms:
            z = float((V @ d.geom_xmat[g].reshape(3, 3)[2] + d.geom_xpos[g][2]).min())
            out[key] = min(out.get(key, np.inf), z)
        return out

    def lowest(self, q, d=None) -> tuple:
        o = self.lows(q, d)
        k = min(o, key=o.get)
        return float(o[k]), k

    def line_lowest(self, q0, q1, n: int = 40) -> tuple:
        """关节空间直线 q0 → q1 途中的最低点。"""
        best = (np.inf, "")
        q0, q1 = np.asarray(q0, dtype=float)[:7], np.asarray(q1, dtype=float)[:7]
        for a in np.linspace(0.0, 1.0, n):
            z, k = self.lowest((1 - a) * q0 + a * q1)
            if z < best[0]:
                best = (z, k)
        return best

    def hand_points_tool(self, site: int, n_dirs: int = 8, keys=("hand", "fr3_link7")) -> list:
        """夹爪本体和第 7 连杆上向外最突出的几个点,在工具(TCP)坐标下。它们和 TCP 固连(关节 7 之后),可以直接当代价项的 point。"""
        d = self.d
        d.qpos[:7] = 0.0
        mujoco.mj_kinematics(self.m, d)
        from .robot import mj_tcp                                         # TCP 不在 site 上:还有 TCP_OFFSET 和绕 z 的偏角(第一版直接用 site,点全偏了 10 cm)
        ps, Rs, _ = mj_tcp(self.m, d, site)
        P = np.concatenate([(V @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - ps) @ Rs for key, g, V in self.geoms if key in keys])
        dirs = [np.array([sx, sy, sz], dtype=float) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)][:n_dirs]
        idx = np.unique([int((P @ (v / np.linalg.norm(v))).argmax()) for v in dirs])
        return [P[i].copy() for i in idx]
