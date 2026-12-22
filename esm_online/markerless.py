"""Pen in the hand without tape bands, from one external depth camera (ZED 2i): R46/R50 primitives P1 (axis) + P2/P3 (barrel ends).
Same algorithm and thresholds as R50 pen3.py with one change for the real robot: no rendered robot mask.  The hand and fingers are
left out by their place in the EE frame (|x| < 14 mm = fingers, more than 16 mm off the expected axis = hand body), and an end
is accepted only if the depth image shows the barrel surface there and nothing nearer just beyond it.
In simulation (8 episodes): found in 100 % of the frames, position 1.9 mm, axis 0.05 deg.  Not yet tried on real ZED depth."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .percep import fit_cylinder


@dataclass
class PenShape:
    radius: float = 0.008
    back: float = -0.067          # barrel's back end along the axis from the pen origin (m); + = towards the nib
    front: float = 0.043          # where the barrel narrows
    nib_x: float = 0.065
    grasp: tuple = (0.0, 0.0, 0.0045)   # nominal pen origin in the EE frame (= TCP: flange + 0.1034 m, z towards the fingertips, fingers close along y)
    nib_dir: tuple = (1.0, 0.0, 0.0)    # nominal nib direction in the EE frame


def radial(X, o, a):
    d = X - o
    return np.linalg.norm(d - np.outer(d @ a, a), axis=1)


class MarkerlessPen:
    FINGER, FINGER_EDGE = 0.014, 0.018

    def __init__(self, shape: PenShape, K, table_z_margin=0.0015):
        self.s, self.K, self.margin = shape, np.asarray(K, float), table_z_margin
        self.g, self.a_nom = np.asarray(shape.grasp, float), np.asarray(shape.nib_dir, float)
        self.prev = None

    def reset(self):
        self.prev = None

    def _px(self, Xh, Rhc, phc):
        Xc = (np.atleast_2d(Xh) - phc) @ Rhc
        return Xc[:, :2] / Xc[:, 2:3] * np.diag(self.K)[:2] + self.K[:2, 2], Xc[:, 2]

    def cloud(self, depth, Rhc, phc):
        """Depth points in the EE frame inside a box around the pen (only that part of the image is read)."""
        L = max(abs(self.s.back), self.s.nib_x) + 0.06
        z0, z1 = self.g[2] - 0.059, self.g[2] + 0.091
        box = np.array([[x, y, z] for x in (-L, L) for y in (-0.045, 0.045) for z in (z0, z1)])
        uv, zc = self._px(box, Rhc, phc)
        H, W = depth.shape
        if np.any(zc <= 0.01):
            return np.zeros((0, 3))
        u0, v0 = max(int(uv[:, 0].min()) - 4, 0), max(int(uv[:, 1].min()) - 4, 0)
        u1, v1 = min(int(uv[:, 0].max()) + 5, W), min(int(uv[:, 1].max()) + 5, H)
        if u1 - u0 < 4 or v1 - v0 < 4:
            return np.zeros((0, 3))
        d = depth[v0:v1, u0:u1]
        v, u = np.nonzero(d > 0)
        z = d[v, u]
        Xc = np.c_[(u + u0 + 0.5 - self.K[0, 2]) / self.K[0, 0] * z, (v + v0 + 0.5 - self.K[1, 2]) / self.K[1, 1] * z, z]
        X = Xc @ Rhc.T + phc
        return X[(np.abs(X[:, 1]) < 0.045) & (X[:, 2] > z0) & (X[:, 2] < z1) & (np.abs(X[:, 0]) < L)]

    def _axis(self, X):
        s, (o0, a0) = self.s, self.prev or (self.g, self.a_nom)
        s0 = (X - o0) @ a0
        off = np.abs(X[:, 0]) > self.FINGER
        Xg = X[(radial(X, o0, a0) < s.radius + 0.008) & off & (s0 > s.back + 0.004) & (s0 < s.front - 0.004)]
        if len(Xg) < 150:
            return None
        if len(Xg) > 2500:
            Xg = Xg[np.linspace(0, len(Xg) - 1, 2500).astype(int)]
        o, a = o0, a0
        for tol in (0.004, 0.0015):
            o, a = fit_cylinder(Xg, o, a, s.radius)
            Xg = Xg[np.abs(radial(Xg, o, a) - s.radius) < tol]
            if len(Xg) < 120:
                return None
        o, a = fit_cylinder(Xg, o, a, s.radius)
        if a @ self.a_nom < 0:
            a = -a
        Xa = X[(np.abs(radial(X, o, a) - s.radius) < 0.0015) & (np.abs((X - o) @ a) < 0.12) & off]
        return o, a, Xa

    def _end_ok(self, depth, Rhc, phc, o, a, s_end, outward):
        p = o + a * s_end
        if abs(p[0]) <= self.FINGER_EDGE:                 # the edge of the finger band, not the pen's end
            return False
        n = phc - self.g; n = n - (n @ a) * a; n /= np.linalg.norm(n)
        H, W = depth.shape

        def at(s_):
            uv, z = self._px(o + a * s_ + n * self.s.radius, Rhc, phc)
            u, v = int(uv[0, 0]), int(uv[0, 1])
            return (depth[v, u], z[0]) if 15 <= u < W - 15 and 15 <= v < H - 15 else (None, None)
        d, z = at(s_end - outward * 0.003)                # the barrel itself, 3 mm inside the end
        if d is None or not 0 < d or abs(d - z) > 0.006:
            return False
        for k in (0.004, 0.008):                          # nothing in front of the place just beyond the end
            d, z = at(s_end + outward * k)
            if d is None or 0 < d < z - 0.003:
                return False
        return True

    def step(self, depth, T_base_cam, R_wh, p_wh, z_floor):   # R_wh, p_wh: EE pose in the base frame
        """-> ((origin, R) in the EE frame or None, info). z_floor: table / paper height in the base frame."""
        s = self.s
        Rhc, phc = R_wh.T @ T_base_cam[0], R_wh.T @ (T_base_cam[1] - p_wh)
        X = self.cloud(depth, Rhc, phc)
        if len(X):
            X = X[(X @ R_wh.T + p_wh)[:, 2] > z_floor + self.margin]
        info = {"pen_pts": int(len(X))}
        r = self._axis(X) if len(X) >= 150 else None
        if r is None:
            self.prev = None
            return None, info
        ol, a, Xa = r
        self.prev = (ol + a * ((self.g - ol) @ a), a)
        t = (Xa - ol) @ a
        if len(t) < 50:
            return None, info
        sb, sf = np.percentile(t, 0.5), np.percentile(t, 99.5)
        okb, okf = self._end_ok(depth, Rhc, phc, ol, a, sb, -1), self._end_ok(depth, Rhc, phc, ol, a, sf, +1)
        ob, of = ol + a * (sb - s.back), ol + a * (sf - s.front)
        info.update(pen_len_mm=round(float(sf - sb) * 1000, 1), pen_ends=[bool(okb), bool(okf)], pen_axis_deg=round(float(np.degrees(np.arccos(np.clip(a @ self.a_nom, -1, 1)))), 2))
        o = (ob + of) / 2 if okb and okf and abs((sf - sb) - (s.front - s.back)) < 0.003 else ob if okb else of if okf else None
        if o is None:
            return None, info
        z = np.array([0, 0, 1.0]) - a[2] * a; z /= np.linalg.norm(z)
        return (o, np.stack([a, np.cross(z, a), z], 1)), info


    # ---------------- how far the pen is turned about the line between the fingers
    def finger_plane(self):
        """(planned pen direction, direction in which the nib moves when it gets higher), both in the plane the pen can turn in. The planned
        direction may be anything in the config: along x (pen square to the fingers) or e.g. 45 deg down (pen slanted in the fingers)."""
        y = np.array([0, 1.0, 0]); a0 = self.a_nom - (self.a_nom @ y) * y; a0 /= np.linalg.norm(a0)
        return a0, np.cross(y, a0)

    def finger_tilt(self, depth, T_base_cam, R_wh, p_wh, z_floor, reach=0.028, max_deg=30.0):
        """Between two flat fingers the pen can only turn about the finger line (EE y). That angle shows directly in the picture of a camera
        looking along y, so it is read from the pen's outline in the image and needs the depth only to tell pen from background: the 1 %
        depth error of a ZED, which bends the 3-D axis by 2 deg, hardly touches it.
        -> (deg, + = nib higher than planned; info) or (None, info)."""
        s = self.s; Rhc, phc = R_wh.T @ T_base_cam[0], R_wh.T @ (T_base_cam[1] - p_wh)
        X = self.cloud(depth, Rhc, phc)
        if len(X):
            X = X[(X @ R_wh.T + p_wh)[:, 2] > z_floor + 0.004]
            t = (X - self.g) @ self.a_nom; X = X[(np.abs(X[:, 0]) > self.FINGER) & (radial(X, self.g, self.a_nom) < reach) & (t > s.back - 0.012) & (t < s.front + 0.012)]
        info = {"tilt_pts": int(len(X))}
        if len(X) < 300:
            return None, info
        uv, _ = self._px(X, Rhc, phc)
        c = np.median(uv, axis=0)
        for _ in range(4):                                        # main direction of the outline; stray pixels (flying points at the edges) dropped
            d = uv - c; w, V = np.linalg.eigh(d.T @ d / len(d)); v, n = V[:, 1], V[:, 0]; off = d @ n; lim = 1.6 * np.percentile(np.abs(off), 80)
            keep = np.abs(off) < lim; uv = uv[keep]; c = uv.mean(0)
            if len(uv) < 300 or keep.mean() > 0.995:
                break
        a0, up = self.finger_plane()

        def ang(deg):
            a = np.cos(np.radians(deg)) * a0 + np.sin(np.radians(deg)) * up
            q, _ = self._px(np.array([self.g + a * s.back, self.g + a * s.front]), Rhc, phc); e = q[1] - q[0]
            return np.arctan2(e[0] * v[1] - e[1] * v[0], abs(e @ v)) * np.sign(e @ v)
        lo, hi = -max_deg, max_deg; flo, fhi = ang(lo), ang(hi)
        info["tilt_len_px"] = round(float(np.ptp((uv - c) @ v)), 0)
        if flo * fhi > 0 or info["tilt_len_px"] < 60:
            return None, info
        for _ in range(30):
            m = (lo + hi) / 2; fm = ang(m)
            lo, flo, hi = (m, fm, hi) if fm * flo > 0 else (lo, flo, m)
        info["line_px"] = [(c - v * 1).tolist(), (c + v * 1).tolist()]
        return float((lo + hi) / 2), info
