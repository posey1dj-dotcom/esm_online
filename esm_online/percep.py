"""Perception for the writing monitor (online package copy of R44 percep.py; geometry, colours and the contact sign are
constructor options here, defaults = R44).

Original R44 notes:
Perception for the writing monitor (R44). Uses only the two camera images, robot kinematics (hand pose) and the
end-effector force; never the simulator's object state.

  paper pose  : AprilTags (tag36h11, ids 0-3, 16 mm, paper corners) in the ZED image -> PnP over all detected corners ->
                paper pose in the world -> table-plane pose (x, y, yaw).
  pen in hand : two tape bands (green at pen x = -0.03 m, magenta at +0.03 m) in the D405 colour image + D405 depth ->
                band axis points in the hand frame -> pen axis and centre. Roll about the pen axis is unobservable and fixed by
                convention (pen z = hand z made orthogonal to the axis).
  ink         : ZED and D405 images rectified onto the paper canvas (0.25 mm/px) with the estimated paper pose (D405 pose from
                kinematics + hand-eye); a pixel is dark if a 3.25 mm closing raises it by > 45 % (thin dark strokes, not shadows); only on
                visible paper (depth within tolerance of the estimated plane), outside the tags (8 mm margin), the outer 5 mm of the
                paper and a 7 mm disc around the estimated nib; only in the write and retreat phases.
                A canvas pixel becomes ink after 2 frames with a dark observation; new marks = pixels confirmed this frame.
  contact     : end-effector force along world z with a Franka-like noise (white 0.3 N + slow drift 0.3 N, 5 s), against the
                held-pen baseline measured in the 'tilt' phase (pen in the air); enter below baseline - 0.6 N, leave above - 0.35 N.
Extrinsics: the ZED pose in the world (0.1 deg, 1 mm) and the D405 pose in the hand (0.2 deg, 0.5 mm) carry a fixed calibration
error per setup (seeded), i.e. a careful calibration. With 0.2 deg / 2 mm on the ZED the two cameras' ink maps were ~3.5 mm apart."""
from __future__ import annotations

import math

import cv2
import numpy as np

PEN_R = 0.0083
BAND_X = {"green": -0.030, "magenta": 0.030}
HSV = {"green": ((45, 120, 50), (85, 255, 255)), "magenta": ((140, 120, 50), (170, 255, 255))}
NIB_X = 0.065
CANVAS_MM = 0.25
PAPER_MEDIAN = 5                                            # temporal median over the last 5 accepted paper estimates (0.5 s)
INK_MERGE_MM = {"d405": 0.75, "zed": 5.0}                  # D405 is the primary ink sensor; the ZED only fills places with no ink within 5 mm (cross-camera offset)
EDGE_MM = 5.0                                               # ignore the outer 5 mm of the paper
NIB_EXCL_MM = 7.0                                           # around the estimated nib: the sim nib is a 4 mm black sphere and deflects up to ~5 mm in contact
TCP_IN_HAND = np.array([0.0, 0.0, 0.1034])


def rodrigues(w):
    R, _ = cv2.Rodrigues(np.asarray(w, float).reshape(3, 1))
    return R


def perturb(R, p, rot_deg, trans_mm, rng):
    """Fixed calibration error: small rotation (deg) about a random axis and a random translation (mm)."""
    ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
    dv = rng.normal(size=3); dv /= np.linalg.norm(dv)
    return rodrigues(ax * math.radians(rot_deg)) @ R, p + dv * trans_mm / 1000.0


def fit_cylinder(X, o, a, r, iters=20):
    """Levenberg-Marquardt fit of an infinite cylinder of known radius r to points X (n x 3). 4 parameters: axis direction
    a0 + al*u + be*v and axis point o0 + s*u + t*v (u, v orthonormal, perpendicular to the initial direction a0).
    Returns axis point o and unit direction a."""
    a0 = a / np.linalg.norm(a)
    u = np.cross(a0, [0.0, 0.0, 1.0]) if abs(a0[2]) < 0.9 else np.cross(a0, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u); v = np.cross(a0, u)

    def unpack(p):
        aa = a0 + p[0] * u + p[1] * v
        return o + p[2] * u + p[3] * v, aa / np.linalg.norm(aa)

    def res(p):
        o_, a_ = unpack(p)
        d = X - o_
        return np.linalg.norm(d - np.outer(d @ a_, a_), axis=1) - r
    p = np.zeros(4); f = res(p); cost = f @ f; lam = 1e-3
    for _ in range(iters):
        J = np.empty((len(f), 4))
        for j in range(4):
            dp = np.zeros(4); dp[j] = 1e-6
            J[:, j] = (res(p + dp) - f) / 1e-6
        A, g = J.T @ J, J.T @ f
        while True:
            step = np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), -g)
            f2 = res(p + step); c2 = f2 @ f2
            if c2 < cost:
                p, f, cost, lam = p + step, f2, c2, lam * 0.3
                break
            lam *= 10
            if lam > 1e6:
                return unpack(p)
        if np.linalg.norm(step) < 1e-8:
            break
    return unpack(p)


class Perception:
    def __init__(self, K, T_world_zed, T_hand_d405, tag_layout_mm, paper_half_xy_m, surface_z, seed=0, force_seed=0,
                 zed_err=(0.1, 1.0), d405_err=(0.2, 0.5), force_noise=(0.3, 0.3, 5.0),
                 pen_radius=PEN_R, hsv=None, nib_x=NIB_X, band_x=None, contact_sign=-1.0, contact_enter=0.6, contact_exit=0.35,
                 tag_dict=cv2.aruco.DICT_APRILTAG_36h11):
        """Real robot: zed_err=(0, 0), d405_err=(0, 0), force_noise=(0, 0, 5) (the data already carry their own errors);
        contact_sign = +1 if pressing the pen on the paper INCREASES the logged force z (check with a press test), -1 as in the sim."""
        self.pen_r, self.hsv, self.nib_x = pen_radius, (hsv or HSV), nib_x
        self.band_x = band_x or BAND_X                                         # band centres along the pen axis from the pen origin (m)
        self.csign, self.c_in, self.c_out = contact_sign, contact_enter, contact_exit
        """K: {'zed': K, 'd405': K}; T_*: (R, p) of the OpenCV camera frame (x right, y down, z forward), true values;
        the calibration error is applied here. paper_half_xy_m = (half x, half y) of the paper frame (m)."""
        rng = np.random.default_rng(10_000 + seed)
        self.K = K
        self.T_wz = perturb(*T_world_zed, *zed_err, rng)
        self.T_hd = perturb(*T_hand_d405, *d405_err, rng)
        self.tags = {i: np.c_[np.asarray(c, float) / 1000.0, np.zeros(4)] for i, c in tag_layout_mm.items()}
        self.hx, self.hy = paper_half_xy_m
        self.surface_z = surface_z
        d = cv2.aruco.getPredefinedDictionary(tag_dict)
        p = cv2.aruco.DetectorParameters(); p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.det = cv2.aruco.ArucoDetector(d, p)
        self.Wc, self.Hc = int(round(2 * self.hx * 1000 / CANVAS_MM)), int(round(2 * self.hy * 1000 / CANVAS_MM))
        self.A = np.array([[CANVAS_MM / 1000, 0, -self.hx], [0, -CANVAS_MM / 1000, self.hy], [0, 0, 1.0]])   # canvas px -> paper m
        tagm = np.zeros((self.Hc, self.Wc), np.uint8)
        for c in tag_layout_mm.values():
            c = np.asarray(c, float)
            u0, v0 = self._mm2c(c.min(0)[0] - 8, c.max(0)[1] + 8); u1, v1 = self._mm2c(c.max(0)[0] + 8, c.min(0)[1] - 8)
            tagm[max(v0, 0):v1, max(u0, 0):u1] = 1
        e = int(round(EDGE_MM / CANVAS_MM))
        tagm[:e, :] = 1; tagm[-e:, :] = 1; tagm[:, :e] = 1; tagm[:, -e:] = 1     # paper border: the table shows through when the estimate is off
        self.tag_mask = tagm.astype(bool)
        self.votes = np.zeros((self.Hc, self.Wc), np.uint8)
        self.ink = np.zeros((self.Hc, self.Wc), bool)
        self.ink_t = np.full((self.Hc, self.Wc), np.nan, np.float32)        # confirmation time per canvas pixel
        self.fn = force_noise; self.frng = np.random.default_rng(force_seed); self.fbias = 0.0
        self.base, self.base_buf, self.contact = None, [], False
        self.last_paper, self.paper_hist = None, []
        self._rays = {}

    # ---------------- helpers
    def _mm2c(self, x_mm, y_mm):
        return int(round((x_mm + self.hx * 1000) / CANVAS_MM)), int(round((self.hy * 1000 - y_mm) / CANVAS_MM))

    def canvas_to_paper(self, uv):
        uv = np.asarray(uv, float)
        return np.c_[uv[:, 0] * CANVAS_MM / 1000 - self.hx + CANVAS_MM / 2000, self.hy - uv[:, 1] * CANVAS_MM / 1000 - CANVAS_MM / 2000]

    def rays(self, name, shape):
        if name not in self._rays:
            K = self.K[name]; h, w = shape
            u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
            self._rays[name] = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).astype(np.float32)
        return self._rays[name]

    @staticmethod
    def paper_R(yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]) @ np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])

    # ---------------- paper
    def paper_pose(self, rgb_zed):
        if getattr(self, "paper_method", "plane") == "plane":
            return self.paper_pose_plane(rgb_zed)
        gray = cv2.cvtColor(rgb_zed, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        if ids is None:
            return None, {"n_tags": 0}
        obj, img = [], []
        for c, i in zip(corners, ids.ravel()):
            if int(i) in self.tags:
                obj.append(self.tags[int(i)]); img.append(c.reshape(4, 2))
        if not obj:
            return None, {"n_tags": 0}
        obj, img = np.concatenate(obj).astype(np.float64), np.concatenate(img).astype(np.float64)
        ok, rv, tv = cv2.solvePnP(obj, img, self.K["zed"], None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None, {"n_tags": len(obj) // 4}
        rv, tv = cv2.solvePnPRefineLM(obj, img, self.K["zed"], None, rv, tv)
        proj, _ = cv2.projectPoints(obj, rv, tv, self.K["zed"], None)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, 1))))
        Rcp = rodrigues(rv); Rwc, pwc = self.T_wz
        Rwp, pwp = Rwc @ Rcp, Rwc @ tv.ravel() + pwc
        a = Rwp[:, 0]
        yaw = math.atan2(a[0], -a[1])
        info = {"n_tags": len(obj) // 4, "reproj_px": err, "z": float(pwp[2]), "tilt_deg": math.degrees(math.acos(min(1.0, abs(Rwp[2, 2]))))}
        if len(obj) // 4 < 2 or err > 2.0:                                  # one tag (IPPE ambiguity) or a bad fit: keep the last estimate
            return None, info
        self.paper_hist.append((float(pwp[0]), float(pwp[1]), yaw)); self.paper_hist = self.paper_hist[-PAPER_MEDIAN:]
        h = np.array(self.paper_hist)
        est = (float(np.median(h[:, 0])), float(np.median(h[:, 1])), float(np.median(h[:, 2])))
        self.last_paper = est
        return est, info

    def paper_pose_plane(self, rgb_zed):
        """Planar fit (default here; in R44 it gave paper p95 ~1.4 mm vs 3.7-10.7 mm for PnP on the same frames): the paper lies on the table, whose height is known, so every
        detected tag corner is intersected with the plane z = surface_z and the paper's (x, y, yaw) is a 2-D rigid fit of all
        corners. One tag is enough; outliers are rejected by the fit residual."""
        gray = cv2.cvtColor(rgb_zed, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self.det.detectMarkers(gray)
        if ids is None:
            return None, {"n_tags": 0}
        q, uv = [], []
        for c, i in zip(corners, ids.ravel()):
            if int(i) in self.tags:
                q.append(self.tags[int(i)][:, :2]); uv.append(c.reshape(4, 2))
        if not q:
            return None, {"n_tags": 0}
        q, uv = np.concatenate(q), np.concatenate(uv)
        K = self.K["zed"]; Rwc, pwc = self.T_wz
        rays = np.c_[(uv[:, 0] - K[0, 2]) / K[0, 0], (uv[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(uv))] @ Rwc.T
        s = (self.surface_z - pwc[2]) / rays[:, 2]
        w = pwc[:2] + rays[:, :2] * s[:, None]                                 # corners on the table plane, world xy
        qq = np.c_[q[:, 1], -q[:, 0]]                                         # paper frame -> base axes at yaw 0 (PAPER_R0)
        wc, qc = w - w.mean(0), qq - qq.mean(0)
        yaw = math.atan2(float(np.sum(qc[:, 0] * wc[:, 1] - qc[:, 1] * wc[:, 0])), float(np.sum(qc * wc)))
        Rz2 = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
        c = w.mean(0) - Rz2 @ qq.mean(0)
        rms = float(np.sqrt(np.mean(np.sum((w - (c + qq @ Rz2.T)) ** 2, 1)))) * 1000
        info = {"n_tags": len(q) // 4, "rms_mm": rms}
        if rms > 1.5:
            return None, info
        self.paper_hist.append((float(c[0]), float(c[1]), yaw)); self.paper_hist = self.paper_hist[-PAPER_MEDIAN:]
        h = np.array(self.paper_hist)
        est = (float(np.median(h[:, 0])), float(np.median(h[:, 1])), float(np.median(h[:, 2])))
        self.last_paper = est
        return est, info

    # ---------------- pen in hand
    def pen_in_hand(self, rgb_d, depth_d):
        hsv = cv2.cvtColor(rgb_d, cv2.COLOR_RGB2HSV)
        rays = self.rays("d405", depth_d.shape)
        Rhc, phc = self.T_hd
        pts, cloud, info = {}, {}, {}
        for name, (lo, hi) in self.hsv.items():
            m = cv2.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
            m = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
            m &= depth_d > 0
            info[f"px_{name}"] = int(m.sum())
            if m.sum() < 40:
                return None, info
            X = (rays[m] * depth_d[m][:, None]) @ Rhc.T + phc                 # band surface points, hand frame
            if len(X) > 1500:
                X = X[np.linspace(0, len(X) - 1, 1500).astype(int)]
            cloud[name] = X
            c = X.mean(0)
            v = c - phc
            pts[name] = c + v / np.linalg.norm(v) * (2 / math.pi) * self.pen_r     # visible half-cylinder -> axis (initial guess)
        o, a = fit_cylinder(np.concatenate(list(cloud.values())), (pts["magenta"] + pts["green"]) / 2, pts["magenta"] - pts["green"], self.pen_r)
        cg, cm = (float((cloud[n].mean(0) - o) @ a) for n in ("green", "magenta"))
        o = o + a * ((cg + cm) / 2 - (self.band_x["green"] + self.band_x["magenta"]) / 2)   # pen origin along the fitted axis
        L = abs(cm - cg)
        z = np.array([0, 0, 1.0]) - a[2] * a; z /= np.linalg.norm(z)
        R = np.stack([a, np.cross(z, a), z], 1)
        info["band_dist_mm"] = float(L * 1000)
        return (o, R), info

    # ---------------- ink
    def _plane_cam(self, R_wc, p_wc, paper):
        x, y, yaw = paper
        Rp, pp = self.paper_R(yaw), np.array([x, y, self.surface_z])
        Rcp, tcp = R_wc.T @ Rp, R_wc.T @ (pp - p_wc)
        return Rcp, tcp

    def ink_obs(self, name, rgb, depth, T_wc, paper, nib_paper_xy, tol):
        """Dark and valid masks on the canvas from one camera."""
        R_wc, p_wc = T_wc
        Rcp, tcp = self._plane_cam(R_wc, p_wc, paper)
        H = self.K[name] @ np.c_[Rcp[:, 0], Rcp[:, 1], tcp] @ self.A
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        n_c = Rcp[:, 2]; d0 = float(n_c @ tcp)
        den = self.rays(name, depth.shape) @ n_c
        zplane = d0 / np.where(np.abs(den) < 1e-9, 1e-9, den)
        vis = ((depth > 0) & (np.abs(depth - zplane) < tol)).astype(np.uint8)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        rect = cv2.warpPerspective(gray, H, (self.Wc, self.Hc), flags=flags, borderValue=0)
        valid = cv2.warpPerspective(vis, H, (self.Wc, self.Hc), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0) > 0
        valid = cv2.erode(valid.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))              # 3.25 mm: closes thin strokes, not shadows
        close = cv2.morphologyEx(rect, cv2.MORPH_CLOSE, k)
        dark = ((close - rect) > 0.45 * np.maximum(close, 1.0)) & valid & ~self.tag_mask
        if nib_paper_xy is not None:
            u, v = self._mm2c(nib_paper_xy[0] * 1000, nib_paper_xy[1] * 1000)
            excl = np.zeros_like(valid, np.uint8); cv2.circle(excl, (u, v), int(NIB_EXCL_MM / CANVAS_MM), 1, -1)
            dark &= excl == 0; valid &= excl == 0
        return dark, valid

    def ink_step(self, obs, t=None):
        """obs: list of (camera, dark, valid) this frame. Returns new marks (paper frame, m).
        A candidate counts only if it is farther than INK_MERGE_MM[camera] from ink confirmed in earlier frames; a canvas pixel
        becomes ink after 2 frames with a counted dark observation (from either camera)."""
        cand = np.zeros_like(self.ink); valid = np.zeros_like(self.ink)
        ink8 = self.ink.astype(np.uint8)
        for cam, d, v in obs:
            r = int(round(INK_MERGE_MM[cam] / CANVAS_MM))
            near = (cv2.dilate(ink8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0) if self.ink.any() else np.zeros_like(self.ink)
            cand |= d & ~near; valid |= v
        self.votes[cand] = np.minimum(self.votes[cand] + 1, 255)
        new = (self.votes >= 2) & ~self.ink & cand
        if new.any():                                                       # drop isolated specks (< 0.25 mm^2)
            n, lab, st, _ = cv2.connectedComponentsWithStats(new.astype(np.uint8), connectivity=8)
            small = np.nonzero(st[1:, cv2.CC_STAT_AREA] < 4)[0] + 1
            if len(small):
                new &= ~np.isin(lab, small)
        self.ink |= new
        if t is not None:
            self.ink_t[new] = t
        vv, uu = np.nonzero(new)
        return self.canvas_to_paper(np.c_[uu, vv]) if len(uu) else np.zeros((0, 2)), int(valid.sum())

    # ---------------- contact from force
    def contact_step(self, Fz_true, phase, dt=0.1):
        w, b, tau = self.fn
        a = math.exp(-dt / tau)
        self.fbias = a * self.fbias + self.frng.normal(0, b * math.sqrt(1 - a * a))
        fz = Fz_true + self.frng.normal(0, w) + self.fbias
        if phase == "tilt":
            self.base_buf.append(fz); self.base = float(np.median(self.base_buf))
        if self.base is None or phase not in ("write", "retreat"):
            self.contact = False
            return 0.0, fz
        d = self.csign * (fz - self.base)                                    # > 0 when pressing
        if not self.contact and d > self.c_in:
            self.contact = True
        elif self.contact and d < self.c_out:
            self.contact = False
        return float(self.contact), fz
