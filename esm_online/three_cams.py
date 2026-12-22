"""Monitoring session for the real set-up with three cameras: wrist D435 + external ZED 2i + external ZED Mini (no ROS here; the
node ros2_node3.py feeds it).  Which camera does what is written in the config (cameras: <name>: roles):

  paper  AprilTags -> paper pose on the known table height     default: zedmini
  ink    dark thin strokes on the visible paper                default: zedmini
  pen    pen in the hand without tape (markerless.py)          default: zed2i
  (none) only recorded / shown                                 default: d435 -- at its real mount it is 5-7 cm from the pen, below its
         ~15 cm minimum range, and its view of the nib is blocked, so it is not used for any measurement

Per frame: paper pose -> nib (kinematics + the planner's tool point) -> ink in a window around the nib and the samples still waiting to
be judged -> per-stroke completion (strokes.py) -> requests to the executor; the ESM rules (core.OnlineMonitor) run on the same frame,
except while the pen is lifted for an inspection or a rewrite."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import cv2
import numpy as np

from .core import EpisodeLog, Frame, OnlineMonitor
from .markerless import MarkerlessPen, PenShape
from . import evidence as EV
from . import percep as PC
from .strokes import PenGate, RepairSupervisor, StrokeMonitor, StrokeParams

ROLES = {"paper", "ink", "pen"}


def _quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [w, x, y, z]


def check_cameras(cams: dict) -> dict:
    """role -> camera names; every role must be there, 'paper' and 'pen' once."""
    out = {r: [] for r in ROLES}
    for n, c in cams.items():
        if c.get("mount") not in ("base", "ee"):
            raise ValueError(f"camera {n}: mount must be 'base' (fixed) or 'ee' (on the hand)")
        for r in c.get("roles") or []:
            if r not in ROLES:
                raise ValueError(f"camera {n}: unknown role {r}")
            out[r].append(n)
    for r in ("paper", "pen"):
        if len(out[r]) != 1:
            raise ValueError(f"role '{r}' needs exactly one camera, got {out[r]}")
    if not out["ink"]:
        raise ValueError("role 'ink' needs at least one camera")
    if cams[out["paper"][0]]["mount"] != "base" or cams[out["pen"][0]]["mount"] != "base":
        raise ValueError("the paper and pen cameras must be fixed (mount: base)")
    return out


class Session:
    def __init__(self, cfg: dict, K: dict, T: dict, episode: dict):
        """K: camera -> 3x3; T: camera -> (R, p) of the OpenCV optical frame in the base frame (mount base) or the EE frame (mount ee);
        episode: the executor's start message {name, path_mm, surface_z}."""
        self.cfg, self.K, self.T = cfg, {n: np.asarray(k, float) for n, k in K.items()}, T
        self.cams = cfg["cameras"]; self.roles = check_cameras(self.cams)
        pc, pen, ct = cfg["paper"], cfg["pen"], cfg["contact"]
        self.sz = float(episode.get("surface_z", pc["surface_z"]))
        tags = {int(i): np.asarray(c, float) for i, c in pc["tags_mm"].items()}
        cp = self.roles["paper"][0]
        K_ = {**self.K, "zed": self.K[cp]}
        self.P = PC.Perception(K_, T[cp], (np.eye(3), np.zeros(3)), tags, (pc["half_x_mm"] / 1000, pc["half_y_mm"] / 1000), self.sz, zed_err=(0, 0), d405_err=(0, 0),
                               force_noise=(0.0, 0.0, 5.0), nib_x=pen["nib_x_m"], contact_sign=float(ct["sign"]), contact_enter=float(ct["enter_N"]), contact_exit=float(ct["exit_N"]))
        self.P.paper_method = "plane"
        for i, n in enumerate(self.roles["ink"]):                  # the first ink camera draws the map, the others only fill places without ink
            PC.INK_MERGE_MM[n] = 0.75 if i == 0 else 5.0
        ic = cfg.get("ink") or {}
        self.excl = float(ic.get("nib_excl_mm", PC.NIB_EXCL_MM))
        self.contrast = float(ic.get("contrast", 0.45))
        self.pen = MarkerlessPen(PenShape(radius=pen["radius_m"], back=pen["back_m"], front=pen["front_m"], nib_x=pen["nib_x_m"],
                                          grasp=tuple(pen.get("grasp_in_ee_m", (0.0, 0.0, 0.0045))), nib_dir=tuple(pen.get("nib_dir_in_ee", (1.0, 0.0, 0.0)))), self.K[self.roles["pen"][0]])
        self.name = episode.get("name") or time.strftime("ep_%Y%m%d_%H%M%S")
        self.mon = StrokeMonitor(episode["path_mm"], StrokeParams.from_dict({"excl_mm": self.excl, **(cfg.get("strokes") or {})}))
        self.sup = RepairSupervisor(self.mon)
        mc = cfg.get("monitor") or {}
        path_m = [np.asarray(s, float) / 1000.0 for s in episode["path_mm"]]
        self.rules = OnlineMonitor(mc["frozen"], self.sz, path_m, c=mc.get("c"), lag=mc.get("lag"), name=self.name, nib_x=pen["nib_x_m"]) if mc.get("frozen") else None
        self.log = EpisodeLog(Path(cfg["log_dir"]) / f"{self.name}.jsonl", {"surface_z": self.sz, "path_mm": episode["path_mm"], "nib_x": pen["nib_x_m"], "config": cfg,
                                                                            "frozen": mc.get("frozen"), "start_wall": time.time()})
        self.phase, self.exec_state, self.point, self.frame0 = None, "", None, None
        self.last_pen, self.nib_ref, self.nib_now = None, [], []       # pen angle in the hand (deg): before writing / last frames
        self.bg = np.zeros((self.P.Hc, self.P.Wc), np.uint8); self.bg_mask = None
        u = np.array([self.P._mm2c(x, y) for x, y in self.mon.P + [self.mon.par.ink_dx_mm, self.mon.par.ink_dy_mm]])
        self.su, self.sv = np.clip(u[:, 0], 0, self.P.Wc - 1), np.clip(u[:, 1], 0, self.P.Hc - 1)
        self.k = 0
        # ---- pen gate: is the pen held as planned? measured while it is carried to the paper, answered before the first stroke
        self.tilt_ref = float(pen.get("tilt_ref_deg", 0.0)); self.gate = PenGate(pen.get("max_tilt_deg", 5.0)); self.last_tilt = (None, {})
        ev = cfg.get("evidence") or {}
        self.rec = EV.Recorder(Path(cfg["log_dir"]) / f"{self.name}_evidence", seconds=float(ev.get("seconds", 4.0)), rate=float(cfg.get("rate_hz", 10.0))) if ev.get("enable", True) else None

    # ---------------- messages from the executor
    def on_phase(self, p):
        self.phase = p

    def on_spec(self, s, t):
        s.setdefault("t", t); s.setdefault("phase", self.phase)
        for term in (s.get("spec") or {}).get("terms") or []:
            if isinstance(term, dict) and term.get("profile") == "path" and term.get("attr") == "pos" and term.get("point") is not None and term.get("path"):
                f = (s.get("frames_world") or {}).get(term.get("frame"))
                if f:
                    self.point, self.frame0 = np.asarray(term["point"], float), (np.asarray(f["R"], float), np.asarray(f["p"], float))
        if self.rules is not None and self.exec_state in ("", "writing"):
            self.rules.add_spec(s)
        self.log.write({"type": "spec", **s})

    def on_exec(self, m, t):
        self.exec_state = m.get("state", "")
        if self.exec_state == "gate":
            self.gate.ask(t)
        else:
            self.sup.on_exec(m, t)
        self.log.write({"type": "exec", "t_rx": t, **m})

    def on_human(self, m, t):
        self.sup.on_human(m.get("action")); self.log.write({"type": "human", "t_rx": t, **m})

    # ---------------- ink
    def _ink_window(self, name, rgb, depth, T_wc, paper, nib_xy, tol, win):
        """percep.ink_obs on one canvas window (as R48/R50's ink window): dark and valid masks of the window."""
        P = self.P; u0, v0, u1, v1 = win; w, h = u1 - u0, v1 - v0
        none = np.zeros((h, w), bool), np.zeros((h, w), bool)
        Rcp, tcp = P._plane_cam(*T_wc, paper)
        H = self.K[name] @ np.c_[Rcp[:, 0], Rcp[:, 1], tcp] @ P.A @ np.array([[1, 0, u0], [0, 1, v0], [0, 0, 1.0]])
        c = H @ np.array([[0, w, 0, w], [0, 0, h, h], [1, 1, 1, 1.0]])
        if np.any(c[2] <= 0):
            return none
        x, y = c[0] / c[2], c[1] / c[2]; Hi, Wi = depth.shape
        x0, y0 = max(int(x.min()) - 8, 0), max(int(y.min()) - 8, 0); x1, y1 = min(int(x.max()) + 9, Wi), min(int(y.max()) + 9, Hi)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return none
        Hc = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ H
        gray = cv2.cvtColor(rgb[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY).astype(np.float32); dep = depth[y0:y1, x0:x1]
        n_c = Rcp[:, 2]; den = P.rays(name, depth.shape)[y0:y1, x0:x1] @ n_c
        zplane = float(n_c @ tcp) / np.where(np.abs(den) < 1e-9, 1e-9, den)
        vis = ((dep > 0) & (dep > zplane - tol)).astype(np.uint8)               # hidden = something clearly nearer than the paper; real stereo depth is off by ~1 %, so "on the plane" is not required
        rect = cv2.warpPerspective(gray, Hc, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)
        valid = cv2.warpPerspective(vis, Hc, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=0)
        valid = cv2.erode(valid, np.ones((9, 9), np.uint8)) > 0
        close = cv2.morphologyEx(rect, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        dark = ((close - rect) > self.contrast * np.maximum(close, 1.0)) & valid & ~P.tag_mask[v0:v1, u0:u1]
        if nib_xy is not None:
            u, v = P._mm2c(nib_xy[0] * 1000, nib_xy[1] * 1000)
            ex = np.zeros((h, w), np.uint8); cv2.circle(ex, (u - u0, v - v0), int(self.excl / PC.CANVAS_MM), 1, -1)
            dark &= ex == 0; valid &= ex == 0
        return dark, valid

    def _window(self, nib_xy, lifted):
        """Canvas window: around the nib and every sample still to be judged; everything written so far while the pen is lifted."""
        P, m = self.P, self.mon
        if nib_xy is None or lifted:
            q = m.P; pad = 20.0
        else:
            pend = m.P[m.pending_mask()]
            near = pend[np.linalg.norm(pend - nib_xy * 1000, axis=1) < 60.0] if len(pend) else pend
            q = np.concatenate([near, (nib_xy * 1000)[None] + [[-9.0, -9.0], [9.0, 9.0]]]); pad = 5.0
        lo, hi = q.min(0) - pad, q.max(0) + pad
        u0, v0 = P._mm2c(lo[0], hi[1]); u1, v1 = P._mm2c(hi[0], lo[1])
        u0, v0, u1, v1 = max(u0, 0), max(v0, 0), min(u1, P.Wc), min(v1, P.Hc)
        return (u0, v0, u1, v1) if u1 - u0 > 20 and v1 - v0 > 20 else None

    # ---------------- pen gate
    def _pen_gate(self, t, depth, R_ee, p_ee):
        """-> message for the executor or None. "stop" as soon as the pen is clearly askew; "go" only when the executor asks (state "gate")."""
        if self.phase not in ("lift", "tilt"):
            return None
        deg, info = self.pen.finger_tilt(depth, self.T[self.roles["pen"][0]], R_ee, p_ee, self.sz); self.last_tilt = (deg, info)
        r = self.gate.step(t, None if deg is None else deg - self.tilt_ref)
        if r is None:
            return None
        if r[0] == "stop":
            self.sup.state = "over"
        return self.sup._say(r[0], t, **r[1])

    # ---------------- evidence
    def _project(self, cam, X, T_wc):
        Xc = (np.atleast_2d(X) - T_wc[1]) @ T_wc[0]
        return Xc[:, :2] / Xc[:, 2:3] * np.diag(self.K[cam])[:2] + self.K[cam][:2, 2]

    def _evidence(self, t, action, images, R_ee, p_ee, paper, nib_xy):
        """Pictures for a pause / stop. Returns the folder (put into the message), or None."""
        a, cause = action["action"], action.get("cause")
        if self.rec is None or a not in ("pause", "stop", "need_human", "resume"):
            return None
        rgbs = {n: images[n][0] for n in images}
        info = {k: v for k, v in action.items() if k not in ("id", "t", "cause", "action")}
        if cause == "pen_tilted":
            cam = self.roles["pen"][0]; T_wc = self.T[cam]; g, s_ = self.pen.g, self.pen.s; deg = action["tilt_deg"] + self.tilt_ref
            a0, up = self.pen.finger_plane(); ax = lambda d: math.cos(math.radians(d)) * a0 + math.sin(math.radians(d)) * up
            ends = lambda d: self._project(cam, np.array([g + ax(d) * s_.back, g + ax(d) * s_.nib_x]) @ R_ee.T + p_ee, T_wc)
            want, got = ends(self.tilt_ref), ends(deg)
            self.rec.open(t, cause, rgbs, cam, info)

            def draw(im, f):
                for q, c in ((want, EV.GREEN), (got, EV.RED)):
                    cv2.line(im, f(q[0]), f(q[1]), c, 3, cv2.LINE_AA); cv2.circle(im, f(q[1]), 8, c, 2, cv2.LINE_AA)
            head = [f"笔抓歪了：偏 {abs(action['tilt_deg']):.1f}°（允许 {self.gate.limit:g}°），笔尖比计划{'高' if action['tilt_deg'] > 0 else '低'} {abs(math.sin(math.radians(action['tilt_deg']))) * s_.nib_x * 1000:.0f} mm",
                    f"t = {t:.1f} s，阶段 {self.phase}，还没落笔就停下    绿：应有的方向   红：实际方向"]
            self.rec.add_image("alarm.jpg", EV.side_by_side(rgbs[cam], EV.crop_box(np.vstack([want, got]), rgbs[cam].shape, 60), draw, head))
            return str(self.rec.dir)
        if paper is None or not action.get("segments") and a != "resume":
            return None
        cam = self.roles["ink"][0]; m = self.mon; T_wc = self.T[cam] if self.cams[cam]["mount"] == "base" else (R_ee @ self.T[cam][0], R_ee @ self.T[cam][1] + p_ee)
        Rp, pp = self.P.paper_R(paper[2]), np.array([paper[0], paper[1], self.sz])
        uv = self._project(cam, np.c_[(m.P + [m.par.ink_dx_mm, m.par.ink_dy_mm]) / 1000, np.zeros(len(m.P))] @ Rp.T + pp, T_wc)
        if a == "pause":
            self.rec.open(t, cause, rgbs, cam, info)
        elif self.rec.dir is None:
            return None
        if a == "resume":
            self.rec.doc["cleared"] = True; self.rec.save(); self.rec.dir = None
            return None
        miss = m.missing_mask() | m.pending_mask()

        def draw(im, f):
            for i in range(len(m.strokes)):
                for j in range(m.start[i], m.start[i + 1] - 1):
                    c = EV.RED if miss[j] or miss[j + 1] else EV.GREEN if m.inked[j] and m.inked[j + 1] else EV.BLUE
                    cv2.line(im, f(uv[j]), f(uv[j + 1]), c, 4 if c == EV.RED else 2, cv2.LINE_AA)
            if a == "pause" and nib_xy is not None:
                q = self._project(cam, np.array([[nib_xy[0], nib_xy[1], 0.0]]) @ Rp.T + pp, T_wc)[0]; cv2.circle(im, f(q), 14, EV.YELLOW, 2, cv2.LINE_AA)
        i = action["stroke"]
        head = [f"第 {i + 1} 笔缺 {action['missing']:.0%}（{action['missing_mm']:g} mm）：{EV.CAUSE.get(cause, cause)}",
                f"t = {t:.1f} s，{'报警时刻' if a == 'pause' else '抬笔后复看，确认'}    红：该有墨但没有   绿：有墨   蓝：还没写到" + ("   黄圈：笔尖" if a == "pause" else "")]
        self.rec.add_image("alarm.jpg" if a == "pause" else "second_look.jpg", EV.side_by_side(rgbs[cam], EV.crop_box(uv, rgbs[cam].shape, 40), draw, head), **({} if a == "pause" else {"confirmed": info, "final_cause": cause}))
        return str(self.rec.dir)

    # ---------------- one frame
    def step(self, t, images: dict, R_ee, p_ee, F, width, tcp_off=(0.0, 0.0, 0.0)):
        """images: camera -> (rgb uint8, depth float32 m aligned to it). -> {"alarms", "action", "status"}"""
        tm = {}; t0 = time.perf_counter(); P, mon = self.P, self.mon
        cp, cq = self.roles["paper"][0], self.roles["pen"][0]
        p_tcp = p_ee + R_ee @ np.asarray(tcp_off, float)
        paper, pinfo = P.paper_pose(images[cp][0]); used = paper or P.last_paper
        tm["paper"] = time.perf_counter() - t0; t1 = time.perf_counter()
        lifted = self.exec_state in ("held", "waiting_human")
        pen, qinfo = (None, {})
        if self.phase in ("grasp", "lift", "tilt", "write", "retreat"):
            pen, qinfo = self.pen.step(images[cq][1], self.T[cq], R_ee, p_ee, self.sz)
        else:
            self.pen.reset()
        self.last_pen = pen
        tm["pen"] = time.perf_counter() - t1; t1 = time.perf_counter()
        gate = self._pen_gate(t, images[cq][1], R_ee, p_ee)
        # pen turned in the hand since it was picked up: from its angle in the picture, not from the 3-D position (which a 1 % depth error moves by 5-7 mm)
        if self.phase == "write" and not lifted and self.k % 3 == 0:
            deg, _ = self.pen.finger_tilt(images[cq][1], self.T[cq], R_ee, p_ee, self.sz)
            if deg is not None:
                self.nib_now = (self.nib_now + [deg])[-5:]; self.last_tilt = (deg, {})
        elif self.phase == "tilt" and self.last_tilt[0] is not None:
            self.nib_ref = (self.nib_ref + [self.last_tilt[0]])[-20:]
        pen_shift = abs(math.sin(math.radians(float(np.median(self.nib_now) - np.median(self.nib_ref))))) * self.cfg["pen"]["nib_x_m"] * 1000 if len(self.nib_now) >= 3 and len(self.nib_ref) >= 3 else None
        if self.rec is not None:
            self.rec.add(t, {n: im[0] for n, im in images.items()})
        contact, fz = P.contact_step(float(F[2]), self.phase)
        if lifted:
            contact = 0.0; P.contact = False
        nib0 = nib_xy = None; h = None
        if self.point is not None:
            nw = p_tcp + R_ee @ self.point; R0, p0 = self.frame0
            nib0 = R0.T @ (nw - p0) * 1000; h = float(nib0[2])                       # planned paper frame, mm
            if used is not None:
                x, y, yaw = used
                nib_xy = (P.paper_R(yaw).T @ (nw - np.array([x, y, self.sz])))[:2]
        marks, visible, shift = np.zeros((0, 2)), None, None
        if used is not None and self.phase in ("lift", "tilt", "write", "retreat"):
            win = self._window(nib_xy if self.phase == "write" else None, lifted or self.phase != "write")
            obs = []
            if win is not None:
                u0, v0, u1, v1 = win; seen = np.zeros((P.Hc, P.Wc), bool)
                for n in self.roles["ink"]:
                    T_wc = self.T[n] if self.cams[n]["mount"] == "base" else (R_ee @ self.T[n][0], R_ee @ self.T[n][1] + p_ee)
                    ex = nib_xy if (nib_xy is not None and self.phase == "write" and not lifted) else None
                    d, v = self._ink_window(n, *images[n], T_wc, used, ex, float(self.cams[n].get("occlusion_m", 0.012)), win)
                    D = np.zeros((P.Hc, P.Wc), bool); D[v0:v1, u0:u1] = d; V = np.zeros_like(D); V[v0:v1, u0:u1] = v
                    if self.bg_mask is not None:
                        D &= ~self.bg_mask
                    obs.append((n, D, V)); seen |= V
                if self.phase in ("lift", "tilt"):                                # before writing: whatever is dark already is not our ink
                    for _, D, _ in obs:
                        self.bg[D] = np.minimum(self.bg[D] + 1, 255)
                else:
                    if self.bg_mask is None:
                        self.bg_mask = cv2.dilate((self.bg >= 2).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    marks, _ = P.ink_step(obs, t=t)
                    visible = seen[self.sv, self.su]
            if self.frame0 is not None:
                R0, p0 = self.frame0
                shift = math.hypot(used[0] - p0[0], used[1] - p0[1]) * 1000
        tm["ink"] = time.perf_counter() - t1; t1 = time.perf_counter()
        action = None
        if self.phase in ("write", "retreat") and nib0 is not None:
            mon.update(t, nib0[:2], h, contact, marks * 1000, np.zeros(len(mon.P), bool) if visible is None else visible, shift, pen_shift)
            action = self.sup.step(t)
        action = gate or action
        if action:
            folder = self._evidence(t, action, images, R_ee, p_ee, used, nib_xy)
            if folder:
                action["evidence"] = folder
        diag = {"n_tags": pinfo.get("n_tags", 0), "paper_rms_mm": pinfo.get("rms_mm"), **qinfo, "fz": fz, "exec": self.exec_state, "paper_shift_mm": shift, "pen_shift_mm": pen_shift, "pen_tilt_deg": None if self.last_tilt[0] is None else round(self.last_tilt[0] - self.tilt_ref, 2),
                "nib_mm": None if nib0 is None else np.round(nib0, 2).tolist(), "strokes": [[s["passed"], s["missing"], s["unseen"]] for s in mon.stroke_state()]}
        fr = Frame(t=t, phase=self.phase or "", tcp_p=p_tcp.tolist(), tcp_q=_quat(R_ee), hand_p=p_ee.tolist(), hand_R=R_ee.ravel().tolist(), width=width, F=[float(x) for x in F[:3]],
                   paper=used if paper is not None else None, pen=None if pen is None else [pen[0].tolist(), pen[1].ravel().tolist()], marks=np.round(marks, 5).tolist(), contact=contact, diag=diag)
        alarms = []
        if self.rules is not None and self.exec_state in ("", "writing"):
            alarms = [{**e, "episode": self.name} for e in self.rules.step(fr)]
        tm["rules"] = time.perf_counter() - t1
        diag["ms"] = {k: round(v * 1000, 1) for k, v in tm.items()}; diag["ms_total"] = round((time.perf_counter() - t0) * 1000, 1)
        self.log.write({**fr.to_json(), **({} if visible is None else {"visible": "".join("1" if v else "0" for v in visible)})})
        if action:
            self.log.write({"type": "action", **action})
        self.k += 1
        return {"alarms": alarms, "action": action, "status": {"t": t, "phase": self.phase, "paper_ok": paper is not None, "pen_ok": pen is not None, "n_marks": int(len(marks)), "contact": contact, **diag}}

    def close(self):
        if self.rules is not None:
            self.log.write({"type": "summary", "events": self.rules.events, "first": self.rules.first})
        self.log.write({"type": "strokes", **self.sup.summary()})
        self.log.close()
