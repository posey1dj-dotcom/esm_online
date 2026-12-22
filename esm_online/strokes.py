"""Per-stroke completion monitor and repair supervisor (no ROS, no camera code here).

Question answered on every frame: the nib has already passed this piece of the planned stroke and the camera can see it -- is
there ink on it?  This replaces "for how long has no new ink been seen", which one false mark resets and which needs a threshold
longer than the time left before the character fails.

  PathTracker        which planned samples the nib has passed (planned paper frame, from robot kinematics only)
  StrokeMonitor      per 1 mm sample: passed / seen since / inked -> missing length and fraction of every stroke
  RepairSupervisor   what to ask the executor for: pause -> look again with the pen lifted -> resume | repair | need_human

Limits on one stroke (fraction of that stroke's length, user's decision 2026-12-22):
  < warn (10 %)   ignored
  >= warn         pause (lift the pen, hold), look again, write the missing piece once more
  >= fail (30 %)  the stroke counts as failed; same handling, and it is recorded as failed until it has been repaired

Messages (JSON in std_msgs/String):
  /esm/action  monitor -> executor
    {"id", "action": "pause" | "resume" | "repair" | "need_human" | "stop" | "go" | "abort" | "alive", "stroke" (0-based), "missing" (fraction of the
     stroke), "missing_mm", "segments": [[stroke, s0_mm, s1_mm], ...], "cause": "no_ink" | "no_contact" | "misplaced" | "paper_moved" |
     "pen_moved" | "not_visible",
     "stroke_failed": bool, "ask_vlm": bool, "text"}
  /esm/exec    executor -> monitor
    {"state": "writing" | "held" | "repairing" | "finished" | "aborted", "id", "final": bool, "segments"}
Nothing here calls a language model: "ask_vlm": true only marks the cases that would go to one; the arm holds and waits for a person."""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np


@dataclass
class StrokeParams:
    warn: float = 0.10            # missing fraction of one stroke that triggers a pause
    fail: float = 0.30            # missing fraction of one stroke that counts as a failed stroke
    min_gap_mm: float = 3.0       # a missing piece shorter than this is never acted on
    step_mm: float = 1.0          # sampling of the planned strokes
    pass_tol_mm: float = 6.0      # nib within this of the planned stroke = on the stroke
    lookahead_mm: float = 10.0    # how far ahead of the last passed sample the nib may jump between two frames
    near_mm: float = 3.0          # nib lower than this above the paper (or in contact) = writing height
    lateral_mm: float = 3.5       # ink within this across the stroke counts (the benchmark's coverage tolerance)
    along_mm: float = 1.5         # and within this along the stroke
    excl_mm: float = 7.0          # paper this close to the nib is not judged (hidden by the nib)
    min_views: int = 3            # frames in which a sample must have been seen without ink before it is called missing
    blind_s: float = 1.5          # only without visibility information: call a sample missing this long after the nib passed it
    inspect_s: float = 0.8        # look at least this long after the pen has been lifted
    inspect_max_s: float = 3.0    # and at most this long, even if some samples are still hidden
    pad_mm: float = 1.5           # rewrite this much more on both sides of a missing piece
    stop_only: bool = False       # true: confirmed missing ink ends the run ("stop") instead of being rewritten
    max_repairs: int = 3          # repairs per episode; after that a person is asked
    paper_moved_mm: float = 3.0   # measured paper this far from the planned pose = "paper moved"
    unseen_max: float = 0.10      # after the second look: more than this part of a stroke still never seen = say so, do not call it written
    pen_moved_mm: float = 6.0     # nib this far from where it was in the hand before writing (pen camera) = "pen moved"
    ink_dx_mm: float = 0.0        # constant offset of the measured ink from the planned strokes (paper frame), from normal episodes:
    ink_dy_mm: float = 0.0        #   tools/calibrate_strokes.py; subtracted from every mark
    offpath_mm: float = 5.0       # fresh ink farther than this from everything the nib has passed = written in the wrong place
    misplaced_mm: float = 15.0    # (looked for up to this far beside a missing piece)

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        bad = set(d or {}) - known
        if bad:
            raise ValueError(f"unknown stroke parameters: {sorted(bad)}")
        return cls(**(d or {}))


def resample(stroke_mm, step):
    """Polyline -> samples every ~step mm, their arc length and unit tangents."""
    s = np.asarray(stroke_mm, float).reshape(-1, 2)
    seg = np.linalg.norm(np.diff(s, axis=0), axis=1)
    keep = np.r_[True, seg > 1e-9]
    s = s[keep]; a = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
    n = max(2, int(round(a[-1] / step)) + 1)
    u = np.linspace(0.0, a[-1], n)
    P = np.c_[np.interp(u, a, s[:, 0]), np.interp(u, a, s[:, 1])]
    T = np.gradient(P, axis=0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9)
    return P, u, T


def cut(stroke_mm, s0, s1):
    """The piece [s0, s1] (arc length, mm) of a polyline."""
    s = np.asarray(stroke_mm, float).reshape(-1, 2)
    a = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]
    s0, s1 = max(0.0, float(s0)), min(float(a[-1]), float(s1))
    u = np.r_[s0, a[(a > s0 + 1e-6) & (a < s1 - 1e-6)], s1]
    return np.c_[np.interp(u, a, s[:, 0]), np.interp(u, a, s[:, 1])]


class PathTracker:
    """Which samples the nib has passed, in writing order. Position only: planned strokes against the nib from kinematics."""

    def __init__(self, tracks, par: StrokeParams):
        """tracks: list of (key, P) with P the samples of one piece in writing order (paper frame, mm)."""
        self.par, self.tracks = par, [(k, np.asarray(P, float)) for k, P in tracks]
        self.i, self.j, self.lifted = 0, -1, True

    def update(self, nib_xy, near: bool, high: bool):
        """-> list of (key, first new index, last new index) passed in this frame."""
        if high:
            self.lifted = True
        if not near or self.i >= len(self.tracks):
            return []
        look = max(1, int(round(self.par.lookahead_mm / self.par.step_mm)))
        if self.j >= 0 and not (self.lifted and self._starts_later(nib_xy, look)):
            return self._advance(nib_xy, look)
        if self.j < 0 and not self._on_start(self.i, nib_xy, look) and not self._starts_later(nib_xy, look):
            return []
        return self._advance(nib_xy, look)

    def _on_start(self, i, nib_xy, look):
        P = self.tracks[i][1][:look + 1]
        return float(np.linalg.norm(P - nib_xy, axis=1).min()) <= self.par.pass_tol_mm

    def _starts_later(self, nib_xy, look):
        """After a pen lift: does the nib stand at the beginning of a later piece (and no longer on this one)?"""
        P = self.tracks[self.i][1]
        if self.j >= 0:
            here = float(np.linalg.norm(P[self.j:self.j + look + 1] - nib_xy, axis=1).min())
        else:
            here = float(np.linalg.norm(P[:look + 1] - nib_xy, axis=1).min())
        done = self.j >= len(P) - 1 - int(round(3.0 / self.par.step_mm))
        for i in range(self.i + 1, len(self.tracks)):
            d = float(np.linalg.norm(self.tracks[i][1][:look + 1] - nib_xy, axis=1).min())
            if d <= self.par.pass_tol_mm and (done or d < here):
                self.i, self.j = i, -1
                return True
        return False

    def _advance(self, nib_xy, look):
        key, P = self.tracks[self.i]
        a = max(self.j, 0); b = min(len(P), a + look + 1)
        d = np.linalg.norm(P[a:b] - nib_xy, axis=1)
        k = int(d.argmin())
        if d[k] > self.par.pass_tol_mm or a + k <= self.j:
            return []
        first, self.j, self.lifted = self.j + 1, a + k, False
        return [(key, first, self.j)]


class StrokeMonitor:
    def __init__(self, strokes_mm, par: StrokeParams | None = None):
        self.par = par or StrokeParams()
        self.strokes = [np.asarray(s, float).reshape(-1, 2) for s in strokes_mm]
        rs = [resample(s, self.par.step_mm) for s in self.strokes]
        self.P = np.concatenate([r[0] for r in rs]); self.S = np.concatenate([r[1] for r in rs]); self.T = np.concatenate([r[2] for r in rs])
        self.N = np.c_[-self.T[:, 1], self.T[:, 0]]
        self.K = np.concatenate([np.full(len(r[0]), i) for i, r in enumerate(rs)])
        self.start = np.r_[0, np.cumsum([len(r[0]) for r in rs])]
        self.length = np.array([r[1][-1] for r in rs])
        n = len(self.P)
        self.t_pass = np.full(n, np.nan); self.touch = np.zeros(n, bool); self.views = np.zeros(n, int)
        self.inked = np.zeros(n, bool); self.accepted = np.zeros(n, bool)       # accepted: looked at and let go (person, or too short)
        self.tracker = PathTracker([(i, rs[i][0]) for i in range(len(rs))], self.par)
        self._main = self.tracker
        self.marks = np.zeros((0, 2)); self.mark_t = np.zeros(0); self.t = 0.0; self.paper_shift = self.pen_shift = None

    # ---------------- inputs
    def update(self, t, nib_xy_mm, nib_h_mm, contact, marks_mm=(), visible=None, ink_shift_mm=None, pen_shift_mm=None):
        """t [s]; nib_xy_mm, nib_h_mm: nib in the PLANNED paper frame from kinematics (None while the pen is not held);
        contact: nib-paper contact; marks_mm: ink newly confirmed in this frame, in the MEASURED paper frame;
        visible: bool per sample (self.P) = this piece of paper was seen in this frame; None = no such information;
        ink_shift_mm: displacement of the measured paper from the planned one (mm), None if unknown;
        pen_shift_mm: how far the nib has moved in the hand since writing began (mm, pen camera), None if unknown.
        The last two never cause a pause by themselves; they decide what is done about missing ink."""
        par = self.par
        self.t = float(t)
        if ink_shift_mm is not None:
            self.paper_shift = float(ink_shift_mm)
        if pen_shift_mm is not None:
            self.pen_shift = float(pen_shift_mm)
        m = np.asarray(marks_mm, float).reshape(-1, 2) - [par.ink_dx_mm, par.ink_dy_mm]
        if len(m):
            self.marks = np.concatenate([self.marks, m])[-20000:]
            self.mark_t = np.concatenate([self.mark_t, np.full(len(m), float(t))])[-20000:]
            self._ink(m)
        far = np.ones(len(self.P), bool)
        if nib_xy_mm is not None:
            xy = np.asarray(nib_xy_mm, float)
            near = bool(contact) or nib_h_mm < par.near_mm
            for key, a, b in self.tracker.update(xy, near, high=nib_h_mm > 2 * par.near_mm and not contact):
                g = self._global(key, a, b)
                self.t_pass[g] = t; self.touch[g] = bool(contact); self.views[g] = 0; self.accepted[g] = False
            far = np.linalg.norm(self.P - xy, axis=1) > par.excl_mm if nib_h_mm < 2 * par.near_mm or contact else far
        passed = np.isfinite(self.t_pass)
        if visible is None:
            self.views[passed & far & (t - self.t_pass >= par.blind_s)] = par.min_views
        else:
            self.views[passed & far & np.asarray(visible, bool) & (t > self.t_pass)] += 1

    def _global(self, key, a, b):
        if isinstance(key, tuple):                       # a repair piece: (stroke, offset of its first sample)
            i, off = key
            return np.arange(self.start[i] + off + a, self.start[i] + off + b + 1)
        return np.arange(self.start[key] + a, self.start[key] + b + 1)

    def _ink(self, m):
        todo = np.flatnonzero(~self.inked)
        if not len(todo):
            return
        if len(m) > 3000:
            m = m[np.linspace(0, len(m) - 1, 3000).astype(int)]
        d = m[None] - self.P[todo][:, None]
        al = np.abs(np.einsum("ijk,ik->ij", d, self.T[todo])); la = np.abs(np.einsum("ijk,ik->ij", d, self.N[todo]))
        self.inked[todo[((al <= self.par.along_mm) & (la <= self.par.lateral_mm)).any(1)]] = True

    # ---------------- state
    def missing_mask(self):
        return np.isfinite(self.t_pass) & (self.views >= self.par.min_views) & ~self.inked & ~self.accepted

    def pending_mask(self):
        """Passed, no ink yet, not seen often enough to judge."""
        return np.isfinite(self.t_pass) & (self.views < self.par.min_views) & ~self.inked & ~self.accepted

    def runs(self, mask, min_mm=0.0):
        """Contiguous pieces of a sample mask: [stroke, s0, s1] in mm."""
        out = []
        for i in range(len(self.strokes)):
            a, b = self.start[i], self.start[i + 1]
            idx = np.flatnonzero(mask[a:b])
            if not len(idx):
                continue
            for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                s0, s1 = self.S[a + g[0]], self.S[a + g[-1]]
                h = self.par.step_mm / 2
                s0, s1 = max(0.0, s0 - h), min(self.length[i], s1 + h)
                if s1 - s0 >= min_mm:
                    out.append([i, float(s0), float(s1)])
        return out

    def stroke_state(self):
        miss, pend, ps = self.missing_mask(), self.pending_mask(), np.isfinite(self.t_pass)
        out = []
        for i in range(len(self.strokes)):
            k = self.K == i
            out.append({"stroke": i, "length_mm": round(float(self.length[i]), 1), "passed": round(float(ps[k].mean()), 3), "inked": round(float((self.inked & ps)[k].mean()), 3),
                        "missing": round(float(miss[k].mean()), 3), "unseen": round(float(pend[k].mean()), 3)})
        return out

    def worst(self):
        """(stroke, missing fraction, pieces) of the stroke that needs attention now, or None. Pieces shorter than min_gap_mm do not count."""
        runs = self.runs(self.missing_mask(), self.par.min_gap_mm)
        best = None
        for i in sorted({r[0] for r in runs}):
            rs = [r for r in runs if r[0] == i]
            fr = sum(r[2] - r[1] for r in rs) / self.length[i]
            if fr >= self.par.warn and (best is None or fr > best[1]):
                best = (i, float(fr), rs)
        return best

    def cause(self, runs):
        """Why there is no ink on these pieces: pen moved in the hand, nib not on the paper, ink somewhere else, or a pen that does not write."""
        k = np.zeros(len(self.P), bool)
        for i, s0, s1 in runs:
            k |= (self.K == i) & (self.S >= s0) & (self.S <= s1)
        if not k.any():
            return "no_ink"
        if (self.pen_shift or 0.0) >= self.par.pen_moved_mm:
            return "pen_moved"
        if float(self.touch[k].mean()) < 0.5:
            return "no_contact"
        fresh = self._cells(self.marks[self.mark_t > float(np.nanmin(self.t_pass[k])) + 0.5])     # ink that appeared since the nib passed the missing piece
        if len(fresh) >= self.par.min_gap_mm:
            if (self.paper_shift or 0.0) >= self.par.paper_moved_mm:
                return "paper_moved"
            passed = self.P[np.isfinite(self.t_pass)]
            d = np.linalg.norm(fresh[:, None] - passed[None], axis=2).min(1)
            off = (d > self.par.offpath_mm) & (d <= self.par.misplaced_mm)       # ink where the nib was not supposed to be (farther away: shadows, dirt)
            if off.sum() >= self.par.min_gap_mm + 1 and off.mean() >= 0.2:
                return "misplaced"
        return "no_ink"

    @staticmethod
    def _cells(m):
        """Ink as 1 mm cells, so that counts mean millimetres of stroke and not image resolution."""
        return np.unique(np.floor(np.asarray(m, float)), axis=0) + 0.5 if len(m) else np.zeros((0, 2))

    # ---------------- repair
    def padded(self, runs):
        """Pieces to rewrite: padded, clipped to what the nib has already passed, merged."""
        out = []
        for i, s0, s1 in runs:
            k = (self.K == i) & np.isfinite(self.t_pass)
            hi = float(self.S[k].max()) if k.any() else self.length[i]
            a, b = max(0.0, s0 - self.par.pad_mm), min(hi, s1 + self.par.pad_mm)
            if out and out[-1][0] == i and a <= out[-1][2] + 1.0:
                out[-1][2] = max(out[-1][2], b)
            else:
                out.append([i, a, b])
        return [[int(i), round(a, 2), round(b, 2)] for i, a, b in out if b - a >= 1.0]

    def start_repair(self, segments):
        tr = []
        for i, s0, s1 in segments:
            a, b = self.start[int(i)], self.start[int(i) + 1]
            idx = np.flatnonzero((self.S[a:b] >= s0 - 1e-6) & (self.S[a:b] <= s1 + 1e-6))
            if len(idx):
                tr.append(((int(i), int(idx[0])), self.P[a + idx[0]:a + idx[-1] + 1]))
                g = a + idx
                self.views[g] = 0; self.accepted[g] = False
        self.tracker = PathTracker(tr, self.par)

    def end_repair(self):
        self.tracker = self._main; self.tracker.lifted = True

    def accept_missing(self):
        """Let go of what is missing now (a person said go on, or it is too short to matter)."""
        self.accepted |= self.missing_mask()


class PenGate:
    """Is the pen held as planned? Fed with the pen's angle in the hand (deg, 0 = as planned, + = nib higher) while it is carried to the
    paper. Says "stop" as soon as the pen is clearly askew; answers "go" / "stop" when the executor asks before the first stroke (state
    "gate"); says "need_human" if the angle cannot be measured."""

    def __init__(self, limit_deg=5.0, need=5, window_s=1.5, patience_s=3.0):
        self.limit, self.need, self.window_s, self.patience = float(limit_deg), int(need), float(window_s), float(patience_s)
        self.v, self.done, self.t_ask = [], False, None

    def ask(self, t):
        self.t_ask, self.done = t, False

    def step(self, t, deg):
        """-> (action, extra fields) or None"""
        if deg is not None:
            self.v = (self.v + [(t, float(deg))])[-50:]
        v = [d for a, d in self.v if t - a <= self.window_s][-7:]
        if self.done:
            return None
        if len(v) >= self.need:
            last, med = v[-self.need:], round(float(np.median(v)), 1); info = {"tilt_deg": med, "limit_deg": self.limit}
            if min(abs(x) for x in last) > self.limit and len({x > 0 for x in last}) == 1:
                self.done, self.t_ask = True, None
                return "stop", {"cause": "pen_tilted", "ask_vlm": False, **info, "text": "the pen is not held as planned; writing was not started"}
            if self.t_ask is not None:
                self.t_ask = None
                if abs(med) > self.limit:
                    self.done = True
                    return "stop", {"cause": "pen_tilted", "ask_vlm": False, **info, "text": "the pen is not held as planned; writing was not started"}
                return "go", info
        if self.t_ask is not None and t - self.t_ask > self.patience:
            self.t_ask = None
            return "need_human", {"cause": "not_visible", "ask_vlm": False, "text": "the pen camera cannot see the pen well enough to tell whether it is straight"}
        return None


class RepairSupervisor:
    """Turns the stroke state into requests for the executor and follows its answers. At most one request is open at a time."""

    def __init__(self, mon: StrokeMonitor):
        self.mon, self.par = mon, mon.par
        self.state, self.id, self.t_held, self.n_repairs, self.final = "watch", 0, None, 0, False
        self.repaired, self.t_sent = [], None
        self.log = []                                    # every request, for the episode record
        self.failed = {}                                 # stroke -> worst missing fraction >= fail seen so far

    def on_exec(self, msg, t):
        st = msg.get("state")
        if st == "held":
            self.final = bool(msg.get("final"))
            self.state = "inspect" if self.state != "human" else "human"
            self.t_held = t
            if self.repaired_running:
                self.mon.end_repair()
        elif st == "repairing":
            self.mon.start_repair(msg.get("segments") or []); self.repaired = [list(s) for s in msg.get("segments") or []]
            self.state, self.repaired_running = "repairing", True
        elif st == "writing":
            self.state, self.repaired, self.repaired_running = "watch", [], False
        elif st in ("finished", "aborted"):
            self.state = "over"

    repaired_running = False

    def _say(self, action, t, **kw):
        self.id += 1
        msg = {"id": self.id, "action": action, "t": round(float(t), 3), **kw}
        self.log.append(msg); self.t_sent = t
        return msg

    def _describe(self, w):
        i, fr, runs = w
        if fr >= self.par.fail:
            self.failed[i] = max(fr, self.failed.get(i, 0.0))
        return {"stroke": int(i), "missing": round(float(fr), 3), "missing_mm": round(float(sum(r[2] - r[1] for r in runs)), 1), "segments": [[int(r[0]), round(r[1], 1), round(r[2], 1)] for r in runs],
                "stroke_failed": bool(fr >= self.par.fail)}

    def step(self, t):
        """Call once per frame after StrokeMonitor.update. -> a message for /esm/action, or None."""
        mon, par = self.mon, self.par
        if self.state == "watch":
            w = mon.worst()
            if w is None:
                return None
            self.state = "pausing"
            return self._say("pause", t, cause=mon.cause(w[2]), ask_vlm=False, **self._describe(w))
        if self.state == "pausing" and t - self.t_sent > 2.0:     # no answer from the executor: ask again
            w = mon.worst()
            if w is None:
                self.state = "watch"; return None
            return self._say("pause", t, cause=mon.cause(w[2]), ask_vlm=False, repeated=True, **self._describe(w))
        if self.state != "inspect" or t - self.t_held < par.inspect_s:
            return None
        if mon.pending_mask().any() and t - self.t_held < par.inspect_max_s:
            return None
        runs = mon.runs(mon.missing_mask(), par.min_gap_mm)
        unseen = round(sum(r[2] - r[1] for r in mon.runs(mon.pending_mask())), 1)
        blind = [(i, float((mon.pending_mask() & (mon.K == i)).sum()) * par.step_mm / mon.length[i]) for i in range(len(mon.strokes))]
        i, fr = max(blind, key=lambda x: x[1])
        if not runs and fr >= par.unseen_max:            # nothing is known to be missing, but the camera cannot see the stroke: never report that as written
            self.state = "human"
            return self._say("need_human", t, cause="not_visible", ask_vlm=False, stroke=int(i), unseen=round(fr, 3), unseen_mm=unseen, segments=[],
                             text="the ink camera cannot see this stroke even with the pen lifted: check the camera, its calibration and occlusion_m")
        if not runs:                                     # the ink is there (it was only hidden or late), or the repair worked
            mon.accept_missing()
            self.state = "answered"
            return self._say("resume", t, unseen_mm=unseen, text="ink found on every piece that was checked")
        cause = mon.cause(runs)
        w = max(((i, sum(r[2] - r[1] for r in runs if r[0] == i) / mon.length[i], [r for r in runs if r[0] == i]) for i in {r[0] for r in runs}), key=lambda x: x[1])
        info = {**self._describe(w), "segments": mon.padded(runs), "cause": cause, "unseen_mm": unseen}
        if par.stop_only:
            self.state = "over"
            return self._say("stop", t, ask_vlm=False, text="missing ink confirmed with the pen lifted", **info)
        again = [r for r in runs if any(r[0] == q[0] and min(r[2], q[2]) - max(r[1], q[1]) > 0.5 * (r[2] - r[1]) for q in self.repaired)]
        if cause in ("misplaced", "paper_moved", "pen_moved"):        # ink cannot be taken back: rewriting on top does not help
            self.state = "human"
            return self._say("need_human", t, ask_vlm=True, text={"pen_moved": "the pen has moved in the gripper: grasp it again", "paper_moved": "the paper has moved: measure it again or use a new sheet"}.get(cause, "ink is beside the planned stroke; a rewrite cannot fix it"), **info)
        if again or self.n_repairs >= par.max_repairs:
            self.state = "human"
            return self._say("need_human", t, ask_vlm=cause != "no_ink", text="still no ink after rewriting: change the pen, then send resume or repair" if cause == "no_ink"
                             else "the nib still does not reach the paper after a new approach", **info)
        self.n_repairs += 1
        self.state = "answered"
        return self._say("repair", t, ask_vlm=False, **info)

    def on_human(self, action):
        """A person answered (resume / repair / abort) while the arm was holding."""
        if action == "resume":
            self.mon.accept_missing()
        if action == "repair":
            self.repaired = []
        self.state = "answered"

    def summary(self):
        return {"strokes": self.mon.stroke_state(), "n_repairs": self.n_repairs, "failed_seen": {str(k): round(v, 3) for k, v in self.failed.items()}, "requests": self.log}
