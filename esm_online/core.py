"""Online writing monitor core (ROS-independent).

Same rules, observation semantics and event logic as the offline evaluation (results/.../R44_perception_write_sim/eval_percep.py),
fed one frame at a time:
  - robot side (from the robot): TCP pose, gripper width, end-effector force, phase label, motion specs;
  - perception side (percep.py): paper pose (held while no estimate passes the checks), pen pose in the hand / EE frame,
    new ink marks on the paper, nib-paper contact (from force);
  - vision observations are evaluated at image time k - lag (time-aligned); rules that use an ink signal run `lag` frames late;
  - per rule: confirm after N_CONFIRM samples above tau, latch, release after N_RELEASE samples below RELEASE_FRAC*tau
    (identical to esm.events.rule_events, but incremental).
A frame log (JSON lines) is written for every episode; calibrate_from_logs() turns logs of normal episodes into a frozen
threshold file with the R39 procedure (tau = max(c*M, floor), status rules, main result = normal | capability_bound)."""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .esm import monitor as M
from .esm.events import N_CONFIRM, N_RELEASE, RELEASE_FRAC
from .esm.obs import PAPER_R0, Episode, Rz, quat_R

VISION = ("pen", "nib", "paper")
MIN_VALID, MAIN = 20, ("normal", "capability_bound")


@dataclass
class Frame:
    t: float                                   # s since episode start
    phase: str                                 # approach / grasp / lift / tilt / write / retreat
    tcp_p: list                                # TCP position (base frame, m) -- the frame the planner's specs use
    tcp_q: list                                # TCP orientation, quaternion w x y z
    hand_p: list                               # pose of the frame the D405 extrinsic and the pen estimate are expressed in
    hand_R: list                               # 3x3 row-major (9 numbers)
    width: float                               # gripper opening (m), sum of both fingers
    F: list                                    # end-effector external force (base frame, N), 3 numbers
    paper: list | None = None                  # (x, y, yaw) estimate, or None
    pen: list | None = None                    # [origin(3), R(9)] in the hand frame, or None
    marks: list = field(default_factory=list)  # new ink marks this frame, paper frame (m), [[x, y], ...]
    contact: float = 0.0                       # nib-paper contact estimate 0/1
    diag: dict = field(default_factory=dict)

    def to_json(self):
        return {"type": "frame", **{k: getattr(self, k) for k in self.__dataclass_fields__}}


class LiveEpisode(Episode):
    """Episode interface over growing buffers (does not call Episode.__init__)."""

    def __init__(self, name, surface_z, path_m, nib_x=0.065, lag=1):
        self.name, self.lag, self.nib_x = name, lag, nib_x
        self.rows, self.specs, self.t, self.phase, self.phase_start_k = [], [], [], [], {}
        self.paper_surface_z = surface_z
        self.path = [np.asarray(s, float) for s in path_m]
        self._paper, self._pen, self._marks, self._contact, self._hand = [], [], [], [], []
        self.ink_t = self.ink_xy = self.ink_on = np.zeros(0)

    def add_spec(self, spec):
        self.specs.append(spec); self.specs.sort(key=lambda s: s["t"])

    def append(self, f: Frame):
        k = len(self.t)
        self.rows.append({"t": f.t, "phase": f.phase, "arms": {"arm": {"tcp": list(f.tcp_p) + list(f.tcp_q), "fingers": [f.width / 2, f.width / 2], "F": list(f.F)}},
                          "objects": {}, "obj_contacts": {}})
        self.t.append(float(f.t)); self.phase.append(f.phase); self.phase_start_k.setdefault(f.phase, k)
        self._paper.append(f.paper if f.paper is not None else (self._paper[-1] if self._paper else None))
        self._pen.append(None if f.pen is None else (np.asarray(f.pen[0], float), np.asarray(f.pen[1], float).reshape(3, 3)))
        self._marks.append(np.asarray(f.marks, float).reshape(-1, 2))
        self._contact.append(float(f.contact))
        self._hand.append((np.asarray(f.hand_R, float).reshape(3, 3), np.asarray(f.hand_p, float)))
        return k

    def pose(self, name, k):
        if name == "paper":
            p = self._paper[k]
            return None if p is None else (np.array([p[0], p[1], self.paper_surface_z]), Rz(math.degrees(p[2])) @ PAPER_R0)
        if name in ("pen", "nib"):
            if self._pen[k] is None:
                return None
            Rh, ph = self._hand[k]; o, Rp = self._pen[k]
            Rw, pw = Rh @ Rp, Rh @ o + ph
            return (pw, Rw) if name == "pen" else (pw + Rw[:, 0] * self.nib_x, Rw)
        return super().pose(name, k)

    def scalar(self, name, k):
        if name == "nib_paper_contact":
            return self._contact[k]
        return super().scalar(name, k)

    def new_marks(self, k):
        m = self._marks[k]
        return m, np.ones(len(m), bool)


def _vision_obs(o):
    return o[0] in ("pose", "rel_pose", "pos_in") and any(isinstance(x, str) and x in VISION for x in o[1:3])


_INSTALLED = False


def install_lag():
    """Vision observations at image time k - ep.lag (for LiveEpisode). Idempotent."""
    global _INSTALLED
    if _INSTALLED:
        return
    orig = M.obs_value

    def obs_value(ep, o, k):
        lag = getattr(ep, "lag", 0)
        if lag and isinstance(ep, LiveEpisode) and _vision_obs(o):
            return None if k < lag else orig(ep, o, k - lag)
        return orig(ep, o, k)
    M.obs_value = obs_value
    _INSTALLED = True


def uses_ink(r):
    sigs = [r.obs[1]] if r.obs[0] in ("scalar", "set") else []
    if r.metric in ("missing_duration", "missing_fraction"):
        sigs.append(r.ref[1])
    sigs += [g[0] for g in (r.gate or [])]
    return any(isinstance(s, str) and s.startswith("ink.") for s in sigs)


def status(r, Mx, nv, tau):                     # R39 eval_run.status
    binary = r.metric == "abs" and r.obs[0] == "scalar" and r.floor == 0.5
    if nv == 0:
        return "uncalibratable"
    if r.ref[0] == "nominal":
        return "insufficient_nominal"
    if nv < MIN_VALID:
        return "insufficient_valid_frames"
    if binary and Mx >= 1.0:
        return "unusable_binary_range_covered"
    if tau == r.floor:
        return "capability_bound"
    return "normal"


def load_rule_specs(path):
    """Rule specs from an R39-style frozen file (calibration fields dropped) or a plain {"rules": [...]}."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    specs = [{k: v for k, v in r.items() if k != "calibration"} for r in d["rules"]]
    errs, rules = M.validate({"rules": specs})
    if errs:
        raise ValueError(f"rule validation failed: {errs}")
    return specs, rules


class _RuleFSM:
    __slots__ = ("pend", "below", "cur")

    def __init__(self):
        self.pend = self.below = 0
        self.cur = None

    def step(self, tk, k, a, r, tau):
        """Returns a raised event dict or None (esm.events.rule_events, one sample at a time)."""
        if not a:
            self.cur = None; self.pend = self.below = 0
            return None
        if r is None:
            self.pend = self.below = 0
            return None
        if self.cur is None:
            if r > tau:
                self.pend += 1
                if self.pend >= N_CONFIRM:
                    self.cur = {"t_raise": tk, "k_raise": k, "r_raise": r, "peak": r}
                    self.pend = 0
                    return dict(self.cur)
            else:
                self.pend = 0
        else:
            self.cur["peak"] = max(self.cur["peak"], r)
            if r < RELEASE_FRAC * tau:
                self.below += 1
                if self.below >= N_RELEASE:
                    self.cur, self.below = None, 0
            else:
                self.below = 0
        return None


class OnlineMonitor:
    def __init__(self, frozen_path, surface_z, path_m, c=None, lag=None, name="live", nib_x=0.065):
        """frozen_path: output of calibrate_from_logs (rules + calibration + c + lag)."""
        install_lag()
        d = json.loads(Path(frozen_path).read_text(encoding="utf-8"))
        self.c = float(c if c is not None else d["c"]); self.lag = int(lag if lag is not None else d["lag"])
        _, rules = load_rule_specs(frozen_path)
        cal = d["calibration"]
        self.rules = [r for r in rules if cal[r.id]["main"]]
        self.tau = {r.id: max(self.c * cal[r.id]["M"], cal[r.id]["floor"]) for r in self.rules}
        self.ep = LiveEpisode(name, surface_z, path_m, nib_x=nib_x, lag=self.lag)
        self.runs = {r.id: M.RuleRun(r, self.ep, None) for r in self.rules}
        self.ink = {r.id for r in self.rules if uses_ink(r)}
        self.fsm = {r.id: _RuleFSM() for r in self.rules}
        self.events, self.first = [], None
        self.step_ms = []

    def add_spec(self, spec):
        self.ep.add_spec(spec)

    def step(self, f: Frame):
        t0 = time.perf_counter()
        k = self.ep.append(f); tk = self.ep.t[k]; out = []
        for rid, run in self.runs.items():
            if rid in self.ink:
                a, r = (False, None) if k < self.lag else run.step(k - self.lag)
            else:
                a, r = run.step(k)
            ev = self.fsm[rid].step(tk, k, a, r, self.tau[rid])
            if ev:
                ev.update(rule=rid, tau=self.tau[rid]); out.append(ev); self.events.append(ev)
                if self.first is None or ev["t_raise"] < self.first["t_raise"]:
                    self.first = ev
        self.step_ms.append((time.perf_counter() - t0) * 1000)
        return out


# ───────────── logs
def code_version(path=None):
    """Git commit of the repository this code runs from (short hash, "+dirty" if there are uncommitted changes), so every log says
    which code produced it. ESM_CODE_VERSION overrides it (e.g. when the code was copied without .git); None if neither is available."""
    import os
    import subprocess
    if os.environ.get("ESM_CODE_VERSION"):
        return os.environ["ESM_CODE_VERSION"]
    d = str(Path(path or __file__).resolve().parent)
    try:
        h = subprocess.run(["git", "-C", d, "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, timeout=5)
        if h.returncode != 0:
            return None
        dirty = subprocess.run(["git", "-C", d, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=5)
        return h.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return None


class EpisodeLog:
    def __init__(self, path, meta):
        self.path = Path(path); self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "w", encoding="utf-8")
        self.write({"type": "meta", "code_version": code_version(), **meta})

    def write(self, obj):
        self.f.write(json.dumps(obj, ensure_ascii=False, default=float) + "\n"); self.f.flush()

    def close(self):
        self.f.close()


def read_log(path):
    meta, specs, frames = None, [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        d = json.loads(line)
        if d["type"] == "meta":
            meta = d
        elif d["type"] == "spec":
            specs.append({k: v for k, v in d.items() if k != "type"})
        elif d["type"] == "frame":
            frames.append(Frame(**{k: v for k, v in d.items() if k != "type"}))
    return meta, specs, frames


def episode_from_log(path, lag):
    meta, specs, frames = read_log(path)
    ep = LiveEpisode(Path(path).stem, meta["surface_z"], [np.asarray(s, float) / 1000.0 for s in meta["path_mm"]], nib_x=meta.get("nib_x", 0.065), lag=lag)
    for s in specs:
        ep.add_spec(s)
    for f in frames:
        ep.append(f)
    return ep


def calibrate_from_logs(rules_path, normal_logs, out_path, c=1.25, lag=1):
    """R39 calibration on logged normal episodes (>= 4 recommended; each rule needs >= 20 valid frames in every one)."""
    install_lag()
    specs, rules = load_rule_specs(rules_path)
    eps = [episode_from_log(p, lag) for p in normal_logs]
    ink = {r.id for r in rules if uses_ink(r)}
    stats = {}
    for r in rules:
        Mx, valid = 0.0, []
        for ep in eps:
            run = M.RuleRun(r, ep, None); res = []
            for k in range(len(ep.t)):
                if r.id in ink:
                    v = None if k < lag else run.step(k - lag)[1]
                else:
                    v = run.step(k)[1]
                res.append(v)
            v = [x for x in res if x is not None]
            valid.append(len(v)); Mx = max([Mx] + v)
        nv = min(valid); st = status(r, Mx, nv, max(1.25 * Mx, r.floor))
        stats[r.id] = {"M": Mx, "floor": r.floor, "min_valid": nv, "status": st, "main": st in MAIN}
    doc = {"rules": specs, "calibration": stats, "c": c, "lag": lag, "normal_logs": [str(p) for p in normal_logs],
           "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    Path(out_path).write_text(json.dumps(doc, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return stats
