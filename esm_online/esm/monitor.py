"""Rule compilation (restricted JSON -> deterministic evaluators), validation, residuals, calibration, replay.

Only the interface contract (interface.md) is supported. Anything else is a validation error (no silent reinterpretation).
"""
from __future__ import annotations

import math
import re
import time

import numpy as np

from .events import merge, rule_events
from .obs import PHASES, Episode, geodesic_deg

POSE_SIGNALS = {"tcp.pose": "tcp", "pen.pose": "pen", "nib.pose": "nib", "paper.pose": "paper"}
SCALAR_SIGNALS = {"gripper.width", "ee_force", "nib_paper_contact", "ink.new_mark_count", "ink.new_marks_off_paper", "phase_time"}
SET_SIGNALS = {"ink.new_marks"}
ENT = {"tcp", "pen", "nib", "paper"}
FRAMES = {"world", "tcp", "paper", "spec:write.surface:paper"}
METRICS = {"abs", "l2", "rotation_angle", "distance_to_path", "missing_duration", "missing_fraction", "directed_shortfall"}
EXP_TYPES = {"constant", "spec_ref", "captured_ref", "nominal_ref", "path", "effect"}
EXP_KEYS = {"type", "binding", "value", "range", "window_s", "direction", "min_change", "min_change_source"}   # every key the runtime reads from 'expected'
DIRECTED_KEYS = {"direction", "min_change", "min_change_source"}       # R12 (Q3): only with metric directed_shortfall
# units of registered scalar signals (used only by directed_shortfall: d_min must be in the signal's unit)
SCALAR_UNITS = {"gripper.width": "m", "ee_force": "N", "nib_paper_contact": "0/1", "ink.new_mark_count": "count",
                "ink.new_marks_off_paper": "count", "phase_time": "s"}
OPS = {">": np.greater, ">=": np.greater_equal, "<": np.less, "<=": np.less_equal, "==": np.equal}
BINARY_SIGNALS = {"nib_paper_contact"}                                   # registered 0/1 signals (transfer protocol D2)
FLOOR = {"binary": 0.5, "m_pose": 0.0005, "m_ink": 0.0003, "deg": 0.3, "s": 0.1, "N": 1.0, "m_grip": 0.0001, "count": 1.0}


# ───────────── parsing of signal / binding expressions
def parse_signal(s: str):
    s = (s or "").strip().replace(" ", "")
    if s in POSE_SIGNALS:
        return ("pose", POSE_SIGNALS[s])
    if s in SCALAR_SIGNALS:
        return ("scalar", s)
    if s in SET_SIGNALS:
        return ("set", s)
    m = re.fullmatch(r"rel_pose\((\w+),(\w+)\)", s)
    if m and m.group(1) in ENT and m.group(2) in ENT:
        return ("rel_pose", m.group(1), m.group(2))
    m = re.fullmatch(r"pos_in\((\w+),([\w:.]+)\)", s)
    if m and m.group(1) in ENT - {"paper"} and m.group(2) in FRAMES:
        return ("pos_in", m.group(1), m.group(2))
    raise ValueError(f"unsupported observed signal '{s}'")


def parse_binding(etype: str, b):
    """Returns a tuple describing the expected-state source."""
    if etype == "constant":
        if isinstance(b, (int, float)):
            return ("const", float(b))
        try:
            return ("const", float(str(b).strip()))
        except ValueError:
            raise ValueError(f"constant binding must be a number, got '{b}'")
    s = str(b or "").strip().replace(" ", "")
    if etype in ("spec_ref", "path"):
        if s == "spec:write.surface:paper":
            return ("spec_paper",)
        if s == "spec:write.tool_point":
            return ("spec_tool_point",)
        if s == "spec:write.path":
            return ("spec_path",)
        m = re.fullmatch(r"spec:(\w+)\.gripper\.width", s)
        if m and m.group(1) in PHASES:
            return ("spec_grip", m.group(1))
        m = re.fullmatch(r"spec:(\w+)\.(\w+)\.target", s)
        if m and m.group(1) in PHASES:
            return ("spec_target", m.group(1), m.group(2))
        raise ValueError(f"unsupported spec binding '{b}'")
    if etype == "captured_ref":
        m = re.fullmatch(r"capture\((.+),at=([\w:]+)\)", s)
        if not m:
            raise ValueError(f"captured_ref binding must be capture(<signal>, at=<event>), got '{b}'")
        sig = parse_signal(m.group(1))
        ev = m.group(2)
        if ev != "gate_first_true" and not (re.fullmatch(r"phase_(start|end):(\w+)", ev) and ev.split(":")[1] in PHASES):
            raise ValueError(f"unsupported capture event '{ev}'")
        return ("capture", sig, ev)
    if etype == "nominal_ref":
        m = re.fullmatch(r"nominal\((.+),align=phase_time\)", s)
        if not m:
            raise ValueError(f"nominal_ref binding must be nominal(<signal>, align=phase_time), got '{b}'")
        sig = parse_signal(m.group(1))
        if sig[0] not in ("scalar", "pos_in"):
            raise ValueError("nominal_ref supports scalar or position signals only")
        return ("nominal", sig)
    if etype == "effect":
        m = re.fullmatch(r"([\w.]+)(>=|<=|==|>|<)(-?[\d.]+)", s)
        if not m or m.group(1) not in SCALAR_SIGNALS:
            raise ValueError(f"effect binding must be '<scalar signal><op><number>', got '{b}'")
        return ("effect", m.group(1), m.group(2), float(m.group(3)))
    raise ValueError(f"unsupported expected.type '{etype}'")


def parse_gate(g):
    if g in (None, "null", "", [], {}):
        return []
    gs = g if isinstance(g, list) else [g]
    out = []
    for x in gs:
        if isinstance(x, str):            # tolerate "sig op value" strings only if exact
            m = re.fullmatch(r"\s*([\w.]+)\s*(>=|<=|==|>|<)\s*(-?[\d.]+)\s*", x)
            if not m:
                raise ValueError(f"gate '{x}' not in gate syntax")
            x = {"signal": m.group(1), "op": m.group(2), "value": float(m.group(3))}
        if not isinstance(x, dict) or x.get("signal") not in SCALAR_SIGNALS or x.get("op") not in OPS:
            raise ValueError(f"gate {x} not in gate syntax (scalar registered signal, op in {list(OPS)})")
        out.append((x["signal"], x["op"], float(x["value"])))
    return out


# ───────────── compiled rule
class Rule:
    def __init__(self, spec: dict):
        self.spec = spec
        self.id = spec.get("id")
        act = spec.get("active") or {}
        self.phases = act.get("phases") or []
        bad = [p for p in self.phases if p not in PHASES]
        if not self.phases or bad:
            raise ValueError(f"active.phases must be non-empty subset of {PHASES}; got {self.phases}")
        self.gate = parse_gate(act.get("gate"))
        exp = spec.get("expected") or {}
        if not isinstance(exp, dict):
            raise ValueError("expected must be an object")
        extra = sorted(set(exp) - EXP_KEYS)
        if extra:   # R10: e.g. expected.axes was accepted and silently ignored (computed as full 3-D l2)
            raise ValueError(f"expected field(s) {extra} not supported by the runtime (allowed: {sorted(EXP_KEYS)}); they would be silently ignored")
        if "range" in exp and exp["range"] is not None:   # R10: string bounds such as 'capture+0.12' passed validation and raised at runtime
            rg = exp["range"]
            if not (isinstance(rg, (list, tuple)) and len(rg) == 2):
                raise ValueError(f"expected.range must be [lo, hi], got {rg!r}")
            for v in rg:
                if v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)):
                    raise ValueError(f"expected.range bounds must be numbers or null, got {v!r} (expressions are not supported)")
        self.etype = exp.get("type")
        if self.etype not in EXP_TYPES:
            raise ValueError(f"expected.type '{self.etype}' not supported")
        self.metric = spec.get("metric")
        if self.metric not in METRICS:
            raise ValueError(f"metric '{self.metric}' not registered")
        self.obs = parse_signal((spec.get("observed") or {}).get("signal"))
        self.ref = parse_binding(self.etype, exp.get("binding", exp.get("value")))
        self.range = exp.get("range")
        self.window_s = exp.get("window_s")
        self.direction = exp.get("direction")
        self.min_change = exp.get("min_change")
        self.min_change_source = exp.get("min_change_source")
        if self.metric == "missing_fraction" and not self.window_s:
            raise ValueError("missing_fraction requires expected.window_s")
        self._check_compat()
        self._check_directed()
        self.floor = self._floor()

    def _check_directed(self):
        """R12 (Q3) directed lower bound on the change from a captured scalar baseline:
        delta = s * (y - y0), residual e = max(0, d_min - delta). d_min (expected) and tau (calibrated) are separate."""
        o, r, m, spec = self.obs, self.ref, self.metric, self.spec
        exp = spec.get("expected") or {}
        present = sorted(DIRECTED_KEYS & set(exp))
        if m != "directed_shortfall":
            if present:
                raise ValueError(f"expected field(s) {present} are only used by metric directed_shortfall; they would be silently ignored")
            return
        if o[0] != "scalar":
            raise ValueError("directed_shortfall requires a registered scalar observation")
        if r[0] != "capture":
            raise ValueError("directed_shortfall requires expected.type captured_ref (baseline captured at an explicit event)")
        if self.range is not None:
            raise ValueError("directed_shortfall does not take expected.range")
        d = self.direction
        if isinstance(d, bool) or d not in (1, -1):
            raise ValueError(f"expected.direction must be 1 (increase) or -1 (decrease), got {d!r}")
        v = self.min_change
        if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise ValueError(f"expected.min_change must be a finite number >= 0 in the signal's unit, got {v!r}")
        src = self.min_change_source
        if not isinstance(src, str) or not src.strip():
            raise ValueError("expected.min_change_source must name the input field that establishes min_change")
        u = SCALAR_UNITS.get(o[1])
        if u is not None and spec.get("unit") != u:
            raise ValueError(f"directed_shortfall on {o[1]} must use the signal unit '{u}' (got '{spec.get('unit')}')")

    def _check_compat(self):
        o, r, m = self.obs, self.ref, self.metric
        if m in ("missing_duration", "missing_fraction") and r[0] != "effect":
            raise ValueError(f"{m} requires expected.type=effect")
        if r[0] == "effect" and m not in ("missing_duration", "missing_fraction"):
            raise ValueError("effect expectation requires missing_duration or missing_fraction")
        if m == "distance_to_path":
            if r[0] != "spec_path":
                raise ValueError("distance_to_path requires binding spec:write.path")
            if not (o[0] == "set" or (o[0] == "pos_in" and o[2] in ("paper", "spec:write.surface:paper"))):
                raise ValueError("distance_to_path requires a point set in a paper frame or pos_in(<A>, paper|spec:write.surface:paper)")
        if m == "rotation_angle" and o[0] not in ("pose", "rel_pose"):
            raise ValueError("rotation_angle requires a pose observation")
        if m == "abs" and o[0] != "scalar":
            raise ValueError("abs requires a scalar observation")
        if r[0] == "spec_paper" and not (o == ("pose", "paper")):
            raise ValueError("spec:write.surface:paper must be compared with paper.pose")
        if r[0] == "spec_tool_point" and not (o[0] == "pos_in" and o[2] == "tcp"):
            raise ValueError("spec:write.tool_point is in the TCP frame: compare with pos_in(<A>,tcp)")
        if r[0] == "capture" and r[1] != o:
            raise ValueError("captured signal must equal the observed signal")
        # transfer protocol S2: combinations that would silently evaluate to UNKNOWN or drop semantics
        pose_ref = r[0] == "spec_paper" or (r[0] == "capture" and r[1][0] in ("pose", "rel_pose"))
        if m == "rotation_angle" and not pose_ref:
            raise ValueError("rotation_angle needs a pose reference (spec:write.surface:paper or capture of a pose / rel_pose signal); "
                             f"binding kind '{r[0]}' (e.g. a quaternion target, constant, nominal) would be UNKNOWN at every sample")
        if m == "l2":
            if r[0] in ("spec_path", "effect", "spec_grip"):
                raise ValueError(f"l2 cannot compare observation {o} with binding kind '{r[0]}' (dimension/semantics mismatch)")
            if r[0] == "const" and o[0] != "scalar":
                raise ValueError("l2 against a scalar constant requires a scalar observation")
            if r[0] == "spec_target" and not (o[0] == "pose" or (o[0] == "pos_in" and o[2] == "world")):
                raise ValueError("spec:<phase>.<term>.target is in the world frame; l2 needs a world-frame position (X.pose or pos_in(A,world))")
            if r[0] == "spec_target" and "ori" in r[2]:
                raise ValueError("l2 against an orientation (quaternion) target is not a position difference")
            if r[0] == "nominal" and r[1][0] != o[0]:
                raise ValueError("nominal signal must have the same type as the observed signal")
        if self.range is not None and m != "abs":
            raise ValueError(f"expected.range is only implemented for metric abs (got {m}); it would be silently ignored")
        if o[0] == "scalar" and o[1] in BINARY_SIGNALS and m not in ("abs", "missing_duration", "missing_fraction"):
            raise ValueError(f"0/1 signal {o[1]} supports only abs (binary residual) or use inside an effect expression")

    def _floor(self):
        o, m = self.obs, self.metric
        if m == "rotation_angle":
            return FLOOR["deg"]
        if m == "missing_duration":
            return FLOOR["s"]
        if m == "missing_fraction":
            return 1.0 / max(1, int(round(float(self.window_s) / 0.1)))
        if m == "distance_to_path":
            return FLOOR["m_ink"] if o[0] == "set" else FLOOR["m_pose"]
        if m == "l2":
            return FLOOR["m_pose"]
        if m in ("abs", "directed_shortfall"):
            if o[1] in BINARY_SIGNALS:
                return FLOOR["binary"]                                      # transfer protocol D2
            return {"gripper.width": FLOOR["m_grip"], "ee_force": FLOOR["N"], "phase_time": FLOOR["s"],
                    "ink.new_mark_count": 1.0, "ink.new_marks_off_paper": 1.0}.get(o[1], 0.0)
        return 0.0


# ───────────── evaluation of observations / references
def obs_value(ep: Episode, o, k: int):
    kind = o[0]
    if kind == "pose":
        return ep.pose(o[1], k)
    if kind == "scalar":
        return ep.scalar(o[1], k)
    if kind == "set":
        return ep.new_marks(k)[0]
    if kind == "rel_pose":
        a, b = ep.pose(o[1], k), ep.pose(o[2], k)
        if a is None or b is None:
            return None
        return b[1].T @ (a[0] - b[0]), b[1].T @ a[1]
    if kind == "pos_in":
        a = ep.pose(o[1], k)
        if a is None:
            return None
        f = o[2]
        if f == "world":
            return a[0]
        if f in ("tcp", "paper"):
            b = ep.pose(f, k)
        else:
            s = ep.spec_at("write", k)
            if s is None or "surface:paper" not in (s.get("frames_world") or {}):
                return None
            fw = s["frames_world"]["surface:paper"]
            b = (np.asarray(fw["p"], float), np.asarray(fw["R"], float))
        if b is None:
            return None
        return b[1].T @ (a[0] - b[0])
    raise ValueError(o)


def gate_ok(ep, gate, k):
    for sig, op, v in gate:
        x = ep.scalar(sig, k)
        if x is None or not bool(OPS[op](x, v)):
            return False
    return True


def _seg_dist(p, path):
    best = math.inf
    for s in path:
        a, b = s[:-1], s[1:]
        ab = b - a
        L = np.maximum((ab * ab).sum(1), 1e-18)
        u = np.clip(((p - a) * ab).sum(1) / L, 0, 1)
        d = np.linalg.norm(a + u[:, None] * ab - p, axis=1)
        best = min(best, float(d.min()))
    return best


class RuleRun:
    """Stateful per-episode evaluator (captured references, missing-effect history)."""

    def __init__(self, rule: Rule, ep: Episode, nominal=None):
        self.r, self.ep, self.nominal = rule, ep, nominal
        self.cap = None
        self.cap_t = None
        self.last_effect_t = None
        self.hist = []          # (t, effect_present) for active & gated samples
        self.gate_seen = False

    def _ref(self, k, gated):
        r, ep = self.r.ref, self.ep
        if r[0] == "const":
            return r[1]
        if r[0] == "spec_paper":
            s = ep.spec_at("write", k)
            if s is None or "surface:paper" not in (s.get("frames_world") or {}):
                return None
            fw = s["frames_world"]["surface:paper"]
            return np.asarray(fw["p"], float), np.asarray(fw["R"], float)
        if r[0] == "spec_tool_point":
            s = ep.spec_at("write", k)
            if s is None:
                return None
            for term in s["spec"].get("terms", []):
                if term.get("id") in ("write", "lever") and term.get("point") is not None:
                    return np.asarray(term["point"], float)
            return None
        if r[0] == "spec_path":
            return ep.path if ep.spec_at("write", k) is not None or True else None   # pre-known path (allowed)
        if r[0] == "spec_grip":
            s = ep.spec_at(r[1], k)
            g = (s or {}).get("spec", {}).get("gripper") if s else None
            return float(g["width"]) if g and "width" in g else None
        if r[0] == "spec_target":
            s = ep.spec_at(r[1], k)
            if s is None:
                return None
            for term in s["spec"].get("terms", []):
                if term.get("id") == r[2] and term.get("target") is not None:
                    return np.asarray(term["target"], float)
            return None
        if r[0] == "capture":
            return self.cap
        if r[0] == "nominal":
            return self.nominal(ep, k) if self.nominal else None
        return None

    def _maybe_capture(self, k, active, gated):
        r = self.r.ref
        if r[0] != "capture" or self.cap is not None:
            return
        ev, ep = r[2], self.ep
        hit = False
        if ev == "gate_first_true":
            hit = active and gated
        else:
            kind, ph = ev.split(":")
            if kind == "phase_start":
                hit = ep.phase[k] == ph
            else:   # phase_end: first sample after the phase
                i = PHASES.index(ph)
                hit = ep.phase[k] in PHASES[i + 1:]
        if hit:
            v = obs_value(ep, r[1], k)
            if v is not None:
                self.cap, self.cap_t = v, float(ep.t[k])

    def step(self, k):
        """Returns (active, residual or None)."""
        ep, R = self.ep, self.r
        in_phase = ep.phase[k] in R.phases
        gated = gate_ok(ep, R.gate, k) if in_phase else False
        self._maybe_capture(k, in_phase, gated)
        if not in_phase:
            return False, None
        t = float(ep.t[k])
        if R.metric in ("missing_duration", "missing_fraction"):
            _, sig, op, v = R.ref
            x = ep.scalar(sig, k)
            if not gated:
                return True, None
            present = x is not None and bool(OPS[op](x, v))
            if present:
                self.last_effect_t = t
            self.hist.append((t, present))
            if R.metric == "missing_duration":
                start = self.last_effect_t if self.last_effect_t is not None else self.hist[0][0] - 0.1
                # duration counted over active & gated samples since last effect
                n = 0
                for tt, pr in reversed(self.hist):
                    if pr:
                        break
                    n += 1
                return True, 0.1 * n
            w = [pr for tt, pr in self.hist if tt > t - float(R.window_s) + 1e-9]
            return True, float(sum(not p for p in w)) / len(w)
        if not gated:
            return True, None
        o = obs_value(ep, R.obs, k)
        e = self._ref(k, gated)
        if o is None or e is None:
            return True, None
        m = R.metric
        if m == "distance_to_path":
            pts = o if R.obs[0] == "set" else np.asarray(o)[None, :2]
            if len(pts) == 0:
                return True, None
            return True, float(max(_seg_dist(p[:2], e) for p in pts))
        if m == "rotation_angle":
            Ro = o[1]
            Re = e[1] if isinstance(e, tuple) else None
            if Re is None:
                return True, None
            return True, geodesic_deg(Re, Ro)
        if m == "l2":
            po = o[0] if isinstance(o, tuple) else np.asarray(o, float)
            pe = e[0] if isinstance(e, tuple) else np.asarray(e, float)
            if np.shape(pe) != np.shape(po):
                return True, None
            return True, float(np.linalg.norm(po - pe))
        if m == "directed_shortfall":
            delta = float(self.r.direction) * (float(o) - float(e))
            return True, max(0.0, float(self.r.min_change) - delta)
        if m == "abs":
            x = float(o)
            if self.r.range:
                lo, hi = (float(v) if v is not None else None for v in self.r.range)
                return True, max(0.0, (lo - x) if lo is not None else 0.0, (x - hi) if hi is not None else 0.0)
            return True, abs(x - float(e))
        return True, None


def residual_series(rules, ep: Episode, nominal=None):
    runs = [RuleRun(r, ep, nominal.get(r.id) if nominal else None) for r in rules]
    T = [float(x) for x in ep.t]
    act = {r.id: [] for r in rules}
    res = {r.id: [] for r in rules}
    dt = []
    for k in range(len(T)):
        t0 = time.perf_counter()
        for rr in runs:
            a, v = rr.step(k)
            act[rr.r.id].append(a)
            res[rr.r.id].append(v)
        dt.append(time.perf_counter() - t0)
    caps = {rr.r.id: rr.cap_t for rr in runs}
    return T, act, res, dt, caps


def replay(rules, taus: dict, ep: Episode, nominal=None):
    """Causal replay: residuals are computed sample by sample; event logic only uses residuals up to the current sample."""
    T, act, res, dt, caps = residual_series(rules, ep, nominal)
    t0 = time.perf_counter()
    per_rule = {r.id: rule_events(T, act[r.id], res[r.id], taus[r.id]) for r in rules if r.id in taus}
    ev_dt = (time.perf_counter() - t0) / max(1, len(T))
    return {"t": T, "active": act, "resid": res, "per_rule": per_rule, "events": merge(per_rule),
            "frame_s": [x + ev_dt for x in dt], "captures": caps}


# ───────────── validation of the model output
def validate(out: dict):
    errors, rules = [], []
    if not isinstance(out, dict) or not isinstance(out.get("rules"), list):
        return [{"rule": None, "error": "top-level JSON must contain a 'rules' list"}], []
    ids = set()
    for i, sp in enumerate(out["rules"]):
        rid = sp.get("id") if isinstance(sp, dict) else None
        try:
            if not isinstance(sp, dict):
                raise ValueError("rule must be a JSON object")
            if not rid or rid in ids:
                raise ValueError("missing or duplicate id")
            for f in ("entity", "attribute", "frame", "source", "evidence", "active", "expected", "observed", "metric", "unit", "rationale", "limitations"):
                if f not in sp:
                    raise ValueError(f"missing field '{f}'")
            if sp["source"] not in ("spec_direct", "spec_implied", "intent", "nominal"):
                raise ValueError(f"source '{sp['source']}' not allowed")
            if sp["unit"] not in ("m", "deg", "s", "N", "fraction", "count", "0/1"):
                raise ValueError(f"unit '{sp['unit']}' not registered")
            r = Rule(sp)
            exp_unit = {"rotation_angle": "deg", "missing_duration": "s", "missing_fraction": "fraction", "distance_to_path": "m", "l2": "m"}.get(r.metric)
            if exp_unit and sp["unit"] != exp_unit:
                raise ValueError(f"unit '{sp['unit']}' inconsistent with metric {r.metric} (expects {exp_unit})")
            ids.add(rid)
            rules.append(r)
        except ValueError as e:
            errors.append({"rule": rid or f"#{i}", "error": str(e)})
        except Exception as e:   # R27-D6 (Q28): malformed rule (e.g. active given as a list) must be a validation error, not a crash
            errors.append({"rule": rid or f"#{i}", "error": f"malformed rule ({type(e).__name__}: {e})"})
    return errors, rules
