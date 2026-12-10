"""Causal observation access for one write episode (trace.json).

Only reads: rows (10 Hz robot/object state), specs (motion specifications with issue time),
meta.paper_traj (paper pose proxy), meta.ink_truth (ink proxy), meta.target_mm (spec path "write"),
meta.objects_info (initial bounds, for paper surface height). Never reads meta.problem / exec / exec_t /
fault_t / harms / complete / coverage / spec_res (labels, injection settings, outcomes).

Every accessor takes a row index k and uses data with timestamp <= t_k only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

PAPER_R0 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # surface:paper axes at yaw 0 (matches spec frames_world R)
PHASES = ["approach", "grasp", "lift", "tilt", "write", "retreat"]
FORBIDDEN_META = ("problem", "exec", "exec_t", "fault_t", "harms", "complete", "coverage", "spec_res", "paper")


def quat_R(q) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def geodesic_deg(Ra, Rb) -> float:
    """SO(3) geodesic angle acos(clip((tr(Ra^T Rb)-1)/2)) in degrees (design doc §4)."""
    c = (float(np.trace(np.asarray(Ra).T @ np.asarray(Rb))) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def Rz(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


class Episode:
    def __init__(self, ep_dir: Path):
        self.name = Path(ep_dir).name
        d = json.loads((Path(ep_dir) / "trace.json").read_text(encoding="utf-8"))
        m = d.get("meta", {})
        # keep only the allowed meta fields; drop the rest so nothing downstream can read them
        self.rows = d["rows"]
        self.specs = sorted(d.get("specs", []), key=lambda s: s["t"])
        self.t = np.array([r["t"] for r in self.rows], float)
        self.phase = [r.get("phase") for r in self.rows]
        pt = np.asarray(m.get("paper_traj") or [], float).reshape(-1, 4)
        self.paper_t, self.paper_xyyaw = pt[:, 0], pt[:, 1:4]
        pb = ((m.get("objects_info") or {}).get("paper") or {}).get("bounds")
        self.paper_surface_z = float(pb[1][2]) if pb else float(m.get("table_z", 0.1)) + 0.002
        ink = np.asarray(m.get("ink_truth") or [], float).reshape(-1, 4)
        self.ink_t, self.ink_xy, self.ink_on = ink[:, 0], ink[:, 1:3] / 1000.0, ink[:, 3] > 0.5
        self.path = [np.asarray(s, float) / 1000.0 for s in (m.get("target_mm") or [])]   # spec path "write", paper frame, m
        # phase start times (first row of each phase), observed causally as phase labels arrive
        self.phase_start_k = {}
        for k, p in enumerate(self.phase):
            if p not in self.phase_start_k:
                self.phase_start_k[p] = k

    # ---------- spec references (available from issue time) ----------
    def spec_at(self, phase: str, k: int):
        """Latest spec of the given phase issued at or before t_k (None if not yet issued)."""
        t = self.t[k] + 1e-9
        cand = [s for s in self.specs if s["phase"] == phase and s["t"] <= t]
        return cand[-1] if cand else None

    # ---------- poses ----------
    def pose(self, name: str, k: int):
        """(p, R) world. name in tcp, pen, nib, paper. None if unavailable."""
        r = self.rows[k]
        if name == "tcp":
            v = r["arms"]["arm"]["tcp"]
        elif name in ("pen", "nib"):
            v = r["objects"].get(name)
            if v is None:
                return None
        elif name == "paper":
            j = int(np.searchsorted(self.paper_t, self.t[k] + 1e-9)) - 1   # last paper sample <= t_k (causal, no interpolation)
            if j < 0:
                return None
            x, y, yaw = self.paper_xyyaw[j]
            return np.array([x, y, self.paper_surface_z]), Rz(yaw) @ PAPER_R0
        else:
            raise KeyError(name)
        return np.asarray(v[:3], float), quat_R(v[3:7])

    def scalar(self, name: str, k: int):
        r = self.rows[k]
        if name == "gripper.width":
            return float(sum(r["arms"]["arm"]["fingers"]))
        if name == "ee_force":
            return float(np.linalg.norm(r["arms"]["arm"]["F"]))
        if name == "nib_paper_contact":
            return 1.0 if (r.get("obj_contacts") or {}).get("nib|paper", 0.0) > 0 else 0.0
        if name == "ink.new_mark_count":
            return float(len(self.new_marks(k)[0]))
        if name == "ink.new_marks_off_paper":
            return float(int((~self.new_marks(k)[1]).sum()))
        if name == "phase_time":
            p = self.phase[k]
            return float(self.t[k] - self.t[self.phase_start_k[p]])
        raise KeyError(name)

    def new_marks(self, k: int):
        """Ink marks deposited in (t_k - 0.1, t_k], actual paper surface frame (m), and on-paper flags."""
        t = self.t[k]
        sel = (self.ink_t > t - 0.1 + 1e-9) & (self.ink_t <= t + 1e-9)
        return self.ink_xy[sel], self.ink_on[sel]


def load(root: Path, name: str) -> Episode:
    return Episode(Path(root) / name)
