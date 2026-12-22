"""From logs of NORMAL episodes recorded by ros2_node3.py (strokes.act: false): the constant offset of the measured ink from the planned
strokes, the angle a straight pen measures, and how the stroke monitor would have behaved on them.

    python tools/calibrate_strokes.py logs/ep1.jsonl logs/ep2.jsonl ... [--params '{"warn": 0.1}']

Prints ink_dx_mm / ink_dy_mm and tilt_ref_deg for the config (recorded with tilt_ref_deg: 0), then for every episode the worst stroke and whether the arm would have been paused (each
such pause on a normal episode is a false one). Use >= 4 episodes, 8-12 is better. Logs without visibility information (the old
two-camera node) are judged by time (blind_s) instead."""
import argparse, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esm_online.strokes import RepairSupervisor, StrokeMonitor, StrokeParams  # noqa: E402


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read(path):
    meta, frames, point, fr = None, [], None, None
    for ln in open(path, encoding="utf-8"):
        d = json.loads(ln)
        if d["type"] == "meta":
            meta = d
        elif d["type"] == "frame":
            frames.append(d)
        elif d["type"] == "spec":
            for t in (d.get("spec") or {}).get("terms") or []:
                if isinstance(t, dict) and t.get("profile") == "path" and t.get("attr") == "pos" and t.get("point") is not None and t.get("path"):
                    f = (d.get("frames_world") or {}).get(t.get("frame"))
                    if f:
                        point, fr = np.asarray(t["point"], float), (np.asarray(f["R"], float), np.asarray(f["p"], float))
    if point is None:
        raise SystemExit(f"{path}: no writing spec in the log")
    return meta, frames, point, fr


def replay(path, par):
    meta, frames, point, (R0, p0) = read(path)
    mon = StrokeMonitor(meta["path_mm"], par); sup = RepairSupervisor(mon); first = None
    for f in frames:
        if f["phase"] not in ("write", "retreat"):
            continue
        nib = R0.T @ (np.asarray(f["tcp_p"]) + quat_R(f["tcp_q"]) @ point - p0) * 1000
        vis = np.array([c == "1" for c in f["visible"]]) if "visible" in f else None
        mon.update(f["t"], nib[:2], nib[2], f["contact"], np.asarray(f["marks"], float).reshape(-1, 2) * 1000, vis)
        m = sup.step(f["t"])
        if m and first is None:
            first = m
    return mon, first


def tilt(path):
    """Median pen angle of one episode between lifting and the first stroke, None if the pen was not measured."""
    v = [d for d in ((f.get("diag") or f).get("pen_tilt_deg") for f in read(path)[1] if f["phase"] in ("lift", "tilt")) if d is not None]
    return float(np.median(v)) if len(v) >= 5 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+"); ap.add_argument("--params", default="{}")
    a = ap.parse_args(); base = json.loads(a.params)
    off = []
    for p in a.logs:
        mon, _ = replay(p, StrokeParams.from_dict({**base, "ink_dx_mm": 0.0, "ink_dy_mm": 0.0}))
        m = mon.marks
        if len(m) < 50:
            print(f"{Path(p).stem}: only {len(m)} ink points, not used"); continue
        d = np.linalg.norm(m[:, None] - mon.P[None], axis=2); k = d.argmin(1); near = d.min(1) < 6.0
        # offset along the normal of the nearest sample, solved for one common 2-D shift
        N = mon.N[k[near]]; r = np.einsum("ij,ij->i", m[near] - mon.P[k[near]], N)
        off.append(np.linalg.lstsq(N.T @ N + 1e-6 * np.eye(2), N.T @ r, rcond=None)[0])
    if not off:
        raise SystemExit("no usable log")
    off = np.array(off); med = np.median(off, axis=0)
    print(f"ink offset from the planned strokes, median of {len(off)} episodes:\n  ink_dx_mm: {med[0]:.2f}\n  ink_dy_mm: {med[1]:.2f}\n  spread over episodes (max - min): {np.ptp(off[:, 0]):.2f}, {np.ptp(off[:, 1]):.2f} mm")
    deg = [d for d in map(tilt, a.logs) if d is not None]
    if deg:
        print(f"pen angle of {len(deg)} normal episodes:\n  tilt_ref_deg: {np.median(deg):.1f}\n  spread (max - min): {np.ptp(deg):.1f}  (pen.max_tilt_deg should be at least twice this)")
    par = StrokeParams.from_dict({**base, "ink_dx_mm": float(med[0]), "ink_dy_mm": float(med[1])}); n = 0
    for p in a.logs:
        mon, first = replay(p, par); st = mon.stroke_state(); w = max(st, key=lambda s: s["missing"]); n += first is not None
        print(f"{Path(p).stem:<24} worst stroke {w['stroke'] + 1}: missing {w['missing']:.0%}, unseen {w['unseen']:.0%}, not passed {1 - w['passed']:.0%}  "
              + (f"WOULD PAUSE at t={first['t']:.1f} s ({first['cause']}, {first['missing_mm']} mm)" if first else "no pause"))
    print(f"false pauses: {n}/{len(a.logs)}")


if __name__ == "__main__":
    main()
