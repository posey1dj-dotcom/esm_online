"""Offline check of esm_online/strokes.py on the recorded normal writing episodes (data/sim_normals), with ink faults injected and a
simple model of what the camera sees (no images here).

    python tools/eval_strokes.py [--recall 0.96] [--bias-mm 0.5] [--hide 0.1]

Faults change only the ink (as in the simulator: the robot moves the same): dry from the start, dry after x s of writing, intermittent
(each 0.4 s of writing without ink with probability q), nib above the paper, paper displaced under the pen.
The first "pause" is recorded, then the pen is taken as lifted and the supervisor's decision is recorded; no rewriting here. Reported: false pauses on normal episodes, share of failed strokes
that get a pause, its delay after the first missing ink, the cause, and how well the missing piece is located."""
import argparse, collections, glob, json, math, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from esm_online.strokes import RepairSupervisor, StrokeMonitor, StrokeParams  # noqa: E402


def quat_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def load(f):
    tr = json.load(open(f, encoding="utf-8")); m = tr["meta"]
    sp = next(s for s in tr["specs"] if s["phase"] == "write")
    pt = np.array(next(t for t in sp["spec"]["terms"] if t["id"] == "write")["point"]); fr = sp["frames_world"]["surface:paper"]
    Rp, pp = np.array(fr["R"]), np.array(fr["p"])
    rows = []
    for r in tr["rows"]:
        tcp = r["arms"]["arm"]["tcp"]
        nib = (Rp.T @ (np.array(tcp[:3]) + quat_R(tcp[3:7]) @ pt - pp)) * 1000
        rows.append((r["t"], r["phase"], nib, (r.get("obj_contacts") or {}).get("nib|paper", 0.0) > 0))
    ink = np.array(m["ink_truth"], float)
    return {"name": Path(f).parent.name, "rows": rows, "ink": ink[ink[:, 3] > 0.5][:, :3], "target": m["target_mm"]}


def inject(ep, fault, rng):
    """-> ink dots that exist (t, x, y), contact override, paper shift (mm), time from which ink is missing."""
    ink, t0 = ep["ink"], ep["ink"][0, 0]
    kind, val = fault
    if kind == "normal":
        return ink, None, np.zeros(2), None
    if kind == "dry":                                    # dry from val s of writing
        k = ink[:, 0] >= t0 + val
        return ink[~k], None, np.zeros(2), (float(ink[k][0, 0]) if k.any() else None)
    if kind == "skip":                                   # each 0.4 s without ink with probability val
        b = np.floor((ink[:, 0] - t0) / 0.4).astype(int); off = rng.random(b.max() + 1) < val; k = off[b]
        return ink[~k], None, np.zeros(2), (float(ink[k][0, 0]) if k.any() else None)
    if kind == "float":                                  # nib above the paper from val s on
        k = ink[:, 0] >= t0 + val
        return ink[~k], t0 + val, np.zeros(2), float(ink[k][0, 0])
    if kind == "beside":                                 # the pen turned in the gripper: ink lands val mm beside, the paper has not moved
        a = rng.uniform(0, 2 * math.pi)
        return ink + np.r_[0, val * np.array([math.cos(a), math.sin(a)])], None, np.zeros(2), float(ink[0, 0])
    if kind == "paper":                                  # paper displaced by val mm before writing: ink lands beside the strokes (paper frame)
        a = rng.uniform(0, 2 * math.pi); s = val * np.array([math.cos(a), math.sin(a)])
        return ink + np.r_[0, s], None, s, float(ink[0, 0])
    raise ValueError(kind)


def run(ep, fault, a, rng, par):
    ink, t_float, shift, t_miss = inject(ep, fault, rng)
    mon = StrokeMonitor(ep["target"], par); sup = RepairSupervisor(mon)
    bias = rng.normal(size=2); bias *= a.bias_mm / np.linalg.norm(bias)
    cell = np.floor(ink[:, 1:] / 1.0).astype(int) if len(ink) else np.zeros((0, 2), int)
    lost = {}
    undet = np.array([lost.setdefault(tuple(c), rng.random() > a.recall) for c in cell], bool) if len(ink) else np.zeros(0, bool)
    seen = np.zeros(len(ink), int); given = np.zeros(len(ink), bool); first = decision = None
    for t, ph, nib, con in ep["rows"]:
        if ph not in ("write", "retreat"):
            continue
        if t_float is not None and t >= t_float:
            con = False
        nib_paper = nib[:2] + shift                      # in the measured paper frame
        if len(ink):
            vis = (ink[:, 0] <= t) & (np.linalg.norm(ink[:, 1:] - nib_paper, axis=1) > par.excl_mm) & ~undet & (rng.random(len(ink)) > a.hide)
            seen += vis
            new = (seen >= 2) & ~given; given |= new
            marks = ink[new, 1:] + bias + rng.normal(0, 0.2, (int(new.sum()), 2))
        else:
            marks = np.zeros((0, 2))
        visible = (np.linalg.norm(mon.P - nib_paper, axis=1) > par.excl_mm) & (rng.random(len(mon.P)) > a.hide)
        mon.update(t, nib[:2], nib[2], con, marks, visible, float(np.linalg.norm(shift)))
        msg = sup.step(t)
        if msg:                                          # the arm lifts the pen and holds: look again without the nib in the way
            first = msg; sup.on_exec({"state": "held", "id": msg["id"]}, t)
            for j in range(1, 40):
                tj = t + 0.1 * j; marks = np.zeros((0, 2))
                if len(ink):
                    seen += (ink[:, 0] <= t) & ~undet & (rng.random(len(ink)) > a.hide)
                    new = (seen >= 2) & ~given; given |= new
                    marks = ink[new, 1:] + bias + rng.normal(0, 0.2, (int(new.sum()), 2))
                mon.update(tj, nib[:2], nib[2] + 20.0, False, marks, rng.random(len(mon.P)) > a.hide, float(np.linalg.norm(shift)))
                d = sup.step(tj)
                if d:
                    break
            decision = d; break
    P_ink = np.zeros(len(mon.P), bool) if not len(ink) else (np.linalg.norm(mon.P[:, None] - ink[None, :, 1:], axis=2) <= 3.5).any(1)
    lost_ = [float((~P_ink)[mon.K == i].mean()) for i in range(len(mon.strokes))]
    return {"decision": decision, "first": first, "t_miss": t_miss, "lost": lost_, "state": mon.stroke_state(), "worst_end": mon.worst()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recall", type=float, default=0.96); ap.add_argument("--bias-mm", type=float, default=0.5); ap.add_argument("--hide", type=float, default=0.1)
    ap.add_argument("--params", default="{}")
    a = ap.parse_args(); par = StrokeParams.from_dict(json.loads(a.params))
    eps = [load(f) for f in sorted(glob.glob(str(ROOT / "data/sim_normals/write/*/trace.json")))]
    print(f"{len(eps)} episodes; recall {a.recall}, bias {a.bias_mm} mm, hidden {a.hide:.0%} of frames")
    print(f"{'fault':<14}{'n':>4}{'fail>=30%':>10}{'paused':>8}{'paused|fail':>12}{'delay s med/max':>18}  cause")
    for fault in [("normal", 0), ("dry", 0.0), ("dry", 1.5), ("dry", 3.0), ("skip", 0.10), ("skip", 0.25), ("skip", 0.5), ("float", 1.5), ("paper", 6.0), ("paper", 10.0), ("beside", 8.0)]:
        rs = [run(ep, fault, a, np.random.default_rng([i, 7]), par) for i, ep in enumerate(eps)]
        p = [r["first"] is not None for r in rs]; bad = [max(r["lost"]) >= 0.30 for r in rs]
        dl = [r["first"]["t"] - r["t_miss"] for r in rs if r["first"] and r["t_miss"] is not None]
        cs = collections.Counter(f"{r['decision']['action']}/{r['decision'].get('cause', '')}" if r["decision"] else "none" for r in rs if r["first"])
        both = sum(x and y for x, y in zip(p, bad))
        print(f"{fault[0] + ' ' + str(fault[1]):<14}{len(rs):>4}{sum(bad):>10}{sum(p):>8}{f'{both}/{sum(bad)}':>12}{(f'{np.median(dl):.2f} / {max(dl):.2f}' if dl else '-'):>18}  {dict(cs)}")


if __name__ == "__main__":
    main()
