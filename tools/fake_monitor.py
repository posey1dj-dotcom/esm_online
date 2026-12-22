"""Closed-loop dry run without ROS, cameras or robot: reads what real_write.py --fake --esm jsonl writes, lays down pretend ink where
the (kinematic) nib touches the pretend paper, hides it the way a camera would, and runs the real stroke monitor and repair supervisor.

    python tools/fake_monitor.py --jsonl <out>/esm_messages.jsonl --fault dry:1.5 [--fixed-after 1] [--human resume:5]

--fault: none | dry:<s of writing after which the pen is dry> | skip:<probability of each 0.4 s without ink> | beside:<mm> | hidden:<s>
         (hidden: the ink is there but the camera misses it until the pen is lifted, i.e. a false alarm)
--fixed-after N: the pen writes again from the N-th rewrite on (0 = never)
--human ACTION:DELAY: a pretend person answers need_human after DELAY s; with "resume" / "repair" the pen writes again from then on
Writes a report next to the jsonl file (<name>.monitor.json): requests, final state per stroke, and the pretend ink's true coverage."""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from esm_online.strokes import PenGate, RepairSupervisor, StrokeMonitor, StrokeParams  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--jsonl", required=True); ap.add_argument("--fault", default="none"); ap.add_argument("--fixed-after", type=int, default=0)
ap.add_argument("--human", default=None); ap.add_argument("--timeout", type=float, default=400.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--recall", type=float, default=0.97); ap.add_argument("--bias-mm", type=float, default=0.5); ap.add_argument("--hide", type=float, default=0.1)
ap.add_argument("--stop-only", action="store_true", help="confirmed missing ink ends the run instead of being rewritten"); ap.add_argument("--max-tilt", type=float, default=5.0)
ap.add_argument("--die-after", type=float, default=None, help="stop answering this many seconds after writing began (monitor crash)")
a = ap.parse_args()
kind, _, val = a.fault.partition(":"); val = float(val) if val else 0.0
rng = np.random.default_rng(a.seed)
src = Path(a.jsonl); act = src.with_suffix(".actions.jsonl")
t_begin = time.time()
while not act.exists() and time.time() - t_begin < a.timeout:
    time.sleep(0.1)
f = open(src, encoding="utf-8"); out = open(act, "a", encoding="utf-8")


def say(m):
    out.write(json.dumps(m) + "\n"); out.flush()


mon = sup = pen_dir = None; phase = ""; state = {}; point = None; frame = None; exec_state = ""
ink, seen, given, undet, cells = np.zeros((0, 2)), np.zeros(0, int), np.zeros(0, bool), np.zeros(0, bool), {}
t_write = 0.0; n_rw = 0; fixed = False; blocks = {}; bias = rng.normal(size=2); bias *= a.bias_mm / np.linalg.norm(bias); human_at = None; done = False
last_tick = last_alive = 0.0; hist = []; t0w = None; buf = ""
t_loop = time.time()
while time.time() - t_begin < a.timeout and not done:
    if time.time() - t_loop > 0.08:
        print(f"[fake-monitor] slow turn {1000 * (time.time() - t_loop):.0f} ms at phase {phase}, {len(buf)} chars pending", flush=True)
    t_loop = time.time()
    chunk = f.read()
    buf += chunk
    *lines, buf = buf.split("\n")
    for ln in lines:
        m = json.loads(ln); d = m["data"]; tp = m["topic"].rsplit("/", 1)[1]
        if tp == "robot_state":
            state = json.loads(d)
        elif tp == "phase":
            phase = d
        elif tp == "episode":
            d = json.loads(d)
            if d["cmd"] == "start":
                mon = StrokeMonitor(d["path_mm"], StrokeParams(stop_only=a.stop_only)); sup = RepairSupervisor(mon); gate = PenGate(a.max_tilt)
            else:
                done = True
        elif tp == "spec":
            d = json.loads(d)
            for t in d["spec"].get("terms", []):
                if t.get("profile") == "path" and t.get("point"):
                    point = np.array(t["point"]); frame = d["frames_world"]["surface:paper"]
        elif tp == "exec":
            d = json.loads(d); exec_state = d["state"]; hist.append(d)
            if exec_state == "gate":
                gate.ask(time.time())
            else:
                sup.on_exec(d, time.time())
            if exec_state == "repairing":
                n_rw += 1
                fixed = fixed or bool(a.fixed_after and n_rw >= a.fixed_after)
            if exec_state == "waiting_human" and a.human:
                human_at = time.time() + float(a.human.split(":")[1])
    now = time.time()
    dead = a.die_after is not None and t0w is not None and now - t0w > a.die_after
    if now - last_alive > 0.5 and not dead:
        say({"action": "alive"}); last_alive = now
    if human_at and now >= human_at:
        act_ = a.human.split(":")[0]; say({"action": act_, "source": "human", "text": "pretend person"}); sup.on_human(act_); human_at = None
        fixed = True
    if now - last_tick < 0.1:
        time.sleep(0.01); continue
    dt = min(0.2, now - last_tick); last_tick = now
    if mon is not None and state and phase in ("grasp", "lift", "tilt"):       # the pen lies level on the table (along base x) until the fingers have closed on it
        T = np.array(state["T_ee"]).reshape(4, 4, order="F")
        if phase == "grasp" or pen_dir is None:
            pen_dir = T[:3, :3].T @ np.array([1.0, 0, 0])
        elif not dead:
            deg = float(np.degrees(np.arctan2(-pen_dir[2], pen_dir[0]))) + rng.normal(0, 0.4)                     # + = nib higher than square to the fingers
            r = gate.step(now, deg)
            if r:
                m = sup._say(r[0], now, **r[1]); say(m); print("[fake-monitor]", {k: v for k, v in m.items() if k != "t"}, flush=True)
    if mon is None or point is None or not state or phase not in ("write", "retreat"):
        continue
    t0w = t0w or now
    T = np.array(state["T_ee"]).reshape(4, 4, order="F"); R, p = np.array(frame["R"]), np.array(frame["p"])
    nib = (R.T @ (T[:3, :3] @ point + T[:3, 3] - p)) * 1000
    con = float(state["F_tared"][2]) < -0.4                           # force of the robot on the paper, downwards
    if con:
        t_write += dt
        writes = True
        if kind == "dry":
            writes = fixed or t_write < val
        if kind == "skip" and exec_state != "repairing":
            writes = blocks.setdefault(int(t_write / 0.4), rng.random() >= val)
        if writes:
            q = nib[:2] + (np.array([0.0, -val]) if kind == "beside" else 0.0)
            pts = np.array([q]) if not len(ink) or np.linalg.norm(ink[-1] - q) > 4 else ink[-1] + (q - ink[-1]) * np.linspace(0, 1, 6)[1:, None]
            und = [cells.setdefault(tuple(np.floor(x).astype(int)), rng.random() > a.recall) for x in pts]
            ink = np.concatenate([ink, pts]); seen = np.r_[seen, np.zeros(len(pts), int)]; given = np.r_[given, np.zeros(len(pts), bool)]; undet = np.r_[undet, und].astype(bool)
    up = nib[2] > 6 and not con
    hidden = kind == "hidden" and t_write >= val and not up
    vis = np.ones(len(ink), bool) if up else np.linalg.norm(ink - nib[:2], axis=1) > 7
    seen += vis & ~undet & (rng.random(len(ink)) > a.hide) & (not hidden)
    new = (seen >= 2) & ~given; given |= new
    svis = (np.ones(len(mon.P), bool) if up else np.linalg.norm(mon.P - nib[:2], axis=1) > 7) & (rng.random(len(mon.P)) > a.hide)
    mon.update(now, nib[:2], nib[2], con, ink[new] + bias, svis, 0.0)
    msg = sup.step(now)
    if msg and not dead:
        say(msg); print("[fake-monitor]", {k: v for k, v in msg.items() if k not in ("t",)}, flush=True)
P = mon.P if mon else np.zeros((0, 2))
ok = (np.linalg.norm(P[:, None] - ink[None], axis=2) <= 3.5).any(1) if len(ink) else np.zeros(len(P), bool)
rep = {"fault": a.fault, "true_missing_per_stroke": [round(float((~ok)[mon.K == i].mean()), 3) for i in range(len(mon.strokes))] if mon else None,
       "true_coverage": round(float(ok.mean()), 3) if len(ok) else None, "exec": hist, "ink": ink.round(2).tolist(), "strokes_mm": [s.tolist() for s in mon.strokes] if mon else None, **(sup.summary() if sup else {})}
src.with_suffix(".monitor.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
print("[fake-monitor] coverage", rep["true_coverage"], "missing per stroke", rep["true_missing_per_stroke"], "| exec", [h["state"] for h in hist], flush=True)
