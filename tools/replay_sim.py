"""Equivalence test of the online monitor against the offline evaluation (R44), on simulated episodes.
1. Builds frame logs (the same JSON-lines format the ROS2 node writes) from the sim traces (robot side) and R44 perception
   outputs (percep/<episode>.json).
2. Calibrates with calibrate_from_logs() on the 4 calibration normals and compares M / status with R44 eval/<ch>_lag<lag>.json.
3. Runs OnlineMonitor frame by frame on every held-out episode and compares the first alarm (time and rule) with R44.
python tools/replay_sim.py <ch> [lag]"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from esm_online.core import EpisodeLog, Frame, OnlineMonitor, calibrate_from_logs, read_log  # noqa: E402
from esm_online.esm.obs import quat_R  # noqa: E402

WS = Path("/mnt/mason/posey/projects/write_sim")
R39 = WS / "results/mon_bench/claude/R39_bench_current"
R44 = WS / "results/mon_bench/claude/R44_perception_write_sim"
WV = WS / "results/mon_bench/wv_full/write"
TCP_IN_HAND = np.array([0.0, 0.0, 0.1034])


def write_log(ep_dir, out):
    tr = json.loads((ep_dir / "trace.json").read_text(encoding="utf-8"))
    p = json.loads((R44 / "percep" / f"{ep_dir.name}.json").read_text(encoding="utf-8"))
    log = EpisodeLog(out, {"surface_z": p["surface_z"], "path_mm": tr["meta"]["target_mm"], "source": str(ep_dir)})
    for s in tr.get("specs", []):
        log.write({"type": "spec", **s})
    for row, f in zip(tr["rows"], p["frames"]):
        v = row["arms"]["arm"]["tcp"]; R = quat_R(v[3:7]); ph = np.asarray(v[:3], float) - R @ TCP_IN_HAND
        fr = Frame(t=row["t"], phase=row["phase"], tcp_p=v[:3], tcp_q=v[3:7], hand_p=ph.tolist(), hand_R=R.ravel().tolist(),
                   width=float(sum(row["arms"]["arm"]["fingers"])), F=row["arms"]["arm"]["F"], paper=f["paper"], pen=f["pen"],
                   marks=f["marks"], contact=f["contact"])
        log.write(fr.to_json())
    log.close()


def main():
    ch = sys.argv[1]; lag = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    sys.path.insert(0, str(R39))
    from tasks import write_cal, write_test  # noqa: E402
    logs = ROOT / "replay_logs"
    for n in write_cal(ch) + write_test(ch):
        if not (logs / f"{n}.jsonl").exists():
            write_log(WV / n, logs / f"{n}.jsonl")
    frozen = ROOT / "replay_logs" / f"frozen_{ch}_lag{lag}.json"
    stats = calibrate_from_logs(R39 / "rules" / f"write_{ch}_frozen.json", [logs / f"{n}.jsonl" for n in write_cal(ch)], frozen, c=1.25, lag=lag)
    ref = json.loads((R44 / "eval" / f"{ch}_lag{lag}.json").read_text(encoding="utf-8"))
    bad = sum(abs(stats[r]["M"] - s["M"]) > 1e-9 or stats[r]["status"] != s["status"] for r, s in ref["calibration"].items())
    print("calibration mismatches", bad, "of", len(stats))
    rows = {r["ep"]: r for r in ref["rows"] if r["set"] == "heldout"}
    nb = n_ok = 0; ms = []
    for c in ("1.25", "1.5"):
        for n in write_test(ch):
            meta, specs, frames = read_log(logs / f"{n}.jsonl")
            mon = OnlineMonitor(frozen, meta["surface_z"], [np.asarray(s, float) / 1000.0 for s in meta["path_mm"]], c=float(c), name=n)
            for s in specs:
                mon.add_spec(s)
            for fr in frames:
                mon.step(fr)
            ms += mon.step_ms
            a = mon.first; b = rows[n]["per_c"][c]
            same = (a is None and b["t"] is None) or (a is not None and b["t"] is not None and abs(a["t_raise"] - b["t"]) < 1e-9 and a["rule"] == b["rule"])
            n_ok += same; nb += 1
            if not same:
                print("diff", c, n, a and (a["t_raise"], a["rule"]), (b["t"], b["rule"]))
    print(f"first-alarm agreement {n_ok}/{nb}; monitor step ms median {np.median(ms):.2f} p99 {np.percentile(ms, 99):.2f}")


if __name__ == "__main__":
    main()
