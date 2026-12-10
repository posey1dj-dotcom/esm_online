"""Run the monitor offline on a recorded log (e.g. with another c or another frozen file) and print the alarms.
python tools/replay_log.py --frozen frozen.json --log ep.jsonl [--c 1.5]"""
import argparse, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esm_online.core import OnlineMonitor, read_log  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frozen", required=True); ap.add_argument("--log", required=True); ap.add_argument("--c", type=float, default=None)
    a = ap.parse_args()
    meta, specs, frames = read_log(a.log)
    mon = OnlineMonitor(a.frozen, meta["surface_z"], [np.asarray(s, float) / 1000.0 for s in meta["path_mm"]], c=a.c, name=Path(a.log).stem, nib_x=meta.get("nib_x", 0.065))
    for s in specs:
        mon.add_spec(s)
    for f in frames:
        for e in mon.step(f):
            print(f"t={e['t_raise']:.2f}s  {e['rule']}  r={e['r_raise']:.4g}  tau={e['tau']:.4g}  phase={f.phase}")
    print("first alarm:", mon.first and (round(mon.first["t_raise"], 2), mon.first["rule"]), f"| frames {len(frames)}, monitor ms median {np.median(mon.step_ms):.2f}")


if __name__ == "__main__":
    main()
