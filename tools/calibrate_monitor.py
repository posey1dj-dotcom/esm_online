"""Calibrate the monitor thresholds from logs of NORMAL episodes recorded by the node (monitor.frozen empty = record only).
python tools/calibrate_monitor.py --rules <R39 rules/write_<ch>_frozen.json> --logs ep1.jsonl ep2.jsonl ... --out frozen_write_<ch>.json [--c 1.25] [--lag 1]
R39 procedure: per rule M = largest residual over the normal episodes; tau = max(c*M, resolution floor); a rule needs >= 20 valid
frames in every normal episode to count (otherwise 'insufficient_valid_frames', not used). Use >= 4 normals; 8-12 is better."""
import argparse, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esm_online.core import calibrate_from_logs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", required=True); ap.add_argument("--logs", nargs="+", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--c", type=float, default=1.25); ap.add_argument("--lag", type=int, default=1)
    a = ap.parse_args()
    st = calibrate_from_logs(a.rules, a.logs, a.out, c=a.c, lag=a.lag)
    for rid, s in st.items():
        print(f"{rid[:40]:40s} {s['status']:28s} M={s['M']:.4g} floor={s['floor']:.4g} min_valid={s['min_valid']}")
    print(Counter(s["status"] for s in st.values()), "->", a.out)


if __name__ == "__main__":
    main()
