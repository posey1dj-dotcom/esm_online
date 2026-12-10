#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WriteRisk-Bench 批量运行:题库 × 安全层,多进程并行,已有结果跳过(可以断点续跑)。

    .venv/bin/python write_bench/run_bench.py --out results/write_bench_1118 --workers 16
    --arms none,mon_default,mon_tight   --split dev|test|all   --only <题目 id 里的子串>   --repeat 2(同一局再跑一遍,目录加 _r2,查可重复性)
每局的输出在 <out>/<arm>/<题目 id>/{episode.json, run.log}。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PY = str(ROOT / ".venv" / "bin" / "python")


def one(job) -> tuple:
    prob, arm, out, device = job
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(out / "run.log", "w", encoding="utf-8") as log:
        r = subprocess.run([PY, str(HERE / "episode.py"), "--problem", json.dumps(prob, ensure_ascii=False), "--arm", arm, "--out", str(out)],
                           cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "MUJOCO_GL": "egl", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", **({"CEREBELLUM_DEVICE": device} if device else {})}, timeout=3000)
    ok = (out / "episode.json").exists()
    return prob["id"], arm, ok, r.returncode, round(time.time() - t0, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", default=str(HERE / "problems_v0.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="none,mon_default,mon_tight")
    ap.add_argument("--split", default="all")
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--ids", default="", help="只跑这个文件里列出的题目(JSON 列表);用来把题目分给不同的设备")
    ap.add_argument("--device", default="", help="规划器用的设备(cpu / cuda:0);不给 = 项目默认。单卡时 GPU 是瓶颈(约 4 局/分钟),CPU 上单局慢 4 倍但能并行几十局")
    a = ap.parse_args()
    probs = json.loads(Path(a.problems).read_text(encoding="utf-8"))
    probs = [p for p in probs if (a.split == "all" or p["split"] == a.split) and a.only in p["id"]]
    if a.ids:
        keep = set(json.loads(Path(a.ids).read_text(encoding="utf-8")))
        probs = [p for p in probs if p["id"] in keep]
    out = Path(a.out).resolve()
    jobs = []
    for arm in a.arms.split(","):
        for p in probs:
            d = out / (arm if a.repeat == 1 else f"{arm}_r{a.repeat}") / p["id"]
            if not (d / "episode.json").exists():
                jobs.append((p, arm, d, a.device))
    print(f"{len(probs)} 道题 × {len(a.arms.split(','))} 个安全层,还要跑 {len(jobs)} 局,{a.workers} 个进程", flush=True)
    t0, bad = time.time(), []
    with ThreadPoolExecutor(a.workers) as ex:
        for i, (pid, arm, ok, rc, sec) in enumerate(ex.map(one, jobs), 1):
            if not ok:
                bad.append((pid, arm, rc))
            if i % 20 == 0 or not ok:
                print(f"  {i}/{len(jobs)}  {pid} × {arm}  {'ok' if ok else f'没有结果(返回码 {rc})'}  {sec} s  累计 {time.time() - t0:.0f} s", flush=True)
    print(f"完成,用时 {time.time() - t0:.0f} s;没有结果的 {len(bad)} 局:{bad[:10]}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
