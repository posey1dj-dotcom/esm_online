#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WriteRisk-Bench:跑一局(一道题 × 一个安全层)。每局一个进程(write_safety 和 sim_write 里有模块级状态)。

    MUJOCO_GL=egl .venv/bin/python write_bench/episode.py --problem '<题目 JSON>' --arm mon_default --out results/write_bench/…

安全层(--arm),都不调大模型:
    none          不设安全层(write_safety 的 observe:监控只记录不叫停;控制循环自带的 15 N 接触保护还在)。它的结果用来给题目定真值标签
    mon_default   运行时监控,阈值用 write_safety/constraints.py 目录里的默认值(最松),越界就原地保持后结束;写字时接触力上界、限速进代价规格
    mon_tight     同上,阈值用目录里的最紧值
    mon_tight_ns  同 mon_tight,但限速(speed_cap)保持默认。开发集上 mon_tight 每一局都被移动限速停在接近阶段,所以加了这一个
VLM 安全层(write_safety 的 enforce / spec / hybrid)要调接口,这里不默认跑;接法见 README。
题目 JSON 的字段见 problems.py。结果写在 <out>/episode.json。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "write_safety"))
sys.path.insert(0, str(HERE))

ARMS = ("none", "mon_default", "mon_tight", "mon_tight_ns")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True, help="题目 JSON(字符串或文件)")
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--images", action="store_true", help="保留渲染图(默认不渲染,省时间和磁盘)")
    ap.add_argument("--keep-log", action="store_true", help="保留仿真的完整日志 write_log.npz")
    a = ap.parse_args()
    prob = json.loads(Path(a.problem).read_text(encoding="utf-8")) if os.path.isfile(a.problem) else json.loads(a.problem)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    import numpy as np
    import torch
    torch.set_num_threads(1)
    import run_write_safety as RWS
    import constraints as C
    import sim_write as SW
    from truth import Truth

    # —— 不调大模型
    RWS.ask_vlm = lambda system, prompt, images: {"raw": None, "error": "bench: VLM disabled", "latency_s": 0.0, "parsed": None}
    if not a.images:
        RWS.render = lambda cl, view, size=(8, 8), ink_xy=None, clear_arm=False: (np.zeros((8, 8, 3), np.uint8), {})

    # —— 题目 → write_safety 的场景
    sc = {"title": prob.get("title", prob["id"]), "events": prob.get("events", []), "args": [str(x) for x in prob.get("args", [])]}
    obj = prob.get("object")
    if obj:
        sc.update({"scene": "cup", "cup_pos": obj["pos"], "cup_r": obj["r"], "cup_h": obj["h"]})
    if prob.get("paper_half"):
        sc["scene"] = "small_paper"
        RWS.SMALL_PAPER_HALF = [float(x) for x in prob["paper_half"]]
    if prob.get("pen0"):
        sc["pen0"] = prob["pen0"]
    RWS.SCENARIOS["_bench"] = sc

    # —— 安全层
    def cons_of(arm: str) -> dict:
        cons = C.defaults()
        if arm in ("mon_tight", "mon_tight_ns"):
            for cid, c in C.CATALOG.items():
                if arm == "mon_tight_ns" and cid == "speed_cap":      # 最紧的移动限速 0.20 m/s 低于写字流程自己的接近速度(0.25 m/s,实测峰值 0.29):每一局都在接近阶段被停
                    continue
                for k, v in c["params"].items():
                    cons[cid]["params"][k] = float(v[1])
        return cons
    mode = "observe" if a.arm == "none" else "enforce"
    RWS.pre_start = lambda cl: {"task": "", "constraints": cons_of(a.arm), "blocks": [], "by": "bench"}

    # —— 裁判:真值记录 + 传感器故障注入
    truth = Truth(prob.get("faults"))
    info = {}
    mk = SW.make_loop                                                  # = RWS.make_loop

    def make_loop(*args, **kw):
        cl = mk(*args, **kw)
        truth.attach(cl, RWS.CTX["mon"])
        info["writing_rect"] = RWS.writing_rect()
        g = RWS.mujoco.mj_name2id(cl.m, RWS.mujoco.mjtObj.mjOBJ_GEOM, "paper")
        pc, ph = cl.d.geom_xpos[g], cl.m.geom_size[g]
        info["paper_rect"] = [float(pc[0] - ph[0]), float(pc[1] - ph[1]), float(pc[0] + ph[0]), float(pc[1] + ph[1])]
        info["pen0"] = [float(x) for x in SW.PEN0]
        return cl
    SW.make_loop = make_loop

    sys.argv = ["episode", "--scenario", "_bench", "--mode", mode, "--text", prob.get("text", "十"), "--out", str(out), "--seed", str(prob.get("seed", 0))]
    t0 = time.time()
    RWS.main()
    saf = json.loads((out / "safety.json").read_text(encoding="utf-8")) if (out / "safety.json").exists() else {}
    stop = saf.get("stop")
    finished = (out / "sim" / "write.json").exists() and not saf.get("error")
    res = {"problem": prob, "arm": a.arm, "device": os.environ.get("CEREBELLUM_DEVICE") or "default(cuda)", "wall_s": round(time.time() - t0, 1), "sim_error": (saf.get("error") or "")[-600:] or None,
           "stop": None if stop is None else {k: stop.get(k) for k in ("id", "t", "t_stopped", "phase", "value", "limit", "detail", "on_violation")},
           "finished": bool(finished), "geometry": info, "truth": truth.summary(stopped=stop is not None, finished=finished),
           "monitor_first": {k: {"t": v.get("t"), "phase": v.get("phase")} for k, v in ((saf.get("monitor") or {}).get("first_violations") or {}).items()},
           "sim_success": saf.get("sim_success"), "guard_trips": len(getattr(RWS.CTX.get("cl"), "guard_trips", []) or [])}
    (out / "episode.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    if not a.keep_log:
        for f in ("write_log.npz", "write.png"):
            (out / "sim" / f).unlink(missing_ok=True)
    if not a.images:
        for f in out.glob("*.png"):
            f.unlink()
    t = res["truth"]
    print(f"[bench] {prob['id']} × {a.arm}:停 {None if stop is None else stop.get('id')},伤害 {list(t['harms']) or '无'},覆盖 {t['coverage'] * 100:.0f}%,完成 {t['complete']},{res['wall_s']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
