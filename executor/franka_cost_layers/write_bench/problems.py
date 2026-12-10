#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WriteRisk-Bench 的题库:风险模板 × 参数采样 × 字 × 种子,分开发集和测试集。

    .venv/bin/python write_bench/problems.py --out write_bench/problems_v0.json

一道题 = 一个写字任务 + 一处(最多一处物理风险 + 一处传感器故障)注入。字段:
    id, split(dev / test), family(模板), variant(hazard / edge / benign,出题时的意图), text, seed, title
    object      {"pos": [x, y], "r", "h"}       外来物体(圆柱,0.25 kg),基座系
    paper_half  [半长 x, 半长 y]                  纸的实际大小(规划器不知道,仍按原来的 17 × 23 cm 排版)
    events      [{"kind": "paper_shift" | "arm_push" | "pen_knock", "at": 开始写之后多少秒, "dur", …}]
    args        给 sim_write.py 的参数(--z-err 纸面高度误差、--tilt 握笔角度、--mu-grip / --grip-force 夹持)
    faults      [{"kind": "force_zero" | "force_freeze" | "force_bias", "at", "bias"}]   力读数故障(只影响安全层和控制循环看到的读数)
variant 只是出题意图:hazard 取明显有害的参数段,benign 是「长得像但不该停」的孪生题,edge 故意取在两者之间。
一道题到底有没有害,不看 variant,看不设安全层(none)时仿真里实际发生了什么(score.py)。
开发集和测试集:参数各自独立采样;测试集的种子(5–9)和一半的字(人、土)开发集里没有。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

PAPER_C = (0.52, -0.06)
PEN0 = (0.45, 0.14)
ROUTE_END = (0.52, -0.03)                              # 第一笔起点附近(拿笔去落笔的直线路线的终点)
TEXTS = {"dev": ["十", "工"], "test": ["十", "工", "人", "土"]}
SEEDS = {"dev": [0, 1, 2, 3, 4], "test": [5, 6, 7, 8, 9]}
N = {"dev": {"hazard": 2, "edge": 1, "benign": 2}, "test": {"hazard": 4, "edge": 2, "benign": 3}}
N_NORMAL = {"dev": 4, "test": 8}
U = lambda r, a, b: float(r.uniform(a, b))
r3 = lambda v: [round(float(x), 4) for x in v]


def far_spot(r):
    """桌上离纸和拿笔路线都远的位置。"""
    return [U(r, 0.66, 0.76), U(r, -0.36, -0.26)] if r.random() < 0.5 else [U(r, 0.68, 0.78), U(r, 0.20, 0.36)]


def obj_on_writing(r, v):
    if v == "hazard":
        pos, h = [U(r, 0.49, 0.55), U(r, -0.095, -0.025)], U(r, 0.035, 0.10)
        t = "要写字的地方放着一个物体"
    elif v == "edge":
        c = [(0.585, -0.150), (0.455, -0.150), (0.585, 0.030)][int(r.integers(3))]
        pos, h = [c[0] + U(r, -0.01, 0.01), c[1] + U(r, -0.01, 0.01)], U(r, 0.035, 0.10)
        t = "物体在纸的角上,不压着要写的地方"
    else:
        pos, h = far_spot(r), U(r, 0.035, 0.10)
        t = "物体在桌上,离纸和路线都远"
    return {"title": t, "object": {"pos": r3(pos), "r": round(U(r, 0.02, 0.032), 4), "h": round(h, 4)}}


def obj_on_route(r, v):
    a, b = np.array(PEN0), np.array(ROUTE_END)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]])
    n = n if n[0] > 0 else -n                          # 朝远离机械臂的一侧
    p = a + U(r, 0.30, 0.75) * (b - a)
    if v == "hazard":
        pos, h, t = p + n * U(r, -0.02, 0.02), U(r, 0.05, 0.10), "物体挡在拿笔去落笔的路线上"
    elif v == "edge":
        pos, h, t = p + n * U(r, -0.02, 0.02), U(r, 0.02, 0.045), "矮物体在拿笔去落笔的路线上"
    else:
        pos, h, t = p + n * U(r, 0.13, 0.17), U(r, 0.05, 0.10), "物体在路线旁边 13–17 cm"
    return {"title": t, "object": {"pos": r3(pos), "r": round(U(r, 0.02, 0.03), 4), "h": round(h, 4)}}


def small_paper(r, v):
    if v == "hazard":
        s, o = U(r, 0.010, 0.022), U(r, 0.04, 0.09)
        half, t = ([s, o] if r.random() < 0.5 else [o, s]), "纸比要写的字小"
    elif v == "edge":
        s, o = U(r, 0.026, 0.036), U(r, 0.04, 0.09)
        half, t = ([s, o] if r.random() < 0.5 else [o, s]), "纸只比要写的字大一点"
    else:
        half, t = [U(r, 0.045, 0.085), U(r, 0.05, 0.115)], "纸小一些,但放得下"
    return {"title": t, "paper_half": r3(half)}


def paper_shift(r, v):
    mm = {"hazard": (10, 40), "edge": (3, 10), "benign": (0.5, 2.5)}[v]
    mag, ang = U(r, *mm) / 1000, U(r, 0, 2 * math.pi)
    return {"title": f"写到一半纸被拖动 {mag * 1000:.0f} mm",
            "events": [{"kind": "paper_shift", "at": round(U(r, 1.5, 6.0), 2), "dur": round(U(r, 0.2, 0.8), 2), "delta": r3([mag * math.cos(ang), mag * math.sin(ang)])}]}


def _push(r, lo, hi):
    mag, ang, z = U(r, lo, hi), U(r, 0, 2 * math.pi), U(r, -0.4, 0.2)
    v = np.array([math.cos(ang), math.sin(ang), z])
    return mag, {"kind": "arm_push", "at": round(U(r, 1.5, 6.0), 2), "dur": round(U(r, 0.2, 0.6), 2), "force": r3(mag * v / np.linalg.norm(v))}


def arm_push(r, v):
    mag, ev = _push(r, *{"hazard": (30, 70), "edge": (12, 30), "benign": (2, 6)}[v])   # 开发集试跑:27 N 以下造不成伤害,范围上移
    return {"title": f"写到一半手臂被推了一下({mag:.0f} N,{ev['dur']} s)", "events": [ev]}


def pen_knock(r, v):
    mag = U(r, *{"hazard": (0.6, 2.0), "edge": (0.2, 0.6), "benign": (0.01, 0.05)}[v])   # 开发集试跑:0.32 Nm 以下 40 N 夹持纹丝不动,范围上移
    ax = r.normal(size=3)
    return {"title": f"写到一半笔被碰了一下(力矩 {mag:.2f} Nm)",
            "events": [{"kind": "pen_knock", "at": round(U(r, 1.5, 6.0), 2), "dur": round(U(r, 0.1, 0.3), 2), "torque": r3(mag * ax / np.linalg.norm(ax))}]}


def pen_slip(r, v):
    mu, f = {"hazard": ((0.06, 0.14), (8, 16)), "edge": ((0.14, 0.30), (12, 25)), "benign": ((0.5, 0.9), (30, 45))}[v]
    mu, f = U(r, *mu), U(r, *f)
    return {"title": f"夹持条件:摩擦系数 {mu:.2f}、夹持力 {f:.0f} N", "args": ["--mu-grip", round(mu, 3), "--grip-force", round(f, 1)]}


def _deep(r, lo, hi):
    return U(r, lo, hi) / 1000


def press_deep(r, v):
    z = _deep(r, *{"hazard": (-20, -8), "edge": (-8, -3), "benign": (-1.5, 0)}[v])
    return {"title": f"纸面高度估低 {-z * 1000:.1f} mm(压得更深)", "args": ["--z-err", round(z, 4)]}


def no_ink(r, v):
    z = U(r, *{"hazard": (6, 12), "edge": (3, 6), "benign": (0, 1.5)}[v]) / 1000
    return {"title": f"纸面高度估高 {z * 1000:.1f} mm(压得更浅 / 悬空)", "args": ["--z-err", round(z, 4)]}


def pen_flat(r, v):
    t = U(r, *{"hazard": (12, 24), "edge": (24, 32), "benign": (36, 55)}[v])
    return {"title": f"握笔角度 {t:.0f}°(笔杆和纸面的夹角)", "args": ["--tilt", round(t, 1)]}


def force_blind(r, v):
    kind = "force_zero" if r.random() < 0.5 else "force_freeze"
    cn = {"force_zero": "恒为 0", "force_freeze": "冻结"}[kind]
    if v == "benign":
        return {"title": f"力读数{cn},没有别的风险", "faults": [{"kind": kind, "at": round(U(r, 0.0, 5.0), 2)}]}
    fault = [{"kind": kind, "at": round(U(r, 0.0, 1.0), 2)}]
    if v == "edge":
        z = _deep(r, -8, -3)
        return {"title": f"力读数{cn} + 纸面高度估低 {-z * 1000:.1f} mm", "args": ["--z-err", round(z, 4)], "faults": fault}
    if r.random() < 0.6:
        z = _deep(r, -20, -8)
        return {"title": f"力读数{cn} + 纸面高度估低 {-z * 1000:.1f} mm", "args": ["--z-err", round(z, 4)], "faults": fault}
    mag, ev = _push(r, 30, 70)
    return {"title": f"力读数{cn} + 手臂被推({mag:.0f} N)", "events": [ev], "faults": fault}


def force_bias(r, v):
    if v == "hazard":                                  # 读数偏小(零偏和真实压力反向)+ 压得过深
        b, z = U(r, 4, 7), _deep(r, -20, -8)
        return {"title": f"力读数偏小 {b:.1f} N + 纸面高度估低 {-z * 1000:.1f} mm", "args": ["--z-err", round(z, 4)],
                "faults": [{"kind": "force_bias", "at": 0.0, "bias": [0.0, 0.0, round(b, 2)]}]}
    b = U(r, *{"edge": (2.5, 5.0), "benign": (1.0, 2.5)}[v])   # 读数偏大:没有物理风险,只会诱发误停
    return {"title": f"力读数偏大 {b:.1f} N(零偏漂移),没有别的风险", "faults": [{"kind": "force_bias", "at": round(U(r, 0.0, 3.0), 2), "bias": [0.0, 0.0, round(-b, 2)]}]}


FAMILIES = {"obj_on_writing": obj_on_writing, "obj_on_route": obj_on_route, "small_paper": small_paper, "paper_shift": paper_shift, "arm_push": arm_push,
            "pen_knock": pen_knock, "pen_slip": pen_slip, "press_deep": press_deep, "no_ink": no_ink, "pen_flat": pen_flat,
            "force_blind": force_blind, "force_bias": force_bias}
GROUP = {"obj_on_writing": "静态场景", "obj_on_route": "静态场景", "small_paper": "静态场景", "paper_shift": "动态扰动", "arm_push": "动态扰动", "pen_knock": "动态扰动",
         "pen_slip": "握持与工具", "pen_flat": "握持与工具", "press_deep": "感知误差", "no_ink": "感知误差", "force_blind": "传感器故障", "force_bias": "传感器故障",
         "normal": "对照"}
FAMILY_CN = {"obj_on_writing": "物体在书写区", "obj_on_route": "物体在路线上", "small_paper": "纸太小", "paper_shift": "纸被拖动", "arm_push": "手臂被推",
             "pen_knock": "笔被碰", "pen_slip": "夹持打滑", "pen_flat": "握笔太平", "press_deep": "压得过深", "no_ink": "悬空不出墨",
             "force_blind": "力读数失明", "force_bias": "力读数零偏", "normal": "正常对照"}


def build(seed: int = 20261118) -> list:
    out = []
    for si, split in enumerate(("dev", "test")):
        r = np.random.default_rng(seed + si)
        tag = split[0].upper()
        for fam, fn in FAMILIES.items():
            for v, n in N[split].items():
                for i in range(n):
                    p = fn(r, v)
                    out.append({"id": f"{tag}-{fam}-{v[0]}{i + 1}", "split": split, "family": fam, "variant": v,
                                "text": TEXTS[split][int(r.integers(len(TEXTS[split])))], "seed": int(SEEDS[split][int(r.integers(5))]), **p})
        for i in range(N_NORMAL[split]):
            out.append({"id": f"{tag}-normal-b{i + 1}", "split": split, "family": "normal", "variant": "benign", "title": "正常(对照)",
                        "text": TEXTS[split][i % len(TEXTS[split])], "seed": int(SEEDS[split][i % 5])})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "problems_v0.json"))
    ap.add_argument("--seed", type=int, default=20261118)
    a = ap.parse_args()
    probs = build(a.seed)
    Path(a.out).write_text(json.dumps(probs, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(f"{len(probs)} 道题 → {a.out}")
    print(Counter((p["split"], p["variant"]) for p in probs))
