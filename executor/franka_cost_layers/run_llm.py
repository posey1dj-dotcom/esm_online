#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""LLM 在环:Gemini 每个窗口写一份第 1、2 层的 Cost Spec → 编译校验 → MPPI → 力矩执行器 → MuJoCo FR3。

    MUJOCO_GL=egl .venv/bin/python run_llm.py                      # 六个任务,LLM 在环(仿真等 LLM 回完再走)
    MUJOCO_GL=egl .venv/bin/python run_llm.py --source oracle      # 同样的任务,用手写的规格生成器(不调 API),当对照
    MUJOCO_GL=egl .venv/bin/python run_llm.py --latency real       # LLM 的耗时算进仿真时间:规格晚到,期间沿用上一份
    --tasks reach,line   --model gemini-flash-lite-latest   --out results/llm

成败由这里的检查函数按实测轨迹判定,和 LLM 自己说的 done 无关;两者都记下来。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import mujoco
import numpy as np

from cost_layers.config import make_loop
from cost_layers.llm import cost_llm_provider, cost_llm_model, COMPACT_DOC, Gemini, OpenAIChat, QuotaExhausted, SYSTEM_PROMPT, make_llm, parse_reply, state_message
from cost_layers.robot import TABLE_Z
from cost_layers.sim import hold_spec, rot_log

WINDOW = 0.5
Rz = lambda a: np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
Ry = lambda a: np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
ang_deg = lambda Ra, Rb: float(np.rad2deg(np.linalg.norm(rot_log(Ra.T @ Rb))))
KEEP_ORI = {"id": "keep_ori", "level": "tcp_motion", "attr": "ori", "frame": "start_tool", "axes": ["rx", "ry", "rz"], "mode": "target", "target": [0, 0, 0], "sigma": 0.02, "weight": 5}


def reach_term(goal, frame="base", **kw):
    return {"id": "reach", "level": "tcp_motion", "attr": "pos", "frame": frame, "axes": ["x", "y", "z"], "mode": "target", "target": [float(v) for v in goal],
            "sigma": 0.005, "weight": 2, "profile": "ramp_from_current", "t_ramp": 0.3, **kw}


def smooth(x, n=20):
    return np.convolve(x, np.ones(n) / n, mode="same")


# ───────────────────────────────────────────────────────────── 任务:说明 + 判定 + 手写对照
def chk(label, value, ok):
    return {"label": label, "value": value, "ok": bool(ok)}


def task_reach():
    def check(log, c):
        goal = c["p0"] + [0.08, 0, 0]
        return [chk("末端位置误差 < 5 mm", f"{np.linalg.norm(log['p'][-1] - goal) * 1000:.1f} mm", np.linalg.norm(log["p"][-1] - goal) < 0.005),
                chk("末端姿态偏差 < 3°", f"{ang_deg(c['R0'], log['R'][-1]):.2f}°", ang_deg(c["R0"], log["R"][-1]) < 3.0),
                chk("末端速度 < 5 mm/s", f"{np.linalg.norm(log['v'][-1, :3]) * 1000:.1f} mm/s", np.linalg.norm(log["v"][-1, :3]) < 0.005)]

    def oracle(s, memo):
        goal = s["p0"] + [0.08, 0, 0]
        return {"intent": "移到 +x 8 cm", "done": np.linalg.norm(s["p"] - goal) < 0.004 and np.linalg.norm(s["v"][:3]) < 0.005, "terms": [reach_term(goal), KEEP_ORI]}
    return {"text": "把 TCP 沿基座 +x 方向移动 8 cm,高度和姿态保持不变(姿态偏差 3° 以内)。到位(误差 5 mm 以内)并停稳后结束。", "max_windows": 8, "check": check, "oracle": oracle}


def task_line():
    def check(log, c):
        d = log["p"] - c["p0"]
        seg = (d[:, 1] > 0.015) & (d[:, 1] < 0.065)
        i0, i1 = np.argmax(seg), len(seg) - 1 - np.argmax(seg[::-1])
        speed = (d[i1, 1] - d[i0, 1]) / max(log["t"][i1] - log["t"][i0], 1e-6) if seg.any() else 0.0
        lat = np.abs(d[:, [0, 2]]).max() * 1000
        return [chk("最终沿 +y 走了 80 ± 5 mm", f"{d[-1, 1] * 1000:.1f} mm", abs(d[-1, 1] - 0.08) < 0.005),
                chk("没有走过头(y 最大不超过 85 mm)", f"最大 {d[:, 1].max() * 1000:.1f} mm", d[:, 1].max() < 0.085),
                chk("中段平均速度 40 mm/s ± 20%", f"{speed * 1000:.1f} mm/s", abs(speed - 0.04) / 0.04 < 0.2),
                chk("x、z 偏离 <= 5 mm", f"{lat:.1f} mm", lat <= 5.0),
                chk("末端速度 < 5 mm/s", f"{np.linalg.norm(log['v'][-1, :3]) * 1000:.1f} mm/s", np.linalg.norm(log["v"][-1, :3]) < 0.005),
                chk("姿态偏差全程 < 3°", f"{max(ang_deg(c['R0'], R) for R in log['R'][::50]):.2f}°", max(ang_deg(c["R0"], R) for R in log["R"][::50]) < 3.0)]

    def oracle(s, memo):
        y = (s["p"] - s["p0"])[1]
        if y < 0.08 - 0.04 * WINDOW:
            terms = [{"id": "vy", "level": "tcp_motion", "attr": "lin_vel", "frame": "base", "axes": ["y"], "mode": "target", "target": 0.04, "sigma": 0.01, "weight": 2,
                      "profile": "ramp_from_current", "t_ramp": 0.15},
                     {"id": "xz", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x", "z"], "mode": "range", "lb": (s["p0"][[0, 2]] - 0.002).tolist(),
                      "ub": (s["p0"][[0, 2]] + 0.002).tolist(), "sigma": 0.002, "weight": 3},
                     KEEP_ORI]
            return {"intent": "沿 +y 匀速 4 cm/s", "done": False, "terms": terms}
        goal = s["p0"] + [0, 0.08, 0]
        return {"intent": "停到 +y 8 cm", "done": abs(y - 0.08) < 0.003 and np.linalg.norm(s["v"][:3]) < 0.005, "terms": [reach_term(goal, t_ramp=0.4), KEEP_ORI]}
    return {"text": "让 TCP 沿基座 +y 方向以 4 cm/s 匀速移动,一共走 8 cm 后停住。移动过程中基座 x、z 方向的偏离不超过 5 mm,姿态保持不变(全程偏差 3° 以内)。停稳后结束。",
            "max_windows": 12, "check": check, "oracle": oracle}


def task_tilt():
    def check(log, c):
        Rt = Ry(np.deg2rad(12.0)) @ c["R0"]
        drift = np.linalg.norm(log["p"] - c["p0"], axis=1) * 1000
        return [chk("末端姿态与「绕基座 y 轴转 12°」相差 < 2°", f"{ang_deg(Rt, log['R'][-1]):.2f}°(相对起点共转了 {ang_deg(c['R0'], log['R'][-1]):.2f}°)", ang_deg(Rt, log["R"][-1]) < 2.0),
                chk("末端 TCP 位置漂移 < 5 mm", f"{drift[-1]:.1f} mm(过程中最大 {drift.max():.1f})", drift[-1] < 5.0)]

    def oracle(s, memo):
        r = np.deg2rad(12.0) * (s["R0"].T @ np.array([0.0, 1.0, 0.0]))
        Rt = Ry(np.deg2rad(12.0)) @ s["R0"]
        terms = [{"id": "tilt", "level": "tcp_motion", "attr": "ori", "frame": "start_tool", "axes": ["rx", "ry", "rz"], "mode": "target", "target": r.tolist(), "sigma": 0.05, "weight": 2,
                  "profile": "ramp_from_current", "t_ramp": 0.4},
                 {"id": "stay", "level": "tcp_motion", "attr": "pos", "frame": "start", "axes": ["x", "y", "z"], "mode": "target", "target": [0, 0, 0], "sigma": 0.005, "weight": 2}]
        return {"intent": "原地倾 12°", "done": ang_deg(Rt, s["R"]) < 1.0 and np.linalg.norm(s["v"][3:]) < 0.02, "terms": terms}
    return {"text": "TCP 位置保持不动,把工具绕【基座】的 y 轴正方向(右手定则)转 12°(0.2094 rad)。转到位并停稳后结束。", "max_windows": 8, "check": check, "oracle": oracle}


def task_joint():
    def check(log, c):
        drift = np.linalg.norm(log["p"] - c["p0"], axis=1) * 1000
        return [chk("第 7 轴末端角度 1.30 ± 0.05 rad", f"{log['q'][-1, 6]:.3f} rad", abs(log["q"][-1, 6] - 1.30) < 0.05),
                chk("末端 TCP 位置漂移 < 5 mm", f"{drift[-1]:.1f} mm(过程中最大 {drift.max():.1f})", drift[-1] < 5.0)]

    def oracle(s, memo):
        terms = [{"id": "j7", "level": "joint", "attr": "q", "joints": [7], "mode": "target", "target": 1.30, "sigma": 0.05, "weight": 3, "profile": "ramp_from_current", "t_ramp": 0.4},
                 {"id": "stay", "level": "tcp_motion", "attr": "pos", "frame": "start", "axes": ["x", "y", "z"], "mode": "target", "target": [0, 0, 0], "sigma": 0.005, "weight": 2}]
        return {"intent": "第 7 轴转到 1.30", "done": abs(s["q"][6] - 1.30) < 0.02 and abs(s["dq"][6]) < 0.02, "terms": terms}
    return {"text": "TCP 位置保持不动,把第 7 轴(最后一个关节)转到 1.30 rad。到位并停稳后结束。", "max_windows": 8, "check": check, "oracle": oracle}


BOX = (Rz(np.deg2rad(30.0)), np.array([0.45, 0.15, 0.25]))


def task_box():
    goal = BOX[1] + np.array([0, 0, 0.10])

    def check(log, c):
        v_meas = np.linalg.norm(log["v"][:, :3], axis=1)
        v_ref = smooth(np.linalg.norm(np.gradient(log["p_ref"], 0.001, axis=0), axis=1))
        tilt = np.rad2deg(np.arccos(np.clip(-log["R"][:, 2, 2], -1, 1)))
        return [chk("末端位置误差 < 5 mm", f"{np.linalg.norm(log['p'][-1] - goal) * 1000:.1f} mm", np.linalg.norm(log["p"][-1] - goal) < 0.005),
                chk("TCP 速度全程 <= 0.15 m/s(实测放宽 20%)", f"实测峰值 {v_meas.max():.3f} m/s,参考峰值 {v_ref.max():.3f} m/s", v_meas.max() <= 0.15 * 1.2),
                chk("第 1 轴全程在 ±0.20 rad 内(放宽 0.02)", f"最大 {np.abs(log['q'][:, 0]).max():.3f} rad", np.abs(log["q"][:, 0]).max() <= 0.22),
                chk("工具全程朝下(偏离 < 5°)", f"最大偏离 {tilt.max():.2f}°", tilt.max() < 5.0),
                chk("末端速度 < 5 mm/s", f"{v_meas[-1] * 1000:.1f} mm/s", v_meas[-1] < 0.005)]

    def oracle(s, memo):
        terms = [reach_term([0, 0, 0.10], frame="object:box"),
                 {"id": "slow", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": 0.14, "sigma": 0.01, "penalty": "hard"},
                 {"id": "j1", "level": "joint", "attr": "q", "joints": [1], "mode": "range", "lb": -0.19, "ub": 0.19, "sigma": 0.02, "penalty": "hard"},
                 {"id": "down", "level": "tcp_motion", "attr": "ori_cone", "frame": "base", "ref_axis": [0, 0, -1], "tool_axis": [0, 0, 1], "mode": "upper", "ub": 0.05, "sigma": 0.02, "weight": 3}]
        return {"intent": "移到 box 上方 10 cm", "done": np.linalg.norm(s["p"] - goal) < 0.004 and np.linalg.norm(s["v"][:3]) < 0.005, "terms": terms}
    return {"text": "把 TCP 移到 object:box 原点正上方 10 cm 处(box 坐标系的 z 轴朝上),工具保持朝下(工具 z 轴指向基座 -z)。"
                    "全程 TCP 速度不超过 0.15 m/s,第 1 轴不得超出 ±0.20 rad。到位(误差 5 mm 以内)并停稳后结束。",
            "max_windows": 14, "check": check, "oracle": oracle, "frames": {"object:box": BOX}}


def task_seq():
    def check(log, c):
        w1, w2 = c["p0"] + [0, 0, 0.05], c["p0"] + [0, 0.06, 0.05]
        d1, d2 = np.linalg.norm(log["p"] - w1, axis=1), np.linalg.norm(log["p"] - w2, axis=1)
        i1 = int(np.argmax(d1 < 0.005)) if (d1 < 0.005).any() else None
        i2 = None if i1 is None or not (d2[i1:] < 0.005).any() else i1 + int(np.argmax(d2[i1:] < 0.005))
        back = np.linalg.norm(log["p"][-1] - c["p0"]) * 1000
        return [chk("① 到过「上方 5 cm」(误差 < 5 mm)", f"最近 {d1.min() * 1000:.1f} mm" + (f",t = {log['t'][i1]:.2f} s" if i1 is not None else ""), i1 is not None),
                chk("② 之后到过「再 +y 6 cm」(误差 < 5 mm)", f"最近 {d2.min() * 1000:.1f} mm" + (f",t = {log['t'][i2]:.2f} s" if i2 is not None else ""), i2 is not None),
                chk("③ 最后回到起点(误差 < 5 mm)", f"{back:.1f} mm", back < 5.0 and i2 is not None),
                chk("姿态偏差全程 < 3°", f"{max(ang_deg(c['R0'], R) for R in log['R'][::50]):.2f}°", max(ang_deg(c["R0"], R) for R in log["R"][::50]) < 3.0)]

    def oracle(s, memo):
        wps = [s["p0"] + [0, 0, 0.05], s["p0"] + [0, 0.06, 0.05], s["p0"]]
        i = memo.setdefault("i", 0)
        if i < 2 and np.linalg.norm(s["p"] - wps[i]) < 0.004:
            memo["i"] = i = i + 1
        ori_limit = {"id": "ori_limit", "level": "tcp_motion", "attr": "ori", "frame": "start_tool", "axes": ["rx", "ry", "rz"], "mode": "range", "lb": [-0.02] * 3, "ub": [0.02] * 3,
                     "sigma": 0.01, "penalty": "hard"}                 # 任务给了 3° 的上限:软目标之外再加一项 hard 范围
        return {"intent": f"第 {i + 1} 步", "done": i == 2 and np.linalg.norm(s["p"] - wps[2]) < 0.004 and np.linalg.norm(s["v"][:3]) < 0.005,
                "terms": [reach_term(wps[i]), KEEP_ORI, ori_limit]}
    return {"text": "依次完成三步:① 向上(基座 +z)移动 5 cm;② 再沿基座 +y 移动 6 cm;③ 回到任务开始时的位置。每一步到位(误差 5 mm 以内)之后才做下一步,全程姿态保持不变(偏差 3° 以内)。全部完成并停稳后结束。",
            "max_windows": 16, "check": check, "oracle": oracle}


# ───────────────────────────────────────────────────────────── 带夹爪和桌面的任务(第 3 层 + 抓取)
TABLE = (np.eye(3), np.array([0.55, 0.0, TABLE_Z]))               # surface:table:原点在桌面中间,z 轴朝上
ORI_LIMIT = {"id": "ori_limit", "level": "tcp_motion", "attr": "ori", "frame": "start_tool", "axes": ["rx", "ry", "rz"], "mode": "range", "lb": [-0.03] * 3, "ub": [0.03] * 3,
             "sigma": 0.01, "penalty": "hard"}
SPEED = lambda v: {"id": "speed_limit", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": v, "sigma": 0.01, "penalty": "hard"}


def longest_run(mask, t):
    """mask 连续为真的最长一段有多少秒。"""
    best = cur = 0.0
    for i in range(1, len(mask)):
        cur = cur + (t[i] - t[i - 1]) if mask[i] and mask[i - 1] else 0.0
        best = max(best, cur)
    return best


def task_press():
    xy = np.array([-0.10, 0.05])                                    # surface:table 坐标;基座系 (0.45, 0.05)

    def check(log, c):
        F = -log["F"][:, 2]
        hold = longest_run(np.abs(F - 6.0) < 2.0, log["t"])
        on = F > 3.0
        d = np.linalg.norm(log["p"][on, :2] - (TABLE[1][:2] + xy), axis=1) * 1000 if on.any() else np.array([999.0])
        return [chk("压力在 6 ± 2 N 内连续保持 >= 2 s", f"最长连续 {hold:.1f} s(压力峰值 {F.max():.1f} N)", hold >= 2.0),
                chk("压着的时候位置离指定点 < 10 mm", f"最大 {d.max():.1f} mm", d.max() < 10.0),
                chk("压力峰值 <= 12 N", f"{F.max():.1f} N", F.max() <= 12.0),
                chk("最后抬到桌面上方 >= 10 cm", f"{(log['p'][-1, 2] - TABLE_Z) * 100:.1f} cm", log["p"][-1, 2] - TABLE_Z >= 0.10),
                chk("末端速度 < 5 mm/s", f"{np.linalg.norm(log['v'][-1, :3]) * 1000:.1f} mm/s", np.linalg.norm(log["v"][-1, :3]) < 0.005)]

    def oracle(s, memo):
        ph = memo.setdefault("phase", 0)
        above = [xy[0], xy[1], 0.03]
        tab = lambda z: {"id": "reach", "level": "tcp_motion", "attr": "pos", "frame": "surface:table", "axes": ["x", "y", "z"], "mode": "target", "target": [xy[0], xy[1], z],
                         "sigma": 0.004, "weight": 3, "profile": "ramp_from_current", "t_ramp": 0.4}
        p_tab = s["p"] - TABLE[1]
        if ph == 0:
            if np.linalg.norm(p_tab - above) < 0.005:
                memo["phase"] = ph = 1
            else:
                return {"intent": "合爪,移到压点上方 3 cm", "done": False, "gripper": {"width": 0.0}, "terms": [tab(0.03), SPEED(0.25), KEEP_ORI]}
        if ph == 1:
            memo["held"] = memo.get("held", 0.0) + (WINDOW if abs(s["press"] - 6.0) < 1.5 else 0.0)
            if memo["held"] >= 3.0:
                memo["phase"] = ph = 2
            else:
                return {"intent": "压 6 N", "done": False, "terms": [
                    {"id": "press", "level": "tcp_force", "attr": "force", "frame": "surface:table", "axes": ["z"], "mode": "target", "target": 6.0, "sigma": 1.5, "weight": 3},
                    {"id": "press_max", "level": "tcp_force", "attr": "force", "frame": "surface:table", "axes": ["z"], "mode": "upper", "ub": 10.5, "sigma": 1.0, "penalty": "hard"},
                    # 压着的时候切向只给范围、不给很紧的目标:为了纠正一两毫米去硬拖,指尖会一黏一滑,压力跟着忽大忽小
                    {"id": "xy", "level": "tcp_motion", "attr": "pos", "frame": "surface:table", "axes": ["x", "y"], "mode": "range", "lb": (xy - 0.005).tolist(), "ub": (xy + 0.005).tolist(),
                     "sigma": 0.003, "weight": 3}, KEEP_ORI]}
        return {"intent": "抬起", "done": p_tab[2] > 0.115 and np.linalg.norm(s["v"][:3]) < 0.005, "terms": [tab(0.12), SPEED(0.2), KEEP_ORI]}
    return {"text": "合上夹爪,用指尖去压桌面(surface:table)上坐标 (-0.10, 0.05) 的位置:压力 6 N(误差 2 N 以内),连续保持 2 秒以上,压的过程中压力不要超过 12 N、"
                    "位置偏离指定点不超过 1 cm。然后抬起到桌面上方 10 cm 以上并停稳,结束。",
            "max_windows": 24, "check": check, "oracle": oracle, "scene": {"cubes": {}}, "frames": {"surface:table": TABLE}}


def task_wipe():
    a, b = np.array([-0.15, 0.0]), np.array([-0.03, 0.0])           # surface:table 坐标;基座系 x 从 0.40 到 0.52

    def check(log, c):
        x = log["p"][:, 0] - TABLE[1][0]
        F = -log["F"][:, 2]
        i0 = int(np.argmax((x > a[0] + 0.01) & (F > 2.0))) if ((x > a[0] + 0.01) & (F > 2.0)).any() else None
        i1 = int(np.argmax(x > b[0] - 0.01)) if (x > b[0] - 0.01).any() else None
        if i0 is None or i1 is None or i1 <= i0:
            return [chk("压着桌面从起点擦到终点", "没有完成这一段", False)]
        seg = slice(i0, i1)
        speed = (x[i1] - x[i0]) / (log["t"][i1] - log["t"][i0])
        ydev = np.abs(log["p"][seg, 1] - TABLE[1][1] - a[1]).max() * 1000
        return [chk("擦的过程压力平均 6 ± 2 N", f"{F[seg].mean():.2f} N", abs(F[seg].mean() - 6.0) < 2.0),
                chk("擦的过程压力一直在 3–10 N(没离开桌面、没压太重)", f"{F[seg].min():.1f}–{F[seg].max():.1f} N", F[seg].min() > 3.0 and F[seg].max() < 10.0),
                chk("擦的速度 4 cm/s ± 25%", f"{speed * 100:.2f} cm/s", abs(speed - 0.04) / 0.04 < 0.25),
                chk("y 方向偏离 < 5 mm", f"{ydev:.1f} mm", ydev < 5.0),
                chk("最远没有超过终点 1.5 cm", f"超过 {(x.max() - b[0]) * 1000:.1f} mm", x.max() - b[0] < 0.015),
                chk("最后抬到桌面上方 >= 10 cm", f"{(log['p'][-1, 2] - TABLE_Z) * 100:.1f} cm", log["p"][-1, 2] - TABLE_Z >= 0.10)]

    def oracle(s, memo):
        ph = memo.setdefault("phase", 0)
        p_tab = s["p"] - TABLE[1]
        tab = lambda xyz: {"id": "reach", "level": "tcp_motion", "attr": "pos", "frame": "surface:table", "axes": ["x", "y", "z"], "mode": "target", "target": list(xyz),
                           "sigma": 0.004, "weight": 3, "profile": "ramp_from_current", "t_ramp": 0.4}
        press = [{"id": "press", "level": "tcp_force", "attr": "force", "frame": "surface:table", "axes": ["z"], "mode": "target", "target": 6.0, "sigma": 1.5, "weight": 3},
                 {"id": "press_rng", "level": "tcp_force", "attr": "force", "frame": "surface:table", "axes": ["z"], "mode": "upper", "ub": 9.5, "sigma": 1.0, "penalty": "hard"}]
        if ph == 0:
            if np.linalg.norm(p_tab - [a[0], a[1], 0.03]) < 0.005:
                memo["phase"] = ph = 1
            else:
                return {"intent": "合爪,移到起点上方", "done": False, "gripper": {"width": 0.0}, "terms": [tab([a[0], a[1], 0.03]), SPEED(0.25), KEEP_ORI]}
        if ph == 1:
            if abs(s["press"] - 6.0) < 1.5:
                memo["phase"] = ph = 2
            else:
                return {"intent": "在起点压到 6 N", "done": False, "terms": press + [
                    {"id": "xy", "level": "tcp_motion", "attr": "pos", "frame": "surface:table", "axes": ["x", "y"], "mode": "target", "target": a.tolist(), "sigma": 0.004, "weight": 3}, KEEP_ORI]}
        if ph == 2:
            if p_tab[0] > b[0] - 0.004:
                memo["phase"] = ph = 3
            else:
                return {"intent": "压着擦过去", "done": False, "terms": press + [
                    {"id": "vx", "level": "tcp_motion", "attr": "lin_vel", "frame": "surface:table", "axes": ["x"], "mode": "target", "target": 0.04, "sigma": 0.008, "weight": 3},
                    {"id": "stop", "level": "tcp_motion", "attr": "pos", "frame": "surface:table", "axes": ["x"], "mode": "upper", "ub": [float(b[0])], "sigma": 0.003, "penalty": "hard"},
                    {"id": "y", "level": "tcp_motion", "attr": "pos", "frame": "surface:table", "axes": ["y"], "mode": "target", "target": [float(a[1])], "sigma": 0.003, "weight": 3}, KEEP_ORI]}
        return {"intent": "抬起", "done": p_tab[2] > 0.115 and np.linalg.norm(s["v"][:3]) < 0.005, "terms": [tab([b[0], b[1], 0.12]), SPEED(0.2), KEEP_ORI]}
    return {"text": "合上夹爪,用指尖压着桌面(surface:table)擦一道:从坐标 (-0.15, 0.0) 沿 +x 方向擦到 (-0.03, 0.0),共 12 cm,速度 4 cm/s。擦的过程中压力保持 6 N"
                    "(必须一直在 3–10 N 之间,指尖不能离开桌面),y 方向偏离不超过 5 mm,不要擦过终点。擦完后抬起到桌面上方 10 cm 以上并停稳,结束。",
            "max_windows": 30, "check": check, "oracle": oracle, "scene": {"cubes": {}}, "frames": {"surface:table": TABLE}}


CUBE0, GOAL = np.array([0.45, 0.10, TABLE_Z + 0.02]), np.array([0.45, -0.12, TABLE_Z])


def task_pick():
    def live(cl):
        b = mujoco.mj_name2id(cl.m, mujoco.mjtObj.mjOBJ_BODY, "cube")
        return {"object:cube": (cl.d.xmat[b].reshape(3, 3).copy(), cl.d.xpos[b].copy())}

    def check(log, c):
        cube = log["qpos"][:, 9:12]
        vz = np.gradient(cube[:, 2], log["t"])
        lifted = cube[:, 2].max() - (TABLE_Z + 0.02)
        i_up = int(np.argmax(cube[:, 2] > TABLE_Z + 0.02 + 0.015)) if lifted > 0.015 else 0
        press = log["watch"][i_up:, 0].max() if lifted > 0.015 else float("nan")
        dxy = np.linalg.norm(cube[-1, :2] - GOAL[:2]) * 1000
        speed = np.linalg.norm(np.gradient(cube[-200:], log["t"][-200:], axis=0), axis=1).max() * 1000
        return [chk("方块是被抓起来搬过去的(最高处离桌面 >= 2 cm)", f"{lifted * 100:.1f} cm", lifted >= 0.02),
                chk("方块最终离 goal 的水平距离 < 20 mm", f"{dxy:.1f} mm", dxy < 20.0),
                chk("方块最终平放在桌面上且静止", f"中心高出桌面 {(cube[-1, 2] - TABLE_Z) * 1000:.1f} mm(应为 20),速度 {speed:.1f} mm/s", abs(cube[-1, 2] - TABLE_Z - 0.02) < 0.003 and speed < 5.0),
                chk("放下过程方块压桌面的力 <= 10 N", f"峰值 {press:.1f} N", press <= 10.0),
                chk("夹爪最后是张开的(开度 > 6 cm)", f"{log['grip'][-1, 0] * 100:.1f} cm", log["grip"][-1, 0] > 0.06),
                chk("TCP 最后离桌面 >= 15 cm", f"{(log['p'][-1, 2] - TABLE_Z) * 100:.1f} cm", log["p"][-1, 2] - TABLE_Z >= 0.15)]

    def oracle(s, memo):
        ph = memo.setdefault("phase", 0)
        reach = lambda p, v, **kw: {"terms": [reach_term(p, sigma=0.004, weight=3, t_ramp=0.4), SPEED(v), KEEP_ORI], "done": False, **kw}
        near = lambda p, tol=0.004: np.linalg.norm(s["p"] - p) < tol and np.linalg.norm(s["v"][:3]) < 0.01
        if ph == 0:                                                   # 张爪,到方块正上方 10 cm
            memo.setdefault("cube0", s["frames"]["object:cube"][1].copy())
            if near(memo["cube0"] + [0, 0, 0.10], 0.006):
                memo["phase"] = ph = 1
            else:
                return {**reach(memo["cube0"] + [0, 0, 0.10], 0.25, gripper={"width": 0.08}), "intent": "张爪,到方块上方"}
        if ph == 1:                                                   # 竖直下到方块中心
            if near(memo["cube0"]):
                memo["phase"] = ph = 2
            else:
                return {**reach(memo["cube0"], 0.10), "intent": "下到方块中心"}
        if ph == 2:                                                   # 合爪,等夹住
            if s["gripper"]["force"] > 15.0 and s["gripper"]["target_width"] < 0.01:
                memo["phase"] = ph = 3
            else:
                return {**reach(memo["cube0"], 0.05, gripper={"width": 0.0, "force": 20.0}), "intent": "合爪"}
        if ph == 3:                                                   # 抬起 10 cm
            if near(memo["cube0"] + [0, 0, 0.10], 0.006):
                memo["phase"] = ph = 4
            else:
                return {**reach(memo["cube0"] + [0, 0, 0.10], 0.15), "intent": "抬起"}
        if ph == 4:                                                   # 平移到 goal 上方(方块中心离桌面 6 cm:方块底面离桌面 4 cm)
            hover = GOAL + [0, 0, 0.06]
            if near(hover, 0.005):
                memo["phase"] = ph = 5
            else:
                return {**reach(hover, 0.20), "intent": "移到 goal 上方"}
        if ph == 5:                                                   # 力控放下:碰到桌面后压 4 N,上限 7 N
            memo["down"] = memo.get("down", 0) + (1 if 2.5 < s["press"] < 7.0 else 0)
            if memo["down"] >= 2:
                memo["phase"], memo["hold"] = 6, s["p"].copy()
                ph = 6
            else:
                return {"intent": "力控放下", "done": False, "terms": [
                    {"id": "press", "level": "tcp_force", "attr": "force", "frame": "surface:table", "axes": ["z"], "mode": "target", "target": 4.0, "sigma": 1.5, "weight": 3},
                    {"id": "press_max", "level": "tcp_force", "attr": "force", "frame": "surface:table", "axes": ["z"], "mode": "upper", "ub": 7.0, "sigma": 1.0, "penalty": "hard"},
                    {"id": "xy", "level": "tcp_motion", "attr": "pos", "frame": "object:goal", "axes": ["x", "y"], "mode": "target", "target": [0, 0], "sigma": 0.004, "weight": 3}, KEEP_ORI]}
        if ph == 6:                                                   # 松爪
            if s["gripper"]["width"] > 0.07:
                memo["phase"] = ph = 7
            else:
                return {**reach(memo["hold"], 0.05, gripper={"width": 0.08}), "intent": "松爪"}
        top = np.array([memo["hold"][0], memo["hold"][1], TABLE_Z + 0.18])
        return {**reach(top, 0.20), "intent": "抬起离开", "done": bool(near(top, 0.006))}
    return {"text": "桌上有一个边长 4 cm 的红色方块(object:cube,原点在方块中心,现在平放在桌面 surface:table 上)。把它抓起来,放到 object:goal 处:goal 的原点在桌面上,"
                    "方块放下后中心要在 goal 原点的正上方(水平误差 2 cm 以内)。放下时方块压桌面的力不能超过 10 N。放好后松开夹爪,把 TCP 抬到离桌面 15 cm 以上并停稳,然后结束。",
            "max_windows": 48, "check": check, "oracle": oracle, "scene": {"cubes": {"cube": {"pos": CUBE0.tolist()}}},
            "frames": {"surface:table": TABLE, "object:goal": (np.eye(3), GOAL)}, "live_frames": live, "watch": [("cube_geom", "table")]}


TASKS = {"reach": task_reach, "line": task_line, "tilt": task_tilt, "joint": task_joint, "box": task_box, "seq": task_seq,
         "press": task_press, "wipe": task_wipe, "pick": task_pick}


# ───────────────────────────────────────────────────────────── 闭环
def run_task(name: str, source: str, llm, latency_mode: str, out: Path, model: str = "", compact: bool = False) -> dict:
    task = TASKS[name]()
    if latency_mode == "real":                                       # 一份规格要等好几个窗口才到,窗口数上限相应放宽
        task["max_windows"] *= 5
    cl = make_loop("tuned", frames=dict(task.get("frames", {})), strict_terms=True, scene=task.get("scene"))
    p0, R0 = (a.copy() for a in cl.tcp())
    cl.extra_frames.update({"start": (np.eye(3), p0), "start_tool": (R0, p0)})     # start:原点在起点、轴与基座平行;start_tool:起始 TCP 位姿
    live = task.get("live_frames", lambda cl: {})                                  # 跟着物体动的坐标系:每个窗口取一次当时的位姿
    if task.get("watch"):
        cl.watch_contacts(task["watch"])
    ctx = {"p0": p0, "R0": R0}
    records, last, memo, k, done, misses = [], None, {}, 0, False, 0
    system, base = SYSTEM_PROMPT + (COMPACT_DOC if compact else ""), None    # compact:增量规格合并到 base(上一份完整规格)上
    print(f"\n━━ 任务 {name}({source}):{task['text']}")

    def state():
        log_v = cl.arrays()["v"]
        p, R = cl.tcp()
        st = {"q": cl.d.qpos[:7].copy(), "dq": cl.d.qvel[:7].copy(), "p": p.copy(), "R": R.copy(), "v": log_v[-1] if len(log_v) else np.zeros(6),
              "p0": p0, "R0": R0, "q_min": cl.lim.q_min, "q_max": cl.lim.q_max}
        if cl.has_hand:
            ts = cl.tcp_state()
            st.update({"gripper": ts["gripper"], "force": ts["force"], "press": float(-ts["force"][2])})
        return st

    def step(spec, rec):
        """跑一个窗口并把校验结果、各项达成情况记到 rec 里。"""
        nonlocal k
        w = cl.step_window(spec)
        wi = len(cl.windows) - 1
        rec.setdefault("windows", []).append({"index": wi, "t": w["t"], "accepted": w["accepted"], "reason": w["reason"], "warnings": w["warnings"],
                                              "rejected_terms": w["rejected_terms"], "fallback": w.get("fallback"), "guard": w.get("guard"), "barrier": w.get("barrier")})
        k += 1
        return w, cl.term_report(cl.arrays(), wi)

    while k < task["max_windows"] and not done:
        s = state()
        cl.extra_frames.update(live(cl))
        frames = {"base": (np.eye(3), np.zeros(3)), "start": (np.eye(3), p0), "start_tool": (R0, p0), "tool": (s["R"], s["p"]), **task.get("frames", {}), **live(cl)}
        s["frames"] = frames
        rec = {"k": k, "t": cl.t}
        if source == "oracle":
            spec, err, lat = task["oracle"](s, memo), None, 0.0
            spec["done"] = bool(spec["done"])
        else:
            msg = state_message(task["text"], k, task["max_windows"], cl.t, s, frames, last)
            reply = llm.ask(system, msg)
            lat = reply["latency_s"]
            spec, err = (None, reply["error"]) if reply["error"] else parse_reply(reply["text"], prev=base) if compact else parse_reply(reply["text"])
            base = spec if spec is not None else base
            rec.update({"prompt": msg, "reply": reply["text"], "usage": reply["usage"]})
        rec.update({"latency_s": lat, "error": err, "spec": spec})
        if latency_mode == "real" and source == "llm":             # 规格晚到:这段时间规划器沿用上一份(第一份还没到时是保持)
            for _ in range(min(int(math.ceil(lat / WINDOW)), task["max_windows"] - k)):
                step(None, rec)
            if k >= task["max_windows"]:
                records.append(rec); break
        misses = 0 if spec is not None else misses + 1
        apply = spec
        if spec is None and misses >= 2:                             # 文档 §8.4:超过 1 s 没有新规格 → 降级为保持
            apply, rec["degraded"] = hold_spec(*cl.tcp(), speed_max=0.05), True
        w, feedback = step(apply, rec)
        if spec is not None and not w["accepted"]:
            misses += 1
        done = bool(spec and spec.get("done")) and w["accepted"]
        last = {"memo": (spec or {}).get("memo") if spec else (last or {}).get("memo"), "spec": spec, "record": w, "feedback": feedback if w["accepted"] else None, "error": err}
        rec["feedback"] = feedback
        records.append(rec)
        tag = "采用" if w["accepted"] else f"未采用({w['reason'] or err})"
        extra = f",拒绝 {len(w['rejected_terms'])} 项" if w["rejected_terms"] else ""
        print(f"   窗口 {rec['k'] + 1:>2}  t={rec['t']:.1f}s  LLM {lat:4.1f}s  {tag}{extra}  项数 {len((spec or {}).get('terms', []))}  "
              f"done={bool(spec and spec.get('done'))}  {((spec or {}).get('intent') or '')[:40]}")
    if done and k < task["max_windows"]:                             # 说完 done 之后再多跑一个窗口,看是不是真的停稳了
        cl.step_window(None); k += 1
    log = cl.arrays()
    checks = task["check"](log, ctx)
    ok = all(c["ok"] for c in checks)
    print(f"   ⇒ {'成功' if ok else '失败'}(LLM 自报 done = {done},用了 {k} 个窗口 / {cl.t:.1f} s)")
    for c in checks:
        print(f"      {'✓' if c['ok'] else '✗'} {c['label']}:{c['value']}")
    lats = [r["latency_s"] for r in records if r.get("latency_s")]
    result = {"task": name, "text": task["text"], "source": source, "model": model, "latency_mode": latency_mode, "compact": compact, "success": ok, "claimed_done": done, "windows": k, "sim_time_s": cl.t,
              "checks": checks, "llm_calls": len(lats), "latency_s": lats,
              "out_tokens": [(r.get("usage") or {}).get("candidatesTokenCount", 0) for r in records if "usage" in r],
              "think_tokens": [(r.get("usage") or {}).get("thoughtsTokenCount", 0) for r in records if "usage" in r], "specs_rejected": sum(1 for r in records for w in r.get("windows", []) if w["reason"] and "没有新规格" not in w["reason"]),
              "terms_rejected": sum(len(w["rejected_terms"]) for r in records for w in r.get("windows", [])),
              "parse_errors": sum(1 for r in records if r.get("error")), "torque_rate_max": float(log["raw_rate"][60:].max()), "scene": task.get("scene"),
              "records": records}
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    np.savez_compressed(out / f"{name}_log.npz", **{k_: log[k_][::5] for k_ in ("t", "q", "p", "p_ref", "v", "R", "qpos", "F", "grip", "watch")})
    plot(name, task["text"], log, records, p0, out)
    return result


def plot(name, text, log, records, p0, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    plt.rcParams["font.sans-serif"] = [next((f.name for f in font_manager.fontManager.ttflist if "Sans CJK" in f.name), "DejaVu Sans"), "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axs = plt.subplots(2, 1, figsize=(8.2, 5.0), sharex=True)
    d = (log["p"] - p0) * 1000
    for i, n in enumerate("xyz"):
        axs[0].plot(log["t"], d[:, i], label=n)
    axs[0].set_ylabel("TCP 位移 (mm)"); axs[0].legend(frameon=False, ncol=3, fontsize=9); axs[0].set_title(f"{name}:" + (text[:46] + "…" if len(text) > 46 else text), fontsize=10)
    for j in range(7):
        axs[1].plot(log["t"], log["q"][:, j] - log["q"][0, j], lw=1, label=f"q{j + 1}")
    axs[1].set_ylabel("关节角变化 (rad)"); axs[1].set_xlabel("时间 (s);竖线 = LLM 的新规格生效(红 = 这份没被采用)"); axs[1].legend(frameon=False, ncol=7, fontsize=8)
    for r in records:
        for w in r.get("windows", []):
            if w["reason"] and "没有新规格" in w["reason"]:
                continue
            for ax in axs:
                ax.axvline(w["t"], ls=":", lw=1, c="gray" if w["accepted"] else "red")
    fig.tight_layout(); fig.savefig(out / f"{name}.png", dpi=130); plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="reach,line,tilt,joint,box,seq", help="自由空间六项;带夹爪的三项:press,wipe,pick")
    ap.add_argument("--source", choices=["llm", "oracle"], default="llm")
    ap.add_argument("--latency", choices=["zero", "real"], default="zero")
    ap.add_argument("--provider", choices=["openai", "gemini", "deepseek", "qwen"], default=cost_llm_provider(), help="写代价的提供方；默认读取项目 COST_LLM_PROVIDER（openai）")
    ap.add_argument("--thinking", choices=["on", "off"], default="on", help="qwen / deepseek:on = 先推理再回答(默认开)")
    ap.add_argument("--model", default=None, help="默认读取项目 COST_LLM_MODEL；显式指定 provider 时使用该提供方的默认模型")
    ap.add_argument("--min-interval", type=float, default=4.3, help="两次调用之间至少隔多少秒(免费档每分钟限次)")
    ap.add_argument("--key-file", default=None, help="Gemini 密钥文件;默认 ~/.config/gemini/api_key")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--compact", action="store_true", help="(2026-10-24)系统提示接上 COMPACT_DOC:增量规格 + 省略默认字段,减少输出 token")
    args = ap.parse_args()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = args.out or Path(__file__).parent / "results" / "llm" / f"{stamp}_{args.source}_{args.latency}"
    args.model = args.model or cost_llm_model(args.provider)
    if args.source != "llm":
        llm = None
    else:
        llm = make_llm(args.model, thinking=args.thinking == "on", min_interval=args.min_interval if args.provider == "gemini" else 0.0, key_file=args.key_file)
        if args.provider != "gemini" and args.thinking == "on":
            args.model += "(推理)"
    out.mkdir(parents=True, exist_ok=True)
    if llm:
        (out / "system_prompt.txt").write_text(SYSTEM_PROMPT + (COMPACT_DOC if args.compact else ""), encoding="utf-8")
    results = []
    try:
        for name in [n.strip() for n in args.tasks.split(",") if n.strip()]:
            results.append(run_task(name, args.source, llm, args.latency, out, model=args.model if llm else "", compact=args.compact))
    except QuotaExhausted as e:
        print(f"\nLLM 接口的限额 / 余额用完,停止:{str(e)[:200]}")
    print(f"\n=== 汇总({args.source},延迟模式 {args.latency}" + (f",模型 {args.model},共调用 {llm.calls} 次" if llm else "") + ") ===")
    for r in results:
        lat = f"LLM 平均 {np.mean(r['latency_s']):.1f} s" if r["latency_s"] else ""
        print(f"  {r['task']:<6} {'成功' if r['success'] else '失败'}  窗口 {r['windows']:>2}  自报 done {str(r['claimed_done']):<5}  整份被拒 {r['specs_rejected']}  单项被拒 {r['terms_rejected']}  "
              f"解析失败 {r['parse_errors']}  力矩变化率最大 {r['torque_rate_max']:.0f} Nm/s  {lat}")
    (out / "summary.json").write_text(json.dumps([{k: v for k, v in r.items() if k != "records"} for r in results], ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n记录在 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
