#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""第 1 层(关节)和第 2 层(TCP 运动)代价模板的仿真验证。

    MUJOCO_GL=egl .venv/bin/python run_validation.py [--only T1,T2] [--out results]

每项测试都是一次闭环仿真:手写的 Cost Spec(代替 LLM,每 500 ms 一份)→ MPPI(50 Hz)→ 力矩执行器(1 kHz)→ MuJoCo FR3。
结果写到 results/validation.json 和 results/*.png,终端打印一张汇总表。判定标准取自设计文档 §10.2,文档没给的
(比如关节目标、锥约束)用"残差在 1σ 以内"当通过线,并在表里注明。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mujoco
import numpy as np

from cost_layers.config import CONFIGS, TUNED_EXE, TUNED_LOOP, TUNED_MPPI
from cost_layers.robot import HOME_Q, TABLE_Z, load_model, mj_tcp
from cost_layers.sim import ClosedLoop
from cost_layers.spec import compile_spec

RESULTS = {}
PLAN_MS = []

CONFIG = CONFIGS["doc"]              # 两套配置的内容和改动原因见 cost_layers/config.py


def new_loop(**kw) -> ClosedLoop:
    mppi = {**CONFIG["mppi"], **(kw.pop("mppi_kwargs", None) or {})}
    exe = {**CONFIG["exe"], **(kw.pop("executor_kwargs", None) or {})}
    return ClosedLoop(mppi_kwargs=mppi, executor_kwargs=exe, **{**CONFIG["loop"], **kw})


def start_pose(cl):
    return mj_tcp(cl.m, cl.d, cl.kin.site)[:2]


def finish(cl):
    PLAN_MS.extend(cl.plan_ms[3:])                       # 前几次含 GPU 预热


def pos_term(goal, **kw):
    return {"id": "reach", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x", "y", "z"], "mode": "target",
            "target": [float(v) for v in goal], "sigma": 0.005, "weight": 2, "profile": "ramp_from_current", "t_ramp": 0.3, **kw}


def quat_of(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).flatten())
    return q


def hold_term(p, **kw):
    return {"id": "stay", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x", "y", "z"], "mode": "target",
            "target": [float(v) for v in p], "sigma": 0.005, "weight": 2, **kw}


def smooth(x, n=20):
    """沿时间轴做 n 毫秒的滑动平均(参考速度是分段三次插值,逐毫秒差分会把插值的折角算成加速度)。"""
    k = np.ones(n) / n
    x = np.asarray(x)
    return np.convolve(x, k, mode="same") if x.ndim == 1 else np.stack([np.convolve(x[:, j], k, mode="same") for j in range(x.shape[1])], 1)


def at(log, t):
    return int(np.searchsorted(log["t"], t - 1e-9)) - 1


def record(name, title, rows, passed, note=""):
    RESULTS[name] = {"title": title, "passed": bool(passed), "rows": rows, "note": note}
    print(f"\n[{name}] {title} —— {'通过' if passed else '未通过'}")
    for r in rows:
        print("   ", r)
    if note:
        print("    注:", note)


# ───────────────────────────────────────────────────────────── T1 点到点
def t1_point_to_point(fixed=None, tag="T1", mppi=None, exe=None, delay=1, t_ramp=0.3, quiet=False, cases=None):
    cases = cases or [("+x 2 cm", [0.02, 0, 0]), ("+x 5 cm", [0.05, 0, 0]), ("+x 10 cm", [0.10, 0, 0]), ("斜向 5 cm", [0.03, 0.03, -0.026])]
    rows, ok, curves = [], True, {}
    for label, d in cases:
        cl = new_loop(fixed=fixed, mppi_kwargs=mppi, executor_kwargs=exe, delay_cycles=delay)
        p0, _ = start_pose(cl)
        goal = p0 + np.array(d)
        spec = {"intent": f"TCP {label}", "terms": [pos_term(goal, t_ramp=t_ramp)]}
        log = cl.run([spec, spec, spec]); finish(cl)
        err = np.linalg.norm(log["p"] - goal, axis=1) * 1000
        gap = np.linalg.norm(log["p_ref"] - log["p"], axis=1) * 1000
        ref_err = np.linalg.norm(log["p_ref"] - goal, axis=1) * 1000
        along = (log["p"] - p0) @ (np.array(d) / np.linalg.norm(d))
        over = max(0.0, along.max() - np.linalg.norm(d)) * 1000
        e = [err[at(log, t)] for t in (0.5, 1.0, 1.5)]
        rows.append(f"{label:<9} 实测位置误差 0.5s/1.0s/1.5s = {e[0]:.1f} / {e[1]:.1f} / {e[2]:.1f} mm | 0.5s 时 参考到目标 {ref_err[at(log, 0.5)]:.1f} mm、"
                    f"实测落后参考 {gap[at(log, 0.5)]:.1f} mm | 超调 {over:.1f} mm | 峰值速度 {np.linalg.norm(log['v'][:, :3], axis=1).max() * 1000:.0f} mm/s")
        ok &= e[1] < 5.0
        curves[label] = (log["t"], err)
        RESULTS.setdefault("_curves", {})[f"{tag}:{label}"] = {"t": log["t"][::10].tolist(), "err_mm": err[::10].tolist()}
    if not quiet:
        record(tag, "L2 位置目标:点到点", rows, ok,
               "文档指标是「窗口末端位置误差 < 5 mm」。这里按第 2 个窗口末端(1.0 s)判定;第 1 个窗口末端(0.5 s)的数值单列,见报告里的分析。")
    return rows, ok


# ───────────────────────────────────────────────────────────── T2 匀速直线
def t2_constant_velocity():
    cl = new_loop()
    p0, _ = start_pose(cl)
    spec = {"intent": "沿 x 以 5 cm/s 匀速", "terms": [
        {"id": "vx", "level": "tcp_motion", "attr": "lin_vel", "frame": "base", "axes": ["x"], "mode": "target", "target": 0.05,
         "sigma": 0.01, "weight": 2, "profile": "ramp_from_current", "t_ramp": 0.15},
        {"id": "vyz", "level": "tcp_motion", "attr": "lin_vel", "frame": "base", "axes": ["y", "z"], "mode": "range",
         "lb": -0.005, "ub": 0.005, "sigma": 0.005}]}
    log = cl.run([spec] * 4); finish(cl)
    m = log["t"] > 0.5
    v = log["v"][m, :3]
    vx = v[:, 0].mean()
    dist = log["p"][-1, 0] - log["p"][at(log, 0.5), 0]
    rows = [f"0.5–2.0 s:vx 平均 {vx * 1000:.1f} mm/s(目标 50),误差 {abs(vx - 0.05) / 0.05 * 100:.1f}%;瞬时波动 ±{v[:, 0].std() * 1000:.1f} mm/s",
            f"按位移算的平均速度 {dist / 1.5 * 1000:.1f} mm/s;横向 |vy| 最大 {np.abs(v[:, 1]).max() * 1000:.1f}、|vz| 最大 {np.abs(v[:, 2]).max() * 1000:.1f} mm/s",
            f"路径偏离直线:y 最大 {np.abs(log['p'][:, 1] - p0[1]).max() * 1000:.2f} mm,z 最大 {np.abs(log['p'][:, 2] - p0[2]).max() * 1000:.2f} mm(2 s 走了 {(log['p'][-1, 0] - p0[0]) * 1000:.0f} mm)"]
    from cost_layers.sim import rot_log
    tilt = np.rad2deg([np.linalg.norm(rot_log(log["R"][0].T @ R)) for R in log["R"][::50]])
    rows.append(f"这份规格里没有任何一项管姿态:2 s 内工具姿态漂了 最大 {tilt.max():.1f}°、末端 {tilt[-1]:.1f}°;没有项管的 z 方向位置漂了 {np.abs(log['p'][:, 2] - p0[2]).max() * 1000:.1f} mm")
    rep = cl.term_report(log, 3)
    rows.append("第 4 个窗口末端各项:" + "; ".join(f"{r['id']} 残差 {r['residual_end_sigma']:.2f}σ" + (f" 出界 {r['violation_frac'] * 100:.0f}%" if r["violation_frac"] is not None else "") for r in rep))
    RESULTS.setdefault("_curves", {})["T2"] = {"t": log["t"][::10].tolist(), "vx": log["v"][::10, 0].tolist(), "vy": log["v"][::10, 1].tolist(), "vz": log["v"][::10, 2].tolist()}
    record("T2", "L2 速度目标:匀速直线", rows, abs(dist / 1.5 - 0.05) / 0.05 < 0.2, "文档指标:速度误差 < 20%。")


# ───────────────────────────────────────────────────────────── T3 姿态
def t3_orientation():
    from cost_layers.sim import rot_log
    rows, ok = [], True
    Ry = lambda a: np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    # a) 完整姿态目标:原地绕基座 y 轴倾 15°,位置用 pos 目标保持
    for tr, n_win in ((0.4, 3), (1.0, 4)):
        cl = new_loop()
        p0, R0 = start_pose(cl)
        Rt = Ry(np.deg2rad(15.0)) @ R0
        spec = {"intent": "原地把工具绕 y 轴倾 15°", "terms": [
            {"id": "tilt", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target", "target": quat_of(Rt).tolist(),
             "sigma": 0.05, "weight": 2, "profile": "ramp_from_current", "t_ramp": tr}, hold_term(p0)]}
        log = cl.run([spec] * n_win); finish(cl)
        e_end = np.linalg.norm(rot_log(Rt.T @ log["R"][-1]))
        drift = np.linalg.norm(log["p"] - p0, axis=1) * 1000
        rows.append(f"a) ori 目标(倾 15°,过渡 {tr} s):{log['t'][-1] + 0.001:.1f} s 末姿态误差 {np.rad2deg(e_end):.2f}°(σ = 0.05 rad = 2.9°);"
                    f"TCP 位置漂移 过程中最大 {drift.max():.1f} mm,末端 {drift[-1]:.1f} mm")
        if tr < 0.5:
            ok &= e_end < 0.05 and drift[-1] < 5.0
    rows.append("   过渡 1.0 s 那一行只给数据:过渡时间比窗口(0.5 s)长,而每个窗口都会从当时的实测值重新开始过渡,所以每个窗口只走掉剩余角度的一半。")
    # b) 锥约束对抗目标:任务级目标要倾 25°,hard 锥约束要求工具轴与 -z 夹角 <= 0.17 rad(约 9.7°)
    cl = new_loop()
    p0, R0 = start_pose(cl)
    Rt = Ry(np.deg2rad(25.0)) @ R0
    spec = {"intent": "想倾 25°,但工具必须保持大致竖直", "terms": [
        {"id": "tilt", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target", "target": quat_of(Rt).tolist(),
         "sigma": 0.05, "weight": 2, "profile": "ramp_from_current", "t_ramp": 0.4},
        {"id": "tool_down", "level": "tcp_motion", "attr": "ori_cone", "frame": "base", "ref_axis": [0, 0, -1], "tool_axis": [0, 0, 1],
         "mode": "upper", "ub": 0.17, "sigma": 0.05, "penalty": "hard"}, hold_term(p0)]}
    log = cl.run([spec] * 4); finish(cl)
    cone = np.arccos(np.clip(-(log["R"][:, 2, 2]), -1, 1))
    rep = {r["id"]: r for r in cl.term_report(log, 3)}
    rows.append(f"b) 任务级目标倾 25° 对 hard 锥约束 0.17 rad(9.74°):实测夹角 末端 {np.rad2deg(cone[-1]):.2f}°、最大 {np.rad2deg(cone.max()):.2f}°;"
                f"第 4 窗口锥约束出界时间 {rep['tool_down']['violation_frac'] * 100:.0f}%")
    ok &= cone.max() < 0.17 + 0.05 and cone[-1] > 0.10
    record("T3", "L2 姿态:ori 目标与 ori_cone 约束", rows, ok,
           "文档没有给姿态的验收数值。这里的通过线:a) 过渡 0.4 s 时末端姿态误差 < 1σ 且末端位置漂移 < 5 mm;b) 夹角被目标推到锥面附近(> 0.10 rad)但超出不到 1σ。")


# ───────────────────────────────────────────────────────────── T4 球形范围
def t4_pos_ball():
    cl = new_loop()
    p0, _ = start_pose(cl)
    c = p0 + np.array([0.05, 0.03, 0.0])
    spec = {"intent": "TCP 进到指定球内", "terms": [{"id": "ball", "level": "tcp_motion", "attr": "pos_ball", "frame": "base",
                                             "center": c.tolist(), "radius": 0.02, "mode": "upper", "sigma": 0.005, "weight": 2}]}
    log = cl.run([spec] * 3); finish(cl)
    d = np.linalg.norm(log["p"] - c, axis=1) * 1000
    rows = [f"球心距起点 {np.linalg.norm(c - p0) * 1000:.0f} mm,半径 20 mm:到球心距离 0.5s/1.0s/1.5s = {d[at(log, .5)]:.1f} / {d[at(log, 1.0)]:.1f} / {d[-1]:.1f} mm",
            "进球之后停在球面附近、不再往球心走:范围项在界内代价为零,这是死区的预期行为。"]
    record("T4", "L2 范围:pos_ball(死区)", rows, d[-1] < 20 + 5)


# ───────────────────────────────────────────────────────────── T5 关节目标
def t5_joint_target():
    rows, ok = [], True
    cl = new_loop()
    p0, _ = start_pose(cl)
    q7 = float(HOME_Q[6] + 0.6)
    spec = {"intent": "TCP 不动,第 7 轴转 0.6 rad", "terms": [
        {"id": "j7", "level": "joint", "attr": "q", "joints": [7], "mode": "target", "target": q7, "sigma": 0.05, "weight": 2,
         "profile": "ramp_from_current", "t_ramp": 0.4}, hold_term(p0)]}
    log = cl.run([spec] * 4); finish(cl)
    drift = np.linalg.norm(log["p"] - p0, axis=1) * 1000
    rows.append(f"a) 第 7 轴 target {q7:.3f} rad:1.0 s 时 {log['q'][at(log, 1.0), 6]:.3f},2.0 s 时 {log['q'][-1, 6]:.3f}(误差 {abs(log['q'][-1, 6] - q7):.3f} rad,σ = 0.05);"
                f"TCP 漂移 最大 {drift.max():.1f} mm、末端 {drift[-1]:.1f} mm")
    ok &= abs(log["q"][-1, 6] - q7) < 0.05 and drift[-1] < 5.0
    elbow = lambda **k: {"id": "elbow", "level": "joint", "attr": "q", "joints": [4], "mode": "range", "lb": -2.2, "ub": -2.0, "sigma": 0.05, **k}
    res = {}
    for label, term in (("任务级、weight 5", elbow(weight=5)), ("偏好级(文档示例 elbow_pref 的写法)", elbow(sigma=0.1, priority="preference"))):
        cl = new_loop()
        p0, _ = start_pose(cl)
        log = cl.run([{"intent": "TCP 不动,把肘(第 4 轴)挪到指定区间", "terms": [hold_term(p0), term]}] * 6); finish(cl)
        drift = np.linalg.norm(log["p"] - p0, axis=1) * 1000
        res[label] = (log["q"][-1, 3], drift[-1])
        rows.append(f"b) 第 4 轴 range [-2.2, -2.0]({label}):{HOME_Q[3]:.3f} → 3.0 s 末 {log['q'][-1, 3]:.3f} rad;TCP 漂移 最大 {drift.max():.1f} mm、末端 {drift[-1]:.1f} mm;"
                    f"其余各轴变化 {np.round(log['q'][-1] - HOME_Q, 2).tolist()}")
    a = res["任务级、weight 5"]
    ok &= -2.2 - 0.05 <= a[0] <= -2.0 + 0.05 and a[1] < 5.0
    record("T5", "L1 关节角:target / range 与 L2 位置保持并存", rows, ok,
           "通过线只看 a) 和 b) 的任务级写法。偏好级那一行是给数据:肘要动就得几个关节配合着动,偏好档的代价太小,抵不过配合不好时位置保持项的代价。")


# ───────────────────────────────────────────────────────────── T6 关节限速
def t6_joint_speed_limit():
    rows, peak = [], {}
    for label, extra in (("不限速", []), ("各轴 |dq| <= 0.15 rad/s(hard)", [
            {"id": "slow", "level": "joint", "attr": "dq", "joints": [1, 2, 3, 4, 5, 6, 7], "mode": "range", "lb": -0.15, "ub": 0.15,
             "sigma": 0.05, "penalty": "hard"}])):
        cl = new_loop()
        p0, _ = start_pose(cl)
        goal = p0 + np.array([0.10, 0, 0])
        spec = {"intent": "+x 10 cm", "terms": [pos_term(goal)] + extra}
        log = cl.run([spec] * 4); finish(cl)
        err = np.linalg.norm(log["p"] - goal, axis=1) * 1000
        peak[label] = (np.abs(log["dq_ref"]).max(), np.abs(log["dq"]).max())
        t5 = log["t"][np.argmax(err < 5.0)] if (err < 5.0).any() else float("nan")
        rows.append(f"{label}:参考速度峰值 {peak[label][0]:.3f} rad/s,实测峰值 {peak[label][1]:.3f} rad/s;误差降到 5 mm 用时 {t5:.2f} s;2.0 s 末误差 {err[-1]:.1f} mm")
    ok = peak["各轴 |dq| <= 0.15 rad/s(hard)"][0] <= 0.15 * 1.1 and peak["不限速"][0] > 0.15 * 1.3
    record("T6", "L1 关节速度:range(限速)", rows, ok, "通过线:限速时参考速度峰值不超过上限的 110%,且不限速时确实会超过它(否则这个约束没起作用)。")


# ───────────────────────────────────────────────────────────── T7 关节范围对任务目标
def t7_joint_range_vs_task():
    rows, res = [], {}
    for label, extra in (("不约束第 1 轴", []), ("第 1 轴限制在 ±0.05 rad(hard)", [
            {"id": "j1_box", "level": "joint", "attr": "q", "joints": [1], "mode": "range", "lb": -0.05, "ub": 0.05, "sigma": 0.02, "penalty": "hard"}])):
        cl = new_loop()
        p0, _ = start_pose(cl)
        goal = p0 + np.array([0.0, 0.10, 0.0])
        spec = {"intent": "+y 10 cm", "terms": [pos_term(goal)] + extra}
        log = cl.run([spec] * 4); finish(cl)
        err = np.linalg.norm(log["p"] - goal, axis=1) * 1000
        res[label] = (np.abs(log["q"][:, 0]).max(), err[-1], np.abs(log["q_ref"][:, 0]).max())
        rows.append(f"{label}:第 1 轴最大偏转 实测 {res[label][0]:.3f} rad、参考 {res[label][2]:.3f} rad;2.0 s 末位置误差 {err[-1]:.1f} mm;"
                    f"各轴 |实测 - 参考| 最大 {np.round(np.abs(log['q'] - log['q_ref']).max(0), 3).tolist()}")
    a, b = res["不约束第 1 轴"], res["第 1 轴限制在 ±0.05 rad(hard)"]
    record("T7", "L1 关节角:range(hard)与 L2 位置目标同时存在", rows, b[0] <= 0.05 + 0.02 and a[0] > 0.1 and b[1] < 5.0,
           "通过线:受限时【实测】第 1 轴不超出区间 1σ(0.02 rad),而且任务仍由其余关节完成(末端误差 < 5 mm)。")


# ───────────────────────────────────────────────────────────── T8 驱动力矩预测
def t8_tau_act():
    rows = []
    cl = new_loop()
    p0, _ = start_pose(cl)
    goal = p0 + np.array([0.10, 0, 0])
    log = cl.run([{"intent": "+x 10 cm", "terms": [pos_term(goal)]}] * 2); finish(cl)
    m, d, _ = load_model()
    idx = np.arange(40, len(log["t"]) - 40, 5)
    ddq_ref = smooth(np.gradient(log["dq_ref"], 0.001, axis=0))
    ddq_meas = smooth(np.gradient(log["dq"], 0.001, axis=0))
    pred_ref, pred_meas = [], []
    for i in idx:
        d.qpos[:7] = log["q"][i]; mujoco.mj_forward(m, d)
        a, b = np.zeros(m.nv), np.zeros(m.nv)
        x, y = np.zeros(m.nv), np.zeros(m.nv)
        x[:7], y[:7] = ddq_ref[i], ddq_meas[i]
        mujoco.mj_mulM(m, d, a, x); mujoco.mj_mulM(m, d, b, y)
        pred_ref.append(a[:7]); pred_meas.append(b[:7])
    pred_ref, pred_meas, act = np.array(pred_ref), np.array(pred_meas), smooth(log["tau"])[idx]
    fric = m.dof_frictionloss[:7] * np.sign(log["dq"][idx]) + m.dof_damping[:7] * log["dq"][idx]
    rm = lambda x: np.sqrt((x ** 2).mean(0))
    rows.append("实际驱动力矩(不含重力)的均方根,各轴 Nm:      " + np.array2string(rm(act), precision=2))
    rows.append("文档的预测 τ̂ = M·q̈_ref 与实际的差,均方根:      " + np.array2string(rm(act - pred_ref), precision=2))
    rows.append("M·q̈_实测 + 关节摩擦、阻尼 与实际的差,均方根:    " + np.array2string(rm(act - pred_meas - fric), precision=2))
    rows.append(f"仿真模型的关节摩擦 {np.array2string(m.dof_frictionloss[:7], precision=2)} Nm:10 cm 的移动里惯性力矩和摩擦力矩是同一量级,"
                "而文档的预测只有惯性项。")
    res = {}
    for label, extra in (("不限", []), ("tau_act ∈ ±1.5 Nm(1–4 轴,hard)", [
            {"id": "tau_cap", "level": "joint", "attr": "tau_act", "joints": [1, 2, 3, 4], "mode": "range", "lb": -1.5, "ub": 1.5, "sigma": 0.5, "penalty": "hard"}])):
        cl = new_loop()
        p0, _ = start_pose(cl)
        log = cl.run([{"terms": [pos_term(p0 + np.array([0.10, 0, 0]))] + extra}] * 3); finish(cl)
        ddq = np.abs(smooth(np.gradient(log["dq_ref"], 0.001, axis=0))).max(0)
        res[label] = (ddq[:4].max(), np.abs(log["tau"][:, :4]).max(), np.linalg.norm(log["p"][-1] - (p0 + [0.10, 0, 0])) * 1000)
        rows.append(f"{label}:参考加速度峰值 {res[label][0]:.2f} rad/s²,实际力矩峰值 {res[label][1]:.2f} Nm,1.5 s 末位置误差 {res[label][2]:.1f} mm")
    ok = res["tau_act ∈ ±1.5 Nm(1–4 轴,hard)"][0] < 0.7 * res["不限"][0]
    record("T8", "L1 驱动力矩:tau_act 的预测与范围项", rows, ok,
           "tau_act 用窗口开始时冻结的质量矩阵预测。通过线只要求「加了范围项之后参考加速度明显变小」。tau_ext 依赖第 3 层的接触模型,没有验证。")


# ───────────────────────────────────────────────────────────── T9 编译校验
def t9_compile():
    _, _, lim = load_model()
    I, z = np.eye(3), np.zeros(3)
    frames = {"base": (I, z), "tool": (I, z), "surface:table": (I, z), "object:cup": (I, z)}
    P = lambda **k: {"id": "p", "level": "tcp_motion", "attr": "pos", "frame": "surface:table", "axes": ["z"], "mode": "target", "target": 0.0, "sigma": 0.005, **k}
    F = lambda **k: {"id": "f", "level": "tcp_force", "attr": "force", "frame": "surface:table", "axes": ["z"], "mode": "target", "target": 8, "sigma": 2, **k}
    doc_example = json.loads((Path(__file__).parent / "specs" / "wipe_table_doc_example.json").read_text(encoding="utf-8"))
    cases = [
        ("文档 §9.3 的擦桌子示例", doc_example, lambda c: c.ok and len(c.terms) == 7 and not c.rejected_terms and c.force_axis is not None
         and c.force_axis["F_des"] == 8.0 and np.allclose(c.force_axis["n"], [0, 0, -1])),
        ("base 的 z 上 pos target + 桌面 z 上 force target(不同 frame、同一方向)",
         {"terms": [P(frame="base"), F()]}, lambda c: not c.ok and "力位冲突" in c.reject_reason),
        ("表面 x 方向的 force 写 target", {"terms": [F(axes=["x"])]}, lambda c: len(c.rejected_terms) == 1),
        ("gripper 写错", {"terms": [P()], "gripper": {"w": 1}}, lambda c: any(i == "gripper" for i, _ in c.rejected_terms)),
        ("gripper = close", {"terms": [P()], "gripper": "close"}, lambda c: c.ok and c.gripper == {"width": 0.0, "force": 20.0}),
        ("同一 frame 同一轴:pos target + force target", {"terms": [P(), F()]}, lambda c: not c.ok and "力位冲突" in c.reject_reason),
        ("不同轴:pos target(x)+ force target(z)", {"terms": [P(axes=["x"]), F()]}, lambda c: c.ok),
        ("pos 只是 range + force target 同轴", {"terms": [P(mode="range", lb=-0.01, ub=0.01, target=None), F()]}, lambda c: c.ok),
        ("缺 sigma", {"terms": [{k: v for k, v in P().items() if k != "sigma"}]}, lambda c: c.ok and len(c.rejected_terms) == 1),
        ("缺 frame", {"terms": [{k: v for k, v in P().items() if k != "frame"}]}, lambda c: c.ok and len(c.rejected_terms) == 1),
        ("frame 不存在", {"terms": [P(frame="object:bottle")]}, lambda c: c.ok and len(c.rejected_terms) == 1),
        ("lb >= ub", {"terms": [P(mode="range", lb=0.02, ub=0.01)]}, lambda c: len(c.rejected_terms) == 1),
        ("sigma <= 0", {"terms": [P(sigma=0)]}, lambda c: len(c.rejected_terms) == 1),
        ("weight 超界", {"terms": [P(weight=50)]}, lambda c: c.ok and len(c.terms) == 1 and c.terms[0].gain == 100.0 and c.warnings),
        ("原子项 25 个", {"terms": [P(id=f"p{i}", axes=["x"]) for i in range(25)]}, lambda c: not c.ok),
        ("力项 frame = base", {"terms": [F(frame="base")]}, lambda c: len(c.rejected_terms) == 1),
        ("tau_act 用 target(带 range)", {"terms": [{"id": "t", "level": "joint", "attr": "tau_act", "joints": [1], "mode": "target+range",
                                               "target": 5, "lb": -10, "ub": 10, "sigma": 2}]},
         lambda c: c.ok and len(c.terms) == 1 and c.terms[0].kind == "deadzone" and c.warnings),
        ("tau_act 用 target(不带 range)", {"terms": [{"id": "t", "level": "joint", "attr": "tau_act", "joints": [1], "mode": "target", "target": 5, "sigma": 2}]},
         lambda c: len(c.rejected_terms) == 1),
        ("关节 range 超出硬件限位", {"terms": [{"id": "q", "level": "joint", "attr": "q", "joints": [4], "mode": "range", "lb": -4.0, "ub": 0.5, "sigma": 0.1}]},
         lambda c: c.ok and abs(c.terms[0].lb[0] - lim.q_min[3]) < 1e-9 and abs(c.terms[0].ub[0] - lim.q_max[3]) < 1e-9 and c.warnings),
        ("未知的 attr", {"terms": [P(attr="position")]}, lambda c: len(c.rejected_terms) == 1),
        ("axes 写错", {"terms": [P(axes=["rx"])]}, lambda c: len(c.rejected_terms) == 1),
        ("terms 不是列表", {"terms": "none"}, lambda c: not c.ok),
    ]
    rows, n_ok = [], 0
    for name, spec, check in cases:
        c = compile_spec(spec, frames, lim)
        good = bool(check(c)); n_ok += good
        what = ("整份拒绝: " + c.reject_reason) if not c.ok else (f"通过 {len(c.terms)} 项" + (f",拒绝 {[w for _, w in c.rejected_terms]}" if c.rejected_terms else "")
                                                                  + (f",告警 {len(c.warnings)} 条" if c.warnings else ""))
        rows.append(f"{'✓' if good else '✗'} {name} → {what}")
    record("T9", "编译校验(§6.3,含第 3 层和夹爪字段)", rows, n_ok == len(cases), f"{n_ok}/{len(cases)} 个构造的用例按规则处理。文档指标:冲突规格 100% 被拒绝。")


# ───────────────────────────────────────────────────────────── T10 窗口切换
def t10_window_switch():
    cl = new_loop()
    p0, _ = start_pose(cl)
    a, b = p0 + np.array([0.05, 0, 0]), p0 + np.array([0.05, 0.05, 0])
    vel = {"terms": [{"id": "vx", "level": "tcp_motion", "attr": "lin_vel", "frame": "base", "axes": ["x"], "mode": "target", "target": -0.05,
                      "sigma": 0.01, "weight": 2, "profile": "ramp_from_current", "t_ramp": 0.15},
                     {"id": "vyz", "level": "tcp_motion", "attr": "lin_vel", "frame": "base", "axes": ["y", "z"], "mode": "range", "lb": -0.005, "ub": 0.005, "sigma": 0.005}]}
    conflict = {"terms": [{"id": "p", "level": "tcp_motion", "attr": "pos", "frame": "tool", "axes": ["z"], "mode": "target", "target": 0.0, "sigma": 0.005},
                          {"id": "f", "level": "tcp_force", "attr": "force", "frame": "tool", "axes": ["z"], "mode": "target", "target": 8, "sigma": 2}]}
    schedule = [{"intent": "+x 5 cm", "terms": [pos_term(a)]}, {"intent": "再 +y 5 cm", "terms": [pos_term(b)]},
                {"intent": "保持", "terms": [{"id": "stay", "level": "tcp_motion", "attr": "pos_ball", "frame": "base", "center": b.tolist(), "radius": 0.005, "mode": "upper", "sigma": 0.005}]},
                vel, None, conflict, {"intent": "回到起点", "terms": [pos_term(p0)]}, {"intent": "回到起点", "terms": [pos_term(p0)]}]
    log = cl.run(schedule); finish(cl)
    rows = []
    for w in cl.windows:
        rows.append(f"窗口 {w['index']}(t = {w['t']:.1f} s):{'采用新规格' if w['accepted'] else '沿用上一份 —— ' + str(w['reason'])}" + (f";{w.get('intent')}" if w.get("intent") else ""))
    rate = log["raw_rate"]; dtau = np.abs(np.diff(log["tau"], axis=0)).max(1) / 0.001
    sw = [at(log, 0.5 * k) + 1 for k in range(1, len(schedule))]
    near = np.zeros(len(rate), bool)
    for i in sw:
        near[max(0, i - 50): i + 50] = True
    near[:60] = False
    rows.append(f"切换前后 ±50 ms:执行器想要的力矩变化率最大 {rate[near].max():.0f} Nm/s(Franka 上限 1000);整段(去掉起步 60 ms)最大 {rate[60:].max():.0f} Nm/s")
    rows.append(f"起步 60 ms 内最大 {rate[:60].max():.0f} Nm/s:从静止、力矩为零开始,第一拍要补上关节摩擦对应的力矩,被限幅器压到 1000。")
    dv = np.abs(np.diff(log["dq_ref"], axis=0)).max(1)
    rows.append(f"参考速度每毫秒的最大变化 {dv.max():.4f} rad/s(窗口切换点附近 {dv[near[:-1]].max():.4f});整段力矩变化率超过 1000 Nm/s 的时间占 "
                f"{(rate[60:] > 1000).mean() * 100:.2f}%;末端回到起点的误差 {np.linalg.norm(log['p'][-1] - p0) * 1000:.1f} mm")
    RESULTS.setdefault("_curves", {})["T10"] = {"t": log["t"][::5].tolist(), "rate": rate[::5].tolist(), "p": log["p"][::5].tolist(), "switch": [0.5 * k for k in range(1, len(schedule))]}
    ok = rate[60:].max() < 1000 and cl.windows[4]["accepted"] is False and cl.windows[5]["accepted"] is False and np.linalg.norm(log["p"][-1] - p0) < 0.005
    record("T10", "窗口切换、缺失窗口、被拒规格", rows, ok,
           "文档指标:切换前后 50 ms 内无力矩跳变触发 Franka 反射。这里的通过线:起步 60 ms 之后,执行器限幅之前想要的力矩变化率全程低于 1000 Nm/s。")


# ───────────────────────────────────────────────────────────── T11 固定项
def t11_fixed_terms():
    rows, ok = [], True
    for label, kw in (("weight 2、σ 5 mm(残差 100σ)", {}), ("weight 10、σ 2 mm(合法范围内最狠的写法,残差 250σ)", {"weight": 10, "sigma": 0.002})):
        cl = new_loop()
        p0, _ = start_pose(cl)
        goal = np.array([p0[0], p0[1], 0.99])                   # 工作空间盒子 z 上限 0.90
        log = cl.run([{"terms": [pos_term(goal, profile="hold", **kw)]}] * 5); finish(cl)
        v_ref = smooth(np.linalg.norm(np.gradient(log["p_ref"], 0.001, axis=0), axis=1))
        v_meas = np.linalg.norm(log["v"][:, :3], axis=1)
        acc = np.abs(smooth(np.gradient(log["dq_ref"], 0.001, axis=0))).max()
        rows.append(f"目标在工作空间盒子之外 50 cm(z = 0.99,盒子上限 0.90,不带过渡),{label}:TCP 最高 参考 {log['p_ref'][:, 2].max():.3f} m、实测 {log['p'][:, 2].max():.3f} m;"
                    f"TCP 速度峰值 参考 {v_ref.max():.3f} m/s、实测 {v_meas.max():.3f} m/s(上限 0.5);参考关节加速度峰值 {acc:.1f} rad/s²(上限 8)")
        ok &= log["p_ref"][:, 2].max() < 0.90 + 0.01 and v_ref.max() < 0.5 * 1.05 and acc < 8.0 * 1.1
    cl = new_loop()
    q_max = float(cl.lim.q_max[6])
    log = cl.run([{"terms": [{"id": "j7", "level": "joint", "attr": "q", "joints": [7], "mode": "target", "target": q_max + 0.2, "sigma": 0.05, "weight": 5}]}] * 5); finish(cl)
    rows.append(f"第 7 轴目标 {q_max + 0.2:.3f} rad(硬件上限 {q_max:.3f},编译时裁剪到上限;固定项再向内收 0.1 rad 到 {q_max - 0.1:.3f}):"
                f"最大到 参考 {log['q_ref'][:, 6].max():.3f}、实测 {log['q'][:, 6].max():.3f} rad;参考速度峰值 {np.abs(log['dq_ref'][:, 6]).max():.2f} rad/s(上限 {0.8 * cl.lim.dq_max[6]:.2f});"
                f"编译告警 {cl.windows[0]['warnings']}")
    ok &= log["q"][:, 6].max() < q_max - 0.1 + 0.05 and log["q"][:, 6].max() > q_max - 0.3
    record("T11", "固定项:工作空间、TCP 限速、关节加速度、关节限位", rows, ok,
           "通过线看【参考】:z 不超过盒子 1 cm、TCP 速度不超过上限 5%、关节加速度不超过上限 10%、第 7 轴停在内收后的限位 1σ 以内。自碰撞的球体模型没有实现,不在这次验证里。")


# ───────────────────────────────────────────────────────────── T12 坐标系
def t12_frames():
    rows, ok = [], True
    ang = np.deg2rad(30.0)
    Rz = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
    cl = new_loop(frames={"object:box": (Rz, np.array([0.5, 0.1, 0.2]))})
    spec = {"terms": [{"id": "vx", "level": "tcp_motion", "attr": "lin_vel", "frame": "object:box", "axes": ["x"], "mode": "target", "target": 0.05, "sigma": 0.01, "weight": 2},
                      {"id": "vyz", "level": "tcp_motion", "attr": "lin_vel", "frame": "object:box", "axes": ["y", "z"], "mode": "range", "lb": -0.005, "ub": 0.005, "sigma": 0.005}]}
    log = cl.run([spec] * 3); finish(cl)
    disp = log["p"][-1] - log["p"][at(log, 0.5)]
    direction = np.rad2deg(np.arctan2(disp[1], disp[0]))
    rows.append(f"物体坐标系绕 z 转 30°,沿它的 x 轴 5 cm/s:基座系里的运动方向 {direction:.1f}°(应为 30°),速度 {np.linalg.norm(disp) / 1.0 * 1000:.1f} mm/s")
    ok &= abs(direction - 30) < 3
    cl = new_loop()
    p0, R0 = start_pose(cl)
    spec = {"terms": [{"id": "fwd", "level": "tcp_motion", "attr": "pos", "frame": "tool", "axes": ["x", "y", "z"], "mode": "target", "target": [0, 0, 0.05],
                       "sigma": 0.005, "weight": 2, "profile": "ramp_from_current", "t_ramp": 0.3}]}
    log = cl.run([spec] * 1 + [{"terms": [pos_term(p0 + R0 @ [0, 0, 0.05])]}] * 2); finish(cl)
    moved = log["p"][-1] - p0
    rows.append(f"frame = tool,沿工具 z 轴前进 5 cm(工具 z 轴朝下):基座系位移 {np.round(moved * 1000, 1).tolist()} mm(应为 [0, 0, -50])")
    ok &= np.linalg.norm(moved - R0 @ [0, 0, 0.05]) < 0.005
    record("T12", "坐标系:object 与 tool", rows, ok,
           "frame = tool 时取窗口开始时刻的 TCP 位姿;所以同一份「沿工具 z 前进 5 cm」如果在下一个窗口原样重发,会再前进 5 cm。这个测试第 2、3 个窗口改用基座系目标来保持。")


# ───────────────────────────────────────────────────────────── T13 参数研究
def t13_study():
    """逐项改参数,看每一处改动管的是哪个指标。不受 --config 影响。"""
    M, L, E = TUNED_MPPI, TUNED_LOOP, TUNED_EXE
    drop = lambda d, *keys: {k: v for k, v in d.items() if k not in keys}
    variants = [
        ("文档默认", {}, {}, {}),
        ("文档 + 去掉「全零/减半速度」确定性样本", {"det_samples": False}, {}, {}),
        ("文档 + 有效样本比例 0.2 → 0.05", {"ess_frac": 0.05}, {}, {}),
        ("文档 + 采样噪声 0.15 → 0.05 rad/s", {"sigma_dq": 0.05}, {}, {}),
        ("文档 + 采样噪声 0.15 → 0.03 rad/s", {"sigma_dq": 0.03}, {}, {}),
        ("文档 + 每周期迭代 2 → 6 次", {"iters": 6}, {}, {}),
        ("文档 + 平移刚度 1500 → 3000 N/m", {}, {}, {"k_trans": 3000.0}),
        ("tuned(六处都改)", M, L, E),
        ("tuned 去掉 1 多尺度噪声", drop(M, "sigma_scales"), L, E),
        ("tuned 去掉 2 有效样本比例回到 0.2", drop(M, "ess_frac"), L, E),
        ("tuned 去掉 3 计划交接连续", drop(M, "pin_first", "first_gap"), drop(L, "predict_start"), E),
        ("tuned 第 2 个节点不提前(节点均匀)", drop(M, "first_gap"), L, E),
        ("tuned 去掉 4 分层优先", M, drop(L, "tiered"), E),
        ("tuned 去掉 5 偏差反馈", M, drop(L, "offset_feedback", "offset_tau", "offset_gate", "offset_lateral", "offset_ori"), E),
        ("tuned 偏差反馈只补静止时的位置", M, drop(L, "offset_lateral", "offset_ori"), E),
        ("tuned 偏差反馈不设速度门限", M, {**L, "offset_gate": None}, E),
        ("tuned 去掉 6 零空间改动", M, L, {}),
        ("tuned + 每周期迭代 4 次", {**M, "iters": 4}, L, E),
        ("tuned + 执行器阻尼 ×2", M, L, {**E, "d_scale": 2.0}),
    ]
    vel_spec = {"terms": [
        {"id": "vx", "level": "tcp_motion", "attr": "lin_vel", "frame": "base", "axes": ["x"], "mode": "target", "target": 0.05,
         "sigma": 0.01, "weight": 2, "profile": "ramp_from_current", "t_ramp": 0.15},
        {"id": "vyz", "level": "tcp_motion", "attr": "lin_vel", "frame": "base", "axes": ["y", "z"], "mode": "range", "lb": -0.005, "ub": 0.005, "sigma": 0.005}]}
    j1_box = {"id": "j1_box", "level": "joint", "attr": "q", "joints": [1], "mode": "range", "lb": -0.05, "ub": 0.05, "sigma": 0.02, "penalty": "hard"}
    rows, table = [], []
    rows.append("列:速度目标 50 mm/s 的实际值 | 位置误差 0.5 s / 1.0 s / 1.5 s(超调),mm,分别对 2、5、10 cm | 10 cm 移动里力矩变化率最大值 Nm/s(起步 60 ms 之后)"
                " | hard 关节范围 ±0.05 rad 下第 1 轴实测最大偏转 | 远目标(无过渡)时参考 TCP 速度峰值 m/s(上限 0.5)")
    for name, mk, lk, ek in variants:
        mk_cl = lambda: ClosedLoop(mppi_kwargs=mk, executor_kwargs=ek, **lk)
        cl = mk_cl()
        log = cl.run([vel_spec] * 4); finish(cl)
        vx = (log["p"][-1, 0] - log["p"][at(log, 0.5), 0]) / (log["t"][-1] - 0.5) * 1000
        out, rate = [], 0.0
        for d in (0.02, 0.05, 0.10):
            cl = mk_cl()
            p0, _ = start_pose(cl)
            goal = p0 + np.array([d, 0, 0])
            log = cl.run([{"terms": [pos_term(goal)]}] * 3); finish(cl)
            err = np.linalg.norm(log["p"] - goal, axis=1) * 1000
            out.append([float(err[at(log, 0.5)]), float(err[at(log, 1.0)]), float(err[-1]), float(max(0.0, (log["p"][:, 0] - p0[0]).max() - d) * 1000)])
            rate = float(log["raw_rate"][60:].max())
        cl = mk_cl()
        p0, _ = start_pose(cl)
        log = cl.run([{"terms": [pos_term(p0 + np.array([0.0, 0.10, 0.0])), j1_box]}] * 4); finish(cl)
        j1 = float(np.abs(log["q"][:, 0]).max())
        cl = mk_cl()
        p0, _ = start_pose(cl)
        log = cl.run([{"terms": [pos_term([p0[0], p0[1], 0.99], profile="hold")]}] * 3); finish(cl)
        v_far = float(smooth(np.linalg.norm(np.gradient(log["p_ref"], 0.001, axis=0), axis=1)).max())
        table.append({"name": name, "vx_mm_s": float(vx), "pos": out, "torque_rate": rate, "j1_max": j1, "v_far": v_far})
        cell = lambda o: f"{o[0]:4.1f}/{o[1]:4.1f}/{o[2]:4.1f}({o[3]:.1f})"
        rows.append(f"{name:<24} {vx:5.1f} | {cell(out[0])}  {cell(out[1])}  {cell(out[2])} | {rate:5.0f} | {j1:.3f} | {v_far:.3f}")
    RESULTS["_study"] = table
    record("T13", "参数研究:每一处改动管的是哪个指标", rows, True, "这一项不判通过/不通过,只给数据。")


# ───────────────────────────────────────────────────────────── T15 timing = terminal
def t15_terminal():
    rows, ok = [], True
    for label, extra in (("timing = terminal,weight 2", {"timing": "terminal", "profile": "hold"}),
                         ("timing = terminal,weight 10(上限)", {"timing": "terminal", "profile": "hold", "weight": 10}),
                         ("timing = terminal,weight 2,代价再乘时域步数 25", {"timing": "terminal", "profile": "hold", "_scale": 25.0}),
                         ("timing = running + 0.3 s 过渡(对照)", {})):
        extra = dict(extra)
        scale = extra.pop("_scale", None)
        cl = new_loop(fixed={"terminal_scale": scale} if scale else None)
        p0, _ = start_pose(cl)
        goal = p0 + np.array([0.05, 0.0, 0.0])
        log = cl.run([{"terms": [pos_term(goal, **extra)]}] * 3); finish(cl)
        err = np.linalg.norm(log["p"] - goal, axis=1) * 1000
        speed = np.linalg.norm(log["v"][:, :3], axis=1)
        half = log["t"][np.argmax(err < 25.0)]
        rows.append(f"{label}:位置误差 0.25 s / 0.5 s / 1.0 s / 1.5 s = {err[at(log, 0.25)]:.1f} / {err[at(log, 0.5)]:.1f} / {err[at(log, 1.0)]:.1f} / {err[-1]:.1f} mm;"
                    f"走到一半的时刻 {half:.2f} s;峰值速度 {speed.max() * 1000:.0f} mm/s;力矩变化率最大 {log['raw_rate'][60:].max():.0f} Nm/s")
        if "timing" in extra and "weight" not in extra and not scale:
            ok &= err[at(log, 1.0)] < 5.0
    record("T15", "timing = terminal:只在窗口末端算代价", rows, ok,
           "实现时的取法:每个规划周期只对【当前窗口末端】那一个预测状态算这一项。通过线:weight 2(不乘倍数)时第 2 个窗口末端误差 < 5 mm。")


# ───────────────────────────────────────────────────────────── T14 文档示例(去掉力项)
def t14_doc_example():
    """把文档示例里的力项去掉,只跑其余 5 项(不需要桌面)。带力项的完整版见 T22。"""
    doc = json.loads((Path(__file__).parent / "specs" / "wipe_table_doc_example.json").read_text(encoding="utf-8"))
    rows, ok = [], True
    for label, x_start, n_win in (("桌面中部起步", 0.15, 4), ("离桌面边界 4 cm 起步", 0.51, 6)):
        cl0 = new_loop(); p0, _ = start_pose(cl0)
        origin = np.array([p0[0] - x_start, p0[1] - 0.20, p0[2]])               # 桌面坐标系:与基座平行,TCP 起点在 (x_start, 0.20, 0)
        cl = new_loop(frames={"surface:table": (np.eye(3), origin)})
        no_force = {**doc, "terms": [t for t in doc["terms"] if t["level"] != "tcp_force"]}
        log = cl.run([no_force] * n_win); finish(cl)
        x_tab = log["p"][:, 0] - origin[0]
        m = log["t"] > 0.5
        cone = np.arccos(np.clip(-log["R"][:, 2, 2], -1, 1))
        if x_start < 0.3:
            vx = (x_tab[-1] - x_tab[at(log, 0.5)]) / (log["t"][-1] - 0.5)
            rows.append(f"{label}:采用 {len(cl.window_models[0][0].terms)} 个运动/关节项;"
                        f"vx 平均 {vx * 1000:.1f} mm/s(目标 50);|vy| 最大 {np.abs(log['v'][m, 1]).max() * 1000:.1f} mm/s;"
                        f"工具轴偏离竖直最大 {np.rad2deg(cone.max()):.2f}°;第 4 轴 {log['q'][-1, 3]:.2f} rad(偏好 [-2.4, -1.2])")
            ok &= abs(vx - 0.05) / 0.05 < 0.2 and cone.max() < 0.17 + 0.05
        else:
            rows.append(f"{label}(速度目标要求继续走,hard 范围项要求 x <= 0.55):桌面系 x 最大 {x_tab.max():.4f} m,末端 {x_tab[-1]:.4f} m,"
                        f"末端 vx {log['v'][-200:, 0].mean() * 1000:.1f} mm/s")
            ok &= x_tab.max() < 0.55 + 0.01
    record("T14", "文档 §9.3 擦桌子示例:去掉力项后的 L1 + L2 部分", rows, ok,
           "力项(press)只做了校验,没有求值;这里验证的是其余 5 项能一起工作,以及 hard 范围项压得住 task 级的速度目标。示例里的锥约束是 quadratic(不是 hard),通过线取上界 + 1σ。")


# ───────────────────────────────────────────────────────────── T16 其余写法
def t16_other_forms():
    """前面没有单独测到的属性和写法:speed、ang_vel、dq 的 target、lower、huber、L2 项上的 target+range。"""
    from cost_layers.sim import rot_log
    rows, ok = [], True
    # speed 上界(hard)
    cl = new_loop(); p0, _ = start_pose(cl); goal = p0 + np.array([0.10, 0, 0])
    log = cl.run([{"terms": [pos_term(goal), {"id": "slow", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": 0.10,
                                              "sigma": 0.01, "penalty": "hard"}]}] * 4); finish(cl)
    v_ref = smooth(np.linalg.norm(np.gradient(log["p_ref"], 0.001, axis=0), axis=1))
    err = np.linalg.norm(log["p"] - goal, axis=1) * 1000
    good = v_ref.max() < 0.10 * 1.1 and err[-1] < 5.0
    rows.append(f"{'✓' if good else '✗'} speed 上界 0.10 m/s(hard)+ 10 cm 位置目标:参考 TCP 速度峰值 {v_ref.max():.3f} m/s、实测 {np.linalg.norm(log['v'][:, :3], axis=1).max():.3f} m/s;2.0 s 末位置误差 {err[-1]:.1f} mm")
    ok &= good
    # ang_vel 目标
    cl = new_loop(); p0, R0 = start_pose(cl)
    log = cl.run([{"terms": [{"id": "spin", "level": "tcp_motion", "attr": "ang_vel", "frame": "base", "axes": ["rz"], "mode": "target", "target": 0.2,
                              "sigma": 0.05, "weight": 2, "profile": "ramp_from_current", "t_ramp": 0.15},
                             {"id": "no_tilt", "level": "tcp_motion", "attr": "ang_vel", "frame": "base", "axes": ["rx", "ry"], "mode": "range", "lb": -0.03, "ub": 0.03, "sigma": 0.03},
                             hold_term(p0)]}] * 4); finish(cl)
    i = at(log, 0.5)
    wz = rot_log(log["R"][-1] @ log["R"][i].T)[2] / (log["t"][-1] - log["t"][i])
    drift = np.linalg.norm(log["p"] - p0, axis=1) * 1000
    good = abs(wz - 0.2) / 0.2 < 0.2 and drift[-1] < 5.0
    rows.append(f"{'✓' if good else '✗'} ang_vel 目标 绕基座 z 0.2 rad/s + 位置保持:0.5–2.0 s 平均角速度 {wz:.3f} rad/s;TCP 漂移 最大 {drift.max():.1f} mm、末端 {drift[-1]:.1f} mm")
    ok &= good
    # dq 目标
    cl = new_loop(); p0, _ = start_pose(cl)
    log = cl.run([{"terms": [{"id": "j7_speed", "level": "joint", "attr": "dq", "joints": [7], "mode": "target", "target": 0.3, "sigma": 0.05, "weight": 2,
                              "profile": "ramp_from_current", "t_ramp": 0.15}, hold_term(p0)]}] * 4); finish(cl)
    i = at(log, 0.5)
    w7 = (log["q"][-1, 6] - log["q"][i, 6]) / (log["t"][-1] - log["t"][i])
    good = abs(w7 - 0.3) / 0.3 < 0.2
    rows.append(f"{'✓' if good else '✗'} dq 目标 第 7 轴 0.3 rad/s + 位置保持:0.5–2.0 s 平均 {w7:.3f} rad/s;TCP 漂移末端 {np.linalg.norm(log['p'][-1] - p0) * 1000:.1f} mm")
    ok &= good
    # lower:起点在界外,带过渡
    cl = new_loop(); p0, _ = start_pose(cl); zb = p0[2] + 0.03
    log = cl.run([{"terms": [{"id": "above", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["z"], "mode": "lower", "lb": float(zb), "sigma": 0.005, "weight": 2,
                              "profile": "ramp_from_current", "t_ramp": 0.3},
                             {"id": "xy", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x", "y"], "mode": "target", "target": p0[:2].tolist(), "sigma": 0.005}]}] * 3); finish(cl)
    good = log["p"][-1, 2] > zb - 0.005 and np.linalg.norm(log["p"][-1, :2] - p0[:2]) < 0.005
    rows.append(f"{'✓' if good else '✗'} lower:z 不低于 起点 + 3 cm(起点在界外,0.3 s 过渡):z 从 {p0[2]:.3f} 到 {log['p'][-1, 2]:.3f} m(界 {zb:.3f});xy 漂移 {np.linalg.norm(log['p'][-1, :2] - p0[:2]) * 1000:.1f} mm")
    ok &= good
    # huber
    cl = new_loop(); p0, _ = start_pose(cl); goal = p0 + np.array([0.05, 0, 0])
    log = cl.run([{"terms": [pos_term(goal, penalty="huber")]}] * 3); finish(cl)
    err = np.linalg.norm(log["p"] - goal, axis=1) * 1000
    good = err[at(log, 1.0)] < 5.0
    rows.append(f"{'✓' if good else '✗'} huber 罚函数的 5 cm 位置目标:误差 0.5 s / 1.0 s / 1.5 s = {err[at(log, 0.5)]:.1f} / {err[at(log, 1.0)]:.1f} / {err[-1]:.1f} mm")
    ok &= good
    # target+range:目标在范围之外,范围是 hard 的另一项时应该停在界上;这里先测同一项里的 target+range(共用 σ 和罚函数)
    cl = new_loop(); p0, _ = start_pose(cl)
    log = cl.run([{"terms": [{"id": "x", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x"], "mode": "target+range", "target": float(p0[0] + 0.05),
                              "lb": float(p0[0] - 0.10), "ub": float(p0[0] + 0.03), "sigma": 0.005, "weight": 2, "profile": "ramp_from_current", "t_ramp": 0.3},
                             {"id": "yz", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["y", "z"], "mode": "target", "target": p0[1:].tolist(), "sigma": 0.005}]}] * 3); finish(cl)
    dx = (log["p"][-1, 0] - p0[0]) * 1000
    good = 30.0 - 2.0 < dx < 50.0 + 2.0
    rows.append(f"{'✓' if good else '✗'} target+range 写在同一项里(目标 +5 cm,范围上界 +3 cm,同一组 σ / weight):停在 +{dx:.1f} mm —— 两部分权重相同,结果落在界和目标之间")
    ok &= good
    record("T16", "其余写法:speed、ang_vel、dq 目标、lower、huber、target+range", rows, ok, "每一行各有通过线:速度类误差 < 20%,位置类 < 5 mm。")


# ───────────────────────────────────────────────────────────── 第 3 层:带夹爪和桌面的场景
def scene_loop(surface_origin=(0.55, 0.0), **kw):
    """夹爪 + 桌面的闭环;surface:table 的原点放在桌面上给定的 (x, y),z 轴朝上。返回 (cl, p0, R0)。"""
    cl = new_loop(scene={"cubes": {}}, **kw)
    p0, R0 = (a.copy() for a in cl.tcp())
    cl.extra_frames.update({"start_tool": (R0, p0), "surface:table": (np.eye(3), np.array([surface_origin[0], surface_origin[1], TABLE_Z]))})
    return cl, p0, R0


KEEP_ORI = {"id": "keep_ori", "level": "tcp_motion", "attr": "ori", "frame": "start_tool", "axes": ["rx", "ry", "rz"], "mode": "target", "target": [0, 0, 0], "sigma": 0.02, "weight": 4}


def approach_spec(xy, z=0.04):
    """合上夹爪,移到桌面坐标 xy 的上方 z 处。"""
    return {"gripper": "close", "terms": [
        {"id": "above", "level": "tcp_motion", "attr": "pos", "frame": "surface:table", "axes": ["x", "y", "z"], "mode": "target", "target": [xy[0], xy[1], z],
         "sigma": 0.005, "weight": 2, "profile": "ramp_from_current", "t_ramp": 0.4},
        {"id": "slow", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": 0.25, "sigma": 0.01, "penalty": "hard"}, KEEP_ORI]}


def press_spec(force, xy, **kw):
    return {"terms": [{"id": "press", "level": "tcp_force", "attr": "force", "frame": "surface:table", "axes": ["z"], "mode": "target", "target": float(force), "sigma": 2.0,
                       "weight": 3, "profile": "ramp_from_current", "t_ramp": 0.2, **kw},
                      {"id": "xy", "level": "tcp_motion", "attr": "pos", "frame": "surface:table", "axes": ["x", "y"], "mode": "target", "target": list(xy), "sigma": 0.005, "weight": 2},
                      KEEP_ORI]}


def t20_constant_force():
    rows, ok = [], True
    for target in (4.0, 8.0, 15.0):
        cl, p0, R0 = scene_loop()
        cl.run([approach_spec((-0.10, 0.0))] * 6)
        t_press = cl.t
        log = cl.run([press_spec(target, (-0.10, 0.0))] * 14); finish(cl)
        m = log["t"] >= t_press
        t, F = log["t"][m] - t_press, -log["F"][m, 2]
        steady = F[t > t[-1] - 1.0]
        t_c = t[np.argmax(F > 1.0)] if (F > 1.0).any() else float("nan")
        bad = np.where(np.abs(F - target) > 2.0)[0]
        settle = t[bad[-1]] if len(bad) else 0.0
        xy = np.linalg.norm(log["p"][-1, :2] - np.array([0.45, 0.0])) * 1000
        good = abs(steady.mean() - target) < 2.0
        rows.append(f"{'✓' if good else '✗'} 目标 {target:4.1f} N:最后 1 s 平均 {steady.mean():5.2f} N(波动 ±{steady.std():.2f});碰上时的峰值 {F.max():5.1f} N;{t_c:.1f} s 碰到桌面,"
                    f"{settle:.1f} s 之后一直在 ±2 N 内;xy 偏移 {xy:.1f} mm;力矩变化率最大 {log['raw_rate'][60:].max():.0f} Nm/s")
        ok &= good
        RESULTS.setdefault("_curves", {})[f"T20:{target:g}"] = {"t": t[::10].tolist(), "F": F[::10].tolist()}
    e = cl.est["surface:table"]
    rows.append(f"在线估计(最后一次):接触面高度 {-e['s_n']:.4f} m(桌面 {TABLE_Z:.3f},夹爪指尖比 TCP 长 8 mm,所以 TCP 停在约 0.108);环境刚度 {e['k_e']:.0f} N/m(没有足够的位移变化,保持默认值)")
    record("T20", "L3 恒力接触:从桌面上方 4 cm 压到目标力", rows, ok, "文档指标:稳态力误差 < 2 N。起点没有接触,力目标自己把参考带向桌面(靠近速度上限 3 cm/s)。")


def t21_guarded_approach():
    cl, p0, R0 = scene_loop()
    cl.run([approach_spec((-0.10, 0.0))] * 6)
    t0 = cl.t
    spec = {"terms": [{"id": "down", "level": "tcp_motion", "attr": "lin_vel", "frame": "surface:table", "axes": ["z"], "mode": "target", "target": -0.03, "sigma": 0.01, "weight": 2},
                      {"id": "guard", "level": "tcp_force", "attr": "force", "frame": "surface:table", "axes": ["z"], "mode": "upper", "ub": 6.0, "sigma": 2.0, "penalty": "hard"},
                      {"id": "xy", "level": "tcp_motion", "attr": "pos", "frame": "surface:table", "axes": ["x", "y"], "mode": "target", "target": [-0.10, 0.0], "sigma": 0.005, "weight": 2},
                      KEEP_ORI]}
    log = cl.run([spec] * 10); finish(cl)
    m = log["t"] >= t0
    t, F = log["t"][m] - t0, -log["F"][m, 2]
    steady = F[t > t[-1] - 1.0]
    rows = [f"速度目标「向下 3 cm/s」+ hard 上界「压力 <= 6 N」:碰到桌面后压力稳定在 {steady.mean():.2f} N(±{steady.std():.2f}),峰值 {F.max():.1f} N;"
            f"参考最多压到桌面以下 {(TABLE_Z + 0.0085 - log['p_ref'][m, 2].min()) * 1000:.0f} mm 就不再往下"]
    record("T21", "L3 力上界:带保护的下探", rows, steady.mean() < 6.0 + 2.0 and F.max() < 6.0 + 2.0 * 3 and steady.mean() > 1.0,
           "通过线:稳态压力不超过上界 1σ(2 N),峰值不超过上界 3σ,并且确实碰到了(> 1 N)。")


def t22_wipe():
    doc = json.loads((Path(__file__).parent / "specs" / "wipe_table_doc_example.json").read_text(encoding="utf-8"))
    cl, p0, R0 = scene_loop(surface_origin=(0.30, -0.20))                      # 桌面坐标 (0.10, 0.20) = 基座 (0.40, 0.00)
    cl.run([approach_spec((0.10, 0.20))] * 6)
    cl.run([press_spec(8.0, (0.10, 0.20))] * 8)
    t0 = cl.t
    log = cl.run([doc] * 6); finish(cl)
    first = (log["t"] >= t0) & (log["t"] < t0 + 0.5)                          # 刚开始滑动的 0.5 s 单独看
    F_first = -log["F"][first, 2]
    m = log["t"] >= t0 + 0.5
    F = -log["F"][m, 2]
    Ft = np.linalg.norm(log["F"][m, :2], axis=1)
    x = log["p"][:, 0]
    vx = (x[-1] - x[np.argmax(m)]) / (log["t"][-1] - log["t"][np.argmax(m)])
    cone = np.rad2deg(np.arccos(np.clip(-log["R"][m][:, 2, 2], -1, 1)))
    e = cl.est["surface:table"]
    rows = [f"文档 §9.3 的规格原样(6 项,含 press 8 N):擦拭 2.5 s,压力平均 {F.mean():.2f} N(±{F.std():.2f},范围 {F.min():.1f}–{F.max():.1f});"
            f"vx 平均 {vx * 1000:.1f} mm/s(目标 50);|vy| 最大 {np.abs(log['v'][m, 1]).max() * 1000:.1f} mm/s;工具轴偏离竖直最大 {cone.max():.2f}°",
            f"切向力平均 {Ft.mean():.2f} N,实际摩擦比 {Ft.mean() / max(F.mean(), 1e-6):.2f};在线估计的摩擦系数 {e['mu']:.2f}(初值 0.3);力矩变化率最大 {log['raw_rate'][m].max():.0f} Nm/s",
            f"刚开始滑动的 0.5 s:压力最低掉到 {F_first.min():.1f} N,低于 3 N 的时间 {(F_first < 3.0).sum()} ms(关节摩擦换向),接触状态没有翻转:{not np.diff(log['contact'][first | m].astype(int)).any()}"]
    record("T22", "L3 文档 §9.3 擦桌子示例(完整,带力项)", rows, abs(F.mean() - 8.0) < 2.0 and abs(vx - 0.05) / 0.05 < 0.2 and F.min() > 3.0,
           "通过线(起步 0.5 s 之后):压力平均在 8 ± 2 N、不低于 3 N(没有脱离),速度误差 < 20%。起步那一下的压力下跌单列。")


def t23_lose_contact():
    cl, p0, R0 = scene_loop()
    xy = (-0.10, 0.40)                                                           # 基座 (0.45, 0.40),桌子边缘在 y = 0.45
    cl.run([approach_spec(xy)] * 6)
    cl.run([press_spec(8.0, xy)] * 8)
    t0 = cl.t
    spec = {"terms": [{"id": "press", "level": "tcp_force", "attr": "force", "frame": "surface:table", "axes": ["z"], "mode": "target", "target": 8.0, "sigma": 2.0, "weight": 3},
                      {"id": "slide", "level": "tcp_motion", "attr": "lin_vel", "frame": "surface:table", "axes": ["y"], "mode": "target", "target": 0.05, "sigma": 0.01, "weight": 2},
                      {"id": "x", "level": "tcp_motion", "attr": "pos", "frame": "surface:table", "axes": ["x"], "mode": "target", "target": -0.10, "sigma": 0.005, "weight": 2},
                      KEEP_ORI]}
    log = cl.run([spec] * 10); finish(cl)
    m = log["t"] >= t0
    z, vz, F = log["p"][m, 2], log["v"][m, 2], -log["F"][m, 2]
    off = np.argmax(F[200:] < 0.5) + 200 if (F[200:] < 0.5).any() else None
    surface = TABLE_Z + 0.0085
    rows = [f"压着 8 N 沿 +y 以 5 cm/s 滑出桌子边缘:" + (f"{log['t'][m][off] - t0:.2f} s 时脱离;" if off is not None else "没有脱离;")
            + f"脱离后 TCP 最低到桌面以下 {(surface - z.min()) * 1000:.0f} mm,最大下落速度 {(-vz).max() * 1000:.0f} mm/s;末端 z 速度 {vz[-1] * 1000:.1f} mm/s"
            + f"(表面已判为丢失:{cl.est['surface:table']['lost']});"
            f"门控系数末值 {cl.exe.g_c:.2f},积分项末值 {cl.exe.W_I:.2f} N"]
    record("T23", "L3 失去接触保护", rows, off is not None and (surface - z.min()) < 0.08 and (-vz).max() < 0.4 and cl.exe.g_c < 0.05 and abs(vz[-1]) < 0.025,
           "通过线:脱离后下落不超过 8 cm、速度不超过 0.4 m/s,前馈门控关到 0,之后往下找表面的速度不超过 2.5 cm/s(比感知给的表面多找 3 cm 还没碰到就停)。")


TESTS = {"T1": t1_point_to_point, "T2": t2_constant_velocity, "T3": t3_orientation, "T4": t4_pos_ball, "T5": t5_joint_target,
         "T6": t6_joint_speed_limit, "T7": t7_joint_range_vs_task, "T8": t8_tau_act, "T9": t9_compile, "T10": t10_window_switch,
         "T11": t11_fixed_terms, "T12": t12_frames, "T14": t14_doc_example, "T15": t15_terminal, "T16": t16_other_forms,
         "T20": t20_constant_force, "T21": t21_guarded_approach, "T22": t22_wipe, "T23": t23_lose_contact, "T13": t13_study}


def plots(out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    CJK_FONT = next((f.name for f in font_manager.fontManager.ttflist if "Sans CJK" in f.name), "DejaVu Sans")
    plt.rcParams["font.sans-serif"] = [CJK_FONT, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    C = RESULTS.get("_curves", {})
    t1 = {k.split(":", 1)[1]: v for k, v in C.items() if k.startswith("T1:")}
    if t1:
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        for k, v in t1.items():
            ax.plot(v["t"], v["err_mm"], label=k)
        ax.axhline(5, ls="--", c="gray", lw=1); ax.text(1.42, 5.6, "5 mm", color="gray", fontsize=9)
        for x in (0.5, 1.0):
            ax.axvline(x, ls=":", c="gray", lw=1)
        ax.set_yscale("log"); ax.set_xlabel("时间 (s)"); ax.set_ylabel("TCP 到目标的距离 (mm)"); ax.set_title("T1 点到点:位置误差(竖线 = 窗口边界)")
        ax.legend(frameon=False, fontsize=9); fig.tight_layout(); fig.savefig(out / "T1_point_to_point.png", dpi=130); plt.close(fig)
    if "T2" in C:
        v = C["T2"]; fig, ax = plt.subplots(figsize=(7.2, 3.2))
        ax.plot(v["t"], np.array(v["vx"]) * 1000, label="vx"); ax.plot(v["t"], np.array(v["vy"]) * 1000, label="vy"); ax.plot(v["t"], np.array(v["vz"]) * 1000, label="vz")
        ax.axhline(50, ls="--", c="gray", lw=1); ax.set_xlabel("时间 (s)"); ax.set_ylabel("TCP 速度 (mm/s)"); ax.set_title("T2 匀速直线:目标 vx = 50 mm/s")
        ax.legend(frameon=False, fontsize=9, ncol=3); fig.tight_layout(); fig.savefig(out / "T2_constant_velocity.png", dpi=130); plt.close(fig)
    if "T10" in C:
        v = C["T10"]; fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True)
        p = np.array(v["p"]); p = (p - p[0]) * 1000
        for i, n in enumerate("xyz"):
            axs[0].plot(v["t"], p[:, i], label=n)
        axs[0].set_ylabel("TCP 位移 (mm)"); axs[0].legend(frameon=False, fontsize=9, ncol=3); axs[0].set_title("T10 连续 8 个窗口(竖线 = 窗口切换)")
        axs[1].plot(v["t"], v["rate"], lw=0.8); axs[1].axhline(1000, ls="--", c="gray", lw=1); axs[1].set_yscale("log")
        axs[1].set_ylabel("想要的力矩变化率 (Nm/s)"); axs[1].set_xlabel("时间 (s)")
        for ax in axs:
            for x in v["switch"]:
                ax.axvline(x, ls=":", c="gray", lw=1)
        fig.tight_layout(); fig.savefig(out / "T10_window_switch.png", dpi=130); plt.close(fig)


def main() -> int:
    global CONFIG, RESULTS, PLAN_MS
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--config", default="doc,tuned", help="doc / tuned / doc,tuned")
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = ap.parse_args()
    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(TESTS)
    t0 = time.time()
    summary = {}
    for ci, cname in enumerate(c.strip() for c in args.config.split(",")):
        CONFIG, RESULTS, PLAN_MS = CONFIGS[cname], {}, []
        out = args.out / cname
        out.mkdir(parents=True, exist_ok=True)
        print(f"\n################ 配置 {cname}: {CONFIG} ################")
        for n in names:
            if n in ("T9", "T13") and ci > 0:                 # 编译校验和参数研究与配置无关,只跑一次
                continue
            TESTS[n]()
        pm = np.array(PLAN_MS) if PLAN_MS else np.zeros(1)
        timing = {"cycles": int(pm.size), "median_ms": float(np.median(pm)), "p95_ms": float(np.percentile(pm, 95)), "max_ms": float(pm.max())}
        print(f"\n规划周期耗时({timing['cycles']} 个周期,仅供参考):中位 {timing['median_ms']:.1f} ms,95 分位 {timing['p95_ms']:.1f} ms,最大 {timing['max_ms']:.1f} ms")
        RESULTS["_timing"], RESULTS["_config"] = timing, {"name": cname, **{k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()} for k, v in CONFIG.items()}}
        (out / "validation.json").write_text(json.dumps(RESULTS, ensure_ascii=False, indent=1), encoding="utf-8")
        plots(out)
        summary[cname] = {k: (v["passed"], v["title"]) for k, v in RESULTS.items() if not k.startswith("_")}
    print("\n=== 汇总 ===")
    keys = [k for k in TESTS if any(k in v for v in summary.values())]
    for k in keys:
        cells = "  ".join(f"{c}: {'通过  ' if summary[c][k][0] else '未通过'}" if k in summary[c] else f"{c}: ——    " for c in summary)
        title = next(v[k][1] for v in summary.values() if k in v)
        print(f"  {k:<4} {cells}  {title}")
    print(f"\n用时 {time.time() - t0:.0f} s;结果在 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
