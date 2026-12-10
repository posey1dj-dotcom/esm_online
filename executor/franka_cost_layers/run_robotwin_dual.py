#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""原版 RoboTwin 2.0 的【双臂同步】任务(2026-10-08):两台 Panda 同时由大模型指挥,每份规格分 left / right 两半,两套 MPPI 锁步执行(cost_layers.robotwin_orig.DualCoupler),
场景每个物理步只步进一次,成败用原版 check_success。

    MUJOCO_GL=egl .venv/bin/python run_robotwin_dual.py --tasks pick_dual_bottles,lift_pot --episodes 3 --out results/robotwin_orig/dual_qwen30b_think

大模型的输出格式(和单臂的区别只在 terms / gripper 分到两只手下面):
    {"intent": "...", "memo": "...", "done": false,
     "left":  {"terms": [...], "gripper": {"width": 0}},
     "right": {"terms": [...], "gripper": {"width": 0.08}}}
一只手这一份不动就写 "terms": [](程序替它保持原地)。每只手的 terms 用自己的基座系 / 共用的 surface:table、object:*、grasp:* 坐标系,
另一只手此刻的 TCP 位姿是 frame "tcp:other"。两只手的规格在同一个窗口里同时执行。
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

from cost_layers.llm import cost_llm_model, SYSTEM_PROMPT, QuotaExhausted, make_llm
from cost_layers.robotwin_orig import DualCoupler, RoboTwinServer, make_robotwin_loop
from cost_layers.sim import quat_wxyz, rot_log
from robotwin_pads import tool_down
from run_llm import chk
from run_robotwin_orig import ENDING, obj_geometry, top_grasp_frames
from run_robotwin_tools import TOOLS_DOC

ARMS = ("left", "right")
ZH = {"left": "左臂", "right": "右臂"}

DUAL_DOC = """
## 双臂(这个任务两台机械臂都由你控制,以这里为准)
- 桌子两侧各一台 Panda:left(站在桌子左侧)和 right(右侧),两台的基座系不同,但 surface:table、object:*、grasp:*、tcp:other 这些坐标系对两只手都给(各自换到自己的基座系),
  所以位置目标尽量写在 surface:table 或 object:* 下,不要写 base。
- 输出格式:{"intent", "memo", "done", "left": {"terms": [...], "gripper": {...}}, "right": {"terms": [...], "gripper": {...}}}。
  每只手的 terms 就是单臂的写法(level / attr / frame / axes / mode / target / sigma / weight);这一份不想让某只手动就写 "terms": [],程序替它保持原地。
  gripper 写在各自的手下面,只在要改变那只手夹爪状态的那一份里写。
- 两只手的规格在同一个窗口里【同时】执行,一份规格沿用到两只手都停稳(最多 6 秒)。要两手一起抬起同一个物体时,两边的位置目标写成在 surface:table 下
  各自【现在的位置】加同样的 Δz(每份抬 3–5 cm),姿态都写保持(frame tool),一份一份地抬;两边写的高度不一样物体就会被扭。
- tcp:other:另一只手此刻的 TCP 位姿(位置 = 它的 TCP,姿态 = 它的工具姿态)。两只手的手指、手腕要留出 6 cm 以上的间距,不要让两个 TCP 的位置目标相距 8 cm 以内。
- 哪只手拿哪个物体:靠近哪只手就用哪只手;左右两边的东西分别用左右手同时做,比一只手来回快得多。
- 每只手的「夹爪」行、「夹着」、「TCP 位置」在输入里分别列出;两只手的 grasp:* 坐标系也分别给(同一个物体两只手看到的抓取姿态不一样)。
"""


def hand_to_tcp(cl, pose_world) -> tuple:
    """原版的 panda_hand 位姿(世界系 7 个数)→ 本臂基座系下的 TCP 位姿 (R, p)。"""
    R_h, p_h = cl.to_base(pose_world)
    b = mujoco.mj_name2id(cl.m, mujoco.mjtObj.mjOBJ_BODY, "hand_hand")
    off = cl.d.xmat[b].reshape(3, 3).T @ (cl.tcp()[0] - cl.d.xpos[b])
    return R_h, p_h + R_h @ off


def grippers_open(world) -> dict:
    return chk("两只夹爪都是张开的", f"指令开度 {world['arms']['left']['grip_val']:.2f} / {world['arms']['right']['grip_val']:.2f}(要 > 0.8)",
               bool(world["arms"]["left"]["grip_val"] > 0.8 and world["arms"]["right"]["grip_val"] > 0.8))


# ───────────────────────────────────────────────────────────── 任务
def task_pick_dual_bottles(info: dict, loops: dict) -> dict:
    """envs/pick_dual_bottles.py:左手拿 bottle1、右手拿 bottle2,各提到自己的目标点上方。check_success:每个瓶子的功能点 0 离目标点 x、y 各 10 cm 以内,世界 z > 0.89(桌面 0.74)。"""
    keys = {"left": ("bottle1", "bottle_left"), "right": ("bottle2", "bottle_right")}
    tgt_w = {"left": info["task_poses"]["left_target_pose"], "right": info["task_poses"]["right_target_pose"]}
    geo = {arm: obj_geometry(info, loops[arm], keys[arm][0]) for arm in ARMS}

    def frames(cl, arm):
        fr = cl.actor_frames()
        out = {}
        for a in ARMS:
            key, name = keys[a]
            M, origin, _, _ = geo[a]
            R_m, p_m = fr[key]
            out[f"object:{name}"] = (R_m @ M, p_m + R_m @ origin)
            out[f"object:target_{a}"] = (np.eye(3), cl.to_base(tgt_w[a])[1])
        return out

    def tool_frames(cl, arm, s, obj):
        out = {}
        for a in ARMS:
            out.update(top_grasp_frames(keys[a][1])(cl, s, obj))
        return out

    def detail(world):
        out = []
        for a in ARMS:
            fp = np.asarray(world["fps"][keys[a][0]][0], dtype=float)
            t = np.asarray(tgt_w[a], dtype=float)
            out.append(chk(f"{keys[a][1]} 的功能点离 target_{a} 水平 x、y 各 10 cm 以内", f"x {abs(fp[0] - t[0]) * 100:.1f} cm、y {abs(fp[1] - t[1]) * 100:.1f} cm",
                           bool(abs(fp[0] - t[0]) < 0.1 and abs(fp[1] - t[1]) < 0.1)))
            out.append(chk(f"{keys[a][1]} 的功能点离桌面 15 cm 以上(世界 z > 0.89)", f"离桌面 {(fp[2] - info['table_z']) * 100:.1f} cm", bool(fp[2] > 0.89)))
        return out

    dims = {keys[a][1]: geo[a][2] for a in ARMS}
    text = ("【任务】桌面左侧有一个瓶子 object:bottle_left(离左臂近),右侧有一个瓶子 object:bottle_right(离右臂近),都立在桌面上(原版 001_bottle 模型,"
            + ";".join(f"{n} 包围盒 {d[0] * 100:.1f} × {d[1] * 100:.1f} × 高 {d[2] * 100:.1f} cm" for n, d in dims.items())
            + ")。左臂拿起 bottle_left、右臂拿起 bottle_right,各自提到自己的目标点:object:target_left / object:target_right(只是位置,在桌面上方约 26 cm)。"
              "判定(原版 check_success):每个瓶子的功能点(瓶身中部的标注点,和瓶子中心差不多)离各自目标点水平 x、y 各 10 cm 以内,并且离桌面 15 cm 以上。两只手同时拿着就算完成,不用松手。"
              "两瓶子相距约 30 cm,两只手可以同时做:同一份规格里左手去 bottle_left 上方、右手去 bottle_right 上方。完成后写 done(不要松手、不要抬到 20 cm 以上)。")
    tools = (f"- object:bottle_left / object:bottle_right 的原点是夹它时 TCP 该在的位置(瓶子中心高度);grasp:bottle_left、grasp:bottle_right 是对应的竖直朝下抓取姿态"
             "(每只手看到的不一样,用自己那只手的输入)。瓶子是圆的,任何绕竖直轴的转角都能夹。\n"
             "- 目标点 object:target_left / object:target_right 的原点离桌面约 26 cm:夹住瓶子后把 TCP 移到目标点原点附近(瓶子的功能点就会满足判定)。\n")
    return {"text": text, "objects": {a: {keys[a][1]: {"key": keys[a][0], "dims": geo[a][2], "z_off": geo[a][3]}} for a in ARMS},
            "frames": frames, "tool_frames": tool_frames, "detail": detail, "tools_doc": tools, "labels": {keys[a][0]: f"object:{keys[a][1]}" for a in ARMS}}


def task_lift_pot(info: dict, loops: dict) -> dict:
    """envs/lift_pot.py:两只手各抓锅的一个把手(原版标注的接触点 0 = 左手、1 = 右手),一起把锅抬起。check_success:锅世界 z > 0.82(桌面 0.74,即抬起 8 cm 以上),
    左右 TCP 离各自接触点 3 cm 以内,锅保持正立(z 轴和竖直夹角余弦 > 0.8)。"""
    root = info["artics"]["pot"]["links"][0]

    def pot_pose(world):
        return np.asarray(world["artics"]["pot"]["links"][root], dtype=float)

    def frames(cl, arm):
        w = cl.world
        R, p = cl.to_base(pot_pose(w))
        return {"object:pot": (R, p)}

    CP = {"left": 0, "right": 1}                                           # 原版 check_success:左手对接触点 0,右手对接触点 1

    def tool_frames(cl, arm, s, obj):
        by_arm = cl.world["artics"]["pot"]["cp_hand_by_arm"]
        out = {}
        for a, i in CP.items():
            cps = by_arm[a]
            if i < len(cps) and cps[i]["hand"]:
                out[f"grasp:pot_{a}"] = hand_to_tcp(cl, cps[i]["hand"][0])
        return out

    def detail(world):
        p = pot_pose(world)
        qw, qx, qy, qz = p[3:]
        up = 1 - 2 * (qx * qx + qy * qy)                                   # 锅 z 轴和世界 z 轴的夹角余弦
        out = [chk("锅离桌面 8 cm 以上(世界 z > 0.82)", f"{(p[2] - info['table_z']) * 100:.1f} cm", bool(p[2] > 0.82)),
               chk("锅保持正立(z 轴和竖直的夹角余弦 > 0.8)", f"{up:.2f}", bool(up > 0.8))]
        for a, i in CP.items():
            try:
                cl = loops[a]
                center = np.asarray(world["artics"]["pot"]["cp_hand_by_arm"][a][i]["center"], dtype=float)[:3]
                tcp_w = cl.p_wb + cl.R_wb @ cl.tcp()[0]
                d = float(np.linalg.norm(tcp_w - center))
                out.append(chk(f"{ZH[a]} TCP 离把手接触点 3 cm 以内", f"{d * 100:.1f} cm", d < 0.03))
            except Exception:                                              # noqa: BLE001
                pass
        return out

    text = ("【任务】桌面中央有一口带两个把手的锅 object:pot(原版 060_kitchenpot 模型,把手朝左右两侧)。两只手各夹住一侧的把手,然后【一起】把锅竖直抬起 8 cm 以上,保持锅是平的。"
            "判定(原版 check_success):锅离桌面 8 cm 以上;锅保持正立;左右两只夹爪都还夹在各自的把手上(夹爪本体离标注的把手点 3 cm 以内)。抬起来后保持住写 done(不要松手)。")
    tools = ("- grasp:pot_left(给左臂)、grasp:pot_right(给右臂):原版标注的抓把手位姿,位置 = 夹把手时 TCP 该在的位置,姿态 = 该有的工具姿态(不一定竖直朝下,照写 frame 就行)。"
             "去抓时先到它上方 / 外侧 6–8 cm(沿它的 z 轴反向退),再沿直线靠上去,停稳后合爪(两只手可以同时)。\n"
             "- 两只手都夹住以后,抬起要同步:同一份规格里两只手的位置目标都写 surface:table 下各自现在的位置 + 同样的 Δz(每份 3–4 cm),姿态 frame tool 保持。锅有重量,接触保护阈值已放宽到 40 N。\n")
    return {"text": text, "objects": {a: {} for a in ARMS}, "frames": frames, "tool_frames": tool_frames, "detail": detail, "tools_doc": tools,
            "labels": {"pot": "object:pot"}, "hold_guard": 40.0, "grasp_frames": {"left": "grasp:pot_left", "right": "grasp:pot_right"}}


def task_scan_object(info: dict, loops: dict) -> dict:
    """envs/scan_object.py(2026-10-21):一只手拿扫码枪(024_scanner)、另一只手拿茶叶盒(112_tea-box),用扫码枪对着盒子扫。
    哪只手拿扫码枪按原版:扫码枪在世界 x < 0(左半边)就是左手。原版 check_success:盒子中心 P 投到扫码枪出光点(功能点 0)的光轴(+z)上,
    投影点离出光点每个世界轴 < 2.5 cm,沿光轴的距离在 0–7 cm 之间,两只夹爪都合着。"""
    from cost_layers.ext_pose import quat_to_R as quat_R
    sc_arm = "left" if info["state"]["actors"]["scanner"][0] < 0 else "right"      # 原版:扫码枪在世界 x < 0 就是左手拿
    bx_arm = "right" if sc_arm == "left" else "left"
    geo = {"scanner": obj_geometry(info, loops[sc_arm], "scanner"), "box": obj_geometry(info, loops[bx_arm], "object")}
    keys = {"scanner": "scanner", "box": "object"}
    T_tab = {a: loops[a].to_base([0.0, 0.0, info["table_z"], 1.0, 0.0, 0.0, 0.0])[1] for a in ARMS}
    tb = lambda a, x: np.round(np.asarray(x, float) - T_tab[a], 3).tolist()

    def T(v):
        return quat_R(v[3:7]), np.asarray(v[:3], dtype=float)

    def frames(cl, arm):
        fr = cl.actor_frames()
        out = {}
        for nm, key in keys.items():
            M, origin, _, _ = geo[nm]
            R_m, p_m = fr[key]
            out[f"object:{nm}"] = (R_m @ M, p_m + R_m @ origin)
        return out

    def tool_frames(cl, arm, s, obj):
        return {**top_grasp_frames("scanner")(cl, s, obj), **top_grasp_frames("box")(cl, s, obj)}

    def emit_world(world):
        return T(world["fps"]["scanner"][0])                               # 出光点:光线沿它的 +z 射出

    def box_center_world(world):
        R, p = T(world["actors"]["object"])
        return np.diag([1.0, -1.0, -1.0]), p                              # 盒子中心;姿态取世界轴、z 朝下(从上往下照的方向)

    def detail(world):
        Re, F = emit_world(world)
        P = T(world["actors"]["object"])[1]
        v = Re[:, 2]
        d = float(v @ (P - F))
        lat = np.abs(F + d * v - P)
        return [chk("盒子中心在扫码枪光轴前方 0–7 cm", f"{d * 100:.1f} cm", 0.0 < d < 0.07),
                chk("盒子中心离光轴每个世界轴 < 2.5 cm", f"{np.round(lat * 100, 1).tolist()} cm", bool(np.all(lat < 0.025))),
                chk("两只夹爪都合着", f"{world['arms']['left']['grip_val']:.2f} / {world['arms']['right']['grip_val']:.2f}",
                    bool(world["arms"]["left"]["grip_val"] < 0.2 and world["arms"]["right"]["grip_val"] < 0.2))]

    def extra_text(a, s, fr):
        """两种做法都给同样的事实:出光点此刻在本臂基座系 / TCP 坐标下的位置和光轴方向(基线用 point / ori_cone 写,skill 用 ext:scan_emit)。"""
        cl = loops[a]
        Re, F = emit_world(cl.world)
        R_b, p_b = cl.R_wb.T @ Re, cl.R_wb.T @ (F - cl.p_wb)
        rel, axis_t = s["R"].T @ (p_b - s["p"]), s["R"].T @ R_b[:, 2]
        P = cl.R_wb.T @ (T(cl.world["actors"]["object"])[1] - cl.p_wb)
        return (f"扫码枪出光点(光线沿它的 +z):在 surface:table 下 {tb(a, p_b)},光线方向(本臂基座系){np.round(R_b[:, 2], 3).tolist()};"
                f"在本臂 TCP 坐标下位置 {np.round(rel, 4).tolist()}、光线方向 {np.round(axis_t, 3).tolist()}"
                + (f"(扫码枪在这只手里时,这两个数是固定的:可以当 point 和 ori_cone 的 tool_axis 用)" if a == sc_arm else "")
                + f"\n盒子中心在 surface:table 下 {tb(a, P)}")

    wt = lambda cl: cl.R_wb @ cl.tcp()[0] + cl.p_wb                      # TCP 的世界坐标

    def aim_text(a):
        """aim 用:不给坐标,只说现在对得怎么样(和原版判定同一套量)。"""
        w = loops[a].world
        Re, F = emit_world(w)
        P = T(w["actors"]["object"])[1]
        v = Re[:, 2]
        d = float(v @ (P - F))
        off = float(np.linalg.norm(F + d * v - P))
        return (f"现在:盒子中心在扫码枪光线前方 {d * 100:.1f} cm(要 0–7 cm),离光线 {off * 100:.1f} cm(要每个方向 < 2.5 cm);"
                f"两只手 TCP 相距 {np.linalg.norm(wt(loops['left']) - wt(loops['right'])) * 100:.0f} cm。")

    def ext(world):
        Re, F = emit_world(world)
        return {"scan_emit": (Re, F), "box_center": box_center_world(world)}

    zh_s, zh_b = ZH[sc_arm], ZH[bx_arm]
    sx = 1 if sc_arm == "left" else -1                                    # 原版脚本:光线水平、从扫码枪那一侧射向另一只手(世界 ±x)
    d_s, d_b = geo["scanner"][2], geo["box"][2]
    text = (f"【任务】桌上有一把扫码枪 object:scanner(024_scanner,包围盒 {d_s[0] * 100:.1f} × {d_s[1] * 100:.1f} × {d_s[2] * 100:.1f} cm,离{zh_s}近)"
            f"和一个茶叶盒 object:box(112_tea-box,约 {d_b[0] * 100:.1f} × {d_b[1] * 100:.1f} × {d_b[2] * 100:.1f} cm,离{zh_b}近)。"
            f"{zh_s}({sc_arm})拿起扫码枪、{zh_b}({bx_arm})拿起盒子,两只手都抬起来,然后用扫码枪对着盒子扫:"
            "扫码枪出光点射出的光线要穿过盒子中心。判定(原版 check_success):盒子中心在光线前方 0–7 cm(盒子半边约 3.8 cm,所以出光点离盒子表面 0–3 cm),"
            "盒子中心离光线所在直线每个世界轴方向 < 2.5 cm,两只手都还夹着各自的东西。做到后保持住写 done(不要松手)。")
    if info.get("prefix") == "scan_hold":
        text += (f"\n【开局】原版脚本已经替你做完了抓取:{zh_s}已经夹着扫码枪、{zh_b}已经夹着盒子,两只手都抬起来了(离桌面约 13 cm)。"
                 "你只需要做扫的那一步。全程两只夹爪都不要张开(gripper 不要写)。")
    tools = ("- grasp:scanner / grasp:box 是对应物体竖直朝下的抓取姿态(每只手看到的不一样,用自己那只手的输入)。扫码枪平放着,从上往下夹枪身中部。\n"
             "- 输入里每次都会给「扫码枪出光点」的位置和光线方向:光线沿出光点的 +z 射出,扫码枪平放时光线大致朝下(随型号斜 10–35°)。\n"
             "- 建议的做法(原版脚本就是这么做的,两手 TCP 相距约 40 cm):拿盒子的手把盒子举到桌面中线附近、离桌面约 20 cm 停稳;拿扫码枪的手从自己那一侧【水平】照过去:光线方向大致是世界 ±x(朝着另一只手的方向),出光点在盒子中心外侧约 5 cm。不要从正上方往下照:拿盒子的手是从上往下夹的,夹爪就在盒子顶上,从上面照两只手会撞在一起。\n"
             "- 两只手之间系统自动加了一项间距约束(_sep:两个 TCP 至少相距 " f"{MIN_SEP * 100:.0f}" "cm,软约束);两只手互相挤住会触发接触保护,扫码枪会被挤掉。\n")
    ext_doc = (f"- 这个任务的外部坐标系(两只手都给,各自换到自己的基座系):ext:scan_emit = 扫码枪出光点(光线沿它的 +z),{zh_s}拿着扫码枪以后它就是这只手可以控制的 body;"
               "ext:box_center = 盒子中心(z 轴朝下,x / y 沿世界轴),跟着拿盒子的手动。\n"
               f"- 扫的那一步用一条 skill 就够({sc_arm} 那只手):{{\"skill\": \"track_pose\", \"controlled\": \"ext:scan_emit\", \"target\": \"ext:box_center\", "
               "\"orient\": \"axis\", \"controlled_axis\": [0,0,1], \"target_axis\": " f"[{sx},0,0], \"approach_axis\": [{sx},0,0], " "\"standoff_m\": 0.05, \"pos_tol_m\": 0.01, \"ori_tol_deg\": 8, \"match_velocity\": true}}:"
               f"光线(出光点 +z)水平地沿世界 {'+' if sx > 0 else '-'}x 射向盒子中心、出光点在盒子中心外侧 5 cm;盒子在动也会跟着"
               "(ext:box_center 的 x / y 轴就是世界 x / y,所以 target_axis / approach_axis 写的是世界方向)。不要用 [0,0,1](从正上方照,两只手会撞)。\n")
    return {"text": text, "objects": {sc_arm: {"scanner": {"key": "scanner", "dims": d_s, "z_off": geo["scanner"][3]}}, bx_arm: {"box": {"key": "object", "dims": d_b, "z_off": geo["box"][3]}}},
            "frames": frames, "tool_frames": tool_frames, "detail": detail, "tools_doc": tools, "extra_text": extra_text, "ext": ext, "ext_doc": ext_doc,
            "labels": {"scanner": "object:scanner", "object": "object:box"}, "min_sep": MIN_SEP, "aim_text": aim_text,
            "aim_doc": (f"- 这个任务:ext:scan_emit = {zh_s}手里的扫码枪(tool),ext:box_center = {zh_b}手里的盒子(at)。扫的那一步只要 {sc_arm} 那只手写一条:"
                        "{\"skill\": \"aim\", \"tool\": \"ext:scan_emit\", \"at\": \"ext:box_center\", \"from\": \"side\", \"distance_m\": 0.05}。"
                        f"写之前先让 {zh_b}把盒子举到两手中间、离桌面约 20 cm,并且扫码枪在盒子的侧面(不在正上方)。\n")}


MIN_SEP = 0.15                                                          # scan_object:两只手 TCP 的最小间距(软约束,2026-10-21)

TASKS = {"pick_dual_bottles": task_pick_dual_bottles, "lift_pot": task_lift_pot, "scan_object": task_scan_object}


# ───────────────────────────────────────────────────────────── 一局
def run_episode(tname: str, seed: int, info: dict, srv: RoboTwinServer, llm, args, out: Path) -> dict:
    loops = {a: make_robotwin_loop(srv, a, info, device=args.device, strict_terms=True) for a in ARMS}
    dual = DualCoupler(srv, loops["left"], loops["right"])
    task = TASKS[tname](info, loops)
    if getattr(args, "arm_coll", False):                                  # 2026-10-21:两只手之间的碰撞代价(球模型,cost_layers/arm_collision.py)
        from cost_layers.arm_collision import ArmCollision, box_spheres
        for a in ARMS:
            loops[a].arm_coll = ArmCollision(loops[a], loops["right" if a == "left" else "left"], weight=args.arm_coll_w)
            cl, objs = loops[a], task.get("objects", {})                  # 开局已经在手里的东西:按包围盒生成球,挂在 TCP 上(同 CuRobo 的 attached_object)
            objs = objs.get(a, {}) if a in objs else objs
            p_t, R_t = cl.tcp()
            fr, C, Rr = cl.actor_frames(), [], []
            for o in objs.values():
                b = info["actors"].get(o["key"], {}).get("bounds")
                if b is None or o["key"] not in fr:
                    continue
                R_o, p_o = fr[o["key"]]
                lo, hi = np.asarray(b[0], float), np.asarray(b[1], float)
                if np.linalg.norm(R_o @ ((lo + hi) / 2) + p_o - p_t) > 0.10:
                    continue
                T = np.eye(4); T[:3, :3], T[:3, 3] = R_t.T @ R_o, R_t.T @ (p_o - p_t)
                c, r = box_spheres(T, lo, hi)
                C.append(c); Rr.append(r)
            if C:
                cl.coll_attached = (np.concatenate(C), np.concatenate(Rr))
                print(f"   {a} 手里的东西按 {len(cl.coll_attached[1])} 个球算进臂间碰撞(半径 {np.round(cl.coll_attached[1], 3).tolist()})", flush=True)
    hubs = {}
    if args.ext_skill and task.get("ext"):                               # 2026-10-21:外部位姿 + track_pose skill(仿真里用功能点的真值当「外部测量」,每个规划周期都喂)
        from cost_layers.ext_pose import ExtPoseHub
        for a in ARMS:
            cl = loops[a]
            hub = ExtPoseHub(clock=(lambda c=cl: c.t))
            cl.attach_ext(hub)
            hubs[a] = hub
            orig = cl._advance

            def adv(steps, dt, wi, cl=cl, hub=hub, orig=orig):
                orig(steps, dt, wi)
                for nm, (Rw, pw) in task["ext"](cl.world).items():
                    R_b, p_b = cl.R_wb.T @ Rw, cl.R_wb.T @ (pw - cl.p_wb)
                    hub.feed(nm, R_b, p_b, cl.t)
            cl._advance = adv
            for nm, (Rw, pw) in task["ext"](cl.world).items():
                hub.feed(nm, cl.R_wb.T @ Rw, cl.R_wb.T @ (pw - cl.p_wb), cl.t)
    name = f"{tname}_seed{seed}"
    T_tab = {a: loops[a].to_base([0.0, 0.0, info["table_z"], 1.0, 0.0, 0.0, 0.0])[1] for a in ARMS}
    for a in ARMS:
        loops[a].extra_frames["surface:table"] = (np.eye(3), T_tab[a])
    tb = lambda a, x: np.round(np.asarray(x, float) - T_tab[a], 3).tolist()
    ang = lambda Ra, Rb: float(np.rad2deg(np.linalg.norm(rot_log(Ra.T @ Rb))))
    system = SYSTEM_PROMPT + TOOLS_DOC + DUAL_DOC + "\n## 这个任务多出来的工具和事实\n" + task["tools_doc"]
    if hubs:
        from cost_layers.skills import AIM_DOC, EXT_POSE_DOC
        if args.skill_doc == "aim":
            system += AIM_DOC + task.get("aim_doc", "")
        else:
          system += EXT_POSE_DOC + ("\n双臂:skills 和 terms 一样写在各自那只手下面:\"left\": {\"terms\": [...], \"skills\": [...]}。每只手的外部坐标系在自己的基座系里,输入里分开列。\n"
                                    + task.get("ext_doc", ""))
    (out / f"system_prompt_{tname}.txt").write_text(system, encoding="utf-8")
    print(f"\n━━ {name}(原版场景,双臂同步,{args.model}):{task['text'][:100]}…", flush=True)

    def snapshot(a) -> dict:
        cl = loops[a]
        p, R = cl.tcp()
        v = cl.log["v"][-1] if len(cl.log["v"]) else np.zeros(6)
        return {"p": p.copy(), "R": R.copy(), "v": np.asarray(v), "gripper": dict(cl.tcp_state()["gripper"])}

    def all_frames(a, s) -> dict:
        cl = loops[a]
        obj = task["frames"](cl, a)
        tools = task["tool_frames"](cl, a, s, obj)
        cl.extra_frames.update({**obj, **tools})
        ext = hubs[a].frames() if a in hubs else {}
        return {"base": (np.eye(3), np.zeros(3)), "tool": (s["R"], s["p"]), "surface:table": (np.eye(3), T_tab[a]), "tcp:other": cl.extra_frames["tcp:other"], **obj, **tools, **ext}

    def held(a, s, fr):
        g = s["gripper"]
        if not (g["width"] > 0.004 and g["force"] > 5.0 and g["target_width"] < 0.01):
            return None
        cands = {k: float(np.linalg.norm(v[1] - s["p"])) for k, v in fr.items() if k.startswith(("object:", "grasp:"))}
        if not cands:
            return None
        k = min(cands, key=cands.get)
        return k if cands[k] < 0.04 else None

    def message(S, F, last, notes, calls) -> str:
        Ls = [f"## 任务\n{task['text']}", f"\n## 当前状态(第 {calls + 1} 次,t = {loops['left'].t:.1f} s;最多 {args.max_calls} 次)"]
        for a in ARMS:
            s, fr = S[a], F[a]
            h = held(a, s, fr)
            Ls.append(f"### {a}({ZH[a]})\nTCP 在 surface:table 下 {tb(a, s['p'])}(z 是离桌面的高度);速度 {np.linalg.norm(s['v'][:3]):.3f} m/s;"
                      f"工具 z 轴朝 {np.round(s['R'][:, 2], 2).tolist()}\n夹爪:开度 {s['gripper']['width'] * 100:.1f} cm → "
                      + (f"夹着 {h}" if h else "合上了但没夹着东西" if s["gripper"]["target_width"] < 0.01 else "张开着")
                      + f"\n另一只手 tcp:other 在本臂 surface:table 下 {tb(a, fr['tcp:other'][1])}")
            Ls.append("可用坐标系(本臂基座系下的原点 / 轴):")
            for k, (R, p) in fr.items():
                if k in ("base", "tool"):
                    continue
                if k.startswith("ext:"):
                    continue                                                # 外部坐标系单独一节(ext_status_text)
                Ls.append(f"- {k}:原点(surface:table 下){tb(a, p)}" + ("" if k.startswith(("object:", "surface")) and not k.startswith("grasp") else
                          f";工具 z 轴应朝 {np.round(R[:, 2], 2).tolist()},和现在的姿态相差 {ang(R, s['R']):.0f}°"))
            if a in hubs and args.skill_doc == "aim":                        # aim:不给坐标,只给能直接用的名字和对准情况
                Ls.append(f"#### {a} 能用的外部对象:" + "、".join(f"ext:{n}" for n in sorted(hubs[a].tracks)))
                if task.get("aim_text"):
                    Ls.append(task["aim_text"](a))
            else:
                if a in hubs:
                    from cost_layers.skills import ext_status_text
                    Ls.append(ext_status_text(hubs[a], s["R"], s["p"]).replace("## 外部坐标系", f"#### {a} 的外部坐标系"))
                if task.get("extra_text"):
                    Ls.append(task["extra_text"](a, s, fr))
        if last is not None:
            Ls.append("\n## 上一份规格\n你的备忘:" + str(last.get("memo")) + "\n你写的:" + json.dumps({a: last["spec"].get(a) for a in ARMS}, ensure_ascii=False)[:1500])
            for a in ARMS:
                r = (last.get("records") or {}).get(a)
                if r is not None:
                    Ls.append(f"{a}:校验 {'采用' if r['accepted'] else '被拒:' + str(r['reason']) + str(r.get('rejected_terms') or '')}")
                    for f in (last.get("feedback") or {}).get(a, [])[:8]:
                        Ls.append(f"  - {f['id']}({f['attr']}):值 {np.round(np.asarray(f.get('value', 0.0), float), 3).tolist()},residual_sigma {f.get('residual_sigma', 0):.2f}")
        if notes:
            Ls.append("\n## 系统提示\n" + "\n".join(f"- {n}" for n in notes))
        if getattr(llm, "system_suffix", ""):                               # 只给 Qwen:此刻的任务判定(同单臂)
            w_ = loops["left"].world
            bad = [c for c in task["detail"](w_) if not c["ok"]]
            Ls.append("\n## 任务判定(程序按此刻实测算的)\n" + ("全部满足:现在就写 \"done\": true,不要再碰任何物体。" if w_.get("success") else
                                                     "还没满足:" + (";".join(f"{c['label']}(现在 {c['value']})" for c in bad) or "原版 check_success 不成立")))
        Ls.append("\n写出下一份规格(left 和 right 两部分)。")
        return "\n".join(Ls)

    def guards(own, s, skills=None):
        attrs = {(t.get("level"), t.get("attr")) for t in own if isinstance(t, dict)}
        if skills:                                                          # track_pose 会展开出位置 / 姿态项:不再补「原地保持」
            attrs |= {("tcp_motion", "pos"), ("tcp_motion", "ori")}
        extra = []
        if not ({("tcp_motion", "pos"), ("tcp_motion", "pos_ball"), ("joint", "q")} & attrs):
            extra.append({"id": "_stay", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x", "y", "z"], "mode": "target", "target": [float(x) for x in s["p"]], "sigma": 0.005, "weight": 2})
        if not ({("tcp_motion", "ori"), ("tcp_motion", "ori_cone"), ("joint", "q")} & attrs):
            extra.append({"id": "_keep_ori", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target", "target": quat_wxyz(s["R"]).tolist(), "sigma": 0.03, "weight": 2})
        if task.get("min_sep"):                                             # 两只手之间留空(规划器没有臂间碰撞模型):离另一只手的 TCP 至少 min_sep
            extra.append({"id": "_sep", "level": "tcp_motion", "attr": "pos_ball", "frame": "tcp:other", "mode": "lower", "center": [0.0, 0.0, 0.0],
                          "radius": float(task["min_sep"]), "sigma": 0.01, "weight": 3})
        if task.get("hold_guard") and not any(t.get("level") == "tcp_force" for t in own if isinstance(t, dict)):
            extra.append({"id": "_guard", "level": "tcp_force", "attr": "force_norm", "frame": "tool", "mode": "upper", "ub": float(task["hold_guard"]), "sigma": 1.0, "penalty": "hard"})
        return extra

    def check_side(a, part, fr):
        if not isinstance(part, dict) or not isinstance(part.get("terms"), list):
            return f"{a} 下面没有 terms 列表"
        for t in part["terms"]:
            if not isinstance(t, dict):
                return f"{a}:terms 里有不是对象的项"
            if str(t.get("id", "")).startswith("_"):
                return f"{a} 项 {t.get('id')}:id 不能以下划线开头"
            if t.get("attr") == "ori" and t.get("mode") == "target":
                tv = np.asarray(t.get("target", [1]), dtype=float).reshape(-1)
                zero = (tv.size == 3 and float(np.abs(tv).max()) < 1e-3) or (tv.size == 4 and abs(abs(tv[0]) - 1.0) < 1e-3 and float(np.abs(tv[1:]).max()) < 1e-3)
                if not zero:
                    return f"{a} 项 {t.get('id')}:姿态目标只能写 [0,0,0] 并用 frame 选姿态(grasp:*、tool、tcp:other)"
            if t.get("frame") not in fr and t.get("level") == "tcp_motion":
                return f"{a} 项 {t.get('id')}:frame {t.get('frame')} 不存在;可用:" + "、".join(fr)
        return None

    def settle(grip_cmd: bool) -> int:
        n = 1
        for i in range(11):
            vs = [loops[a].log["v"][-1] for a in ARMS]
            if all(np.linalg.norm(v[:3]) < 0.004 and np.linalg.norm(v[3:]) < 0.02 for v in vs) and not (grip_cmd and i < 2):
                break
            dual.step_windows(None, None); n += 1
        return n

    records, notes, last, calls, done, aborted, misses, done_fails = [], [], None, 0, False, None, 0, 0
    while not done and aborted is None:
        if calls >= args.max_calls:
            aborted = "调用次数用完"; break
        if loops["left"].t >= args.max_sim:
            aborted = "仿真时间用完"; break
        S = {a: snapshot(a) for a in ARMS}
        F = {a: all_frames(a, S[a]) for a in ARMS}
        msg = message(S, F, last, notes, calls)
        notes = []
        reply = llm.ask(system, msg)
        calls += 1
        spec, err = None, reply["error"]
        if not err:
            t = reply["text"].strip().strip("`")
            t = t[4:] if t.lower().startswith("json") else t
            i, j = t.find("{"), t.rfind("}")
            try:
                spec = json.loads(t[i:j + 1]) if i >= 0 and j > i else None
                err = None if isinstance(spec, dict) else "输出里没有 JSON 对象"
            except json.JSONDecodeError as e:
                err = f"JSON 解析失败: {e}"
        rec = {"call": calls, "t": loops["left"].t, "latency_s": reply["latency_s"], "prompt": msg, "reply": reply["text"], "error": err, "spec": spec}
        records.append(rec)
        why = None
        if spec is not None:
            for a in ARMS:
                part = spec.get(a)
                if part is None:
                    spec[a] = {"terms": []}
                why = why or check_side(a, spec[a], F[a])
        if spec is None or why:
            misses += 1
            rec.update({"accepted": False, "reason": err or why})
            last = {"memo": (spec or {}).get("memo") or (last or {}).get("memo"), "spec": spec or {}, "records": None, "feedback": None}
            notes.append("上一份没被采用:" + str(err or why))
            print(f"   [{calls:>2}] t={loops['left'].t:5.1f}s LLM {reply['latency_s']:4.1f}s 没有采用:{(err or why)[:100]}", flush=True)
            if misses >= 8:
                aborted = "连续 8 次没有给出可用的规格"
            dual.step_windows(None, None)
            continue
        if spec.get("done"):
            if bool(loops["left"].world.get("success")):
                done = True
                rec.update({"accepted": True, "kind": "done"})
                print(f"   [{calls:>2}] t={loops['left'].t:5.1f}s LLM {reply['latency_s']:4.1f}s 写了 done,原版判定通过:结束", flush=True)
                break
            done_fails += 1
            bad = [c for c in task["detail"](loops["left"].world) if not c["ok"]]
            notes.append("你写了 done,但按任务的判定还没完成:" + (";".join(f"{c['label']}(现在 {c['value']})" for c in bad) or "原版 check_success 不成立") + "。继续做。")
            if done_fails >= 4:
                aborted = "四次写 done 但任务没完成"
        specs, gcmds, h_before = {}, {}, {}
        for a in ARMS:
            part, s, fr = spec[a], S[a], F[a]
            own = [t for t in part["terms"] if isinstance(t, dict)]
            h_before[a] = held(a, s, fr)
            g = part.get("gripper")
            gcmd = None
            if isinstance(g, dict) and "width" in g:
                want_open = float(g["width"]) >= 0.04
                cur_open = s["gripper"]["target_width"] >= 0.04
                if want_open == cur_open:
                    gcmd = None
                elif not want_open:
                    speed = float(np.linalg.norm(s["v"][:3]))
                    gk = task.get("grasp_frames", {}).get(a)
                    cands = {k: v for k, v in fr.items() if k.startswith("object:") and k.split(":", 1)[1] in task["objects"][a]} if not gk else {gk: fr[gk]}
                    if cands:
                        k = min(cands, key=lambda k_: float(np.linalg.norm(cands[k_][1] - s["p"])))
                        rel = s["p"] - cands[k][1]
                        if speed > 0.015 or np.linalg.norm(rel) > 0.015:
                            notes.append(f"{a} 的合爪没执行:要停稳并且 TCP 在 {k} 上(现在速度 {speed * 1000:.0f} mm/s,离它 {np.linalg.norm(rel) * 1000:.0f} mm,要 15 mm 以内)。先到位,下一份再合爪。")
                        else:
                            gcmd = g
                    else:
                        gcmd = g
                else:
                    gcmd = g
            gcmds[a] = gcmd
            sk = part.get("skills") if (hubs and isinstance(part.get("skills"), list)) else None
            specs[a] = {"intent": spec.get("intent") or "", "terms": own + guards(own, s, sk), **({"skills": sk} if sk else {}),
                        **({"gripper": gcmd} if gcmd is not None else {})}
        n_trips = {a: len(loops[a].guard_trips) for a in ARMS}
        W = dual.step_windows(specs["left"], specs["right"])
        wrec = {a: {"accepted": W[a]["accepted"], "reason": W[a]["reason"], "rejected_terms": [x for x in (W[a]["rejected_terms"] or []) if not str(x[0]).startswith("_")]} for a in ARMS}
        rec.update({"records": wrec})
        if not all(W[a]["accepted"] for a in ARMS):
            misses += 1
            last = {"memo": spec.get("memo"), "spec": spec, "records": wrec, "feedback": None}
            bad = "; ".join(f"{a}:{W[a]['reason']} {wrec[a]['rejected_terms']}" for a in ARMS if not W[a]["accepted"])
            print(f"   [{calls:>2}] t={loops['left'].t:5.1f}s LLM {reply['latency_s']:4.1f}s 规格被拒:{bad}"[:220], flush=True)
            if misses >= 8:
                aborted = "连续 8 次没有给出可用的规格"
            continue
        misses = 0
        n_win = settle(any(g is not None for g in gcmds.values()))
        S2 = {a: snapshot(a) for a in ARMS}
        F2 = {a: all_frames(a, S2[a]) for a in ARMS}
        for a in ARMS:
            h2 = held(a, S2[a], F2[a])
            if gcmds[a] is not None:
                if S2[a]["gripper"]["target_width"] < 0.01:
                    notes.append(f"{a} 合爪完成:" + (f"夹住了 {h2}" if h2 else "没有夹住任何东西"))
                else:
                    notes.append(f"{a} 夹爪已张开" + (f",松开了 {h_before[a]}" if h_before[a] else ""))
            elif h_before[a] and not h2:
                notes.append(f"注意:{a} 刚才夹着 {h_before[a]},现在不在手里了。")
            trips = loops[a].guard_trips[n_trips[a]:]
            if trips:
                notes.append(f"{a} 接触保护触发:合力超过 {trips[0]['limit']:.0f} N,已原地停住;往回退开再换路。")
        fb = {a: [f for f in loops[a].term_report(loops[a].arrays(), len(loops[a].windows) - 1) if not f["id"].startswith("_")] for a in ARMS}
        last = {"memo": spec.get("memo"), "spec": spec, "records": wrec, "feedback": fb}
        rec.update({"windows": n_win, "held_after": {a: held(a, S2[a], F2[a]) for a in ARMS}})
        print(f"   [{calls:>2}] t={loops['left'].t:5.1f}s LLM {reply['latency_s']:4.1f}s 采用(left {len(spec['left']['terms'])} 项 / right {len(spec['right']['terms'])} 项"
              + "".join(f",{a} 夹爪 {gcmds[a]}" for a in ARMS if gcmds[a] is not None) + f",沿用 {n_win} 窗口):{(spec.get('intent') or '')[:50]}", flush=True)

    for _ in range(2):
        dual.step_windows(None, None)
    world = loops["left"].world
    ok, ever = bool(world["success"]), bool(world["ever"])
    checks = task["detail"](world)
    print(f"   ⇒ {'成功' if ok else '失败'}(原版 check_success:结束时 {ok},过程中曾成立 {ever})" + (f"(中止:{aborted})" if aborted else "")
          + f";调用 {calls} 次,仿真 {loops['left'].t:.0f} s,误报 done {done_fails} 次", flush=True)
    for c in checks:
        print(f"      {'✓' if c['ok'] else '✗'} {c['label']}:{c['value']}", flush=True)
    lats = [r["latency_s"] for r in records if r.get("latency_s")]
    result = {"task": name, "robotwin_task": tname, "seed": seed, "arm": "dual", "text": task["text"], "source": "llm_dual", "model": args.model, "thinking": bool(args.thinking),
              "success": ok, "success_ever": ever, "aborted": aborted, "claimed_done": done, "done_fails": done_fails, "llm_calls": calls, "sim_time_s": loops["left"].t,
              "windows": len(loops["left"].windows), "checks": checks, "latency_s": lats, "specs_rejected": sum(1 for r in records if r.get("accepted") is False),
              "guard_trips": {a: len(loops[a].guard_trips) for a in ARMS},
              "arm_clearance": ({"min_m": min(min(loops[a].arm_coll.min_dist or [9.0]) for a in ARMS),
                                 "frac_below_0": float(np.mean(np.asarray(loops["left"].arm_coll.min_dist) < 0.0)) if loops["left"].arm_coll.min_dist else None}
                                if loops["left"].arm_coll is not None else None),
              "records": records}
    dump = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    (out / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=dump), encoding="utf-8")
    return result


VIDEO_CAM = ([0.0, 0.95, 1.38], [0.0, -0.15, 0.9])                    # 世界系:从机械臂对面斜上方看两只手(相机位置、看向哪里)
FFMPEG = os.environ.get("FFMPEG", str(Path.home() / "miniforge3/envs/RoboDojo/bin/ffmpeg"))


def encode_video(frames_dir: Path, mp4: Path, fps: float = 15.0) -> None:
    import shutil
    import subprocess
    if not frames_dir.is_dir() or not any(frames_dir.iterdir()):
        return
    r = subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frames_dir / "%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "26", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(mp4)], capture_output=True, text=True)
    if r.returncode == 0:
        shutil.rmtree(frames_dir)
    else:
        print(f"   视频合成失败:{r.stderr[-300:]}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default=",".join(TASKS), help="可选:" + "、".join(TASKS))
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--seeds", default=None, help="直接指定种子(逗号分隔)")
    ap.add_argument("--start-seed", type=int, default=100000)
    ap.add_argument("--model", default=cost_llm_model(), help="代价生成模型；默认读取项目 COST_LLM_MODEL；gpt-* 使用官方 OpenAI")
    ap.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--min-interval", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--max-calls", type=int, default=60)
    ap.add_argument("--max-sim", type=float, default=300.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--server-gpu", type=int, default=None)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--arm-coll", action="store_true", help="两只手之间加碰撞代价(球模型)")
    ap.add_argument("--arm-coll-w", type=float, default=1.0, help="臂间碰撞代价的权重(分层代价时它在最高层,权重只影响同层里的比较)")
    ap.add_argument("--video", action="store_true", help="边跑边录每一局(results/…/video/*.mp4)")
    ap.add_argument("--prefix", default=None, help="开局先让原版脚本做的前几步(scan_hold = scan_object 两手先各自抓起、抬高,只比较扫的那一步)")
    ap.add_argument("--skill-doc", choices=["full", "aim"], default="full", help="--ext-skill 时给大模型哪种 skill:full = track_pose(要写轴 / 偏移),aim = 只写用什么、对着什么、从哪边、多远")
    ap.add_argument("--ext-skill", action="store_true", help="挂外部位姿 + track_pose skill(任务给了 ext 才有用;仿真里用功能点真值当外部测量)")
    args = ap.parse_args()
    out = args.out or Path(__file__).parent / "results" / "robotwin_orig" / f"{time.strftime('%Y%m%d_%H%M%S')}_dual_{args.model}"
    out.mkdir(parents=True, exist_ok=True)
    llm = make_llm(args.model, thinking=args.thinking, timeout_s=args.timeout, min_interval=args.min_interval)
    if args.model.lower().startswith(('qwen', 'cosmos')) and not os.environ.get('QWEN_NO_RULES'):   # 仿真里给 Qwen 的硬规则(2026-10-08;设 QWEN_NO_RULES=1 关掉做对照)
        from cost_layers.prompt_qwen import QWEN_SIM_RULES
        llm.system_suffix = QWEN_SIM_RULES
    gpu = args.server_gpu if args.server_gpu is not None else (int(args.device.split(":")[1]) if ":" in args.device else None)
    srv = RoboTwinServer(f"/dev/shm/robotwin_dual_{os.getpid()}.sock", gpu=gpu, log=out / "server.log")
    results = []
    dump = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    try:
        for tname in args.tasks.split(","):
            fixed = [int(x) for x in args.seeds.split(",")] if args.seeds else None
            seed, n_done = (fixed[0] if fixed else args.start_seed), 0
            while (n_done < len(fixed)) if fixed else (n_done < args.episodes and seed < args.start_seed + 20 * args.episodes):
                if fixed:
                    seed = fixed[n_done]
                info = srv.call(cmd="setup", task=tname, seed=seed, expert_check=False, prefix=args.prefix)
                info["prefix"] = args.prefix
                if not info["valid"]:
                    print(f"\n   {tname} 种子 {seed} 不用:{info.get('why')}", flush=True)
                    seed, n_done = seed + 1, n_done + (1 if fixed else 0)
                    continue
                frames_dir = (out / "video" / f"{tname}_seed{seed}_frames").resolve()   # 服务端的工作目录不同,要绝对路径
                if args.video:                                              # 边跑边录(仿真时间 15 fps),一局结束后合成 mp4
                    srv.call(cmd="start_record", out_dir=str(frames_dir), fps=15.0, cam_pos=VIDEO_CAM[0], cam_look=VIDEO_CAM[1])
                t0 = time.time()
                r = run_episode(tname, seed, info, srv, llm, args, out)
                if args.video:
                    encode_video(frames_dir, out / "video" / f"{tname}_seed{seed}.mp4")
                r["wall_s"] = time.time() - t0
                results.append({k: v for k, v in r.items() if k != "records"})
                (out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=1, default=dump), encoding="utf-8")
                seed, n_done = seed + 1, n_done + 1
    except QuotaExhausted as e:
        print(f"\n大模型的限额 / 余额用完,停止:{str(e)[:200]}", flush=True)
    finally:
        srv.close()
    print(f"\n=== 汇总(原版 RoboTwin 双臂同步,{args.model}{',开思考' if args.thinking else ''})===")
    for r in results:
        print(f"  {r['task']:<28} {'成功' if r['success'] else '失败'}  调用 {r['llm_calls']:>3}  仿真 {r['sim_time_s']:>4.0f} s  被拒 {r['specs_rejected']:>2}  用时 {r['wall_s'] / 60:.1f} min"
              + (f"  中止:{r['aborted']}" if r["aborted"] else ""))
    print(f"\n记录在 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
