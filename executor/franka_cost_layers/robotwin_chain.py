#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 RoboTwin 的几个任务串成更长的任务(2026-10-06,用户要「串联任务三个布局跑」,找长程能力的边界)。

场景、布局取样、判定都复用 run_robotwin.py / robotwin_cabinet.py 里已经验证过的部分,只是放进同一局里按先后做:
    rank_then_stack        三个同样大的方块:先从左到右按 红、绿、蓝 排成一排,再叠成一摞(红在下,叠在红块所在的位置)。
    size_rank_then_drawer  桌上三个大小不同的方块 + 柜子:先从左到右按 大、中、小 排成一排,再拉开最下层抽屉,把最小的放进去;大、中两块保持在排好的位置。
    drawer_two_items       柜子 + 红、绿两个方块:拉开最下层抽屉,先把红块放进去,再把绿块放进去(两块都落在抽屉底板上、互不叠压)。

判定(回合结束时核对;「前一段做到过」按整段日志找):
    · 排序那一段的条件照 envs/blocks_ranking_*.py 的 check_success(相邻 < 13 cm / 3 cm,顺序正确,夹爪张开),要求在回合中【曾经】全部满足;
    · 最后那一段照对应任务的 check_success 在结束时核对;两件进抽屉的那个还查红块先进、绿块后进。
手写对照没有重做:每一段单独的手写对照都通过过(叠三块 / 排序 / 抽屉各 3 个布局),串起来只是先后做。
qpos 的下标不再写死(柜子场景里抽屉关节夹在中间),从模型里按名字查。
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from cost_layers.robot import TABLE_Z
from robotwin_cabinet import FLOOR, HANDLE_H, HANDLE_OUT, INSIDE_X, TP, TRAVEL, W, WALL_H, XF, cabinet_builder, handle_R, task_put_object_cabinet
from cost_layers.sim import rot_log
from run_llm import chk
from run_robotwin import COLORS, COMMON, ENDING, ROW, TABLE, X0, cube, live_frames, rt2base, sample_blocks

EYE = np.eye(3)


class Idx:
    """按名字找 qpos 下标。live_frames 每次被调用时把模型记下来,判定时就能查。"""

    def __init__(self):
        self.m = None

    def body(self, log, name: str):
        b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, name)
        a = int(self.m.jnt_qposadr[self.m.body_jntadr[b]])
        return log["qpos"][:, a:a + 3]

    def joint(self, log, name: str):
        return log["qpos"][:, int(self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, name)])]


def with_model(idx: Idx, live):
    def f(cl):
        idx.m = cl.m
        return live(cl)
    return f


def row_masks(xyz, halves):
    """排序判定的三个逐时刻掩码:相邻 01、相邻 12、从左到右顺序正确且三块都平放在桌面上。xyz:按「该在左、中、右」顺序排的三条轨迹。
    原版判定不看高度;串联任务里叠成一摞时三块的水平偏差也在几毫米内、碰巧有序就会被当成「排好过」,所以这里多要求三块都在桌面上(中心高 = 半边长 ± 1 cm)。
    10-06 第一批(rank_then_stack 三局)用的是没有这一条的版本,事后核对过三局都是真排成过。"""
    lr = [-p[:, 1] for p in xyz]                                     # RoboTwin 的 x(左右):基座 -y
    fb = [p[:, 0] for p in xyz]
    adj = lambda i, j: (np.abs(lr[i] - lr[j]) < 0.13) & (np.abs(fb[i] - fb[j]) < 0.03)
    flat = np.all([np.abs(p[:, 2] - (TABLE_Z + hh)) < 0.01 for p, hh in zip(xyz, halves)], axis=0)
    return adj(0, 1), adj(1, 2), (lr[0] < lr[1]) & (lr[1] < lr[2]) & flat


def first_true(mask) -> int:
    i = np.flatnonzero(mask)
    return int(i[0]) if len(i) else -1


def when(log, i: int) -> str:
    return f"t = {log['t'][i]:.1f} s" if i >= 0 else "从未"


# ───────────────────────────────────────────────────────────── 1. 先按颜色排,再叠
def task_rank_then_stack(seed: int) -> dict:
    rng = np.random.RandomState(seed)
    names = ["red", "green", "blue"]
    poses = sample_blocks(rng, 3, keep_out=0.01, reject_sorted=True)
    h = float(rng.uniform(0.02, 0.025))                              # 2 h = 4–5 cm:叠起来三块 12–15 cm,和原任务的 5 cm 方块接近
    idx = Idx()

    def check(log, c):
        b = [idx.body(log, n) for n in names]
        a01, a12, srt = row_masks(b, [h, h, h])
        opened = log["grip"][:, 0] > 0.07
        ranked = a01 & a12 & srt & opened
        eps = np.array([0.025, 0.025, 0.012])
        on = lambda top, bot: np.all(np.abs(top - (bot + [0, 0, 2 * h])) < eps, axis=1)
        g_on_r, b_on_g = on(b[1], b[0]), on(b[2], b[1])
        i_rank = first_true(ranked)
        d = lambda top, bot: (top[-1] - bot[-1] - [0, 0, 2 * h]) * 1000
        return [chk("第一段:曾经排成 红、绿、蓝 一排(相邻 < 13 cm / 3 cm,顺序正确,夹爪张开)", when(log, i_rank), i_rank >= 0),
                chk("第二段:绿块在红块正上方(水平 25 mm、高度 12 mm 以内)", f"偏差 {np.round(d(b[1], b[0]), 1).tolist()} mm", bool(g_on_r[-1])),
                chk("第二段:蓝块在绿块正上方(水平 25 mm、高度 12 mm 以内)", f"偏差 {np.round(d(b[2], b[1]), 1).tolist()} mm", bool(b_on_g[-1])),
                chk("夹爪最后是张开的(开度 > 7 cm)", f"{log['grip'][-1, 0] * 100:.1f} cm", bool(opened[-1])),
                chk("(仅记录)叠好的时刻在排好之后", when(log, first_true(g_on_r & b_on_g & opened)), True)]

    text = (COMMON + f"\n【任务】桌上有三个边长 {2 * h * 100:.1f} cm 的方块:红色 object:red、绿色 object:green、蓝色 object:blue。这个任务分两段,按顺序做:\n"
            "第一段:把它们从左到右按 红、绿、蓝 的顺序排成一排。" + ROW + "\n"
            "第二段:排好之后,再把三个方块叠成一摞:红块留在它排好的位置不动,绿块叠到红块上,蓝块叠到绿块上。"
            f"判定:绿块中心在红块中心正上方 {2 * h * 100:.1f} cm(水平误差 2.5 cm、高度误差 1.2 cm 以内),蓝块中心同样在绿块中心正上方。\n"
            "两段都要做到:第一段的一排在过程中必须真正排成过(程序按全程记录核对),第二段的一摞在结束时核对。" + ENDING)
    return {"text": text, "max_windows": 400, "check": check, "oracle": None,
            "scene": {"cubes": {n: cube(poses[i], h, COLORS[n]) for i, n in enumerate(names)}},
            "frames": {"surface:table": TABLE}, "live_frames": with_model(idx, live_frames(names)),
            "meta": {"poses_rt": [p.tolist() for p in poses], "half": [h] * 3, "chain": ["blocks_ranking_rgb", "stack_blocks_three"]}}


# ───────────────────────────────────────────────────────────── 柜子场景的公共部分
def cabinet_parts(seed: int):
    """从单件抽屉任务借:柜子位置、把手 / 抽屉的实时坐标系、给模型的柜子说明、工具和事实。"""
    cab = task_put_object_cabinet(seed)
    yc = -float(cab["meta"]["cabinet_x_rt"])
    t = cab["text"]
    cab_desc = t[t.find("桌子靠里放着"):t.find("桌面右侧有") if "桌面右侧有" in t else t.find("桌面左侧有")]       # 「桌子靠里放着一个…柜子…。」
    drawer_desc = t[t.find("抽屉:沿基座"):t.find("判定:")]                                                     # 抽屉 / 把手 / 面板 / 夹爪机身的几何

    def live_cab(cl):
        b = mujoco.mj_name2id(cl.m, mujoco.mjtObj.mjOBJ_BODY, "drawer")
        p_d = cl.d.xpos[b].copy()
        return {"object:handle": (EYE, p_d + [-HANDLE_OUT, 0.0, HANDLE_H - TP - 0.004]), "object:drawer": (EYE, p_d + [INSIDE_X, 0.0, 0.008])}

    extras = {k: cab[k] for k in ("extra_graspables", "tool_frames", "facts", "hold_guard", "tracked", "geom_labels", "tools_doc", "opened")}
    return yc, cab_desc, drawer_desc, live_cab, extras


def drawer_masks(idx: Idx, log, name: str, yc: float, z0: float, tol_xy=(0.05, 0.05)):
    """某个方块在抽屉里:中心在抽屉内部中心的水平 tol 以内,比开局高 0.7–12 cm。返回 (inside & raised, dxy, rise, q_drawer)。"""
    it, q_d = idx.body(log, name), idx.joint(log, "drawer_slide")
    centre = np.stack([XF + INSIDE_X - q_d, np.full_like(q_d, yc)], 1)
    dxy = np.abs(it[:, :2] - centre)
    rise = it[:, 2] - z0
    inside = (dxy[:, 0] < tol_xy[0]) & (dxy[:, 1] < tol_xy[1])
    raised = (rise > 0.007) & (rise < 0.12)
    return inside & raised, dxy, rise, q_d


def sample_blocks_clear_of_cabinet(rng, n, yc, halves):
    """方块的布局照排序任务取(RoboTwin y ∈ [-0.08, 0.05] → 基座 x ≤ 0.55),柜子正面在基座 x = XF ≈ 0.75,本来就不相交;这里只是再核一遍。"""
    while True:
        poses = sample_blocks(rng, 3, keep_out=0.01, reject_sorted=(n == 3))[:n]  # sample_blocks 只会取三块,少于三块就取前几个
        ok = all(rt2base(p[0], p[1])[0] + hh < XF - 0.05 for p, hh in zip(poses, halves))
        if ok:
            return poses


# ───────────────────────────────────────────────────────────── 2. 先按大小排,再拉开抽屉把最小的放进去
def task_size_rank_then_drawer(seed: int) -> dict:
    rng = np.random.RandomState(seed)
    yc, cab_desc, drawer_desc, live_cab, extras = cabinet_parts(seed)
    colors = [[float(rng.random_sample()), float(rng.random_sample()), float(rng.random_sample()), 1.0] for _ in range(3)]
    halves = [float(rng.uniform(0.03, 0.033)), float(rng.uniform(0.024, 0.027)), float(rng.uniform(0.018, 0.021))]   # 大、中、小
    perm = [int(v) for v in rng.permutation(3)]
    names = ["block_a", "block_b", "block_c"]
    poses = sample_blocks_clear_of_cabinet(rng, 3, yc, [halves[perm[j]] for j in range(3)])
    idx_of_size = [perm.index(k) for k in range(3)]                   # 大、中、小 分别是第几个名字
    small = names[idx_of_size[2]]
    z0_small = TABLE_Z + halves[2]
    idx = Idx()

    def live(cl):
        out = live_frames(names)(cl)
        out.update(live_cab(cl))
        return out

    def check(log, c):
        b = [idx.body(log, names[i]) for i in idx_of_size]           # 大、中、小
        a01, a12, srt = row_masks(b, halves)                           # b 已按 大、中、小 排,halves 也是
        opened = log["grip"][:, 0] > 0.07
        ranked = a01 & a12 & srt & opened
        i_rank = first_true(ranked)
        in_dr, dxy, rise, q_d = drawer_masks(idx, log, small, yc, z0_small)
        lr = [-p[:, 1] for p in b]; fb = [p[:, 0] for p in b]
        still = (np.abs(lr[0] - lr[1]) < 0.13) & (np.abs(fb[0] - fb[1]) < 0.03) & (lr[0] < lr[1])
        return [chk("第一段:曾经排成 大、中、小 一排(相邻 < 13 cm / 3 cm,顺序正确,夹爪张开)", when(log, i_rank), i_rank >= 0),
                chk("第二段:最小的方块在抽屉内部中心的水平 5 cm 以内、落在抽屉底板上", f"偏差 x {dxy[-1, 0] * 100:.1f} cm、y {dxy[-1, 1] * 100:.1f} cm,高 {rise[-1] * 100:.1f} cm;抽屉拉出 {q_d[-1] * 100:.1f} cm", bool(in_dr[-1])),
                chk("第二段:大块和中块仍相邻且大块在左", f"左右 {abs(lr[0][-1] - lr[1][-1]) * 100:.1f} cm,前后 {abs(fb[0][-1] - fb[1][-1]) * 100:.1f} cm", bool(still[-1])),
                chk("夹爪最后是张开的(开度 > 7 cm)", f"{log['grip'][-1, 0] * 100:.1f} cm", bool(opened[-1])),
                chk("(仅记录)最小方块进抽屉的时刻", when(log, first_true(in_dr)), True)]

    sizes = ",".join(f"object:{names[j]} 边长 {2 * halves[perm[j]] * 100:.1f} cm" for j in range(3))
    text = (COMMON + f"\n【任务】{cab_desc}桌面上另外有三个大小不同的方块:{sizes}。这个任务分两段,按顺序做:\n"
            "第一段:把三个方块从左到右按 从大到小 的顺序排成一排(最大的在最左边)。" + ROW + "\n"
            "第二段:排好之后,把柜子【最下面一层抽屉】拉开,把【最小的】那个方块从排好的一排里拿出来放进这层抽屉里;大块和中块留在排好的位置不要碰动。\n"
            + drawer_desc
            + "判定:第一段的一排在过程中必须真正排成过(程序按全程记录核对);结束时最小方块的中心在 object:drawer 原点的水平 5 cm 以内(x、y 各自)、比开局时高 0.7–12 cm(落在抽屉底板上),"
              "大块和中块仍然相邻且大块在中块左边,夹爪张开。" + ENDING)
    return {"text": text, "max_windows": 500, "check": check, "oracle": None,
            "scene": {"cubes": {names[j]: cube(poses[perm[j]], halves[perm[j]], colors[perm[j]]) for j in range(3)}, "customize": cabinet_builder(yc)},
            "frames": {"surface:table": TABLE}, "live_frames": with_model(idx, live), **extras,
            "meta": {"cabinet_x_rt": -yc, "poses_rt": [p.tolist() for p in poses], "half": halves, "names_large_medium_small": [names[i] for i in idx_of_size],
                     "chain": ["blocks_ranking_size", "put_object_cabinet"]}}


# ───────────────────────────────────────────────────────────── 3. 拉开抽屉,先放红再放绿
def task_drawer_two_items(seed: int) -> dict:
    rng = np.random.RandomState(seed)
    yc, cab_desc, drawer_desc, live_cab, extras = cabinet_parts(seed)
    names = ["red", "green"]
    h = float(rng.uniform(0.02, 0.0225))                              # 4–4.5 cm:两块并排放进 18 cm 宽的抽屉还有余量
    poses = sample_blocks_clear_of_cabinet(rng, 2, yc, [h, h])
    z0 = TABLE_Z + h
    idx = Idx()

    def live(cl):
        out = live_frames(names)(cl)
        out.update(live_cab(cl))
        return out

    def check(log, c):
        # 两件都要在抽屉内部(内部 18 × 20 cm,这里放宽到离中心 x 8 cm、y 7 cm 以内),落在底板上;红先进、绿后进;两块不叠压(中心水平距离 ≥ 边长)
        r_in, r_dxy, r_rise, q_d = drawer_masks(idx, log, "red", yc, z0, (0.08, 0.07))
        g_in, g_dxy, g_rise, _ = drawer_masks(idx, log, "green", yc, z0, (0.08, 0.07))
        opened = log["grip"][:, 0] > 0.07
        i_r, i_g = first_true(r_in & opened), first_true(g_in & opened)
        pr, pg = idx.body(log, "red")[-1], idx.body(log, "green")[-1]
        apart = float(np.linalg.norm(pr[:2] - pg[:2])) >= 2 * h - 0.005 and abs(pr[2] - pg[2]) < 0.012
        return [chk("红块在抽屉里(离内部中心 x 8 cm、y 7 cm 以内,落在底板上)", f"偏差 x {r_dxy[-1, 0] * 100:.1f} cm、y {r_dxy[-1, 1] * 100:.1f} cm,高 {r_rise[-1] * 100:.1f} cm;抽屉拉出 {q_d[-1] * 100:.1f} cm", bool(r_in[-1])),
                chk("绿块在抽屉里(同样标准)", f"偏差 x {g_dxy[-1, 0] * 100:.1f} cm、y {g_dxy[-1, 1] * 100:.1f} cm,高 {g_rise[-1] * 100:.1f} cm", bool(g_in[-1])),
                chk("红块先进、绿块后进", f"红 {when(log, i_r)},绿 {when(log, i_g)}", i_r >= 0 and i_g >= 0 and i_r < i_g),
                chk("两块并排、不叠压(中心水平距离 ≥ 边长,高度相同)", f"水平 {np.linalg.norm(pr[:2] - pg[:2]) * 100:.1f} cm,高差 {abs(pr[2] - pg[2]) * 100:.1f} cm", apart),
                chk("夹爪最后是张开的(开度 > 7 cm)", f"{log['grip'][-1, 0] * 100:.1f} cm", bool(opened[-1]))]

    text = (COMMON + f"\n【任务】{cab_desc}桌面上另外有两个边长 {2 * h * 100:.1f} cm 的方块:红色 object:red、绿色 object:green。"
            "把柜子【最下面一层抽屉】拉开,然后【先】把红块放进这层抽屉,【再】把绿块放进去;两块都要落在抽屉底板上并排放着,不要叠在一起、不要压到对方。\n"
            + drawer_desc
            + "判定:结束时两个方块的中心都在 object:drawer 原点附近(x 8 cm、y 7 cm 以内)、比开局时高 0.7–12 cm(落在底板上),两块中心的水平距离不小于一个边长,"
              "红块进抽屉的时刻早于绿块(程序按全程记录核对),夹爪张开。" + ENDING)
    return {"text": text, "max_windows": 500, "check": check, "oracle": None,
            "scene": {"cubes": {n: cube(poses[i], h, COLORS[n]) for i, n in enumerate(names)}, "customize": cabinet_builder(yc)},
            "frames": {"surface:table": TABLE}, "live_frames": with_model(idx, live), **extras,
            "meta": {"cabinet_x_rt": -yc, "poses_rt": [p.tolist() for p in poses], "half": [h, h], "chain": ["put_object_cabinet", "put_object_cabinet"]}}


CHAIN_TASKS = {"rank_then_stack": task_rank_then_stack, "size_rank_then_drawer": task_size_rank_then_drawer, "drawer_two_items": task_drawer_two_items}
