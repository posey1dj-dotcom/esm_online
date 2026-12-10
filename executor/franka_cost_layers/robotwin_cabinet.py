#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RoboTwin 2.0 的 put_object_cabinet(拉开柜子最下面的抽屉,把桌上的物体放进去),在本项目的 MuJoCo 场景里重建,单臂 FR3 版。

原任务(RoboTwin/envs/put_object_cabinet.py)是两只手配合:一只手抓着物体等着,另一只手抓住抽屉把手往外拉 16 cm,再把物体放进抽屉。
单臂只能排成先后两段:抓把手 → 拉开 → 松开退出 → 去抓物体 → 放进抽屉。

重建的是什么:
    · 柜子:PartNet-Mobility 46653 号(三层抽屉),按 model_data.json 的缩放 0.27:宽 23.1 × 深 24.3 × 高 43.6 cm;用长方体拼出来。
      位置照原任务:RoboTwin (x ∈ ±0.05, y = 0.155),不转。最下面一层抽屉是滑动关节(行程 17.8 cm,朝机械臂方向拉出),把手是一根横杆,离桌面 13 cm。
    · 物体:原任务从鼠标 / 订书机 / 玩具车 / 魔方 / 面包 / 手机 / 茶叶盒…里随机取;这里用一个边长 4–5.5 cm 的方块代替(位置和转角的取法照原任务)。
    · 判定:照 check_success —— 物体中心在抽屉内部中心的水平 5 cm 以内,比开局时高 0.7–12 cm,夹爪张开。
和原版不一样的地方:单臂;柜子整体往里挪了 22 cm(原位置离基座太近,抽屉拉到 6 cm 肘关节就到限位),桌面相应加长;把手比原模型多伸出来一些(离面板 6 cm)、是一根圆杆,
并且是斜着抓(FR3 够不到「贴着桌面水平朝前」的姿态);物体换成方块。
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from cost_layers.robot import TABLE_Z
from cost_layers.sim import quat_wxyz, rot_log
from run_llm import SPEED, chk, reach_term
from run_robotwin import COMMON, ENDING, TABLE, X0, cube, live_frames, pick_place_oracle

W, D, H, TP = 0.231, 0.243, 0.436, 0.010                              # 柜子的宽(基座 y)、深(基座 x)、高,板厚
SHIFT = 0.22                                                          # 柜子比原任务整体往里(远离机械臂)挪多少:原位置上抽屉往外拉到 6 cm,FR3 的肘关节(第 4 关节)就顶到限位;
#                                                                       挪 15 cm 时拉到头肘关节只剩约 10°,三个布局里有一个滑脱;挪 22 cm 全程余量 ≥ 13°(运动学核过,柜子左右 ±5 cm 都算了)
XC = 0.155 + X0 + SHIFT                                               # 柜子中心的基座 x
XF = XC - D / 2                                                       # 柜子正面(朝机械臂的一面)的基座 x
DRAWER_TOP = 0.148                                                    # 最下面一层抽屉上沿离桌面
TRAVEL = 0.178                                                        # 抽屉行程
HANDLE_OUT, HANDLE_H = 0.060, 0.130                                   # 把手横杆离面板多远、离桌面多高
INSIDE_X = 0.117                                                      # 抽屉内部中心在面板后面多远
FLOOR = TP + 0.004 + 0.008                                            # 抽屉底板上表面离桌面
PITCH = math.radians(55.0)                                            # 抓把手时工具轴朝前下方的俯角
WALL_H = 0.045                                                        # 抽屉两侧和后面的壁板高(比面板矮):夹爪机身(宽 20.4 cm)比抽屉内部(18 cm)宽,机身底面只比 TCP 高 3.7 cm,
#                                                                       把方块放到底板上时机身底面要高过壁板上沿(最小的方块也留 1.5 cm)
PULL = 0.17                                                           # 手写对照拉出多少(几乎拉到头):竖直朝下放方块时,手腕连杆(第 6 连杆)最前面突出到 TCP 轴线前方约 7 cm,
HOLD_GUARD = 40.0                                                     # 夹着把手期间的接触保护阈值,N(默认 15 N)
PLACE_DX = -0.045                                                     # 会撞上层面板;所以抽屉要拉够,放置点还要比内部中心靠外 4 cm(判定允许偏 5 cm)


def handle_R(sign: float = 1.0) -> np.ndarray:
    """抓把手的姿态:工具 z 轴朝前下方(俯角 PITCH),两指在竖直面里开合(一上一下夹住横杆)。sign = -1 是绕工具轴转 180° 的等价姿态。"""
    c, s = math.cos(PITCH), math.sin(PITCH)
    z, y = np.array([c, 0.0, -s]), sign * np.array([s, 0.0, c])
    return np.stack([np.cross(y, z), y, z], 1)


def cabinet_builder(yc: float):
    def build(spec):
        G = mujoco.mjtGeom
        box = lambda body, name, half, pos, rgba, ct: body.add_geom(name=name, type=G.mjGEOM_BOX, size=[float(v) for v in half], pos=[float(v) for v in pos],
                                                                    rgba=rgba, contype=ct, conaffinity=1, friction=[0.8, 0.005, 0.0001])
        wood, front = [0.72, 0.60, 0.45, 1.0], [0.82, 0.72, 0.58, 1.0]
        wb = spec.worldbody
        for g in wb.geoms:                                            # 柜子往里挪了,桌面跟着加长(近端不动),不让柜子悬在桌子外面
            if g.name == "table":
                g.size, g.pos = [0.42, float(g.size[1]), float(g.size[2])], [0.67, float(g.pos[1]), float(g.pos[2])]
        for sgn, nm in ((1, "l"), (-1, "r")):                         # 柜体(contype 2:和抽屉自己不碰,和机械臂、物体照常碰)
            box(wb, f"cab_side_{nm}", [D / 2, TP / 2, H / 2], [XC, yc + sgn * (W / 2 - TP / 2), TABLE_Z + H / 2], wood, 2)
        box(wb, "cab_back", [TP / 2, W / 2, H / 2], [XC + D / 2 - TP / 2, yc, TABLE_Z + H / 2], wood, 2)
        box(wb, "cab_top", [D / 2, W / 2, TP / 2], [XC, yc, TABLE_Z + H - TP / 2], wood, 2)
        box(wb, "cab_bottom", [D / 2, W / 2, TP / 2], [XC, yc, TABLE_Z + TP / 2], wood, 2)
        box(wb, "cab_front_upper", [0.006, W / 2, (H - DRAWER_TOP) / 2], [XF + 0.006, yc, TABLE_Z + DRAWER_TOP + (H - DRAWER_TOP) / 2], front, 2)
        dr = wb.add_body(name="drawer", pos=[XF, yc, TABLE_Z + TP + 0.004])
        dr.add_joint(name="drawer_slide", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[-1, 0, 0], range=[0.0, TRAVEL], limited=True, damping=8.0, frictionloss=2.0)
        box(dr, "drawer_front", [0.006, 0.100, 0.064], [0.006, 0, 0.064], front, 4)
        box(dr, "drawer_floor", [0.105, 0.094, 0.004], [INSIDE_X, 0, 0.004], wood, 4)
        for sgn, nm in ((1, "l"), (-1, "r")):
            box(dr, f"drawer_wall_{nm}", [0.105, 0.004, WALL_H / 2], [INSIDE_X, sgn * 0.094, 0.008 + WALL_H / 2], wood, 4)
            box(dr, f"handle_post_{nm}", [HANDLE_OUT / 2 - 0.0035, 0.005, 0.005], [-(HANDLE_OUT / 2 - 0.0035), sgn * 0.035, HANDLE_H - TP - 0.004], [0.3, 0.3, 0.32, 1.0], 4)
        box(dr, "drawer_back", [0.004, 0.094, WALL_H / 2], [INSIDE_X + 0.101, 0, 0.008 + WALL_H / 2], wood, 4)
        # 横杆是圆的(直径 1.4 cm,连两头的圆角一共长 9 cm):斜着夹也是面贴着圆柱,不会夹在方棱上
        dr.add_geom(name="handle_bar", type=G.mjGEOM_CAPSULE, size=[0.007, 0.038, 0.0], pos=[-HANDLE_OUT, 0.0, HANDLE_H - TP - 0.004], quat=[math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0],
                    rgba=[0.3, 0.3, 0.32, 1.0], contype=4, conaffinity=1, friction=[0.8, 0.005, 0.0001])
        for g in dr.geoms:
            g.mass = 0.05
            if g.name.startswith("handle_"):                          # 把手的接触要硬:默认的软接触下,手指轻、夹持力大,指垫会陷进去 1 cm 多,把 1.4 cm 的横杆整根吞进去
                g.solref, g.solimp, g.priority = [0.004, 1.0], [0.98, 0.995, 0.001, 0.5, 2.0], 1
    return build


def task_put_object_cabinet(seed: int) -> dict:
    rng = np.random.RandomState(seed)
    x_cab = float(rng.uniform(-0.05, 0.05))
    yc = -x_cab
    x, y = rng.uniform(-0.25, 0.25), rng.uniform(-0.2, -0.1)
    while abs(x) < 0.2:
        x, y = rng.uniform(-0.32, 0.32), rng.uniform(-0.2, -0.1)
    yaw = float(rng.uniform(-math.pi / 3, math.pi / 3))
    half = float(rng.uniform(0.02, 0.0275))
    item = cube([x, y, yaw], half, [0.95, 0.75, 0.1, 1.0])
    z0 = TABLE_Z + half
    eye = np.eye(3)

    def live(cl):
        out = live_frames(["item"])(cl)
        b = mujoco.mj_name2id(cl.m, mujoco.mjtObj.mjOBJ_BODY, "drawer")
        p_d = cl.d.xpos[b].copy()                                     # 抽屉面板底边中点
        out["object:handle"] = (eye, p_d + [-HANDLE_OUT, 0.0, HANDLE_H - TP - 0.004])
        out["object:drawer"] = (eye, p_d + [INSIDE_X, 0.0, 0.008])    # 抽屉内部中心,在底板的上表面
        return out

    def opened(cl) -> float:
        return float(cl.d.qpos[cl.m.jnt_qposadr[mujoco.mj_name2id(cl.m, mujoco.mjtObj.mjOBJ_JOINT, "drawer_slide")]])

    def check(log, c):
        it, q_d = log["qpos"][:, 9:12], log["qpos"][:, 16]
        centre = np.stack([XF + INSIDE_X - q_d, np.full_like(q_d, yc)], 1)
        dxy = np.abs(it[:, :2] - centre)
        rise = it[:, 2] - z0
        inside, raised, open_ = np.all(dxy < 0.05, axis=1), (rise > 0.007) & (rise < 0.12), log["grip"][:, 0] > 0.07
        return [chk("物体在抽屉内部中心的水平 5 cm 以内", f"偏差 x {dxy[-1, 0] * 100:.1f} cm、y {dxy[-1, 1] * 100:.1f} cm;抽屉拉出 {q_d[-1] * 100:.1f} cm", inside[-1]),
                chk("物体比开局时高 0.7–12 cm(落在抽屉底板上)", f"{rise[-1] * 100:.1f} cm", raised[-1]),
                chk("夹爪最后是张开的(开度 > 7 cm)", f"{log['grip'][-1, 0] * 100:.1f} cm", open_[-1]),
                chk("(仅记录,不计入成败)原版判定在过程中", "曾经满足" if bool(np.any(inside & raised & open_)) else "从未满足", True)]

    # ───────── 手写对照:抓把手 → 拉开 → 松开退出 → 抓物体放进抽屉(后半段用 run_robotwin.py 的抓放对照)
    inner = pick_place_oracle(["item"], lambda n, s, m: s["frames"]["object:drawer"][1] + [PLACE_DX, 0.0, half])   # 放在内部中心靠外一点:让手腕连杆避开上面的柜体面板

    def oracle(s, memo):
        ph = memo.setdefault("cab", 0)
        Rh = min((handle_R(1.0), handle_R(-1.0)), key=lambda R: float(np.linalg.norm(rot_log(R.T @ s["R"]))))
        ori = {"id": "ori", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target", "target": quat_wxyz(Rh).tolist(),
               "sigma": 0.02, "weight": 5, "profile": "ramp_from_current", "t_ramp": 0.4}
        reach = lambda p, v, **kw: {"terms": [reach_term(p, sigma=0.004, weight=3, t_ramp=0.4), SPEED(v), ori], "done": False, **kw}
        near = lambda p, tol=0.006: np.linalg.norm(s["p"] - p) < tol and np.linalg.norm(s["v"][:3]) < 0.01 and np.linalg.norm(rot_log(Rh.T @ s["R"])) < 0.05
        p_h = s["frames"]["object:handle"][1]
        # 夹着把手时放宽接触保护:把手连在抽屉上,只能沿 x 滑,夹持对中差几毫米,手臂和它之间的合力就有 15–25 N(默认 15 N 就停)。
        # 布局 1 就是这样:刚开始拉就触发保护,留下的挡板把 TCP 挤偏了 1 cm,横杆从指间滑了出去。
        hold = lambda sp: {**sp, "terms": sp["terms"] + [{"id": "f_guard", "level": "tcp_force", "attr": "force_norm", "frame": "tool", "mode": "upper", "ub": HOLD_GUARD,
                                                             "sigma": 1.0, "penalty": "hard"}]}
        if ph == 0:
            memo["h0"] = p_h.copy(); memo["cab"] = ph = 1
        h0 = memo["h0"]
        back = h0 - 0.08 * Rh[:, 2]                                   # 沿工具轴退 8 cm 的预备点
        if ph == 1:
            if near(back, 0.01):
                memo["cab"] = ph = 2
            else:
                return {**reach(back, 0.20, gripper={"width": 0.08}), "intent": "张爪,到把手前上方,转成斜抓的姿态"}
        if ph == 2:
            if near(h0, 0.004):
                memo["cab"] = ph = 3
            else:
                return {**reach(h0, 0.06), "intent": "沿工具轴伸到把手"}
        if ph == 3:
            memo["n3"] = memo.get("n3", 0) + 1                        # 夹持力由开度误差决定(1.4 cm 的杆最多约 17 N),所以按「合爪指令已发、夹着东西没合到底、过了几拍」来判
            if s["gripper"]["target_width"] < 0.01 and s["gripper"]["force"] > 8.0 and s["gripper"]["width"] > 0.008 and memo["n3"] >= 3:
                memo["cab"] = ph = 4
            else:
                return {**hold(reach(h0, 0.05, gripper={"width": 0.0, "force": 40.0})), "intent": "合爪夹住把手"}
        out_p = h0 + [-PULL, 0.0, 0.0]
        if ph == 4:
            if near(out_p, 0.006):
                memo["cab"] = ph = 5
            else:
                return {**hold(reach(out_p, 0.05)), "intent": f"水平往外拉 {PULL * 100:.0f} cm"}
        if ph == 5:
            if s["gripper"]["width"] > 0.07 and s["gripper"]["target_width"] > 0.07:
                memo["cab"] = ph = 6
            else:
                return {**hold(reach(out_p, 0.05, gripper={"width": 0.08})), "intent": "松开把手"}
        away = out_p - 0.09 * Rh[:, 2]
        if ph == 6:
            if near(away, 0.012):
                memo["cab"] = ph = 7
            else:
                return {**reach(away, 0.10), "intent": "沿工具轴退出"}
        return inner(s, memo)

    side = "右" if y < 0 else "左"
    text = (COMMON.replace("每个方块有自己的坐标系 object:名字(原点在方块中心;方块平放在桌面上,绕竖直轴有随机转角,它的 x、y 轴沿方块的边)。", "")
            + f"\n【任务】桌子靠里放着一个三层抽屉的柜子(宽 {W * 100:.0f} cm、深 {D * 100:.0f} cm、高 {H * 100:.0f} cm,正面朝着机械臂,正面在 surface:table 坐标 x = {XF - X0:.3f} 处)。"
            f"桌面{side}侧有一个边长 {2 * half * 100:.1f} cm 的方块 object:item(原点在方块中心,x、y 轴沿方块的边)。把柜子【最下面一层抽屉】拉开,把这个方块放进这层抽屉里。\n"
            f"抽屉:沿基座 -x 方向(朝机械臂)拉出,最多 {TRAVEL * 100:.0f} cm,现在是关着的。把手是一根沿基座 y 方向的圆横杆(长 9 cm、直径 1.4 cm),在抽屉面板前面 {HANDLE_OUT * 100:.0f} cm、"
            f"离桌面 {HANDLE_H * 100:.0f} cm;object:handle 的原点在横杆的中心,跟着抽屉动。object:drawer 的原点在抽屉内部的正中、底板的上表面(离桌面 {FLOOR * 100:.1f} cm),也跟着抽屉动;"
            f"抽屉内部宽 18 cm(基座 y 方向)、前后 20 cm;两侧和后面的壁板高 {WALL_H * 100:.0f} cm(上沿离桌面 {(FLOOR + WALL_H) * 100:.1f} cm),"
            f"前面的面板更高(上沿离桌面 {(TP + 0.004 + 0.128) * 100:.1f} cm)。两个坐标系的轴都和基座平行。\n"
            f"抽屉上面是另外两层抽屉的面板(固定不动,和柜子正面齐平,从离桌面 {DRAWER_TOP * 100:.0f} cm 一直到柜顶):抽屉没拉出来的部分在它正下方,从上面够不到。"
            f"夹爪机身沿工具 x 方向厚 6.4 cm、沿两指开合方向(工具 y)宽 20.4 cm,机身的底面在 TCP 上方 3.7 cm;指尖比 TCP 低约 1 cm,两指张开时外沿相距 13 cm。机身上面是手腕连杆(离 TCP 高 10–30 cm 的那一段),工具竖直朝下时它最前面突出到 TCP 轴线前方(基座 +x)约 4–7 cm(随手臂姿势变)。\n"
            f"判定:方块中心在 object:drawer 原点的水平 5 cm 以内(x、y 各自),比开局时高 0.7–12 cm(也就是落在抽屉底板上),并且夹爪是张开的。" + ENDING)
    return {"text": text, "max_windows": 300, "check": check, "oracle": oracle, "scene": {"cubes": {"item": item}, "customize": cabinet_builder(yc)},
            "frames": {"surface:table": TABLE}, "live_frames": live, "opened": opened,
            "meta": {"cabinet_x_rt": x_cab, "item_rt": [float(x), float(y), yaw], "half": [half]},
            # 给 run_robotwin_tools.py 的:除了方块之外还能抓的东西、它的抓取姿态、每一轮多报的事实
            "extra_graspables": {"handle": 0.007},
            "tool_frames": lambda cl, s, obj: {"grasp:handle": (min((handle_R(1.0), handle_R(-1.0)), key=lambda R: float(np.linalg.norm(rot_log(R.T @ s["R"])))),
                                                                obj["object:handle"][1].copy())},
            "facts": lambda cl, s, frames: [f"抽屉现在拉出了 {opened(cl) * 100:.1f} cm(最多 {TRAVEL * 100:.0f} cm)。object:drawer 原点现在在柜子正面"
                                            + (f"外面 {(XF - frames['object:drawer'][1][0]) * 100:.1f} cm" if frames['object:drawer'][1][0] < XF else f"里面 {(frames['object:drawer'][1][0] - XF) * 100:.1f} cm(在上层面板的正下方)") + "。"],
            "hold_guard": HOLD_GUARD,
            "tracked": {"抽屉拉出量": (lambda cl: opened(cl) * 100.0, "cm", 1.0)},
            "geom_labels": lambda n: ("抽屉把手" if n.startswith("handle_") else "柜子上面两层的面板" if n == "cab_front_upper" else "柜体" if n.startswith("cab_") else
                                      {"drawer_front": "抽屉面板", "drawer_floor": "抽屉底板", "drawer_back": "抽屉后板"}.get(n, "抽屉侧壁") if n.startswith("drawer_") else None),
            "tools_doc": ("- 现成的抓取姿态 grasp:handle(只用来写姿态):工具轴朝前下方 55°、两指一上一下正好夹住抽屉把手的横杆时的姿态。"
                          "(这台机械臂够不到「贴着桌面水平朝前」的姿态;竖直朝下去抓的话,夹爪机身会撞到上面的面板。)\n"
                          f"- 把手连在抽屉上,只能跟着抽屉沿 x 滑。夹着它的时候,夹持对中差几毫米,手臂和把手之间的合力就会有 15–25 N,这是正常的:"
                          f"合爪夹把手和夹着把手期间,程序把接触保护的阈值从 15 N 放宽到 {HOLD_GUARD:.0f} N(你自己写了 tcp_force 的项就以你写的为准)。\n")}
