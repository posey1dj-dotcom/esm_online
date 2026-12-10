#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""在【原版】RoboTwin 2.0 场景(SAPIEN,~/RoboTwin)上跑「大模型写代价规格 → MPPI → 关节位置」流程。和 run_robotwin_tools.py 的第四档是同一套循环,
只是被控对象从本项目的 MuJoCo 重建版换成了原版环境(cost_layers/robotwin_orig.py + robotwin_server.py),成败用原版任务类的 check_success。

    MUJOCO_GL=egl .venv/bin/python run_robotwin_orig.py --tasks move_stapler_pad,place_mouse_pad --episodes 3 --model deepseek-flash --thinking --out results/robotwin_orig/…
    MUJOCO_GL=egl .venv/bin/python run_robotwin_orig.py --tasks move_stapler_pad --episodes 3 --source oracle        # 手写对照:只验证这条链路做得通

和官方评测(script/eval_policy.py)对得上的地方:任务类、物体模型、物理、demo_clean 配置、种子从 100000 起、check_success 原样;
    --expert-check 时和官方一样先让原版脚本演示跑一遍,跑不通的种子跳过。
对不上的地方(汇报时要带上):机器人是原版自带的 franka-panda 构型(官方榜是 aloha-agilex),两台里只用靠近物体的那一台;
    物体位姿直接取仿真真值(没有相机);关节指令逐物理步给,不经过原版的 TOPP 插值;没有 400 步的动作数上限,改用调用次数 / 仿真时间上限。
成败记两个:success = 回合结束时 check_success 成立(本项目一贯的口径);success_ever = 过程中任何一步成立过(官方评测的口径)。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np

from cost_layers.llm import cost_llm_model, SYSTEM_PROMPT, Gemini, OpenAIChat, QuotaExhausted, make_llm, parse_reply, state_message
from cost_layers.robotwin_orig import RoboTwinServer, make_robotwin_loop
from cost_layers.sim import quat_wxyz, rot_log
from robotwin_pads import box_frames, box_oracle, wrap_half
from run_llm import chk
from run_robotwin_tools import TOOLS_DOC, TOOLS_DOC_0, TOOLS_DOC_3, TOOLS_DOC_4

TOOL_DOWN = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])   # 工具竖直朝下、工具 x 轴朝基座 x(原版的起始姿态略有俯仰,start_tool 用这个正的)
M_BOX = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])        # 原模型坐标 → 给大模型看的物体坐标:x = 模型 z(长边),y = 模型 x(宽),z = 模型 y(朝上)
TABLE_HALF = (0.6, 0.35)                                                      # 原版桌面 1.2 × 0.7 m,中心在世界原点
COMMON = ("【场景】这是 RoboTwin 2.0 的原版场景(原版的物体模型和物理),桌子两侧各有一台 Franka Panda,这个任务由靠近物体的那一台({arm})完成,你控制的就是它。"
          "桌面是 surface:table(原点在桌面中心,z 轴朝上,x、y 轴和基座平行;桌面在基座原点下方 1 cm)。站在机械臂的位置朝桌子看:基座 +x 是前方,基座 +y 是左,基座 -y 是右。夹爪最大张开 8 cm。")
ENDING = "全部完成后松开夹爪,把 TCP 抬到离桌面 20 cm 以上并停稳,然后结束。"
PAD_COLORS = {"Red": "红色", "Green": "绿色", "Blue": "蓝色", "Yellow": "黄色", "Cyan": "青色", "Magenta": "品红色", "Black": "黑色", "Gray": "灰色"}


# ───────────────────────────────────────────────────────────── 任务:原版里本来就只用一只手的那几个
def pad_task(info: dict, cl, obj_key: str, pad_key: str, name: str, zh: str, yaw_target: float, text_of, detail_of) -> dict:
    """物体放到垫子上并摆正的两个任务(move_stapler_pad / place_mouse_pad)共用的部分。"""
    b = np.asarray(info["actors"][obj_key]["bounds"], dtype=float)
    c_m, (W, H, L) = b.mean(0), b[1] - b[0]                           # 原模型:x 是宽、y 朝上、z 是长
    pad_top = float(np.asarray(info["actors"][pad_key]["bounds"])[1][2])

    def frames(cl):
        fr = cl.actor_frames()
        R_m, p_m = fr[obj_key]
        return {f"object:{name}": (R_m @ M_BOX, p_m + R_m @ c_m), "object:pad": (np.eye(3), fr[pad_key][1] + [0.0, 0.0, pad_top])}

    pad_c = frames(cl)["object:pad"][1].copy()

    def facts(cl, s, fr):
        R_o, p_o = fr[f"object:{name}"]
        err = float(np.rad2deg(wrap_half(yaw_target - math.atan2(R_o[1, 0], R_o[0, 0]))))
        d = (p_o - fr["object:pad"][1]) * 100
        return [f"object:{name} 的中心现在离垫子中心:基座 x 方向 {d[0]:+.1f} cm、基座 y 方向 {d[1]:+.1f} cm;它的长边离判定要的朝向还差 {err:+.1f}°(绕竖直轴;按 place:{name} 的姿态去放,这个差会被补掉)。"]

    color = PAD_COLORS.get(str(info["task_attrs"].get("color_name")), "")
    side = "右" if cl.arm == "right" else "左"
    return {"text": COMMON.format(arm="右边那台" if cl.arm == "right" else "左边那台") + text_of(L, W, H, side, color) + ENDING,
            "objects": {name: {"key": obj_key, "dims": (float(L), float(W), float(H))}}, "frames": frames, "tool_frames": box_frames(name, pad_c, yaw_target), "facts": facts,
            "detail": detail_of(obj_key, pad_key), "labels": {obj_key: f"object:{name}", pad_key: "垫子", "table": "桌面", "ground": "地面"},
            "oracle": box_oracle(name, pad_c + [0.0, 0.0, H / 2], yaw_target, final_z=cl.table_z + 0.25, transit_z=cl.table_z + 0.22),
            "tools_doc": (f"- 这个任务里要夹的不是方块,是原版的{zh}模型(包围盒长 {L * 100:.1f} cm、宽 {W * 100:.1f} cm):夹爪最大张开 8 cm,只能夹【窄的那一对侧面】。"
                          f"grasp:{name} 就是这个姿态(工具竖直朝下、两指夹窄边;两个等价朝向里离现在的工具姿态近的那个);"
                          f"grasp2:{name} 是绕竖直轴再转 180° 的那个等价姿态(不是转 90°)。\n"
                          f"- 摆放姿态 place:{name}(只用来写姿态):把{zh}转到判定要求的朝向时工具该有的姿态。它是按{zh}此刻的实测转角算的,"
                          f"夹着的时候它在指间滑了一点也会算进去;夹着{zh}移到垫子上方时把姿态目标写成和它重合(frame 写 place:{name},target 写 [0, 0, 0])。\n"
                          f"- object:pad 只是一个位置(垫子中心,在垫子的上表面),不能夹。{zh}放到垫子上时,它的中心在垫子上表面上方 {H * 50:.1f} cm。\n"
                          f"- start_tool 在这里是「工具竖直朝下、工具 x 轴朝基座 x」的姿态,原点在开局时 TCP 的位置(开局时手臂的实际姿态略有俯仰,不是正朝下)。\n")}


def task_move_stapler_pad(info: dict, cl) -> dict:
    """envs/move_stapler_pad.py 的 check_success:位置各轴 2 cm / 2 cm / 1 cm,四元数四个分量的绝对值最大减最小 < 0.02,两只夹爪张开。"""
    def detail_of(obj_key, pad_key):
        def detail(world):
            s, p = np.asarray(world["actors"][obj_key], dtype=float), np.asarray(world["actors"][pad_key], dtype=float)
            d, qa = np.abs(s[:3] - p[:3]), np.abs(s[3:])
            return [chk("订书机离垫子中心的水平偏差在 2 cm 以内(基座 x、y 各自)", f"基座 x {d[1] * 100:.1f} cm、y {d[0] * 100:.1f} cm", bool(d[0] < 0.02 and d[1] < 0.02)),
                    chk("订书机平放在垫子上(原点离垫子 1 cm 以内)", f"{d[2] * 100:.1f} cm", bool(d[2] < 0.01)),
                    chk("订书机摆正(四元数四个分量的绝对值最大减最小 < 0.02,相当于长边和垫子长边的夹角 2.3° 以内)", f"{qa.max() - qa.min():.3f}", bool(qa.max() - qa.min() < 0.02)),
                    chk("两只夹爪都是张开的", f"指令开度 {world['arms']['left']['grip_val']:.2f} / {world['arms']['right']['grip_val']:.2f}(要 > 0.8)",
                        bool(world["arms"]["left"]["grip_val"] > 0.8 and world["arms"]["right"]["grip_val"] > 0.8))]
        return detail

    def text_of(L, W, H, side, color):
        return (f"\n【任务】桌面上有一个订书机 object:stapler(原版模型;包围盒长 {L * 100:.1f} cm、宽 {W * 100:.1f} cm、高 {H * 100:.1f} cm,平放在桌面上,"
                f"绕竖直轴有随机转角;坐标系原点在包围盒中心,x 轴沿长边、y 轴沿宽边、z 轴朝上)。桌面上还有一块{color}的垫子 object:pad(11 × 6 cm 的薄片,"
                f"长边沿基座 y 方向;坐标系原点在垫子中心、垫子的上表面,轴和基座平行)。把订书机拿起来放到垫子上,并且摆正:订书机的长边和垫子的长边平行。\n"
                f"判定(原版的 check_success):订书机离垫子中心的水平偏差在 2 cm 以内(基座 x、y 各自);订书机的长边和垫子的长边(基座 y 方向)的夹角在 2.3° 以内(头朝哪一边都行);"
                f"订书机平放在垫子上(没有被夹着悬在上面);夹爪是张开的。")

    return pad_task(info, cl, "stapler", "pad", "stapler", "订书机", math.pi / 2, text_of, detail_of)


def task_place_mouse_pad(info: dict, cl) -> dict:
    """envs/place_mouse_pad.py 的 check_success:世界 x 1.5 cm、y 1.2 cm 以内,|q2·q3| 或 |q0·q1| 离 0.49 不到 0.015,两只夹爪张开。"""
    def detail_of(obj_key, pad_key):
        def detail(world):
            s, p = np.asarray(world["actors"][obj_key], dtype=float), np.asarray(world["actors"][pad_key], dtype=float)
            d, qa = np.abs(s[:2] - p[:2]), np.abs(s[3:])
            a, b = qa[2] * qa[3], qa[0] * qa[1]
            return [chk("鼠标离垫子中心:基座 y 方向 1.5 cm、基座 x 方向 1.2 cm 以内", f"基座 x {d[1] * 100:.1f} cm、y {d[0] * 100:.1f} cm", bool(d[0] < 0.015 and d[1] < 0.012)),
                    chk("鼠标摆正(四元数两个分量的乘积离 0.49 不到 0.015,相当于长边离基座 x 方向 25° 以内)", f"{max(a, b):.3f}", bool(abs(a - 0.49) < 0.015 or abs(b - 0.49) < 0.015)),
                    chk("两只夹爪都是张开的", f"指令开度 {world['arms']['left']['grip_val']:.2f} / {world['arms']['right']['grip_val']:.2f}(要 > 0.8)",
                        bool(world["arms"]["left"]["grip_val"] > 0.8 and world["arms"]["right"]["grip_val"] > 0.8))]
        return detail

    def text_of(L, W, H, side, color):
        return (f"\n【任务】桌面上有一个鼠标 object:mouse(原版模型;包围盒长 {L * 100:.1f} cm、宽 {W * 100:.1f} cm、高 {H * 100:.1f} cm,平放在桌面上,"
                f"绕竖直轴有随机转角;坐标系原点在包围盒中心,x 轴沿长边、y 轴沿宽边、z 轴朝上)。桌面上还有一块{color}的垫子 object:pad(7 × 13 cm 的薄片,"
                f"长边沿基座 x 方向;坐标系原点在垫子中心、垫子的上表面,轴和基座平行)。把鼠标拿起来放到垫子上,并且摆正:鼠标的长边沿垫子的长边。\n"
                f"判定(原版的 check_success):鼠标离垫子中心的偏差在基座 y 方向 1.5 cm 以内、基座 x 方向 1.2 cm 以内;鼠标的长边和基座 x 方向的夹角在 25° 以内(头朝哪一边都行);夹爪是张开的。")

    return pad_task(info, cl, "mouse", "target", "mouse", "鼠标", 0.0, text_of, detail_of)


MODEL_ZH = {"047_mouse": "鼠标", "048_stapler": "订书机", "050_bell": "按铃", "057_toycar": "玩具车", "073_rubikscube": "魔方", "075_bread": "面包", "077_phone": "手机",
            "081_playingcards": "扑克牌盒", "086_woodenblock": "木块", "112_tea-box": "茶叶盒", "113_coffee-box": "咖啡盒", "107_soap": "肥皂"}
GRIPPERS_OPEN = lambda world: chk("两只夹爪都是张开的", f"指令开度 {world['arms']['left']['grip_val']:.2f} / {world['arms']['right']['grip_val']:.2f}(要 > 0.8)",
                                   bool(world["arms"]["left"]["grip_val"] > 0.8 and world["arms"]["right"]["grip_val"] > 0.8))


def obj_geometry(info: dict, cl, key: str):
    """一个平放 / 立在桌面上的原版物体,给大模型看的坐标系怎么取:z 朝上,x 沿水平面里较长的那条包围盒边,原点在包围盒中心
    (很薄的物体原点抬到离底面 1.2 cm:TCP 再低指尖就碰桌面了)。返回 (模型坐标 → 这个坐标系的旋转, 原点在模型坐标下的位置, (长, 宽, 高), 原点离底面多高)。"""
    b = np.asarray(info["actors"][key]["bounds"], dtype=float)
    ext, c = b[1] - b[0], b.mean(0)
    R_m = cl.actor_frames()[key][0]
    u = int(np.argmax(np.abs(R_m[2])))                                # 模型的哪根轴朝上
    su = float(np.sign(R_m[2, u]))
    hor = [i for i in range(3) if i != u]
    a = hor[0] if ext[hor[0]] >= ext[hor[1]] else hor[1]
    w = hor[1] if a == hor[0] else hor[0]
    x, z = np.eye(3)[a], su * np.eye(3)[u]
    M = np.stack([x, np.cross(z, x), z], 1)
    z_off = max(float(ext[u]) / 2, 0.012)
    origin = c.copy()
    origin[u] = (b[0][u] if su > 0 else b[1][u]) + su * z_off
    return M, origin, (float(ext[a]), float(ext[w]), float(ext[u])), z_off


def top_grasp_frames(name: str):
    """从上往下夹的两个等价姿态(工具 x 沿物体的长边,两指夹窄的那一对侧面)。"""
    from robotwin_pads import tool_down

    def frames(cl, s, obj):
        R_o, p_o = obj[f"object:{name}"]
        yaw_o, yaw_t = math.atan2(R_o[1, 0], R_o[0, 0]), math.atan2(s["R"][1, 0], s["R"][0, 0])
        k = round((yaw_t - yaw_o) / math.pi)
        return {f"grasp:{name}": (tool_down(yaw_o + k * math.pi), p_o.copy()), f"grasp2:{name}": (tool_down(yaw_o + (k + 1) * math.pi), p_o.copy())}
    return frames


def simple_task(info: dict, cl, obj_key: str, name: str, zh: str, extra_frames, text: str, detail, facts, labels: dict, shape_note: str = "") -> dict:
    """「把一个物体拿起来放到某个位置」的任务共用的部分(不要求摆放朝向)。extra_frames(cl) → 只是位置的坐标系;facts(cl, frames) → 每一轮多报的事实。"""
    M, origin, (L, W, H), z_off = obj_geometry(info, cl, obj_key)

    def frames(cl):
        R_m, p_m = cl.actor_frames()[obj_key]
        return {f"object:{name}": (R_m @ M, p_m + R_m @ origin), **extra_frames(cl)}

    wide = f"注意:它最窄的一对侧面也有 {W * 100:.1f} cm,夹爪张开只有 8 cm,下降时 TCP 的水平位置要对得很准(偏 {max(0.0, (0.08 - W) / 2) * 1000:.0f} mm 手指就会压到它)。" if W > 0.065 else ""
    return {"text": COMMON.format(arm="右边那台" if cl.arm == "right" else "左边那台") + text.format(L=L * 100, W=W * 100, H=H * 100) + ENDING,
            "objects": {name: {"key": obj_key, "dims": (L, W, H), "z_off": z_off}}, "frames": frames, "tool_frames": top_grasp_frames(name),
            "facts": lambda cl, s, fr: facts(cl, fr), "detail": detail, "labels": {obj_key: f"object:{name}", "table": "桌面", "ground": "地面", **labels}, "oracle": None,
            "tools_doc": (f"- 这个任务里要夹的不是方块,是原版的{zh}模型(包围盒长 {L * 100:.1f} cm、宽 {W * 100:.1f} cm、高 {H * 100:.1f} cm):"
                          f"grasp:{name} 是工具竖直朝下、两指夹它【窄的那一对侧面】的姿态(两个等价朝向里离现在的工具姿态近的那个);"
                          f"grasp2:{name} 是绕竖直轴再转 180° 的那个等价姿态(不是转 90°)。{wide}{shape_note}\n"
                          f"- object:{name} 的原点是夹它时 TCP 该在的位置(离它的底面 {z_off * 100:.1f} cm);它立在 / 平放在某个面上时,原点在那个面上方 {z_off * 100:.1f} cm。\n"
                          f"- 这个任务不要求摆放的朝向:搬运和放下时保持抓取时的姿态就行(姿态目标的 frame 写 tool,或者一直写 grasp:{name})。\n"
                          f"- start_tool 在这里是「工具竖直朝下、工具 x 轴朝基座 x」的姿态,原点在开局时 TCP 的位置。\n")}


def base_xy(cl, pose) -> np.ndarray:
    return cl.to_base(pose)[1]


def task_stamp_seal(info: dict, cl) -> dict:
    """envs/stamp_seal.py 的 check_success:印章(模型原点,在底面中心)离目标中心的水平偏差各轴 1 cm 以内,两只夹爪张开。"""
    tgt_w = np.asarray(info["task_poses"]["target_pose"], dtype=float)
    tgt = base_xy(cl, tgt_w)
    color = str(info["task_attrs"].get("color_name", ""))

    def detail(world):
        d = np.abs(np.asarray(world["actors"]["seal"][:2]) - tgt_w[:2])
        return [chk("印章底面中心离标记中心的水平偏差在 1 cm 以内(基座 x、y 各自)", f"基座 x {d[1] * 100:.1f} cm、y {d[0] * 100:.1f} cm", bool(d[0] < 0.01 and d[1] < 0.01)), GRIPPERS_OPEN(world)]

    def facts(cl, fr):
        d = (base_xy(cl, cl.world["actors"]["seal"]) - tgt) * 100
        return [f"印章底面中心现在离标记中心:基座 x 方向 {d[0]:+.1f} cm、基座 y 方向 {d[1]:+.1f} cm(判定要各自在 1 cm 以内)。"]

    text = ("\n【任务】桌面上立着一个印章 object:seal(原版模型;包围盒长 {L:.1f} cm、宽 {W:.1f} cm、高 {H:.1f} cm;坐标系原点在包围盒中心,x、y 轴沿水平的两条包围盒边,z 轴朝上)。"
            f"桌面上有一块 {color} 颜色的方形标记 object:target(7 × 7 cm,只是桌面上的一块颜色,没有厚度,不能夹;原点在标记中心、桌面上,轴和基座平行)。"
            "把印章拿起来,立着盖到标记上。\n判定(原版的 check_success):印章底面中心离标记中心的水平偏差在 1 cm 以内(基座 x、y 各自);夹爪是张开的。")
    return simple_task(info, cl, "seal", "seal", "印章", lambda cl: {"object:target": (np.eye(3), tgt.copy())}, text, detail, facts, {})


def task_move_pillbottle_pad(info: dict, cl) -> dict:
    """envs/move_pillbottle_pad.py 的 check_success:药瓶(模型原点,在底面中心)离垫子中心各轴 3 cm 以内,原点高度离 0.741 不到 5 mm(立在垫子上),两只夹爪张开。"""
    z_ref = 0.741 + float(info["task_attrs"].get("table_z_bias", 0.0))

    def detail(world):
        b, p = np.asarray(world["actors"]["pillbottle"], dtype=float), np.asarray(world["actors"]["pad"], dtype=float)
        d = np.abs(b[:2] - p[:2])
        return [chk("药瓶底面中心离垫子中心的水平偏差在 3 cm 以内(基座 x、y 各自)", f"基座 x {d[1] * 100:.1f} cm、y {d[0] * 100:.1f} cm", bool(d[0] < 0.03 and d[1] < 0.03)),
                chk("药瓶立在垫子上(底面离桌面 5 mm 以内)", f"{(b[2] - z_ref) * 1000:+.1f} mm", bool(abs(b[2] - z_ref) < 0.005)), GRIPPERS_OPEN(world)]

    def facts(cl, fr):
        d = (base_xy(cl, cl.world["actors"]["pillbottle"]) - base_xy(cl, cl.world["actors"]["pad"])) * 100
        return [f"药瓶底面中心现在离垫子中心:基座 x 方向 {d[0]:+.1f} cm、基座 y 方向 {d[1]:+.1f} cm(判定要各自在 3 cm 以内);底面离垫子 {d[2] * 10:+.0f} mm。"]

    text = ("\n【任务】桌面上立着一个药瓶 object:pillbottle(原版模型,圆柱形;包围盒长 {L:.1f} cm、宽 {W:.1f} cm、高 {H:.1f} cm;坐标系原点在包围盒中心,z 轴朝上)。"
            "桌面上有一块蓝色的垫子 object:pad(8 × 8 cm 的薄片,固定在桌面上;原点在垫子中心、垫子的上表面,轴和基座平行)。把药瓶拿起来,立着放到垫子上。\n"
            "判定(原版的 check_success):药瓶底面中心离垫子中心的水平偏差在 3 cm 以内(基座 x、y 各自);药瓶立在垫子上(底面离桌面 5 mm 以内,没有被夹着悬在上面,也没有倒);夹爪是张开的。")
    return simple_task(info, cl, "pillbottle", "pillbottle", "药瓶", lambda cl: {"object:pad": (np.eye(3), cl.actor_frames()["pad"][1] + [0.0, 0.0, 0.0005])}, text, detail, facts, {"pad": "垫子"})


def a2b_task(info: dict, cl, left: bool) -> dict:
    """envs/place_a2b_left.py / place_a2b_right.py 的 check_success:两个物体(模型原点)的水平距离在 8–20 cm 之间,A 在 B 的左边 / 右边(世界 x 更小 / 更大),
    世界 y 相差不到 5 cm,两只夹爪张开。"""
    zh_a, zh_b = (MODEL_ZH.get(str(info["task_attrs"].get(k)), "物体") for k in ("selected_modelname_A", "selected_modelname_B"))
    side, sgn = ("左", "更大") if left else ("右", "更小")

    def measure(world):
        a, b = np.asarray(world["actors"]["object"], dtype=float), np.asarray(world["actors"]["target_object"], dtype=float)
        return float(np.hypot(*(a[:2] - b[:2]))), bool(a[0] < b[0]) if left else bool(a[0] > b[0]), float(abs(a[1] - b[1])), float(b[0] - a[0])

    def detail(world):
        dist, ok_side, dy, _ = measure(world)
        return [chk(f"两个物体的水平距离在 8–20 cm 之间", f"{dist * 100:.1f} cm", bool(0.08 < dist < 0.2)),
                chk(f"{zh_a}在{zh_b}的{side}边(基座 y {sgn})", "是" if ok_side else "不是", ok_side),
                chk("两者在前后方向(基座 x)相差不到 5 cm", f"{dy * 100:.1f} cm", bool(dy < 0.05)), GRIPPERS_OPEN(world)]

    def facts(cl, fr):
        dist, ok_side, dy, dx = measure(cl.world)
        return [f"object:item 和 object:ref 现在水平相距 {dist * 100:.1f} cm;item 在 ref 的{'左' if dx > 0 else '右'}边(基座 y 方向差 {dx * 100:+.1f} cm,正的表示 item 更靠左);前后方向(基座 x)相差 {dy * 100:.1f} cm。"]

    Mb, ob, (Lb, Wb, Hb), _ = obj_geometry(info, cl, "target_object")

    def extra(cl):
        R_m, p_m = cl.actor_frames()["target_object"]
        return {"object:ref": (np.eye(3), p_m + R_m @ ob)}

    text = ("\n【任务】桌面上有两个物体:要搬的是" + zh_a + " object:item(原版模型;包围盒长 {L:.1f} cm、宽 {W:.1f} cm、高 {H:.1f} cm,平放在桌面上,绕竖直轴有随机转角;"
            "坐标系原点在包围盒中心,x 轴沿水平面里较长的那条边,z 轴朝上);另一个是" + zh_b + f" object:ref(包围盒长 {Lb * 100:.1f} cm、宽 {Wb * 100:.1f} cm、高 {Hb * 100:.1f} cm,"
            f"不用动它,不要碰它;原点在它的包围盒中心,轴和基座平行)。把{zh_a}拿起来,放到{zh_b}的{side}边。\n"
            f"判定(原版的 check_success):两个物体的水平距离在 8–20 cm 之间;{zh_a}在{zh_b}的{side}边(基座 y {sgn});两者在前后方向(基座 x)相差不到 5 cm;夹爪是张开的。"
            f"原版的演示把{zh_a}放在{zh_b}正{side}方 13 cm 处。")
    return simple_task(info, cl, "object", "item", zh_a, extra, text, detail, facts, {"target_object": "object:ref"})


def task_open_microwave(info: dict, cl) -> dict:
    """envs/open_microwave.py:抓住门把手把微波炉的门拉开;check_success 是门的开角 ≥ 最大开角的 60%(原版只用左臂)。
    抓取位姿用原版标注的抓取点:0 号是抓把手的位姿,4 号是「沿门的法线再往外 2.8 cm」的位姿,两个都长在门上、跟着门转 ——
    原版的脚本演示就是抓住 0 号之后反复把夹爪挪到 4 号此刻的位姿,一步步把门带开。"""
    from run_llm import SPEED, reach_term
    hi = float(np.asarray(info["artics"]["microwave"]["qlimits"], dtype=float).reshape(-1, 2)[0][1])
    need = 0.6 * hi
    R_h, p_h = cl.to_base(cl.world["arms"][cl.arm]["hand"])
    p_t, R_t = cl.tcp()
    R_off, p_off = R_h.T @ R_t, R_h.T @ (p_t - p_h)                    # 夹爪本体(panda_hand)→ 本项目的 TCP(两指尖中间)

    var = int(os.environ.get("ROBOTWIN_MW_VARIANT", "0"))              # 用哪个俯角的变体:0 = 标注的原始朝向,1… = 原版 choose_best_pose 备选的那几个(越大越接近竖直)

    def tcp_of(i: int):
        # 姿态用原版换算出来的;位置直接取标注的抓取点(把手顶端):照原版的换算(抓取点在夹爪本体前 8 cm),Panda 的指尖中心会落在抓取点后面 2.3 cm,
        # 正好顶进门板里(把手离门板只有 1 cm),一伸过去就撞门。
        # 再沿把手往下挪 GRIP_DOWN:标注点在细杆的最顶端,指垫只有下半截压得到杆,门转到 30° 左右杆就从指间滑出去了(2026-10-06 手写对照)。
        cp = cl.world["artics"]["microwave"]["cp_hand"][i]
        return cl.to_base(cp["hand"][var])[0] @ R_off, cl.to_base(cp["center"])[1] - [0.0, 0.0, GRIP_DOWN]

    GRIP_DOWN = float(os.environ.get("ROBOTWIN_MW_DOWN", "0.015"))

    PRE_W = 0.025                                                      # 伸向把手之前夹爪先收到这么宽:把手右边 2.6 cm 就是旋钮,张着 8 cm 伸过去右指会撞上

    angle = lambda cl: float(cl.world["artics"]["microwave"]["qpos"][0])
    hinge = cl.to_base(cl.world["artics"]["microwave"]["links"]["link_0"])[1]          # 门轴(竖直)经过门这个连杆的原点
    g0 = tcp_of(0)
    side = "左" if g0[1][1] > hinge[1] else "右"
    T_tab = cl.to_base([0.0, 0.0, info["table_z"], 1.0, 0.0, 0.0, 0.0])[1]
    sh = cl.srv.call(cmd="link_shapes", key="microwave")["links"]
    body_link = max((k for k in sh if k != "link_0" and sh[k]), key=lambda k: len(sh[k]))   # 箱体:门(link_0)之外凸件最多的连杆(两种型号的连杆名不一样)
    corners = np.array([[cl.to_base([x, y, z, 1, 0, 0, 0])[1] for x in (b[0][0], b[1][0]) for y in (b[0][1], b[1][1]) for z in (b[0][2], b[1][2])] for b in sh[body_link]]).reshape(-1, 3) - T_tab
    body_x, body_y, body_h = (corners[:, 0].min(), corners[:, 0].max()), (corners[:, 1].min(), corners[:, 1].max()), float(corners[:, 2].max())

    def frames(cl):
        return {"object:handle": (np.eye(3), tcp_of(0)[1])}

    STEP = math.radians(float(os.environ.get("ROBOTWIN_MW_STEP", "5")))  # pull:handle 比把手现在的位置沿圆弧多转多少
    _d0, _d4 = g0[1] - hinge, tcp_of(4)[1] - g0[1]
    turn = float(np.sign(_d0[0] * _d4[1] - _d0[1] * _d4[0]))           # 开门时把手绕门轴(竖直)转的方向:从上往下看逆时针为正

    def tool_frames(cl, s, obj):
        # pull:handle 不直接用标注的 4 号点(沿门的法线直着往外 2.8 cm):直线走一步,夹爪离门轴会比把手远 2 mm 多,而原版夹爪的手指是软的
        # (位置驱动,刚度 1000 N/m),这点径向的力就把手指顶开、把手滑脱了(2026-10-06 手写对照:两次都在 30° 左右滑脱)。改成沿圆弧:把抓取位姿绕门轴再转 STEP。
        Rg, pg = tcp_of(0)
        c, sn = math.cos(turn * STEP), math.sin(turn * STEP)
        Rz = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        return {"grasp:handle": (Rg, pg), "pull:handle": (Rz @ Rg, hinge + Rz @ (pg - hinge))}

    def detail(world):
        q = float(world["artics"]["microwave"]["qpos"][0])
        return [chk(f"门的开角 ≥ 最大开角 {np.degrees(hi):.0f}° 的 60%(也就是 ≥ {np.degrees(need):.0f}°)", f"{np.degrees(q):.1f}°", bool(q >= need))]

    def facts(cl, s, fr):
        d = fr["pull:handle"][1] - fr["grasp:handle"][1]
        return [f"门现在开了 {np.degrees(angle(cl)):.1f}°(判定要 ≥ {np.degrees(need):.0f}°,最大 {np.degrees(hi):.0f}°)。pull:handle 的原点此刻在 grasp:handle 原点的 "
                f"基座 x {d[0] * 100:+.1f} cm、y {d[1] * 100:+.1f} cm、z {d[2] * 100:+.1f} cm 处(把手沿它的圆弧再转 {np.degrees(STEP):.0f}° 之后的位置);门转了,这两个坐标系都跟着转。"]

    def oracle(s, memo):
        ph = memo.setdefault("ph", 0)
        (Rg, pg), (Rp, pp) = s["frames"]["grasp:handle"], s["frames"]["pull:handle"]
        ori = lambda R: {"id": "ori", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target", "target": quat_wxyz(R).tolist(),
                         "sigma": 0.02, "weight": 5, "profile": "ramp_from_current", "t_ramp": 0.4}
        guard = {"id": "f_guard", "level": "tcp_force", "attr": "force_norm", "frame": "tool", "mode": "upper", "ub": 40.0, "sigma": 1.0, "penalty": "hard"}
        reach = lambda p, v, R, **kw: {"terms": [reach_term(p, sigma=0.004, weight=3, t_ramp=0.4), SPEED(v), ori(R)], "done": False, **kw}
        near = lambda p, R, tol=0.006: np.linalg.norm(s["p"] - p) < tol and np.linalg.norm(s["v"][:3]) < 0.01 and np.linalg.norm(rot_log(R.T @ s["R"])) < 0.05
        hold = lambda sp: {**sp, "terms": sp["terms"] + [guard]}
        back = pg - 0.08 * Rg[:, 2]
        if ph == 0:
            if near(back, Rg, 0.01):
                memo["ph"] = ph = 1
            else:
                return {**reach(back, 0.20, Rg, gripper={"width": PRE_W}), "intent": "夹爪收到 2.5 cm,到把手前上方,转成抓把手的姿态"}
        if ph == 1:
            if near(pg, Rg, 0.004):
                memo["ph"] = ph = 2
            else:
                return {**reach(pg, 0.06, Rg), "intent": "沿工具轴伸到把手"}
        if ph == 2:
            memo["n2"] = memo.get("n2", 0) + 1
            if s["gripper"]["target_width"] < 0.01 and memo["n2"] >= 4:
                memo["ph"] = ph = 3
            else:
                return {**hold(reach(pg, 0.05, Rg, gripper={"width": 0.0, "force": 40.0})), "intent": "合爪夹住把手"}
        if ph == 3:
            if angle(cl) >= need + 0.08:
                memo["ph"] = ph = 4
                memo["stop"] = (s["p"].copy(), s["R"].copy())
            else:
                return {**hold(reach(pp, 0.04, Rp)), "intent": f"把夹爪挪到再往外一步的位姿(门现在 {np.degrees(angle(cl)):.0f}°)"}
        p_s, R_s = memo["stop"]
        if ph == 4:
            if s["gripper"]["width"] > 0.07 and s["gripper"]["target_width"] > 0.07:
                memo["ph"] = ph = 5
            else:
                return {**hold(reach(p_s, 0.05, R_s, gripper={"width": 0.08})), "intent": "松开把手"}
        away = p_s - 0.10 * R_s[:, 2]
        return {**reach(away, 0.10, R_s), "intent": "沿工具轴退出", "done": bool(near(away, R_s, 0.012))}

    text = (COMMON.format(arm="左边那台(原版这个任务规定用左臂)") + "\n【任务】桌子靠里放着一台微波炉(原版模型,固定不动),门关着。门轴是竖直的;门把手在门的" + side
            + f"侧,object:handle 的原点就是夹把手时 TCP 该在的位置(长在门上,跟着门动;轴和基座平行),现在离桌面 {(g0[1][2] - cl.table_z) * 100:.0f} cm。"
            f"门轴在 surface:table 坐标 ({hinge[0] - T_tab[0]:.3f}, {hinge[1] - T_tab[1]:.3f}) 处,把手离门轴 {np.hypot(*(g0[1] - hinge)[:2]) * 100:.1f} cm;"
            f"微波炉箱体在 surface:table 坐标 x {body_x[0]:.2f}–{body_x[1]:.2f}、y {body_y[0]:.2f}–{body_y[1]:.2f},高 {body_h * 100:.0f} cm;门在箱体朝机械臂的那一面。"
            f"抓住门把手,把门拉开。\n判定(原版的 check_success):门的开角 ≥ 最大开角 {np.degrees(hi):.0f}° 的 60%,也就是 ≥ {np.degrees(need):.0f}°。"
            "门开到位之后松开夹爪,沿工具轴往后退开 10 cm 以上并停稳,然后结束(不用抬到桌面上方 20 cm)。")
    return {"text": text, "objects": {"handle": {"key": "microwave", "dims": None, "attached": True}}, "frames": frames, "tool_frames": tool_frames, "facts": facts, "detail": detail,
            "labels": {"microwave:link_0": "微波炉的门(把手在门上)", "microwave:link_3": "微波炉的箱体", "table": "桌面", "ground": "地面"}, "oracle": oracle,
            "hold_guard": 40.0, "tracked": {"门的开角": (lambda cl: float(np.degrees(angle(cl))), "°", 2.0)},
            "tools_doc": ("- 这个任务里能夹的只有门把手 object:handle,它连在门上,只能跟着门绕门轴转。\n"
                          "- 抓取姿态 grasp:handle:原版给这个把手标注的抓法 —— 工具轴朝前下方约 50°,两指左右开合夹住把手。它的原点和 object:handle 一样,是夹的时候 TCP 该在的位置。"
                          "去抓的时候先到它沿工具轴往后退 8 cm 的地方(位置目标写在 grasp:handle 坐标系下 [0, 0, -0.08],姿态和 grasp:handle 重合),再沿工具轴伸到 [0, 0, 0],停稳后单独发合爪。\n"
                          "- 把手是一根竖直的细杆(粗 0.7 cm、高 10 cm),离门板只有 1 cm;它右边 2.6 cm 处就是面板上的两个旋钮。夹爪张着 8 cm 伸过去,右边的手指会撞上旋钮。"
                          "所以伸向把手【之前】要先把夹爪收到 2.5 cm:\"gripper\": {\"width\": 0.025}(预收爪:1.2–4 cm 之间的开度不算合爪,不需要对准物体,随时可以发);"
                          "收好之后再伸到 grasp:handle 的原点,然后发 {\"width\": 0, \"force\": 40} 合爪夹住把手。\n"
                          "- 拉门用的位姿 pull:handle:夹住把手之后,夹爪「再往外拉一步」该到的位姿(门再多开一小步之后把手所在的位置,在把手自己的圆弧上;姿态跟着门转)。"
                          "它和 grasp:handle 一样长在门上:门每转一点,它就跟着往前挪一点。所以拉门的写法是:位置目标 frame 写 pull:handle、target 写 [0, 0, 0],"
                          "姿态目标 frame 也写 pull:handle、target 写 [0, 0, 0],速度上限 0.04 m/s;同样的规格一份一份重复发,门一步一步被带开(每份大约开 5°;步子是特意取小的:夹爪转得比门快会把把手从指间拧出去),"
                          "直到「现场的补充信息」里门的开角达到判定要求。门走的是圆弧,不要自己写直线位移去拉。\n"
                          "- 夹着把手的时候,夹持对中差几毫米、或者拉的方向和圆弧差一点,手臂和把手之间的合力就会有 15–25 N,这是正常的:"
                          "合爪夹把手和夹着把手期间,程序把接触保护的阈值从 15 N 放宽到 40 N(你自己写了 tcp_force 的项就以你写的为准)。\n"
                          "- start_tool 在这里是「工具竖直朝下、工具 x 轴朝基座 x」的姿态,原点在开局时 TCP 的位置。\n")}


def top_center_w(info: dict, world: dict, key: str) -> np.ndarray:
    """一个静止物体(秤、展示台)包围盒顶面中心在世界系下的位置:8 个角点换到世界系,x、y 取中点,z 取最高。"""
    b = np.asarray(info["actors"][key]["bounds"], dtype=float)
    pose = np.asarray(world["actors"][key], dtype=float)
    qw, qx, qy, qz = pose[3:]
    Rm = np.array([[1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                   [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                   [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])
    corners = np.array([[b[i][0], b[j][1], b[k][2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)]) @ Rm.T + pose[:3]
    return np.array([(corners[:, 0].min() + corners[:, 0].max()) / 2, (corners[:, 1].min() + corners[:, 1].max()) / 2, corners[:, 2].max()])


def on_top_task(info: dict, cl, support_key: str, zh_s: str, eps_txt: str, ok_fn, dist_fn) -> dict:
    """place_object_scale / place_object_stand(2026-10-08 接入)共用:把一个小物体放到一个静止的台子(电子秤 / 展示台)顶面上。
    ok_fn(world, top_w) → [chk…] 照各自的 check_success;dist_fn(world, top_w) → 给大模型看的水平偏差(cm)。"""
    zh_a = MODEL_ZH.get(str(info["task_attrs"].get("selected_modelname")), "物体")
    top_w = top_center_w(info, info["state"], support_key)
    top_b = cl.to_base(list(top_w) + [1.0, 0.0, 0.0, 0.0])[1]
    h_top = float(top_w[2] - info["table_z"])

    def facts(cl, fr):
        d = dist_fn(cl.world, top_w)
        return [f"object:item 的中心现在离{zh_s}顶面中心水平 {d:.1f} cm({eps_txt})。"]

    text = ("\n【任务】桌面上有一个" + zh_a + " object:item(原版模型;包围盒长 {L:.1f} cm、宽 {W:.1f} cm、高 {H:.1f} cm,平放在桌面上,绕竖直轴有随机转角;"
            "坐标系原点在包围盒中心,x 轴沿水平面里较长的那条边,z 轴朝上)。旁边有一个" + zh_s + f" object:top(固定不动,不能夹;原点在它顶面的中心,顶面离桌面 {h_top * 100:.1f} cm,轴和基座平行)。"
            f"把{zh_a}拿起来,放到{zh_s}的顶面上。\n判定(原版的 check_success):{eps_txt};夹爪是张开的。")
    return simple_task(info, cl, "object", "item", zh_a, lambda cl: {"object:top": (np.eye(3), top_b.copy())}, text, lambda world: ok_fn(world, top_w), facts,
                       {support_key: zh_s}, shape_note=f"放到{zh_s}上时,object:item 的原点应在 object:top 上方约「它的高度的一半」处;{zh_s}顶面离桌面 {h_top * 100:.1f} cm,搬过去之前先抬到比它高 8 cm 以上。")


def task_place_object_scale(info: dict, cl) -> dict:
    """envs/place_object_scale.py 的 check_success:物体(模型原点)离秤的功能点 0 水平 3.5 cm 以内,物体 z 高于功能点 z − 1 cm,拿它的那只手的夹爪张开。"""
    fp = np.asarray(info["state"]["fps"]["scale"][0], dtype=float)

    def ok_fn(world, top_w):
        o = np.asarray(world["actors"]["object"], dtype=float)
        d = float(np.linalg.norm(o[:2] - fp[:2]))
        return [chk("物体离秤面中心水平 3.5 cm 以内", f"{d * 100:.1f} cm", d < 0.035), chk("物体在秤面上(不低于秤面 1 cm)", f"{(o[2] - fp[2]) * 100:+.1f} cm", bool(o[2] > fp[2] - 0.01)),
                chk("拿它的那只夹爪是张开的", f"{world['arms'][cl.arm]['grip_val']:.2f}(要 > 0.8)", bool(world["arms"][cl.arm]["grip_val"] > 0.8))]

    task = on_top_task(info, cl, "scale", "电子秤", "物体离秤面中心水平 3.5 cm 以内,并且落在秤面上", ok_fn,
                       lambda world, top_w: float(np.linalg.norm(np.asarray(world["actors"]["object"][:2]) - fp[:2])) * 100)
    return task


def task_place_object_stand(info: dict, cl) -> dict:
    """envs/place_object_stand.py 的 check_success:物体(模型原点)离展示台(模型原点)水平 x、y 各 3 cm 以内,两只夹爪张开。"""
    def ok_fn(world, top_w):
        o, sd = np.asarray(world["actors"]["object"], dtype=float), np.asarray(world["actors"]["displaystand"], dtype=float)
        d = np.abs(o[:2] - sd[:2])
        return [chk("物体离展示台中心水平 x、y 各 3 cm 以内", f"基座 x {d[1] * 100:.1f} cm、y {d[0] * 100:.1f} cm", bool(d[0] < 0.03 and d[1] < 0.03)), GRIPPERS_OPEN(world)]

    return on_top_task(info, cl, "displaystand", "展示台", "物体离展示台中心水平(基座 x、y 各自)3 cm 以内", ok_fn,
                       lambda world, top_w: float(np.linalg.norm(np.asarray(world["actors"]["object"][:2]) - np.asarray(world["actors"]["displaystand"][:2]))) * 100)


TASKS = {"move_stapler_pad": (task_move_stapler_pad, "stapler"), "place_mouse_pad": (task_place_mouse_pad, "mouse"),   # 任务名 -> (构造函数, 决定用哪只手的物体)
         "place_object_scale": (task_place_object_scale, "object"), "place_object_stand": (task_place_object_stand, "object"),
         "stamp_seal": (task_stamp_seal, "seal"), "move_pillbottle_pad": (task_move_pillbottle_pad, "pillbottle"),
         "place_a2b_left": (lambda info, cl: a2b_task(info, cl, True), "object"), "place_a2b_right": (lambda info, cl: a2b_task(info, cl, False), "object"),
         "open_microwave": (task_open_microwave, "left")}                # 第二项写 left / right 就是固定用那只手


# ───────────────────────────────────────────────────────────── 一局
def run_episode(tname: str, seed: int, info: dict, srv: RoboTwinServer, llm, args, out: Path) -> dict:
    builder, side_key = TASKS[tname]
    arm = side_key if side_key in ("left", "right") else ("right" if info["state"]["actors"][side_key][0] > 0 else "left")   # 和原版演示一样:物体在哪一侧就用哪只手
    cl = make_robotwin_loop(srv, arm, info, device=args.device, strict_terms=True)
    task = builder(info, cl)
    name = f"{tname}_seed{seed}"
    names = list(task["objects"])
    dims = {n: task["objects"][n]["dims"] for n in names}
    attached = {n for n in names if task["objects"][n].get("attached")}     # 连在别的东西上的可夹物(门把手):不查「松手前要落在支撑面上」,也不会掉下桌子
    half = {n: task["objects"][n].get("z_off", dims[n][2] / 2 if dims[n] else 0.0) for n in names}      # 物体坐标系的原点离它的底面多高
    tracked = task.get("tracked", {})                                       # 任务里要跟踪的标量(门的开角):名字 -> (函数(cl) -> 数值, 单位, 变化多少才记)
    key_of = {n: task["objects"][n]["key"] for n in names}
    p0 = cl.tcp()[0].copy()
    R0 = TOOL_DOWN.copy()
    cl.extra_frames.update({"start": (np.eye(3), p0), "start_tool": (R0, p0)})
    T_tab = cl.to_base([0.0, 0.0, info["table_z"], 1.0, 0.0, 0.0, 0.0])[1]
    TABLE = (np.eye(3), T_tab)
    cl.extra_frames["surface:table"] = TABLE
    z_table = cl.table_z
    lv0 = getattr(args, "level", 4) == 0                                   # 第零档:不给任何技能(对照),同 run_robotwin_tools.py
    system = SYSTEM_PROMPT + (TOOLS_DOC_0 if lv0 else TOOLS_DOC + TOOLS_DOC_3 + TOOLS_DOC_4 + "\n## 这个任务多出来的工具和事实\n" + task["tools_doc"])
    (out / f"system_prompt_{tname}.txt").write_text(system, encoding="utf-8")
    ang = lambda Ra, Rb: float(np.rad2deg(np.linalg.norm(rot_log(Ra.T @ Rb))))
    to_table = lambda x: np.asarray(x, float) - T_tab
    label_of = lambda nm: task["labels"].get(nm) or nm
    kerr = cl.kinematics_error()
    print(f"\n━━ {name}(原版场景,{args.model if llm else '手写对照'},用{'右' if arm == 'right' else '左'}臂;运动学镜像差 {kerr[0] * 1e3:.2f} mm):{task['text'][:110]}…", flush=True)

    mem = {"init": None, "events": [], "still": 0}

    def remember(text: str) -> None:
        mem["events"].append(f"t={cl.t:.1f}s {text}")

    def memory_message(frames: dict) -> str:
        Ls = ["", "## 工作记忆(程序根据实测位姿自动记的)", "开局时各物体的中心(surface:table 坐标,m):"
              + ";".join(f"object:{n} {np.round(to_table(p_), 3).tolist()}" for n, p_ in mem["init"].items())]
        moved = [f"object:{n} 离开局位置 {np.linalg.norm(frames[f'object:{n}'][1] - p_) * 100:.1f} cm" for n, p_ in mem["init"].items()
                 if np.linalg.norm(frames[f"object:{n}"][1] - p_) > 0.01]
        Ls.append("现在和开局相比:" + (";".join(moved) if moved else "所有物体都还在开局的位置"))
        ev = mem["events"]
        Ls.append("到现在发生过的事(按时间" + (f",只列最近 16 条,前面还有 {len(ev) - 16} 条" if len(ev) > 16 else "") + "):")
        Ls.extend(f"{i + 1}. {e}" for i, e in list(enumerate(ev))[-16:]) if ev else Ls.append("(还没有)")
        return "\n".join(Ls)

    def snapshot() -> dict:
        p, R = cl.tcp()
        v = cl.log["v"][-1] if len(cl.log["v"]) else np.zeros(6)
        return {"q": cl.d.qpos[:7].copy(), "dq": cl.d.qvel[:7].copy(), "p": p.copy(), "R": R.copy(), "v": np.asarray(v), "p0": p0, "R0": R0,
                "q_min": cl.lim.q_min, "q_max": cl.lim.q_max, "gripper": dict(cl.tcp_state()["gripper"])}

    def all_frames(s: dict) -> dict:
        obj = task["frames"](cl)
        tools = {} if lv0 else task["tool_frames"](cl, s, obj)
        cl.extra_frames.update({**obj, **tools})
        return {"base": (np.eye(3), np.zeros(3)), "start": (np.eye(3), p0), "start_tool": (R0, p0), "tool": (s["R"], s["p"]), "surface:table": TABLE, **obj, **tools}

    def held_object(s: dict, frames: dict):
        g = s["gripper"]
        if not (g["width"] > 0.004 and g["force"] > 5.0 and g["target_width"] < 0.01):
            return None
        d = {n: float(np.linalg.norm(frames[f"object:{n}"][1] - s["p"])) for n in names}
        n = min(d, key=d.get)
        return n if d[n] < 0.04 else None

    def gap_below(n: str, frames: dict):
        """夹着的物体底面离桌面多远(m);在桌面范围之外返回 None。原版场景里物体下面只有桌面(垫子只有 1 mm 厚)。"""
        pw = np.asarray(cl.world["actors"][key_of[n]][:3], dtype=float)
        if abs(pw[0]) > TABLE_HALF[0] or abs(pw[1]) > TABLE_HALF[1]:
            return None
        return float(frames[f"object:{n}"][1][2] - half[n] - z_table)

    def fallen(frames: dict) -> list:
        return [n for n in names if n not in attached and frames[f"object:{n}"][1][2] < z_table - 0.05]

    def contacts_now(held, source: dict, floor: float) -> dict:
        skip = key_of.get(held) if held else None
        found = {}
        for nm, f in source.items():
            if skip and (nm == skip or nm.startswith(skip + ":")):
                continue
            lb = label_of(nm)
            found[lb] = max(found.get(lb, 0.0), float(f))
        return {k_: v for k_, v in found.items() if v > floor}

    def extra_message(s: dict, frames: dict) -> str:
        Ls = ["", "## 现场的补充信息"]
        h = held_object(s, frames)
        g = s["gripper"]
        Ls.append("夹爪里:" + (f"夹着 object:{h}(TCP 离它的中心 {np.linalg.norm(frames[f'object:{h}'][1] - s['p']) * 1000:.0f} mm)" if h else
                              "合上了,但没有夹着任何物体" if g["target_width"] < 0.01 else "张开着,没有夹东西"))
        hit = {} if lv0 else contacts_now(h, cl.world["contacts"], 1.0)
        if not lv0:
            Ls.append("接触:" + ("、".join(f"夹爪 / 手臂压在 {k_} 上(约 {v:.0f} N)" for k_, v in sorted(hit.items(), key=lambda kv: -kv[1])) if hit else "夹爪和手臂没有碰着别的东西"))
        Ls.append(f"TCP 在 surface:table 坐标下 {np.round(to_table(s['p']), 4).tolist()}(z 是离桌面的高度)")
        Ls.append("各物体(surface:table 坐标下的中心,m;z 是中心离桌面的高度):")
        for n in names:
            R_o, p_o = frames[f"object:{n}"]
            rel = s["p"] - p_o
            size = f"长 {dims[n][0] * 100:.1f} × 宽 {dims[n][1] * 100:.1f} × 高 {dims[n][2] * 100:.1f} cm" if dims[n] else "能夹,连在别的东西上"
            Ls.append(f"- object:{n}:{np.round(to_table(p_o), 4).tolist()},{size};TCP 离它的中心 "
                      f"水平 {np.linalg.norm(rel[:2]) * 1000:.0f} mm、竖直 {rel[2] * 1000:+.0f} mm" + ("" if lv0 else f";现在的工具姿态和 grasp:{n} 相差 {ang(frames[f'grasp:{n}'][0], s['R']):.1f}°"))
        for k_ in frames:
            if k_.startswith("object:") and k_.split(":", 1)[1] not in names:
                rel = s["p"] - frames[k_][1]
                Ls.append(f"- {k_}(只是一个位置,不能夹):{np.round(to_table(frames[k_][1]), 4).tolist()};TCP 离它 水平 {np.linalg.norm(rel[:2]) * 1000:.0f} mm、竖直 {rel[2] * 1000:+.0f} mm")
        if not lv0:
            Ls.extend(task["facts"](cl, s, frames))
        return "\n".join(Ls)

    def check_spec(spec: dict, frames: dict):
        for t in spec.get("terms", []):
            if not isinstance(t, dict):
                continue
            tid = str(t.get("id", ""))
            if tid.startswith("_"):
                return f"项 {tid}:id 不能以下划线开头"
            if t.get("attr") == "ori" and t.get("mode") == "target" and not lv0:
                try:
                    tv = np.asarray(t.get("target"), dtype=float).reshape(-1)
                    zero = (tv.size == 3 and float(np.abs(tv).max()) < 1e-3) or (tv.size == 4 and abs(abs(tv[0]) - 1.0) < 1e-3 and float(np.abs(tv[1:]).max()) < 1e-3)
                except Exception:                                         # noqa: BLE001  写错了,留给规格编译器去报
                    zero = True
                if not zero:
                    return (f"项 {tid}:姿态目标不能写自己算的旋转(target 不是 [0, 0, 0])。姿态只能写成「和某个坐标系重合」:frame 写那个坐标系、target 写 [0, 0, 0]。"
                            f"现成的:" + "、".join(k_ for k_ in frames if k_.startswith(("grasp", "place"))) + ";保持这一刻的姿态用 tool;工具竖直朝下、不转用 start_tool")
        return None

    def guards(own: list, s: dict):
        out_, told = [], []
        attrs = {(t.get("level"), t.get("attr")) for t in own if isinstance(t, dict)}
        if not ({("tcp_motion", "pos"), ("tcp_motion", "pos_ball"), ("joint", "q")} & attrs):
            out_.append({"id": "_stay", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x", "y", "z"], "mode": "target", "target": [float(x) for x in s["p"]],
                         "sigma": 0.005, "weight": 2})
            told.append("你上一份规格里没有任何一项管位置;程序已经替你把 TCP 保持在原地(没有任何一项管的量会漂)。")
        if not ({("tcp_motion", "ori"), ("tcp_motion", "ori_cone"), ("joint", "q")} & attrs):
            out_.append({"id": "_keep_ori", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target", "target": quat_wxyz(s["R"]).tolist(),
                         "sigma": 0.03, "weight": 2})
            told.append("你上一份规格里没有任何一项管姿态;程序已经替你保持在当时的姿态。")
        return out_, told

    def settle(grip_cmd: bool) -> int:
        """一份规格一直沿用到机械臂停稳(最多 6 s);动了夹爪至少等 1 s。返回一共用了几个窗口。"""
        n_win = 1
        for i in range(11):
            v = cl.log["v"][-1]
            if np.linalg.norm(v[:3]) < 0.004 and np.linalg.norm(v[3:]) < 0.02 and not (grip_cmd and i < 2):
                break
            cl.step_window(None); n_win += 1
        return n_win

    records, notes, last, calls, done, aborted, misses, done_fails, first_done_ok, memo = [], [], None, 0, False, None, 0, 0, None, {}
    while not done and aborted is None:
        if calls >= args.max_calls:
            aborted = "调用次数用完"; break
        if cl.t >= args.max_sim:
            aborted = "仿真时间用完"; break
        s = snapshot()
        frames = all_frames(s)
        s["frames"] = frames
        if llm is None:                                                    # 手写对照:每个窗口问一次,不等停稳
            if task["oracle"] is None:
                aborted = "这个任务没有写手写对照"; break
            spec = task["oracle"](s, memo)
            w = cl.step_window(spec)
            calls += 1
            if not w["accepted"]:
                aborted = f"手写规格被拒:{w['reason']} {w['rejected_terms']}"
            done = bool(spec.get("done")) and w["accepted"]
            if os.environ.get("ROBOTWIN_DEBUG"):                              # 调试:每个窗口打印 TCP 相对第一个可夹物的偏移、夹爪开度、接触力
                off_ = s["p"] - frames[f"object:{names[0]}"][1]
                print(f"      dbg t={cl.t:5.1f} TCP-物体 {np.round(off_ * 1000, 1).tolist()} mm 开度 {s['gripper']['width'] * 100:.2f} cm F {np.round(cl.F_filt, 1).tolist()} "
                      f"姿态差 {ang(frames[f'grasp:{names[0]}'][0], s['R']):.1f}° {task['facts'](cl, s, frames)[0][:16]}", flush=True)
            if calls % 10 == 0 or done:
                hit = contacts_now(None, cl.world["contacts"], 1.0)
                print(f"   窗口 {calls:>3} t={cl.t:5.1f}s {spec.get('intent')}" + (f"  [接触:{ {k_: round(v) for k_, v in hit.items()} },保护触发 {len(cl.guard_trips)} 次]" if hit or cl.guard_trips else ""), flush=True)
            continue
        if last is not None:
            last["notes"], notes = notes, []
        if mem["init"] is None:
            mem["init"] = {n: frames[f"object:{n}"][1].copy() for n in names}
            mem["scalars"] = {k_: float(v[0](cl)) for k_, v in tracked.items()}
        def verdict_message() -> str:
            """只给 Qwen(llm.system_suffix 非空):原版 check_success 此刻的结果和没过的条目(原版评测是每步判定、一满足就结束)。"""
            if not getattr(llm, "system_suffix", ""):
                return ""
            ok_ = bool(task["success"](cl)) if task.get("success") else bool(cl.world["success"])
            bad = [c for c in task["detail"](cl.world) if not c["ok"]]
            return "\n## 任务判定(程序按此刻实测算的)\n" + ("全部满足:现在就写 \"done\": true,不要再碰任何物体。" if ok_ else
                                                   "还没满足:" + (";".join(f"{c['label']}(现在 {c['value']})" for c in bad) or "原版 check_success 不成立") + "。已经满足的不要再动。")

        msg = state_message(task["text"], calls, args.max_calls, cl.t, s, frames, last).replace(
            "\n写出下一个窗口的规格。", extra_message(s, frames) + ("" if lv0 else memory_message(frames)) + verdict_message() + "\n\n写出下一份规格。")
        reply = llm.ask(system, msg)
        calls += 1
        spec, err = (None, reply["error"]) if reply["error"] else parse_reply(reply["text"])
        rec = {"call": calls, "t": cl.t, "latency_s": reply["latency_s"], "prompt": msg, "reply": reply["text"], "error": err, "usage": reply.get("usage"), "spec": spec}
        records.append(rec)
        why = check_spec(spec, frames) if spec is not None else None
        if spec is None or why:
            misses += 1
            rec.update({"accepted": False, "reason": err or why})
            last = {"memo": (spec or {}).get("memo") or (last or {}).get("memo"), "spec": spec, "error": err, "record": {"accepted": False, "reason": why} if why else None, "feedback": None}
            print(f"   [{calls:>2}] t={cl.t:5.1f}s LLM {reply['latency_s']:4.1f}s 没有采用:{(err or why)[:90]}", flush=True)
            remember(f"你的规格没被采用({(spec or {}).get('intent') or '?'}):{(err or why)[:120]}")
            if misses >= 8:
                aborted = "连续 8 次没有给出可用的规格"
            cl.step_window(None)
            continue
        if spec.get("done"):                                               # 写了 done:按【现在】的状态问原版的 check_success
            ok_now = bool(task["success"](cl)) if task.get("success") else bool(cl.world["success"])   # 任务自带判定的(接力任务的前一段)用它自己的
            if first_done_ok is None:
                first_done_ok = ok_now
            if ok_now:
                done = True
                rec.update({"accepted": True, "kind": "done"})
                print(f"   [{calls:>2}] t={cl.t:5.1f}s LLM {reply['latency_s']:4.1f}s 写了 done,原版判定通过:结束", flush=True)
                break
            done_fails += 1
            bad = [c for c in task["detail"](cl.world) if not c["ok"]]
            why_not = ";".join(f"{c['label']}(现在 {c['value']})" for c in bad) or "原版的 check_success 现在不成立"
            notes.append("你写了 done,但按任务的判定还没完成:" + why_not + "。继续做。")
            remember("你写了 done,核对没通过:" + why_not)
            if done_fails >= 4:
                aborted = "四次写 done 但任务没完成"
        own = [t for t in spec["terms"] if isinstance(t, dict)]
        extra_terms, told = guards(own, s)
        h_before = held_object(s, frames)
        gcmd = spec.get("gripper")
        if isinstance(gcmd, dict) and "width" in gcmd:
            g_cls = lambda w_: "open" if w_ >= 0.04 else ("pre" if w_ >= 0.012 else "close")   # 张开 / 预收爪(收到 1.2–4 cm,不夹东西)/ 合上
            want_open = g_cls(float(gcmd["width"])) != "close"
            if g_cls(float(gcmd["width"])) == g_cls(s["gripper"]["target_width"]):
                gcmd = None
            elif lv0:                                                      # 第零档:夹爪指令照写的执行,不检查
                pass
            elif (want_open and h_before in names and h_before not in attached and (gap_below(h_before, frames) is None or gap_below(h_before, frames) > 0.015)
                  and not (task.get("release_ok") and task["release_ok"](cl, s, frames))):        # 任务另外允许的松手场合(杯把已经套在挂杆上)
                gap = gap_below(h_before, frames)
                why_open = (f"object:{h_before} 的正下方什么都没有(它在桌子外面)" if gap is None else
                            f"object:{h_before} 的底面离它正下方的支撑面还有 {gap * 100:.1f} cm(要在 1.5 cm 以内)")
                notes.append(f"张爪指令没有执行:{why_open}。现在它的中心在 surface:table 下 {np.round(to_table(frames[f'object:{h_before}'][1]), 3).tolist()}"
                             f"(z 是离桌面的高度)。检查你的位置目标用的是哪个坐标系;先把它降到支撑面上再松。这一份规格里的运动照常执行了。")
                remember(f"张爪没执行:{why_open}")
                gcmd = None
            elif not want_open:
                speed = float(np.linalg.norm(s["v"][:3]))
                n_ = min(names, key=lambda n: float(np.linalg.norm(frames[f"object:{n}"][1] - s["p"])))
                rel = s["p"] - frames[f"object:{n_}"][1]
                d_ang = min(ang(frames[k_][0], s["R"]) for k_ in (f"grasp:{n_}", f"grasp2:{n_}") if k_ in frames)
                if speed > 0.015 or np.linalg.norm(rel[:2]) > 0.010 or abs(rel[2]) > 0.008 or d_ang > 8.0:
                    notes.append(f"合爪指令没有执行:合爪的那一刻手臂要已经停稳,TCP 要已经在物体的中心上。现在手臂速度 {speed * 1000:.0f} mm/s,TCP 离最近的 object:{n_} 的中心 "
                                 f"水平 {np.linalg.norm(rel[:2]) * 1000:.0f} mm、竖直 {rel[2] * 1000:+.0f} mm(要在 10 mm、8 mm 以内),姿态和 grasp:{n_} 相差 {d_ang:.1f}°(要在 8° 以内)。"
                                 f"这一份规格里的运动照常执行了;到位停稳之后再单独发合爪。")
                    gcmd = None
                    remember(f"合爪没执行(TCP 离 object:{n_} 水平 {np.linalg.norm(rel[:2]) * 1000:.0f} mm、竖直 {rel[2] * 1000:+.0f} mm,姿态差 {d_ang:.0f}°,速度 {speed * 1000:.0f} mm/s)")
        else:
            gcmd = None
        # 夹着(或正要夹)连在别的东西上的物体(门把手)时,放宽接触保护;模型自己写了力项就不动
        if not lv0 and task.get("hold_guard") and (h_before in attached or (gcmd is not None and float(gcmd.get("width", 1.0)) < 0.04 and attached)) and not any(t.get("level") == "tcp_force" for t in own):
            extra_terms.append({"id": "_guard", "level": "tcp_force", "attr": "force_norm", "frame": "tool", "mode": "upper", "ub": float(task["hold_guard"]), "sigma": 1.0, "penalty": "hard"})
        pos_before = {n: frames[f"object:{n}"][1].copy() for n in names}
        cl.hits.clear()
        n_trips = len(cl.guard_trips)
        w = cl.step_window({"intent": spec.get("intent") or "", "terms": own + extra_terms, **({"gripper": gcmd} if gcmd is not None else {})})
        wrec = {"accepted": w["accepted"], "reason": w["reason"], "rejected_terms": [x for x in (w["rejected_terms"] or []) if not str(x[0]).startswith("_")], "warnings": w["warnings"]}
        rec.update(wrec)
        if not w["accepted"]:
            misses += 1
            last = {"memo": spec.get("memo"), "spec": spec, "error": None, "record": wrec, "feedback": None}
            print(f"   [{calls:>2}] t={cl.t:5.1f}s LLM {reply['latency_s']:4.1f}s 规格被拒:{w['reason']} {w['rejected_terms']}"[:200], flush=True)
            remember(f"你的规格被规划器拒了({spec.get('intent') or '?'}):{str(w['reason'])[:120]}")
            if misses >= 8:
                aborted = "连续 8 次没有给出可用的规格"
            continue
        misses = 0
        notes.extend(told)
        grip_cmd = gcmd is not None
        n_win = settle(grip_cmd)
        s2 = snapshot()
        f2 = all_frames(s2)
        h_after = held_object(s2, f2)
        held_keys = [key_of[h] for h in (h_before, h_after) if h]           # 夹着的 / 刚夹过的东西不算「碰到」(连杆名是「物体:连杆」的形式)
        bumped = contacts_now(None, {k_: v for k_, v in cl.hits.items() if not any(k_ == hk or k_.startswith(hk + ":") for hk in held_keys)}, 8.0)
        trips = cl.guard_trips[n_trips:]
        tb = lambda x: np.round(to_table(x), 3).tolist()
        if trips:
            who = "、".join(f"{k_}(最大约 {v:.0f} N)" for k_, v in sorted(bumped.items(), key=lambda kv: -kv[1])) or "(没认出是什么)"
            notes.append(f"接触保护触发了:这一份规格执行到一半,机械臂撞上了 {who},合力超过 {trips[0]['limit']:.0f} N,已原地停住。朝那个方向已经被挡住:"
                         f"继续往那边走不动,要先往回退开 1 cm 以上,再换一条不碰它的路。撞的时候 TCP 在 surface:table 下 {tb(s2['p'])} 附近。")
        elif bumped:
            notes.append("这一份规格执行期间机械臂碰到过:" + "、".join(f"{k_}(最大约 {v:.0f} N)" for k_, v in sorted(bumped.items(), key=lambda kv: -kv[1])) + "。")
        if grip_cmd and 0.01 <= s2["gripper"]["target_width"] < 0.04 and not h_before:
            notes.append(f"夹爪已收到 {s2['gripper']['target_width'] * 100:.1f} cm(预收爪,没有夹东西)。")
        elif grip_cmd:
            if s2["gripper"]["target_width"] < 0.01:
                notes.append(f"合爪完成:夹住了 object:{h_after}。" if h_after else "合爪完成:没有夹住任何物体(手指之间是空的,或者物体不在两指中间)。先张开夹爪。")
                remember(f"合爪:夹住了 object:{h_after}(当时它在 {tb(f2[f'object:{h_after}'][1])})" if h_after else "合爪:没有夹住任何东西")
            else:
                notes.append("夹爪已张开" + (f";object:{h_before} 已经松开。" if h_before else "。"))
                remember(f"张爪:松开了 object:{h_before},它停在 {tb(f2[f'object:{h_before}'][1])}" if h_before else "张爪(手里本来就没有东西)")
        elif h_before and not h_after:
            notes.append(f"注意:object:{h_before} 刚才还夹着,现在不在手里了(滑掉或者被碰掉了)。")
            remember(f"object:{h_before} 从手里掉了,现在在 {tb(f2[f'object:{h_before}'][1])}")
        elif h_before and h_after == h_before and np.linalg.norm(f2[f"object:{h_before}"][1] - pos_before[h_before]) > 0.01:
            remember(f"夹着 object:{h_before} 从 {tb(pos_before[h_before])} 移到了 {tb(f2[f'object:{h_before}'][1])}")
        gone = fallen(f2)
        for n in names:                                                     # 没夹着却动了:被碰到了
            dn = float(np.linalg.norm(f2[f"object:{n}"][1] - pos_before[n]))
            if n not in (h_before, h_after) and dn > 0.008 and n not in gone and n not in attached:
                remember(f"object:{n} 没被夹着却动了 {dn * 100:.1f} cm(被碰到了),现在在 {tb(f2[f'object:{n}'][1])}")
        for k_, (fn, unit, step_) in tracked.items():
            v_ = float(fn(cl))
            if abs(v_ - mem["scalars"][k_]) > step_:
                remember(f"{k_}:从 {mem['scalars'][k_]:.1f} 变成 {v_:.1f} {unit}")
                mem["scalars"][k_] = v_
        if trips:
            remember("接触保护触发:机械臂撞上了 " + ("、".join(f"{k_}(约 {v:.0f} N)" for k_, v in bumped.items()) or "某个东西") + f",停在 TCP {tb(s2['p'])}(当时的意图:{spec.get('intent') or '?'})")
        elif bumped:
            remember("执行期间碰到过 " + "、".join(f"{k_}(约 {v:.0f} N)" for k_, v in bumped.items()) + f"(意图:{spec.get('intent') or '?'})")
        hit_now = contacts_now(h_after, cl.world["contacts"], 1.0)
        moved_tcp = float(np.linalg.norm(s2["p"] - s["p"]))
        mem["still"] = mem["still"] + 1 if (moved_tcp < 0.005 and not grip_cmd) else 0
        if mem["still"] >= 2:
            remember(f"连续 {mem['still']} 份规格手臂基本没动(这一份 TCP 只动了 {moved_tcp * 1000:.0f} mm)" + (",压在 " + "、".join(hit_now) + " 上" if hit_now else ""))
        elif hit_now and moved_tcp < 0.02:
            remember("手臂停住时压在 " + "、".join(f"{k_}(约 {v:.0f} N)" for k_, v in hit_now.items()) + " 上")
        if gone:
            remember("掉下桌子了,已经够不到:" + "、".join(f"object:{n}" for n in gone))
            aborted = "物体掉下了桌子:" + "、".join(gone)
        feedback = [f for f in cl.term_report(cl.arrays(), len(cl.windows) - 1) if not f["id"].startswith("_")]
        last = {"memo": spec.get("memo"), "spec": spec, "error": None, "record": wrec, "feedback": feedback}
        rec.update({"windows": n_win, "held_after": h_after})
        print(f"   [{calls:>2}] t={cl.t:5.1f}s LLM {reply['latency_s']:4.1f}s 采用({len(own)} 项" + (f",夹爪 {gcmd}" if grip_cmd else ",夹爪指令没执行" if spec.get("gripper") is not None else "") + f",沿用 {n_win} 窗口"
              + (f",夹着 {h_after}" if h_after else "") + f"):{(spec.get('intent') or '')[:46]}", flush=True)

    for _ in range(2):
        cl.step_window(None)
    world = cl.world
    ok, ever = bool(world["success"]), bool(world["ever"])
    if task.get("success"):
        ok = ever = bool(task["success"](cl))
    checks = task["detail"](world)
    print(f"   ⇒ {'成功' if ok else '失败'}(原版 check_success:回合结束时 {ok},过程中曾经成立 {ever})" + (f"(中止:{aborted})" if aborted else "")
          + f";调用 {calls} 次,仿真 {cl.t:.0f} s,自报完成 {done},误报 done {done_fails} 次", flush=True)
    for c in checks:
        print(f"      {'✓' if c['ok'] else '✗'} {c['label']}:{c['value']}", flush=True)
    log = cl.arrays()
    lats = [r["latency_s"] for r in records if r.get("latency_s")]
    result = {"task": name, "robotwin_task": tname, "seed": seed, "arm": arm, "text": task["text"], "source": "llm_tools" if llm else "oracle", "model": args.model if llm else "",
              "thinking": bool(getattr(args, "thinking", False)), "success": ok, "success_ever": ever, "aborted": aborted, "claimed_done": done, "first_done_correct": first_done_ok,
              "done_fails": done_fails, "llm_calls": calls, "sim_time_s": cl.t, "windows": len(cl.windows), "checks": checks, "latency_s": lats,
              "specs_rejected": sum(1 for r in records if r.get("accepted") is False), "guard_trips": len(cl.guard_trips), "kinematics_error_mm": kerr[0] * 1e3,
              "expert_check": info.get("expert"), "task_attrs": {k_: v for k_, v in info["task_attrs"].items() if k_.endswith(("_id", "_name")) and k_ != "task_name"},
              "memory_events": mem["events"], "records": records}
    dump = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    (out / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=dump), encoding="utf-8")
    np.savez_compressed(out / f"{name}_log.npz", **{k_: log[k_][::5] for k_ in ("t", "q", "p", "p_ref", "v", "R", "qpos", "F", "grip")})
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default=",".join(TASKS), help="可选:" + "、".join(TASKS))
    ap.add_argument("--episodes", type=int, default=3, help="每个任务跑几局")
    ap.add_argument("--start-seed", type=int, default=100000, help="官方评测的种子从 100000 起,一局一个,无效的(物体不稳 / 开了 --expert-check 而脚本演示没成功)跳过")
    ap.add_argument("--expert-check", action="store_true", help="和官方评测一样:先让原版的脚本演示跑一遍,跑不通的种子不用(慢)")
    ap.add_argument("--source", choices=["llm", "oracle"], default="llm")
    ap.add_argument("--model", default=cost_llm_model(), help="代价生成模型；默认读取项目 COST_LLM_MODEL；gpt-* 使用官方 OpenAI")
    ap.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True, help="Qwen / DeepSeek 先推理再回答(默认开)")
    ap.add_argument("--level", type=int, default=4, choices=[0, 4], help="0 = 不给任何技能(对照);4 = 全套")
    ap.add_argument("--min-interval", type=float, default=2.0)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--max-calls", type=int, default=90, help="每局最多问多少次(手写对照时是窗口数的上限)")
    ap.add_argument("--max-sim", type=float, default=300.0, help="每局最多多少秒仿真时间")
    ap.add_argument("--device", default=None)   # None = cost_layers.default_device()
    ap.add_argument("--server-gpu", type=int, default=None, help="原版环境(SAPIEN / curobo)用哪张卡;默认和 --device 同一张")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    from cost_layers import default_device
    args.device = args.device or default_device()
    out = args.out or Path(__file__).parent / "results" / "robotwin_orig" / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.model if args.source == 'llm' else 'oracle'}"
    out.mkdir(parents=True, exist_ok=True)
    llm = None
    if args.source == "llm":
        llm = make_llm(args.model, thinking=args.thinking, timeout_s=args.timeout, min_interval=args.min_interval)
        if args.model.lower().startswith(('qwen', 'cosmos')) and not os.environ.get('QWEN_NO_RULES'):   # 仿真里给 Qwen 的硬规则(2026-10-08;设 QWEN_NO_RULES=1 关掉做对照)
            from cost_layers.prompt_qwen import QWEN_SIM_RULES
            llm.system_suffix = QWEN_SIM_RULES
    elif args.max_calls == 90:
        args.max_calls = 200
    gpu = args.server_gpu if args.server_gpu is not None else (int(args.device.split(":")[1]) if ":" in args.device else None)
    srv = RoboTwinServer(f"/dev/shm/robotwin_{os.getpid()}.sock", gpu=gpu, log=out / "server.log")   # Unix 套接字的路径上限约 108 个字符,不能放在结果目录里
    results, dump = [], (lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    try:
        for tname in [t.strip() for t in args.tasks.split(",") if t.strip()]:
            seed, n_done = args.start_seed, 0
            while n_done < args.episodes and seed < args.start_seed + 20 * args.episodes:
                info = srv.call(cmd="setup", task=tname, seed=seed, expert_check=args.expert_check)
                if not info["valid"]:
                    print(f"\n   种子 {seed} 不用:{info.get('why')}", flush=True)
                    seed += 1
                    continue
                t0 = time.time()
                r = run_episode(tname, seed, info, srv, llm, args, out)
                r["wall_s"] = time.time() - t0
                results.append(r)
                (out / "summary.json").write_text(json.dumps([{k: v for k, v in x.items() if k != "records"} for x in results], ensure_ascii=False, indent=1, default=dump), encoding="utf-8")
                seed, n_done = seed + 1, n_done + 1
    except QuotaExhausted as e:
        print(f"\n大模型的限额 / 余额用完,停止:{str(e)[:200]}", flush=True)
    finally:
        srv.close()
    print(f"\n=== 汇总(原版 RoboTwin 场景,{'模型 ' + args.model + (',开思考' if args.thinking else '') if llm else '手写对照'})===")
    for r in results:
        bad = ";".join(c["label"][:18] for c in r["checks"] if not c["ok"])
        print(f"  {r['task']:<30} {'成功' if r['success'] else '失败'}  过程中曾成立 {'是' if r['success_ever'] else '否'}  调用 {r['llm_calls']:>3}  仿真 {r['sim_time_s']:>4.0f} s  被拒 {r['specs_rejected']:>2}  "
              f"误报 done {r['done_fails']}  用时 {r['wall_s'] / 60:.1f} min" + (f"  中止:{r['aborted']}" if r["aborted"] else "") + (f"  未过:{bad}" if bad else ""))
    print(f"\n记录在 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
