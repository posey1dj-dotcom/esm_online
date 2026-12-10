#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""三个字、每个字四维意图各不相同(行笔速度 / 笔的姿态 / 笔压 / 手臂位形)—— 测「大模型写进代价规格的动作意图,控制系统能做出多少」。

    MUJOCO_GL=egl .venv/bin/python sim_write3.py --source oracle --out results/write3/oracle --video     # 手写规格:控制系统本身的上限
    MUJOCO_GL=egl .venv/bin/python sim_write3.py --model gemini-flash-lite-latest --out results/write3/gemini --video
    --text 山水木   --intents 文件.json(每个字的要求,格式见 DEFAULT_INTENTS)

任务(默认):写「山水木」——
    第 1 个字:慢速、笔压 2.0 N、笔比书写姿态更直立约 10°、手肘偏向机器人左侧;
    第 2 个字:快速、笔压 3.0 N、笔更平约 10°、手肘偏向机器人右侧;
    第 3 个字:慢速、笔压 2.5 N、笔尖的水平指向往字的右方偏约 15°、手肘居中。
四个意图在规格里的写法(大模型只写这些、数值由它定;控制系统负责做出来):
    速度    → 路径项 "speed_scale"(spec.py 2026-10-12 加的字段,整条路径的速度倍率)
    笔压    → 路径项 "press_n":程序按碰纸量到的串联刚度换算成这条路径的压深(第 1 层软轴,开环给力)
    笔姿态  → ori 项 frame "pose:write" + 旋转向量 target(ry 改倾角,rz 改倾斜方位)
    手臂位形 → joint 项(attr q,joints [1,3] 或全部 7 个):程序先在「笔尖在纸面中心、书写姿态」的零空间里用 IK 解出左 / 中 / 右三个位形给它选
每个字分两份规格:先「调整」(笔尖到这个字路径的起点,同时换姿态、换位形,停稳),再「写」(路径 + 姿态 + 位形)。
评价:每个字分别量「规格里要的」和「做出来的」:行笔速度(对路径时间表)、笔画中段笔压、笔杆方向、手肘位置 / 关节角;再给整体的字形 / 滑笔判定(sim_write.evaluate)。
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np

import sim_write as W
from cost_layers import strokes as S
from cost_layers.config import make_loop
from cost_layers.llm import cost_llm_model, QuotaExhausted, SYSTEM_PROMPT, make_llm, parse_reply, state_message
from cost_layers.robot import TABLE_Z, mj_tcp
from cost_layers.sim import quat_wxyz, rot_log
from sim_write import GRIP_KD, GRIP_KP, LEVER_DOC, PAPER, PAPER_C, PAPER_HALF, PEN, TOUCH_ADDENDUM, WINDOW, WRITE_ADDENDUM, axis_angle, ik_dls, pen_builder

DEFAULT_INTENTS = [
    {"speed": "很慢(约 3 mm/s)", "force_n": 1.5, "pen": "笔杆近乎竖直(离竖直约 10°),右手握笔(笔杆向字的右侧倾斜,字在笔的左边)", "arm": "手肘高高抬起(手臂从上方压下来写)", "hover_cm": 1.0, "joint_range": None},
    {"speed": "很快(约 30 mm/s)", "force_n": 4.0, "pen": "笔杆平躺(离竖直约 55°),左手握笔(笔杆向字的左侧倾斜,字在笔的右边)", "arm": "手肘压低甩到机器人右侧(基座 −y 一侧,手臂从侧面伸过来写)", "hover_cm": 3.0, "joint_range": None},
    {"speed": "中速(约 10 mm/s)", "force_n": 2.5, "pen": "中等倾角(离竖直约 33°),正前握笔(笔杆朝写字者倾斜)", "arm": "手肘甩到机器人左侧(基座 +y 一侧)", "hover_cm": 1.0,
     "joint_range": {"joint": 1, "lb_deg": 25.0, "ub_deg": 60.0, "text": "写这个字的全程基座关节 1 必须保持在 +25° 到 +60° 之间(硬约束,基座朝左转着写)"}},
]
SPEED_SCALE = {"很慢": 0.3, "慢": 0.5, "中": 1.0, "快": 2.0, "很快": 3.0}      # 手写规格(oracle)对「快 / 慢」的取值;大模型自己定
ARM_KEYS = ("左", "中", "右")
# 握笔姿态(2026-10-12 第二版):书写姿态 pose:write 绕竖直轴(纸面法向)转 ψ,改变笔杆的倾斜方位 —— 右手握笔 = 笔杆向字的右侧倾斜(抓点在笔尖右边,字在笔的左边),
# 左手握笔相反,正前 = 笔杆朝写字者(机器人)倾斜。ψ = ±90° 时抓点正好在笔尖的右 / 左边;三个方位各自有一套零空间位形候选。
# 2026-10-12 第三版:握笔姿态 = 倾角(竖直 10° / 中等 33° / 平躺 55°,绕两指连线)× 方位(正前 / 右手 / 左手,绕竖直 0 / +90 / −90°),共 9 个坐标系;
# 每个坐标系各有 左 / 右 / 高 / 中 四个位形候选 —— 用户要的是整体姿态和握笔姿态都【大幅度】按意图变。
PEN_TILTS = [("竖直", "up", 83.0, "离竖直约 10°"), ("中等", "mid", 60.0, "离竖直约 33°"), ("平躺", "flat", 38.0, "离竖直约 55°")]
PEN_HOLDS = [("正前", "front", 0.0), ("右手", "right", 90.0), ("左手", "left", -90.0)]
PEN_POSES = [(f"{tl}{hl}", f"pose:write_{tk}_{hk}", psi, tilt_cfg, tl, hl) for tl, tk, tilt_cfg, _ in PEN_TILTS for hl, hk, psi in PEN_HOLDS]


# ───────────────────────────────────────────────────────────── 手臂位形候选(零空间里的左 / 中 / 右)
def posture_candidates(m, site, lim, Rw, nib_tool, nib_target, q_seed, margin_min: float = 0.4, min_solutions: int = 3, wide_seeds: bool = False, accept=None, time_budget: float | None = None, enough: int | None = None) -> dict:
    """笔尖放在 nib_target、姿态 Rw 时,7 轴手臂还剩一个自由度(手肘绕肩-腕连线转)。从一堆种子解 IK,去掉翻腕 / 绕背的那一支(|q1| > 1.5)和余量小的,
    按手肘(fr3_link4)在基座 y 方向的位置取最左、最右、居中三个。返回 {"左": {"q", "elbow"}, "中": …, "右": …}。
    min_solutions(2026-10-12,真机用):解出来的位形少于 3 个但 ≥ 它时不报错,有几个登记几个(左 / 右 / 高 / 中 会有重复);仿真保持 3(不够就报错)。
    wide_seeds:种子撒得更开(关节 1、3、5 更大范围,关节 7 再加 ±π 两支)—— 抓取朝向翻了 180° 时(腕部相机在笔尾一侧)原来的种子常常一个都解不出。"""
    d = mujoco.MjData(m)
    b4 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "fr3_link4")
    sols = []
    import time as _time
    t_start_, stop_ = _time.perf_counter(), False                        # 2026-10-13:真机上一个解不出的姿态要白搜 8 + 89 s(撒宽的种子 2145 次逆解)。time_budget 秒到了、或者已有 enough 个解就停
    r1 = np.linspace(-2.0, 2.0, 13) if wide_seeds else np.linspace(-1.2, 1.2, 9)
    r3 = np.linspace(-2.5, 2.5, 11) if wide_seeds else np.linspace(-1.5, 1.5, 7)
    r5 = (-1.6, -0.8, 0.0, 0.8, 1.6) if wide_seeds else (-0.8, 0.0, 0.8)
    r7 = (-math.pi, 0.0, math.pi) if wide_seeds else (0.0,)
    for dq1 in r1:
        if stop_:
            break
        for dq3 in r3:
            if (time_budget is not None and _time.perf_counter() - t_start_ > time_budget) or (enough is not None and len(sols) >= enough):
                stop_ = True
                break
            for dq5 in r5:
                for dq7 in r7:
                    q0 = q_seed.copy(); q0[0] += dq1; q0[2] += dq3; q0[4] += dq5; q0[6] += dq7
                    q = ik_dls(m, site, lim, nib_target - Rw @ nib_tool, Rw, q0)
                    if q is None or abs(q[0]) > 1.5 or float(np.minimum(q - lim.q_min, lim.q_max - q).min()) < margin_min:
                        continue
                    if any(np.linalg.norm(q - s_[0]) < 0.1 for s_ in sols):
                        continue
                    if accept is not None and not accept(q):                # 2026-10-13:真机用来去掉手腕 / 夹爪本体贴桌面的解
                        continue
                    d.qpos[:7] = q; mujoco.mj_kinematics(m, d)
                    sols.append((q, d.xpos[b4].copy()))
    if len(sols) < max(1, min_solutions):
        raise RuntimeError(f"书写姿态下只解出 {len(sols)} 个位形,不够分左 / 中 / 右")
    sols.sort(key=lambda s_: s_[1][1])
    right, left = sols[0], sols[-1]
    high = max(sols, key=lambda s_: s_[1][2])
    mid_y = 0.5 * (right[1][1] + left[1][1])
    mid = min(sols, key=lambda s_: abs(s_[1][1] - mid_y))
    out = {"左": {"q": left[0], "elbow": left[1]}, "右": {"q": right[0], "elbow": right[1]}, "高": {"q": high[0], "elbow": high[1]}, "中": {"q": mid[0], "elbow": mid[1]}}
    # 2026-10-13(真机用户:「稍微立一点,别躺得太过」):「右立 / 左立」= 手肘在最右(最左)和居中的正中间的那个解。只有它和两头都不是同一个解时才登记
    for name_, end_ in (("右立", right), ("左立", left)):
        y_ = 0.5 * (end_[1][1] + mid_y)
        s_ = min(sols, key=lambda x_: abs(x_[1][1] - y_))
        if s_ is not end_ and s_ is not mid:
            out[name_] = {"q": s_[0], "elbow": s_[1]}
    return out


def rotvec_R(r) -> np.ndarray:
    r = np.asarray(r, float)
    a = float(np.linalg.norm(r))
    return np.eye(3) if a < 1e-12 else axis_angle(r / a, a)


def quat_R(q) -> np.ndarray:
    out = np.zeros(9)
    mujoco.mju_quat2Mat(out, np.asarray(q, float) / np.linalg.norm(q))
    return out.reshape(3, 3)


def pen_dir_desc(u_base: np.ndarray) -> str:
    """笔杆方向(基座系单位向量,抓点 → 笔尖)说成人话:离竖直多少度、笔尖的水平指向在纸面坐标下偏向哪边。"""
    tilt = math.degrees(math.acos(float(np.clip(-u_base[2], -1.0, 1.0))))
    h = PAPER[0].T @ (u_base * [1, 1, 0])
    az = math.degrees(math.atan2(h[1], h[0]))                          # 纸面坐标:x = 字的右方,y = 字的上方
    return f"笔杆离竖直 {tilt:.1f}°,笔尖的水平指向在纸面坐标下方位角 {az:+.0f}°(0° = 字的右方,90° = 字的上方)"


# ───────────────────────────────────────────────────────────── 给大模型的补充说明
MULTI_DOC = """
6. 写字。这次写三个字,路径有三条:write_1、write_2、write_3(frame surface:paper,各含那个字所有笔画的落笔和抬笔;第一个点在那个字第一笔的起点上方 1 cm)。
   每个字都有各自的【速度、笔压、笔的姿态、手臂位形】要求(见任务),这些全部写进规格、由规划器去做。每个字分两份规格:
   6a. 调整:pos 项(point = 笔尖,frame "surface:paper",target = 这条路径的第一个点再抬高 2 cm(z 加 0.02),sigma 0.004,weight 3,profile "ramp_from_current")
       + 这个字的姿态项 + 这个字的位形项(写法见下)。换握笔姿态要绕竖直轴转 90°–180°,所以要在纸面上方 3 cm 处转,贴着纸转笔尖会扫到纸。
       【换握笔姿态时 6a 分两份】:先发一份以位形项为主的(位形项 7 关节、sigma 0.1、weight 5;姿态项 sigma 0.3、weight 1;pos 项 sigma 0.02、weight 1;
       再加一条笔尖高度下界 {"id": "keep_up", "level": "tcp_motion", "attr": "pos", "frame": "surface:paper", "axes": ["z"], "mode": "lower", "lb": 0.006, "point": 笔尖, "sigma": 0.003, "penalty": "hard"}
       和一条关节限速 {"id": "slow_turn", "level": "joint", "attr": "dq", "joints": [1,2,3,4,5,6,7], "mode": "range", "lb": -0.6, "ub": 0.6, "sigma": 0.05, "penalty": "hard"}(转太快笔会在指间甩动)),
       等输入里的关节平均差 < 0.3 rad 后,再发收紧的那份(姿态 sigma 0.03、pos sigma 0.004、位形 sigma 0.2 weight 2)。
       原因:姿态项收紧着转,规划器走最短的转法,手腕会拧到另一支解上顶住限位,之后字写不出来;让位形项先把手腕带到候选那一支解上就没这个问题。
       等到:笔尖离目标点 < 5 mm、输入里报的姿态差 < 2°、位形项的关节平均差 < 0.25 rad、停稳,再写(候选位形是在纸面中心解的,笔尖在别处时关节会差零点一几弧度,这是正常的,不要为此反复重发)。
   6b. 写(只有姿态差 < 2° 时系统才接受路径;差得多的会被拒掉并要求先做 6a):路径项(point = 笔尖,frame "surface:paper","profile": "path","path": "write_N",sigma 0.0005,weight 5,外加 speed_scale 和 press_n)
       + 和 6a 完全一样的姿态项、位形项。不要加 force 项、force_norm 项和 speed 上界。一条路径走完才会再来问你;【已经走完】的路径【绝对不要再发】(重发 = 把那个字再写一遍;即使「路径跟随」报告说有一段没走到也不重发,那多半是位形转换造成的,直接写下一个字)。
   四个意图的写法:
   - 速度:路径项里 "speed_scale": 倍数(0.25–3)。1 = 配好的 10 mm/s 行笔速度;「慢」取 0.4–0.6,「快」取 1.8–2.5。
   - 笔压:路径项里 "press_n": 牛(0.5–5)。程序按碰纸量到的刚度把它换算成这条路径的压深,写的时候竖直方向已经放软;不要写 force 项。
   - 抬笔高度(位置控制):路径项里 "hover_m": 米(0.005–0.06)。这个字笔画之间抬笔抬多高;路径的第一个点也随之变(起点上方 hover_m)。
   - 关节范围(硬约束,任务要求时才写):和路径项一起写一条 {"id": "joint_limit", "level": "joint", "attr": "q", "joints": [关节号], "mode": "range", "lb": [下界 rad], "ub": [上界 rad], "sigma": 0.02, "penalty": "hard"}。
     hard 项要求当前值已经在界内,所以 6a 里先用位形项把那个关节调进范围(选一个该关节在范围内的候选位形),6b 再写 hard 项。
   - 笔的姿态(握笔方式)= 倾角 × 方位,共 9 个坐标系 pose:write_<倾角>_<方位>,ori 项 frame 写其中一个、target 写 [0,0,0](axes ["rx","ry","rz"]、mode "target"、sigma 0.02、weight 5;6a 里离得远时加 profile "ramp_from_current"、t_ramp 0.4、sigma 0.03):
       · 倾角:up = 笔杆近乎竖直(离竖直约 10°);mid = 中等(约 33°,普通书写姿态);flat = 平躺(约 55°)。
       · 方位:front = 正前握笔(笔杆朝写字者倾斜,笔尖在抓点前方);right = 右手握笔(笔杆向字的右侧倾斜,字在笔的左边);left = 左手握笔(字在笔的右边)。
       例:笔近乎竖直 + 右手握笔 → "pose:write_up_right";平躺 + 左手 → "pose:write_flat_left";中等 + 正前 → "pose:write_mid_front"。
       只有输入里「夹着的工具」一栏列出来的坐标系才可用(手臂够不着的组合不会列,例如竖直 + 正前)。
     不要再写 rx / ry / rz 的微调,直接选坐标系。
   - 手臂位形:joint 项 {"id": "posture", "level": "joint", "attr": "q", "joints": [1,2,3,4,5,6,7], "mode": "target", "target": 候选位形的 7 个关节角, "sigma": 0.2, "weight": 2(写的那份 1)}。
     【要写全部 7 个关节】:换握笔姿态时手腕可以从两边转过去,只给关节 1、3 的话规划器会把手腕拧到另一支解上顶住限位,之后字就写不出来。
     候选位形在输入里「手臂位形候选」一栏:每种握笔姿态各有 左 / 右 / 高 / 中 四个(都是笔尖在纸面中心上方时解出来的,给的是 7 个关节角和手肘在基座系的 y、z):
     「手肘高抬 / 手臂从上方压下来」选 高;「手肘甩到左 / 右侧、从侧面伸过来」选 左 / 右;「居中」选 中。
     【位形要和这个字选的握笔姿态配套】(握笔方位不同,零空间完全不同)。不要给关节项写 hard。
7. 三条路径都【已经走完】之后:TCP 竖直抬高 8 cm(当前 TCP 位置的 z 加 0.08,frame "base"),姿态保持最后一个字的握笔姿态(那个 frame,target [0,0,0]);到位停稳后 done。全程不要松开夹爪。
"""


def system_prompt(cfg: dict) -> str:
    head = WRITE_ADDENDUM.split("6. 写:")[0]
    touch = TOUCH_ADDENDUM.replace("路径 write 这时才可用", "路径 write_1、write_2、write_3 这时才可用").replace("第 6 步(路径会先把笔尖抬起来再走到第一笔)", "第 6 步(6a 调整,路径起点在纸面上方 1 cm)")
    s = SYSTEM_PROMPT + head + MULTI_DOC + (touch if cfg.get("touch") else "")
    if cfg.get("lever_ub"):
        s += "\n## 可选:抓点力臂上界(写在 6b 那一份里)\n" + LEVER_DOC % {"lever": cfg["lever_ub"], "mu": PEN["mu_paper"]}
    return s


def intents_text(text, intents: list) -> str:
    """text:字符串(逐字)或每个字的列表(西文单词可以整个算一个字,见 write_real_llm_full.text_units)。"""
    units = list(text)
    head = f"「{''.join(units)}」三个字" if len(units) == 3 and all(len(u) == 1 for u in units) else f"{len(units)} 个字(" + "、".join(f"「{u}」" for u in units) + ")"
    L = [f"用笔在纸上写{head},每个字的要求不同:"]
    for i, (ch, it) in enumerate(zip(units, intents), 1):
        L.append(f"  第 {i} 个字「{ch}」(路径 write_{i}):{it['speed']}写;笔压 {it['force_n']:g} N;笔的姿态:{it['pen']};手臂位形:{it['arm']};"
                 f"笔画之间抬笔高度 {it.get('hover_cm', 1.0):g} cm" + (f";{it['joint_range']['text']}" if it.get("joint_range") else "") + "。")
    return "\n".join(L)


# ───────────────────────────────────────────────────────────── 手写的规格生成器(对照:把同样的意图直接写成规格)
def oracle_intent(it: dict) -> dict:
    """意图(人话)→ 规格里的数值,手写版的映射:慢 0.5 / 快 2.0;右手 / 左手 / 正前握笔 → 对应的姿态坐标系;直立 ry −0.17、更平 ry +0.17;左 / 中 / 右位形。"""
    r = np.zeros(3)
    pen = it["pen"]
    tilt = "平躺" if ("平躺" in pen or "很平" in pen) else "竖直" if ("近乎竖直" in pen or "笔杆竖直" in pen) else "中等"      # 「离竖直约 33°」里也有「竖直」二字,先判平躺 / 近乎竖直
    hand = "右手" if "右手" in pen else "左手" if "左手" in pen else "正前"
    lab = tilt + hand
    frame = next(f for l_, f, *_ in PEN_POSES if l_ == lab)
    arm_txt = it["arm"]
    arm = "高" if ("高" in arm_txt or "上方" in arm_txt) else "中" if "居中" in arm_txt else "左" if "左" in arm_txt else "右" if "右" in arm_txt else "中"
    sp = it["speed"]
    scale = SPEED_SCALE["很慢"] if "很慢" in sp else SPEED_SCALE["很快"] if "很快" in sp else SPEED_SCALE["慢"] if "慢" in sp else SPEED_SCALE["快"] if "快" in sp else 1.0
    jr = it.get("joint_range")
    return {"speed_scale": scale, "press_n": float(it["force_n"]), "rotvec": r, "hand": lab, "frame": frame, "arm": f"{lab}/{arm}",
            "hover_m": float(it.get("hover_cm", 1.0)) / 100.0,
            "joint_range": None if not jr else {"joint": int(jr["joint"]), "lb": math.radians(jr["lb_deg"]), "ub": math.radians(jr["ub_deg"])}}


def make_oracle(cfg, intents, postures):
    enc = [oracle_intent(it) for it in intents]

    def oracle(s, memo):
        ph = memo.setdefault("phase", 0)
        Rg, Rw = s["R_grasp"], s["R_write"]
        ori = lambda R, **kw: {"id": "ori", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target",
                               "target": quat_wxyz(R).tolist(), "sigma": 0.03, "weight": 5, **kw}
        ori_w = lambda r, frame="pose:write", **kw: {"id": "ori", "level": "tcp_motion", "attr": "ori", "frame": frame, "axes": ["rx", "ry", "rz"], "mode": "target",
                                                     "target": [float(x) for x in r], "sigma": 0.02, "weight": 5, **kw}
        # 位形项写全部 7 个关节:换握笔姿态要绕竖直转 ±90°~180°,只给关节 1、3 时规划器会把手腕拧到另一支解上顶住限位(10-12 v6:q5 −2.7、q6 4.4 都离限位 0.1 rad)
        posture = lambda key, w=2.0, sig=0.2: {"id": "posture", "level": "joint", "attr": "q", "joints": [1, 2, 3, 4, 5, 6, 7], "mode": "target",
                                               "target": [float(x) for x in postures[key]["q"]], "sigma": sig, "weight": w}
        reach = lambda p, v, R, **kw: {"terms": [
            {"id": "reach", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x", "y", "z"], "mode": "target", "target": [float(x) for x in p],
             "sigma": 0.004, "weight": 3, "profile": "ramp_from_current", "t_ramp": 0.4},
            {"id": "speed_limit", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": v, "sigma": 0.01, "penalty": "hard"}, ori(R)],
            "done": False, **kw}
        near = lambda p, tol=0.004: np.linalg.norm(s["p"] - p) < tol and np.linalg.norm(s["v"][:3]) < 0.01
        if ph == 0:
            memo.setdefault("pen0", s["frames"]["object:pen"][1].copy())
            if near(memo["pen0"] + [0, 0, 0.10], 0.006) and np.linalg.norm(rot_log(Rg.T @ s["R"])) < 0.05:
                memo["phase"] = ph = 1
            else:
                return {**reach(memo["pen0"] + [0, 0, 0.10], 0.25, Rg, gripper={"width": 0.08}), "intent": "张爪,到笔上方"}
        if ph == 1:
            if near(memo["pen0"], 0.003):
                memo["phase"] = ph = 2
            else:
                return {**reach(memo["pen0"], 0.10, Rg), "intent": "下到抓取高度"}
        if ph == 2:
            if s["gripper"]["force"] > 0.6 * cfg["grip_force"] and s["gripper"]["target_width"] < 0.01:
                memo["phase"] = ph = 3
            else:
                return {**reach(memo["pen0"], 0.05, Rg, gripper={"width": 0.0, "force": cfg["grip_force"]}), "intent": "合爪"}
        if ph == 3:
            if near(memo["pen0"] + [0, 0, 0.10], 0.006):
                memo["phase"], memo["tilt_p"] = 4, s["p"].copy()
                ph = 4
            else:
                return {**reach(memo["pen0"] + [0, 0, 0.10], 0.15, Rg), "intent": "抬起"}
        if ph == 4:
            if np.rad2deg(np.linalg.norm(rot_log(Rw.T @ s["R"]))) < 2.0 and np.linalg.norm(s["v"][3:]) < 0.03:
                memo["phase"] = ph = 5
            else:
                t = reach(memo["tilt_p"], 0.10, Rw)
                t["terms"][2].update({"profile": "ramp_from_current", "t_ramp": 0.4})
                return {**t, "intent": "倾斜到书写姿态"}
        nib_now_pp = lambda: s["frames"]["surface:paper"][0].T @ (s["p"] + s["R"] @ s["nib_point"] - s["frames"]["surface:paper"][1])
        if ph == 5 and cfg.get("touch") and s["touch"] is None:           # 碰纸(和 sim_write 一样)
            tp = s["touch_point"]
            nib_t = lambda z: {"id": "reach", "level": "tcp_motion", "attr": "pos", "frame": "surface:paper", "axes": ["x", "y", "z"], "mode": "target",
                               "target": [float(tp[0]), float(tp[1]), z], "point": [float(x) for x in s["nib_point"]], "sigma": 0.004, "weight": 3,
                               "profile": "ramp_from_current", "t_ramp": 0.4}
            spd = lambda v: {"id": "speed_limit", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": v, "sigma": 0.01, "penalty": "hard"}
            if not memo.get("above_touch"):
                if np.linalg.norm(nib_now_pp() - [tp[0], tp[1], 0.012]) < 0.003 and np.linalg.norm(s["v"][:3]) < 0.01:
                    memo["above_touch"] = True
                else:
                    return {"intent": "笔尖到碰纸点上方", "done": False, "terms": [nib_t(0.012), spd(0.10), ori(Rw)]}
            probe = {"id": "probe", "level": "tcp_motion", "attr": "pos", "frame": "surface:paper", "axes": ["x", "y", "z"], "mode": "target", "profile": "path",
                     "waypoints": [[float(tp[0]), float(tp[1]), 0.012], [float(tp[0]), float(tp[1]), -0.010]], "speed": 0.003,
                     "point": [float(x) for x in s["nib_point"]], "sigma": 0.002, "weight": 5}
            return {"intent": "慢速下探碰纸", "done": False, "terms": [probe, ori(Rw),
                    {"id": "touch", "level": "tcp_force", "attr": "force_norm", "frame": "surface:paper", "mode": "upper", "ub": float(s["touch_ub"]), "sigma": 1.0, "penalty": "hard"}]}
        if ph == 5:
            for i, e in enumerate(enc):
                name = f"write_{i + 1}"
                if s["path_done"].get(name):
                    continue
                first = s["paths"][name]["waypoints"][0]
                above = first + [0.0, 0.0, 0.02]                            # 换握笔姿态在起点上方 3 cm 处转:1 cm 处转会把笔尖扫到纸上(10-12 v6:15 N、笔滑 5 mm)
                R_req = s["frames"][e["frame"]][0] @ rotvec_R(e["rotvec"])
                q_t = postures[e["arm"]]["q"]
                ori_err = np.rad2deg(np.linalg.norm(rot_log(R_req.T @ s["R"])))
                q_err = float(np.abs(s["q"] - q_t).mean())
                stopped = np.linalg.norm(s["v"][:3]) < 0.01 and np.linalg.norm(s["dq"]) < 0.08
                if not memo.get(f"adj_{name}"):
                    n_adj = memo[f"n_adj_{name}"] = memo.get(f"n_adj_{name}", 0) + 1
                    print(f"      [调整 {name}] 笔尖离起点上方 {np.linalg.norm(nib_now_pp() - above) * 1000:.1f} mm,姿态差 {ori_err:.1f}°,7 关节平均差 {q_err:.3f} rad"
                          f"(q {np.round(s['q'], 2).tolist()} → {np.round(q_t, 2).tolist()}),停稳 {stopped}", flush=True)
                    if (np.linalg.norm(nib_now_pp() - above) < 0.005 and ori_err < 2.0 and q_err < 0.25 and stopped) or n_adj >= 10:
                        memo[f"adj_{name}"] = True                        # 10 份还没到位就按现状写(大模型也会这么做);偏差留给评价去量
                    elif q_err > 0.3 and not memo.get(f"adjA_done_{name}") and n_adj <= 6:
                        # 第一阶段(换握笔姿态要绕竖直转 90°–180°):以 7 关节位形项为主、姿态 / 位置项放松,让手腕走候选位形那一支解;
                        # 姿态项收紧着转的话,规划器走最短的转法,手腕拧到另一支解顶在限位上(10-12 v6/v7:q6 4.42、q5 −2.4),之后怎么拉都拉不回来。
                        # 笔尖高度加一条 hard 下界,关节空间走过去的途中不许压到纸。
                        return {"intent": f"第 {i + 1} 个字:换握笔姿态(位形项主导)", "done": False, "terms": [
                            {"id": "reach", "level": "tcp_motion", "attr": "pos", "frame": "surface:paper", "axes": ["x", "y", "z"], "mode": "target",
                             "target": [float(x) for x in above], "point": [float(x) for x in s["nib_point"]], "sigma": 0.02, "weight": 1, "profile": "ramp_from_current", "t_ramp": 0.4},
                            {"id": "keep_up", "level": "tcp_motion", "attr": "pos", "frame": "surface:paper", "axes": ["z"], "mode": "lower", "lb": 0.006,
                             "point": [float(x) for x in s["nib_point"]], "sigma": 0.003, "penalty": "hard"},
                            ori_w(e["rotvec"], e["frame"], profile="ramp_from_current", t_ramp=0.4, sigma=0.3, weight=1), posture(e["arm"], 5.0, 0.15),
                            # 转手限速:v8 里 180° 的换手 2 s 转完,笔在指间被甩动 1–2 mm(空中、无接触),之后笔尖位置估计偏了,笔压整体偏高 1–1.5 N
                            {"id": "slow_turn", "level": "joint", "attr": "dq", "joints": [1, 2, 3, 4, 5, 6, 7], "mode": "range", "lb": -0.6, "ub": 0.6, "sigma": 0.05, "penalty": "hard"}]}
                    else:
                        memo[f"adjA_done_{name}"] = True
                        return {"intent": f"第 {i + 1} 个字:调整姿态 / 位形,笔尖到 {name} 起点", "done": False, "terms": [
                            {"id": "reach", "level": "tcp_motion", "attr": "pos", "frame": "surface:paper", "axes": ["x", "y", "z"], "mode": "target",
                             "target": [float(x) for x in above], "point": [float(x) for x in s["nib_point"]], "sigma": 0.004, "weight": 3, "profile": "ramp_from_current", "t_ramp": 0.4},
                            ori_w(e["rotvec"], e["frame"], profile="ramp_from_current", t_ramp=0.4, sigma=0.03), posture(e["arm"])]}
                terms_ = [{"id": "write", "level": "tcp_motion", "attr": "pos", "frame": "surface:paper", "axes": ["x", "y", "z"], "mode": "target", "profile": "path",
                           "path": name, "point": [float(x) for x in s["nib_point"]], "sigma": cfg["path_sigma"], "weight": cfg["path_weight"],
                           "speed_scale": e["speed_scale"], "press_n": e["press_n"], "hover_m": e["hover_m"]},
                          ori_w(e["rotvec"], e["frame"]), posture(e["arm"], 1.0)]
                if e.get("joint_range"):                                  # 关节范围(硬约束):例如写这个字时基座关节 1 不许超过 ±8°
                    jr = e["joint_range"]
                    terms_.append({"id": "joint_limit", "level": "joint", "attr": "q", "joints": [jr["joint"]], "mode": "range", "lb": [jr["lb"]], "ub": [jr["ub"]],
                                   "sigma": 0.02, "penalty": "hard"})
                if cfg.get("lever_ub"):
                    terms_.append({"id": "lever", "level": "tcp_force", "attr": "grasp_lever", "frame": "surface:paper", "mode": "upper", "ub": float(cfg["lever_ub"]),
                                   "point": [float(x) for x in s["nib_point"]], "mu": PEN["mu_paper"], "sigma": 0.005, "weight": 2})
                return {"intent": f"第 {i + 1} 个字:沿 {name} 写(speed×{e['speed_scale']:g},{e['press_n']:g} N,{e['hand']}握笔,位形 {e['arm']})", "done": False, "terms": terms_}
            memo["phase"], memo["end_p"] = 6, s["p"].copy()
        top = memo["end_p"] + [0, 0, 0.08]
        return {**reach(top, 0.15, Rw), "intent": "抬起离开", "done": bool(near(top, 0.006))}
    return oracle


# ───────────────────────────────────────────────────────────── 闭环
def run(cfg: dict, text: str, intents: list, source: str, llm, out: Path) -> dict:
    height, press0 = cfg["height"], cfg["press"]
    k_ser0 = 1.0 / (1.0 / cfg["k_nib"] + 1.0 / cfg["soft_k"]) if cfg.get("soft_k") else cfg["k_nib"]
    strokes2d, height, owners = S.layout([{"text": text}], height, width_max=2 * PAPER_HALF[1] - 0.03, height_max=2 * PAPER_HALF[0] - 0.03)
    groups, cur = [], None                                              # 连续同一个字的笔画归到一条路径
    for i, o in enumerate(owners):
        if cur is None or o != cur[0]:
            cur = (o, []); groups.append(cur)
        cur[1].append(i)
    if len(groups) != len(intents):
        raise ValueError(f"字数 {len(groups)} 和意图条数 {len(intents)} 不一致")
    names = [f"write_{i + 1}" for i in range(len(groups))]
    char_strokes = {n: [strokes2d[j] for j in g[1]] for n, g in zip(names, groups)}
    exe_kw = {**({"k_trans": float(cfg["k_trans"])} if cfg.get("k_trans") else {}), **({"d_scale": float(cfg["d_scale"])} if cfg.get("d_scale") else {})}
    cl = make_loop("tuned", frames={"surface:paper": PAPER}, strict_terms=True, scene={"cubes": {}, "customize": pen_builder(cfg["k_nib"], cfg["yaw"], cfg.get("mu_grip"))}, seed=cfg["seed"],
                   **({"executor_kwargs": exe_kw} if exe_kw else {}))
    m, d = cl.m, cl.d
    m.actuator_gainprm[cl._grip_id, 0], m.actuator_biasprm[cl._grip_id, 1:3] = GRIP_KP, [-GRIP_KP, -GRIP_KD]
    cl.exe.friction_ff, cl.exe.friction_eps = float(cfg.get("friction_ff", 0.0)), float(cfg.get("friction_eps", 0.02))
    if cfg.get("joint_friction_scale") is not None:                        # 2026-10-12 晚(见 sim_write.py):模型关节干摩擦倍率,真机内部有摩擦补偿
        m.dof_frictionloss[:7] *= float(cfg["joint_friction_scale"])
    probe = bool(cfg.get("probe"))                                          # 每笔落笔探到力再走(sim.ClosedLoop.press_on;见 sim_write.py 的说明)
    pb_ = dict(depth=float(cfg.get("probe_below", 0.003)), land_z=float(cfg.get("probe_slow_mm", 3.5)) / 1000.0, v_land=float(cfg.get("probe_v_land", 3.0)) / 1000.0,
               zon=(None if cfg.get("probe_zon_mm") is None else float(cfg["probe_zon_mm"]) / 1000.0),
               dwell=float(cfg.get("probe_settle", 1.0)), end_dwell=float(cfg.get("probe_end_dwell", 0.5)))   # 落笔后原地停 settle 秒(定压期间不横移,起笔不丢);笔尾停 end_dwell 秒再抬(参考落后时间表时尾巴不丢)   # 盯力起始高度(纸面上方);None = 慢落段顶 + 0.5 mm。仿真可取 hover − 1.5 mm:笔在指间转了、笔尖估计偏 1 cm 也探得到   # 关节摩擦前馈(见 sim.Executor):软轴写字时笔压随行笔方向变的主因
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    pen_b, nib_b, elbow_b = bid("pen"), bid("nib"), bid("fr3_link4")
    cl.watch_contacts([("nib_geom", "paper"), ("pen_nose", "paper"), ("pen_barrel", "paper"), ("nib_geom", "table"), ("pen_nose", "table")])
    p0, R0 = (a.copy() for a in cl.tcp())
    cl.extra_frames.update({"start": (np.eye(3), p0), "start_tool": (R0, p0)})

    def pen_frame():
        Rp = d.xmat[pen_b].reshape(3, 3)
        a = Rp[:, 0] * [1, 1, 0]; a /= np.linalg.norm(a)
        return np.stack([a, np.cross([0, 0, 1.0], a), [0, 0, 1.0]], 1), d.xpos[pen_b] + [0, 0, PEN["grasp_up"]]

    Rp0, grasp_p = pen_frame()
    grasp_p = grasp_p.copy()
    a0 = Rp0[:, 0]
    R_grasp = np.stack([a0, np.cross([0, 0, -1.0], a0), [0, 0, -1.0]], 1)
    R_write = axis_angle(R_grasp[:, 1], -math.radians(cfg["tilt"])) @ R_grasp
    u_tool = np.array([PEN["nib_x"], 0.0, -PEN["grasp_up"]])
    nib_tgt = np.array([PAPER_C[0], PAPER_C[1], PAPER[1][2] + 0.01])
    poses = {"pose:grasp": (R_grasp, grasp_p)}
    pen_pose_R = {}
    postures = {}                                                       # "握笔/肘" → {"q", "elbow", "frame"}
    for lab, fname, psi, tilt_cfg, _tl, _hl in PEN_POSES:
        R_psi = axis_angle([0.0, 0.0, 1.0], math.radians(psi)) @ axis_angle(R_grasp[:, 1], -math.radians(tilt_cfg)) @ R_grasp
        try:
            cands = posture_candidates(m, cl.kin.site, cl.lim, R_psi, u_tool, nib_tgt, d.qpos[:7].copy())
        except RuntimeError as e:                                       # 这个握笔姿态手臂够不着(例如笔近乎竖直 + 正前握笔):不登记,提示词里也不列
            print(f"   [位形候选] {lab}握笔({fname}):不可用({e})", flush=True)
            continue
        poses[fname], pen_pose_R[lab] = (R_psi, grasp_p + [0, 0, 0.10]), R_psi
        for k_, v_ in cands.items():
            postures[f"{lab}/{k_}"] = {**v_, "frame": fname}
        print(f"   [位形候选] {lab}握笔({fname},倾角 cfg {tilt_cfg:g},绕竖直 {psi:+.0f}°):" + ";".join(f"{k_}:q={np.round(v_['q'], 2).tolist()} 手肘 y={v_['elbow'][1]:+.2f} z={v_['elbow'][2]:.2f}" for k_, v_ in cands.items()), flush=True)
    cl.extra_frames.update(poses)

    hold = {"nib_point": None, "path_done": {}, "path_T": 0.0, "touch": None, "touch_ub": None, "touch_from": None, "pen_tool": None, "soft_on": False,
            "z0": 0.0, "k_use": k_ser0, "press": {n: press0 for n in names}, "scale": {n: 1.0 for n in names}, "hover": {n: cfg["hover"] for n in names}, "req": {}, "path_report": {}, "force_bias": 0.0}
    path_ref = {}

    def register_path(name: str, F: float, scale: float = 1.0, hover: float | None = None) -> None:
        """这个字的路径按目标笔压 F、行笔速度倍率 scale 重排:压深 = F / 当前的串联刚度(碰纸前用名义值,碰纸后用量到的);碰纸后高度加上量到的接触零点。
        speed_scale 只缩放行笔段(落笔 / 抬笔 / 笔画之间的速度不变):快写时落笔也跟着快会砸纸(10-12 第一轮:×2 时落笔 40 mm/s,峰值 8.6 N)。"""
        touched = hold["touch"] is not None
        # 在线修正(对应真机第 3 层的每笔慢回路):上一个字量到的笔压偏差(做出来的 − 要的)扣掉再换算压深;第一个字只能靠碰纸标定
        depth = float(np.clip(max(F - hold["force_bias"], 0.3) / hold["k_use"], 0.0003, 0.008))
        if probe:
            depth = pb_["depth"]                                            # 探到力:落笔段参考压到纸面以下 probe_below,高度由每一笔的接触力定
        hover = hold["hover"][name] if hover is None else hover
        if probe:
            hover = max(hover, 0.015)                                       # 探到力:抬笔判定在接触点上方 8 mm,悬空至少 15 mm 才稳当(10 mm 时接触点偏高 1 mm 就解不开锁存)
        wp_, spd_, spans_ = (S.pen_path(char_strokes[name], depth=depth - (0.0 if touched else cfg["z_err"]), hover=hover, v_draw=cfg["v_draw"] * scale,
                                        tip_radius=0.0 if touched else PEN["nib_r"], land_z=pb_["land_z"], v_land=pb_["v_land"], dwell=pb_["dwell"], end_dwell=pb_["end_dwell"]) if probe else
                             S.pen_path(char_strokes[name], depth=depth - (0.0 if touched else cfg["z_err"]), hover=hover, v_draw=cfg["v_draw"] * scale,
                                        tip_radius=0.0 if touched else PEN["nib_r"]))
        if touched:
            wp_[:, 2] += hold["z0"]
        cl.paths[name] = {"waypoints": wp_, "speed": spd_, "frame": "surface:paper", "accel": cfg["accel"]}
        path_ref[name] = {"wp": wp_, "spd": spd_, "spans": spans_, "depth": depth, "press": F, "scale": scale, "hover": hover}
        hold["press"][name], hold["scale"][name], hold["hover"][name] = F, scale, hover

    if not cfg.get("touch"):
        for n in names:
            register_path(n, press0)

    def soft_mode(on: bool) -> None:
        if not cfg.get("soft_k") or hold["soft_on"] == on:
            return
        hold["soft_on"] = on
        if on:
            cl.exe.soft = {"n": np.array([0.0, 0.0, 1.0]), "k": float(cfg["soft_k"])}
            cl.soft_axis_tool, cl.soft_axis = None, np.array([0.0, 0.0, 1.0])
            if hold["nib_point"] is not None and not probe:
                z_c = PAPER[1][2] + hold.get("z_contact_nib", PEN["nib_r"])
                share = cfg["k_nib"] / (cfg["k_nib"] + cfg["soft_k"])
                nib_ = hold["nib_point"].copy()
                cl.soft_expect = lambda p_, R_: np.array([0.0, 0.0, share * max(0.0, z_c - float((p_ + R_ @ nib_)[2]))])
        else:
            cl.exe.soft, cl.soft_axis_tool, cl.soft_axis, cl.soft_expect = None, None, None, None

    touch_point = np.array(char_strokes[names[0]][0][0], dtype=float)

    def finish_touch() -> None:
        trip = cl.guard_trips[-1]
        L = cl.arrays()
        sel = L["t"] >= hold["touch_from"]
        t, F = L["t"][sel], L["F"][sel]
        nz = ((L["p"][sel] + np.einsum("nij,j->ni", L["R"][sel], hold["nib_point"]) - PAPER[1]) @ PAPER[0])[:, 2]
        kt = min(int(np.searchsorted(t, trip["t"])), len(t) - 1)
        base = float(F[:max(10, kt // 5), 2].mean())
        press_f = -(F[:, 2] - base)
        i1 = kt
        while i1 > 0 and press_f[i1] > 0.08:
            i1 -= 1
        up = np.arange(i1, kt + 1)[press_f[i1:kt + 1] > 0.3 * press_f[kt]]
        k_meas = float(abs(np.polyfit(nz[up], press_f[up], 1)[0])) if (len(up) >= 5 and np.ptp(nz[up]) > 1e-4) else float("nan")
        z0 = float(nz[up[0]]) + (float(press_f[up[0]]) / k_meas if np.isfinite(k_meas) and k_meas > 50 else 0.0) if len(up) else float(nz[i1])
        k_nib_use = k_meas if np.isfinite(k_meas) and k_meas > 50 else cfg["k_nib"]
        hold["k_use"] = 1.0 / (1.0 / cfg["soft_k"] + 1.0 / k_nib_use) if cfg.get("soft_k") else k_nib_use
        if probe and abs(z0) > 0.004:
            print(f"   [碰纸] 量到的着纸高度 {z0 * 1000:+.1f} mm 离名义纸面超过 4 mm(多半是笔杆 / 笔头误触发),探到力模式下不采用,路径按名义纸面摆(每笔靠接触力找高度)", flush=True)
            z0 = 0.0
        hold["z0"], hold["z_contact_nib"] = z0, float(z0)
        hold["touch"] = {"t": float(trip["t"]), "z0_mm": z0 * 1000, "k_n_per_mm": k_meas / 1000 if np.isfinite(k_meas) else None, "k_use_n_per_mm": hold["k_use"] / 1000,
                         "force_at_stop": float(trip["force"]), "limit": float(trip["limit"])}
        for n in names:
            register_path(n, hold["press"][n], hold["scale"][n])
        print(f"   [碰纸] 接触力 {trip['force']:.2f} N 超过 {trip['limit']:.2f} N 停住;被控点碰纸时 z = {z0 * 1000:+.2f} mm,笔尖刚度 {k_meas / 1000:.2f} N/mm,"
              f"写字时串联刚度 {hold['k_use'] / 1000:.2f} N/mm(1 N ≈ {1000 / hold['k_use']:.2f} mm);三条路径已登记", flush=True)

    def apply_path_fields(spec) -> None:
        """规格里路径项带的 press_n / speed_scale → 这条路径按它们重排(编译前)。speed_scale 从项里拿掉(只缩放行笔段,不让 spec.py 再整条缩放);
        press_n 留着不碍事(编译器不认识的字段忽略)。"""
        for t_ in (spec or {}).get("terms", []) or []:
            if not (isinstance(t_, dict) and str(t_.get("path", "")) in names):
                continue
            name = str(t_["path"])
            F, sc, hv = hold["press"][name], hold["scale"][name], hold["hover"][name]
            try:
                if t_.get("press_n") is not None:
                    F = float(np.clip(float(t_["press_n"]), 0.3, 6.0))
                if t_.get("speed_scale") is not None:
                    sc = float(np.clip(float(t_.pop("speed_scale")), 0.1, 4.0))
                    t_["_speed_scale"] = sc
                if t_.get("hover_m") is not None:
                    hv = float(np.clip(float(t_["hover_m"]), 0.005, 0.06))
            except (TypeError, ValueError):
                continue
            if abs(F - hold["press"][name]) > 1e-9 or abs(sc - hold["scale"][name]) > 1e-9 or abs(hv - hold["hover"][name]) > 1e-9 or name not in path_ref:
                register_path(name, F, sc, hv)

    def capture_request(spec, name: str, frames, t_spec: float, path_T: float) -> None:
        """记下这份「写」规格里要的四个量(之后和做出来的比)。"""
        req = {"t0": t_spec, "T": path_T, "speed_scale": 1.0, "press_n": hold["press"][name], "hover_m": hold["hover"][name], "R_req": None, "ori_frame": None, "rotvec": None,
               "posture": {}, "joint_range": None}
        for t_ in spec.get("terms", []):
            if not isinstance(t_, dict):
                continue
            if t_.get("path") == name and t_.get("attr") == "pos":
                req["speed_scale"] = float(t_.get("_speed_scale", hold["scale"][name]))
            if t_.get("attr") == "ori" and t_.get("mode") == "target" and t_.get("target") is not None and t_.get("frame") in frames:
                tg = np.asarray(t_["target"], float)
                Rf = np.asarray(frames[t_["frame"]][0], float)
                req["R_req"] = Rf @ (quat_R(tg) if tg.size == 4 else rotvec_R(tg))
                req["ori_frame"], req["rotvec"] = t_["frame"], (tg.tolist() if tg.size == 3 else None)
            if t_.get("level") == "joint" and t_.get("attr") == "q" and t_.get("mode") == "target" and t_.get("target") is not None:
                js = t_["joints"] if isinstance(t_.get("joints"), list) else [t_.get("joints")]
                tg = np.atleast_1d(np.asarray(t_["target"], float))
                for j, v in zip(js, tg if tg.size == len(js) else np.full(len(js), tg[0])):
                    req["posture"][int(j)] = float(v)
            if t_.get("level") == "joint" and t_.get("attr") == "q" and t_.get("mode") in ("range", "upper", "lower"):
                js = t_["joints"] if isinstance(t_.get("joints"), list) else [t_.get("joints")]
                lb = np.atleast_1d(np.asarray(t_.get("lb", -np.inf), float)); ub = np.atleast_1d(np.asarray(t_.get("ub", np.inf), float))
                req["joint_range"] = {"joint": int(js[0]), "lb": float(lb[0]), "ub": float(ub[0]), "hard": t_.get("penalty") == "hard"}
        term = next((t_ for t_ in cl.cost_new.terms if t_.extra.get("path_x") is not None), None)
        if term is not None:                                           # 时间表里落笔段的平均速度(拐角减速、加减速都算进去),做出来的速度和它比
            px, pt = np.asarray(term.extra["path_x"], float), np.asarray(term.extra["path_t"], float)
            if hold.get("probe"):
                # 探压模式下真实接触从参考过纸面(z=0)起、到参考抬过 lift_mm 止(抬到 lift_mm 之前压力环一直把笔尖按在纸上),
                # 和做出来的速度一样:按接触段算、每段去掉首尾 0.3 s,再算接触中段的平均行笔速度(否则时间表只算到底的那一截,比做出来的虚高)
                req["sched_speed"] = sched_speed_probe(px, pt, lift_mm=0.008)
            else:
                low = px[:, 2] < px[:, 2].min() + 0.001
                v = np.linalg.norm(np.diff(px, axis=0), axis=1) / np.maximum(np.diff(pt), 1e-6)
                req["sched_speed"] = float(v[low[1:] & low[:-1]].mean()) if (low[1:] & low[:-1]).any() else float("nan")
        hold["req"][name] = req

    def path_report(t_install: float, frames_now: dict) -> dict | None:
        term = next((t_ for t_ in cl.cost_new.terms if "path_t" in t_.extra), None)
        if term is None or np.asarray(term.extra["path_x"]).shape[1] != 3 or term.frame not in frames_now:
            return None
        pt, px = np.asarray(term.extra["path_t"], float), np.asarray(term.extra["path_x"], float)
        Rf, pf = (np.asarray(a, float) for a in frames_now[term.frame])
        point = np.asarray(term.extra.get("point", np.zeros(3)), float)
        L = cl.arrays()
        sel = (L["t"] >= t_install) & (L["t"] <= t_install + pt[-1])
        if sel.sum() < 10:
            return None
        actual = ((L["p"][sel] + np.einsum("nij,j->ni", L["R"][sel], point) - pf) @ Rf)[::10]
        dense = np.concatenate([px[i] + (px[i + 1] - px[i]) * np.linspace(0, 1, max(2, int(np.linalg.norm(px[i + 1] - px[i]) / 0.001) + 1))[:, None]
                                for i in range(1, len(px) - 1)]) if len(px) > 2 else px[1:]
        dmin = np.concatenate([np.linalg.norm(dense[i:i + 500, None] - actual[None], axis=-1).min(1) for i in range(0, len(dense), 500)])
        missed = dmin > 0.004
        return {"missed_frac": float(missed.mean()), "worst_mm": float(dmin.max() * 1000), "T": float(pt[-1])}

    def state():
        p, R = cl.tcp()
        v = cl.log["v"][-1] if cl.log["v"] else np.zeros(6)
        ts = cl.tcp_state()
        return {"q": d.qpos[:7].copy(), "dq": d.qvel[:7].copy(), "p": p.copy(), "R": R.copy(), "v": np.asarray(v), "p0": p0, "R0": R0,
                "q_min": cl.lim.q_min, "q_max": cl.lim.q_max, "gripper": ts["gripper"], "force": ts["force"], "R_grasp": R_grasp, "R_write": R_write,
                "nib_point": hold["nib_point"], "path_done": hold["path_done"], "touch": hold["touch"], "touch_point": touch_point, "touch_ub": hold["touch_ub"],
                "paths": cl.paths}

    def extra_message(s) -> str:
        gp_now = grasp_p if s["nib_point"] is not None else pen_frame()[1].copy()      # 还没夹住时抓取点跟着笔走(第一次没夹住、笔被碰偏的情况)
        L = ["", "## 写字任务的补充信息",
             f"书写姿态 pose:write = 抓笔姿态 pose:grasp 绕两指连线倾斜 {cfg['tilt']:g}°。现在的姿态和书写姿态相差 {np.rad2deg(np.linalg.norm(rot_log(R_write.T @ s['R']))):.1f}°,和抓笔姿态相差 {np.rad2deg(np.linalg.norm(rot_log(R_grasp.T @ s['R']))):.1f}°",
             f"抓取点(基座系,m):{np.round(gp_now, 4).tolist()};抓取点上方:{np.round(gp_now + [0, 0, 0.10], 4).tolist()};TCP 现在离抓取点 {np.linalg.norm(s['p'] - gp_now) * 1000:.1f} mm,离抓取点上方 {np.linalg.norm(s['p'] - gp_now - [0, 0, 0.10]) * 1000:.1f} mm"
             + ("" if np.linalg.norm(gp_now - grasp_p) < 0.003 else f"(笔被碰动过,抓取点已按笔现在的位置更新;原来是 {np.round(grasp_p, 4).tolist()})"),
             f"夹持力用 {cfg['grip_force']:g} N。"]
        if s["nib_point"] is not None:
            nib = s["p"] + s["R"] @ s["nib_point"]
            u = s["R"] @ (hold["pen_tool"][1] if hold["pen_tool"] is not None else s["nib_point"] / np.linalg.norm(s["nib_point"]))
            L.append(f"夹着的工具:笔。笔尖的 point(工具坐标,m)= {np.round(s['nib_point'], 4).tolist()};按它算,笔尖现在在 surface:paper 下的位置 {np.round((nib - PAPER[1]) @ PAPER[0], 4).tolist()}")
            L.append(f"笔现在的方向:{pen_dir_desc(u)}")
            for lab, fname, *_ in PEN_POSES:
                if lab not in pen_pose_R:                                   # 手臂够不着的组合没登记,不列
                    continue
                L.append(f"  · {lab}握笔({fname}):{pen_dir_desc(pen_pose_R[lab] @ u_tool / np.linalg.norm(u_tool))};现在的姿态和它相差 {np.rad2deg(np.linalg.norm(rot_log(pen_pose_R[lab].T @ s['R']))):.1f}°")
            if hold["req"]:
                last_req = hold["req"][max(hold["req"], key=lambda n_: hold['req'][n_]['t0'])]
                if last_req["R_req"] is not None:
                    L.append(f"现在的姿态和你上一份「写」规格里要的姿态相差 {np.rad2deg(np.linalg.norm(rot_log(last_req['R_req'].T @ s['R']))):.1f}°")
        else:
            L.append("夹着的工具:无(还没夹住笔)")
        ey = d.xpos[elbow_b][1]
        L.append(f"手臂现在的位形:q1 = {s['q'][0]:+.3f},q3 = {s['q'][2]:+.3f} rad;手肘(第 4 连杆)在基座系 y = {ey:+.3f} m")
        margin = np.minimum(s["q"] - s["q_min"], s["q_max"] - s["q"])
        near = [int(j) + 1 for j in np.nonzero(margin < 0.2)[0]]
        if near:                                                       # 手腕拧到另一支解顶住限位时提醒:这时只有位形项主导的那份规格能把它拉回来
            L.append(f"【注意】关节 {near} 已经顶在限位附近(余量 < 0.2 rad),说明手腕走到了另一支解上;姿态项收紧着调是调不过来的,"
                     f"先发「位形项主导」的那份(位形项 7 关节 sigma 0.1 weight 5、姿态项 sigma 0.3 weight 1、pos 项 sigma 0.02 weight 1、不加任何 hard 关节范围),等关节平均差 < 0.3 rad 再收紧。")
        L.append("## 手臂位形候选(笔尖在纸面中心上方时解出的;q1–q7,rad;按握笔姿态分组,要配套用;左 / 右 = 手肘在基座 y 的两端,高 = 手肘最高,中 = 居中)")
        for k_, v_ in postures.items():
            L.append(f"- {k_}({v_['frame']}):q = {np.round(v_['q'], 2).tolist()},手肘 y = {v_['elbow'][1]:+.2f} z = {v_['elbow'][2]:.2f} m")
        if cfg.get("touch"):
            L.append(f"碰纸点(surface:paper 下的 x, y,m):{np.round(touch_point, 4).tolist()};碰纸阈值(force_norm 的 ub,N):{hold['touch_ub'] if hold['touch_ub'] is not None else '夹住笔之后给出'}")
            L.append("碰纸标定:" + (f"【已完成】量到纸面比名义高度{'高' if hold['touch']['z0_mm'] >= 0 else '低'} {abs(hold['touch']['z0_mm']):.1f} mm,三条路径已按它登记,可以写了(不要再碰纸)"
                                    if hold["touch"] else "【还没做】(先做 5a、5b)"))
        L.append("## 可用路径")
        if cfg.get("touch") and hold["touch"] is None:
            L.append("- write_1、write_2、write_3:碰纸标定完成之后才可用")
            return "\n".join(L)
        for n, ch in zip(names, [g[0] for g in groups]):
            pr_ = path_ref[n]
            st = "【已经走完】" if hold["path_done"].get(n) else "【还没走】"
            rep = hold["path_report"].get(n)
            follow = "" if rep is None else (" 路径跟随:整条都走到了" if rep["missed_frac"] < 0.02 else " 路径跟随:%.0f%% 没走到(最远差 %.0f mm)" % (rep["missed_frac"] * 100, rep["worst_mm"]))
            L.append(f"- {n}(frame surface:paper,写「{ch}」):{len(pr_['spans'])} 笔,{len(pr_['wp'])} 个点;第一个点 {np.round(pr_['wp'][0], 4).tolist()},最后一个点 {np.round(pr_['wp'][-1], 4).tolist()};"
                     f"当前按笔压 {pr_['press']:g} N 登记(压深 {pr_['depth'] * 1000:.2f} mm,写 press_n 会改)。{st}" + follow)
        return "\n".join(L)

    oracle = make_oracle(cfg, intents, postures)
    system = system_prompt(cfg)
    task_text = (intents_text(text, intents) + "\n(桌上平放着一支笔 object:pen,纸是 surface:paper。先抓笔、抬起、倾斜到书写姿态,"
                 + ("先碰纸找到纸面(见「这次要先碰纸」)," if cfg.get("touch") else "") + "再逐个字:先调整姿态 / 位形到那个字路径的起点,再沿路径写;三个字都写完后抬起停稳。各步的做法见系统说明。)")
    records, memo, last, k, done, t_grasp, t_write = [], {}, None, 0, False, None, None
    print(f"\n━━ 三字四意图({source}):{text}  字高 {height * 100:.1f} cm,{len(strokes2d)} 笔\n{intents_text(text, intents)}")
    while k < cfg["max_calls"] and not done:
        g_now = cl.tcp_state()["gripper"]
        held_now = g_now["force"] > 0.6 * cfg["grip_force"]
        if hold["nib_point"] is None and held_now:
            Rp, pp = pen_frame()
            p, R = cl.tcp()
            nib_seen = pp - [0, 0, PEN["grasp_up"]] + Rp[:, 0] * (PEN["nib_x"] + cfg["nib_err"])
            hold["nib_point"], t_grasp = R.T @ (nib_seen - p), cl.t
            cl.grasp_point = hold["nib_point"]
            hold["pen_tool"] = (R.T @ (pp - [0, 0, PEN["grasp_up"]] - p), R.T @ Rp[:, 0])
        if cfg.get("touch") and hold["touch_ub"] is None and hold["nib_point"] is not None and cl.t - t_grasp > 1.0:
            hold["touch_ub"] = round(float(np.linalg.norm(cl.F_filt)) + cfg["touch_margin"], 2)
        s = state()
        frames = {"base": (np.eye(3), np.zeros(3)), "start": (np.eye(3), p0), "start_tool": (R0, p0), "tool": (s["R"], s["p"]),
                  "surface:paper": PAPER, "object:pen": pen_frame(), **poses}
        cl.extra_frames["object:pen"] = frames["object:pen"]
        s["frames"] = frames
        rec = {"k": k, "t": cl.t}
        if source == "oracle":
            spec, err, lat = oracle(s, memo), None, 0.0
        else:
            msg = state_message(task_text, k, cfg["max_calls"], cl.t, s, frames, last).replace("\n写出下一个窗口的规格。", extra_message(s) + "\n\n写出下一份规格。")
            reply = llm.ask(system, msg)
            lat = reply["latency_s"]
            spec, err = (None, reply["error"]) if reply["error"] else parse_reply(reply["text"])
            rec.update({"prompt": msg, "reply": reply["text"], "usage": reply["usage"]})
        if spec:
            resent = next((t_["path"] for t_ in spec.get("terms", []) if isinstance(t_, dict) and t_.get("path") in names and hold["path_done"].get(t_["path"])), None)
            if resent:                                                # 走完的路径不许重发(重走 = 把那个字再写一遍):不用这份,原地保持,把原因回给大模型
                spec, err = None, f"路径 {resent} 已经【走完】,不能重发;写下一个字(6a 调整)或抬起 done"
        if spec:
            # 发路径时姿态差太多(没做 6a 就换握笔姿态直接写):规划器会一边绕竖直转手一边落笔,笔尖 / 笔杆扫到纸(10-12 gemini_v4:两条路径都在 2 个窗口内触发接触保护)。拒掉,让它先调整。
            pth = next((t_ for t_ in spec.get("terms", []) if isinstance(t_, dict) and t_.get("path") in names), None)
            ori_t = next((t_ for t_ in spec.get("terms", []) if isinstance(t_, dict) and t_.get("attr") == "ori" and t_.get("target") is not None and t_.get("frame") in frames), None)
            if pth is not None and ori_t is not None:
                tg = np.asarray(ori_t["target"], float)
                R_want = np.asarray(frames[ori_t["frame"]][0], float) @ (quat_R(tg) if tg.size == 4 else rotvec_R(tg))
                dev = float(np.rad2deg(np.linalg.norm(rot_log(R_want.T @ s["R"]))))
                if dev > 15.0:
                    spec, err = None, f"现在的姿态和这份规格要的姿态相差 {dev:.0f}°,不能直接发路径(转手时笔会扫到纸);先做 6a(换握笔姿态分两份,在起点上方 3 cm 处转),姿态差 < 2° 再发路径 {pth['path']}"
            # 位形同理(gemini13:换字时只发了一份 3 s 的 6a 就写,位形差 0.47 rad;写字那份位形项是弱偏好,行笔中不会再把位形拉过去)
            q_t_ = next((t_ for t_ in (spec or {}).get("terms", []) if isinstance(t_, dict) and t_.get("level") == "joint" and t_.get("attr") == "q" and str(t_.get("mode", "")).startswith("target")
                         and t_.get("target") is not None and np.atleast_1d(np.asarray(t_["target"], float)).size == 7), None)
            if spec and pth is not None and q_t_ is not None:
                q_dev = float(np.abs(s["q"] - np.asarray(q_t_["target"], float)).mean())
                if q_dev > 0.3:
                    spec, err = None, f"现在的位形和这份规格里位形项要的 7 个关节平均差 {q_dev:.2f} rad(> 0.3),不能直接发路径(写字那份位形项是弱偏好,行笔中到不了);先做 6a(位形项主导那份,等输入里关节平均差 < 0.3 rad 再收紧),再发路径 {pth['path']}"
        if spec and spec.get("done") and hold["touch"] is not None and not all(hold["path_done"].get(n_) for n_ in names):
            left = [n_ for n_ in names if not hold["path_done"].get(n_)]        # 还有字没写就说 done:不收(gemini_zbh2 两次被拒后直接宣布写完)
            spec, err = None, f"路径 {left} 还【没走完】,任务没有完成,不能 done;先做 6a 调整再写它"
        if spec:
            apply_path_fields(spec)
            if probe and isinstance(spec.get("terms"), list):           # 路径项 sigma 2 mm 在 10 mm/s 行笔时是死区(规划器 2.3 Hz 停走,硬接触下力 0.8↔4 N),收到 path_sigma
                for t_ in spec["terms"]:
                    if isinstance(t_, dict) and str(t_.get("path", "")) in names and t_.get("attr") == "pos" and float(t_.get("sigma", 0.002)) > cfg["path_sigma"]:
                        t_["sigma"] = float(cfg["path_sigma"])
            if isinstance(spec.get("terms"), list) and any(isinstance(t_, dict) and str(t_.get("path", "")) in names for t_ in spec["terms"]):
                for t_ in spec["terms"]:                                   # 写字那份里位形项只能是弱偏好(weight ≤ 1、sigma ≥ 0.2),和真机 writer 一致:gemini12 写「木」位形 weight 2 → 倾角差 4°、位形反而更偏
                    if isinstance(t_, dict) and t_.get("level") == "joint" and t_.get("attr") == "q" and str(t_.get("mode", "")).startswith("target"):
                        t_["weight"], t_["sigma"] = min(float(t_.get("weight", 1.0)), 1.0), max(float(t_.get("sigma", 0.2)), 0.2)
        trips0, t_spec = len(cl.guard_trips), cl.t
        w = cl.step_window(spec)
        n_win = 1
        touching = bool(cfg.get("touch") and hold["touch"] is None and hold["nib_point"] is not None and w["accepted"] and cl.cost_new.guard is not None)
        if touching and hold["touch_from"] is None:
            hold["touch_from"] = t_spec
        path_T = max([t_.extra.get("path_T", 0.0) for t_ in cl.cost_new.terms], default=0.0) if w["accepted"] else 0.0
        write_name = next((t_.get("path") for t_ in (spec or {}).get("terms", []) if isinstance(t_, dict) and t_.get("path") in names), None) if w["accepted"] else None
        if touching:
            for _ in range(24):
                if len(cl.guard_trips) > trips0:
                    break
                cl.step_window(None); n_win += 1
            path_T = 0.0
        elif path_T > 0.0:
            hold["path_T"] += path_T
            if write_name:
                t_write = cl.t - WINDOW if t_write is None else t_write
                capture_request(spec, write_name, frames, t_spec, path_T)
                soft_mode(True)
                if probe and hold["nib_point"] is not None:
                    z_c = PAPER[1][2] + float(hold.get("z_contact_nib", PEN["nib_r"]))
                    k_env_ = (hold["touch"]["k_n_per_mm"] * 1000.0) if (hold.get("touch") and hold["touch"].get("k_n_per_mm")) else None
                    cl.press_on(n=[0.0, 0.0, -1.0], point=hold["nib_point"], z_on=z_c + (pb_["zon"] if pb_.get("zon") is not None else pb_["land_z"] + 0.0005), z_off=z_c + (pb_["zon"] + 0.001 if pb_.get("zon") is not None else pb_["land_z"] + 0.0035),
                                F_des=float(hold["press"][write_name]), F_touch=float(cfg.get("probe_force", 0.8)), settle=float(cfg.get("probe_settle", 1.0)),
                                d_max=float(cfg.get("probe_dmax_mm", 4.0)) / 1000.0, k=cfg.get("probe_gain"), k_env=k_env_, rate=float(cfg.get("probe_rate_mm_s", 3.0)) / 1000.0,
                                probe_lim=pb_["depth"] + 0.008, track_gain=float(cfg.get("probe_track_gain", 1.0)), hold_ref=True)
            trips = len(cl.guard_trips)
            for _ in range(int(math.ceil(path_T / WINDOW))):
                cl.step_window(None); n_win += 1
                if len(cl.guard_trips) > trips:
                    break
            else:
                if write_name:
                    hold["path_done"][write_name] = True
            if write_name:
                hold["path_report"][write_name] = path_report(t_spec, frames)
                soft_mode(False)
                st_ = cl.press_off()
                if st_ is not None:
                    hold.setdefault("probe", {})[write_name] = st_
                    zc_ = [x for x in st_["strokes"] if x.get("z_contact") is not None]
                    print(f"      [探到力] {write_name}:{st_['n_contact']} 笔探到了纸,{st_['n_miss']} 笔悬空;接触高度(相对碰纸) "
                          + ",".join(f"{(x['z_contact'] - (PAPER[1][2] + float(hold.get('z_contact_nib', PEN['nib_r'])))) * 1000:+.2f}" for x in zc_) + " mm;压深 "
                          + ",".join(f"{x['d_mm']:.2f}" for x in zc_) + f" mm;落笔期间平均 {st_['F_mean_n'] if st_['F_mean_n'] is None else round(st_['F_mean_n'], 2)} N(目标 {hold['press'][write_name]:g})", flush=True)
                if probe and any(not hold["path_done"].get(n_) for n_ in names) and hold["nib_point"] is not None:
                    # 写完一个字、还有字没写:程序把笔尖竖直抬到离纸 5 cm(姿态不变)再交出去(真机脚本同样做了;oracle4:大转在 1 cm 高处开始,笔杆压到纸 11.6 N、笔在指间转 3.4 mm)
                    p_l, R_l = cl.tcp()
                    nib_l = p_l + R_l @ hold["nib_point"]
                    goal_l = nib_l + [0.0, 0.0, PAPER[1][2] + float(hold.get("z_contact_nib", 0.0)) + 0.05 - nib_l[2]]
                    lift_spec = {"intent": "写完抬笔(程序)", "terms": [
                        {"id": "_lift", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x", "y", "z"], "mode": "target", "target": [float(x) for x in goal_l],
                         "point": [float(x) for x in hold["nib_point"]], "sigma": 0.004, "weight": 3, "profile": "ramp_from_current", "t_ramp": 0.4},
                        {"id": "_lift_ori", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target", "target": quat_wxyz(R_l).tolist(),
                         "sigma": 0.02, "weight": 5}]}
                    w_l = cl.step_window(lift_spec); n_win += 1
                    for _ in range(12):
                        p_n, R_n = cl.tcp()
                        if (p_n + R_n @ hold["nib_point"])[2] >= goal_l[2] - 0.006 and np.linalg.norm(cl.log["v"][-1][:3]) < 0.01:
                            break
                        cl.step_window(None); n_win += 1
                    print(f"      [程序] 写完 {write_name}:笔尖竖直抬到离纸 5 cm({'规格被拒:' + str(w_l['reason']) if not w_l['accepted'] else '到位'})", flush=True)
                Lw = cl.arrays()
                selw = (Lw["t"] >= t_spec) & (Lw["watch"][:, 0] > 0.15)
                if selw.sum() > 50:
                    f_meas = float(np.median(Lw["watch"][selw, 0]))        # 这个字落笔时的笔压(中位数,仿真里是真值;真机上换成滤波后的竖直读数减悬空模板)
                    err_f = f_meas - hold["press"][write_name]
                    hold["force_bias"] = float(np.clip(0.5 * hold["force_bias"] + 0.5 * err_f, -1.5, 2.5))
                    hold["req"][write_name]["force_meas"] = f_meas
                    print(f"      [笔压修正] {write_name} 要 {hold['press'][write_name]:g} N,做出 {f_meas:.2f} N;之后的字按偏差 {hold['force_bias']:+.2f} N 修正压深", flush=True)
                    for n_ in names:                                    # 还没写的字按新的偏差重排
                        if not hold["path_done"].get(n_):
                            register_path(n_, hold["press"][n_], hold["scale"][n_], hold["hover"][n_])
        elif w["accepted"]:
            for i in range(5):                                        # 调整姿态 / 位形这种规格:最多沿用 5 个窗口;TCP 和关节都停下来就提前回来
                v = cl.log["v"][-1]
                if np.linalg.norm(v[:3]) < 0.004 and np.linalg.norm(v[3:]) < 0.02 and np.linalg.norm(d.qvel[:7]) < 0.05 and not (i == 0 and spec.get("gripper")):
                    break
                cl.step_window(None); n_win += 1
        if touching and len(cl.guard_trips) > trips0:
            finish_touch()
        feedback = cl.term_report(cl.arrays(), len(cl.windows) - 1) if w["accepted"] else None
        done = bool(spec and spec.get("done")) and w["accepted"]
        last = {"memo": (spec or {}).get("memo") if spec else (last or {}).get("memo"), "spec": spec, "record": w, "feedback": feedback, "error": err}
        rec.update({"latency_s": lat, "error": err, "spec": spec, "accepted": w["accepted"], "reason": w["reason"], "rejected_terms": w["rejected_terms"],
                    "warnings": w["warnings"], "windows": n_win, "path_T": path_T, "guard": w.get("guard")})
        records.append(rec)
        k += 1
        out.mkdir(parents=True, exist_ok=True)
        (out / "records_partial.json").write_text(json.dumps(records, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
        tag = "采用" if w["accepted"] else f"未采用({w['reason'] or err or w['rejected_terms']})"
        print(f"   第 {k:>2} 次  t={rec['t']:5.1f}s  LLM {lat:4.1f}s  {tag}  沿用 {n_win} 个窗口"
              + (f"(路径 {path_T:.1f} s)" if path_T else "") + f"  done={bool(spec and spec.get('done'))}  {((spec or {}).get('intent') or '')[:50]}", flush=True)
    if done:
        cl.step_window(None)
    log = cl.arrays()
    res = W.evaluate(cl, log, strokes2d, None, hold, t_grasp, t_write, cfg, R_write)
    realign_per_char(res, hold, names, char_strokes, strokes2d, cfg["nib_err"])      # 各字各自的握笔姿态 → 各字各自的整体平移
    per = per_char(cl, log, hold, names, [g[0] for g in groups], char_strokes, postures, cfg, pen_b, elbow_b, res)
    for i_, c in enumerate(res["checks"]):                            # 固定的 1–3 N 带换成「各字自己的目标 ±1 N」(三个字的目标笔压本来就不同)
        if "1–3 N" in c["label"]:
            fr = [(c_["char"], c_["realized"]["force_in_1n_frac"]) for c_ in per if c_.get("realized")]
            res["checks"][i_] = {"label": "笔画中段笔压在各字目标 ±1 N 内的时间 >= 60%", "ok": bool(fr) and all(v >= 0.6 for _, v in fr),
                                 "value": ",".join(f"「{ch}」{v * 100:.0f}%" for ch, v in fr) + f"(原 1–3 N 带:{c['value']})"}
    ok = all(c["ok"] for c in res["checks"])
    n_dim = sum(len(c_["verdict"]) for c_ in per)
    n_ok = sum(sum(c_["verdict"].values()) for c_ in per)
    print(f"   ⇒ 整体{'成功' if ok else '失败'}(自报 done = {done},{k} 次规格 / 仿真 {cl.t:.1f} s);意图表达 {n_ok}/{n_dim}")
    for c in res["checks"]:
        print(f"      {'✓' if c['ok'] else '✗'} {c['label']}:{c['value']}")
    for c_ in per:
        print("      " + c_["line"])
    out.mkdir(parents=True, exist_ok=True)
    lats = [r["latency_s"] for r in records if r.get("latency_s")]
    result = {"probe": hold.get("probe"), "task": task_text, "text": text, "intents": intents, "source": source, "height_m": height, "press_n": press0, "k_series_nominal": k_ser0, "k_use": hold["k_use"],
              "postures": {k_: {"q": v_["q"].tolist(), "elbow": v_["elbow"].tolist()} for k_, v_ in postures.items()},
              "cfg": cfg, "success": ok, "intent_ok": n_ok, "intent_total": n_dim, "claimed_done": done, "calls": k, "sim_time_s": cl.t, "checks": res["checks"], "metrics": res["metrics"],
              "per_char": per, "requests": hold["req"], "llm_calls": len(lats), "latency_s": lats, "plan_ms_mean": float(np.mean(cl.plan_ms)), "records": records}
    (out / "write.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    np.savez_compressed(out / "write_log.npz", t=log["t"][::5], qpos=log["qpos"][::5], F=log["F"][::5], M=log["M"][::5], watch=log["watch"][::5], p=log["p"][::5], press_d=np.asarray(log.get("press_d", []))[::5],
                        p_ref=log["p_ref"][::5], q_ref=log["q_ref"][::5], R=log["R"][::5], ink=res["ink"], ink_f=res["ink_f"], ink_t=res["ink_t"],
                        nib_point=np.zeros(3) if hold["nib_point"] is None else hold["nib_point"])
    W.plot(out, text, source, strokes2d, res, height)
    plot_intents(out, per, text)
    if cfg.get("video"):
        (render_demo if cfg.get("demo_video") else W.render)(out)
    return result


# ───────────────────────────────────────────────────────────── 每个字:要的 vs 做出来的
def sched_speed_probe(px: np.ndarray, pt: np.ndarray, lift_mm: float = 0.008, edge_s: float = 0.3, dt: float = 0.01) -> float:
    """时间表里「笔尖应该在纸上」的那些时段的平均行笔速度(探压模式)。接触:参考 z 降到 0(纸面)起,升过 lift_mm 止;每段去掉首尾 edge_s。"""
    tt = np.arange(pt[0], pt[-1], dt)
    xy = np.column_stack([np.interp(tt, pt, px[:, i]) for i in range(2)]); z = np.interp(tt, pt, px[:, 2])
    on = np.zeros(len(tt), bool); c = False
    for i in range(len(tt)):
        c = (z[i] <= 0.0) if not c else (z[i] <= lift_mm)
        on[i] = c
    idx = np.nonzero(on)[0]
    if not len(idx):
        return float("nan")
    cuts = np.nonzero(np.diff(idx) > 1)[0]
    starts, ends = np.r_[idx[0], idx[cuts + 1]], np.r_[idx[cuts], idx[-1]]
    n_e = int(round(edge_s / dt)); L = T = 0.0
    for a, b in zip(starts, ends):
        a, b = a + n_e, b - n_e
        if b - a > 1:
            L += float(np.linalg.norm(np.diff(xy[a:b + 1], axis=0), axis=1).sum()); T += (b - a) * dt
    return float(L / T) if T > 0 else float("nan")


def realign_per_char(res: dict, hold: dict, names: list, char_strokes: dict, strokes2d: list, nib_err_m: float) -> None:
    """三个字各用各的握笔姿态,笔尖沿笔杆的感知误差在不同倾角下投到纸面的横向偏差不同 → 每个字作为整体平移的量不同(字形不受影响)。
    评分改成按字分别扣除整体平移,再算覆盖/偏差;各字的平移量单独报出来。"""
    ink, ink_t = res["ink"], res["ink_t"]
    if not len(ink):
        return
    raw = ink[:, :2] + np.asarray(res["metrics"]["shift_mm"], float) / 1000      # 还原成没平移的墨迹
    new, assigned, shifts = raw.copy(), np.zeros(len(ink), bool), {}
    for n in names:
        req = hold["req"].get(n)
        if req is None:
            continue
        sel = (ink_t >= req["t0"]) & (ink_t <= req["t0"] + req["T"] + 1.0) & ~assigned
        if not sel.any():
            continue
        tg = np.concatenate([S.densify(s_, 0.0005) for s_ in char_strokes[n]])
        pts, sh = raw[sel], np.zeros(2)
        for _ in range(8):
            j = np.linalg.norm((pts[:, None] - sh) - tg[None], axis=-1).argmin(1); sh = (pts - tg[j]).mean(0)
        new[sel] = pts - sh; assigned |= sel; shifts[n] = sh
    res["ink"] = np.column_stack([new, ink[:, 2]])
    target = np.concatenate([S.densify(s_, 0.0005) for s_ in strokes2d])
    d_ink, d_cov = W.nearest(new, target) * 1000, W.nearest(target, new) * 1000
    per = [float((W.nearest(S.densify(s_, 0.0005), new) * 1000 < 2.0).mean()) for s_ in strokes2d]
    m = res["metrics"]
    m.update({"ink_dev_mean_mm": float(d_ink.mean()), "ink_dev_p95_mm": float(np.percentile(d_ink, 95)), "ink_dev_max_mm": float(d_ink.max()),
              "coverage_2mm": float((d_cov < 2.0).mean()), "coverage_per_stroke": per, "shift_per_char_mm": {n: (sh * 1000).tolist() for n, sh in shifts.items()}})
    sh_txt = ",".join(f"{n} ({sh[0] * 1000:+.1f},{sh[1] * 1000:+.1f})" for n, sh in shifts.items())
    for c in res["checks"]:
        if c["label"].startswith("每一笔都写出来了"):
            c.update({"value": f"整体 {m['coverage_2mm'] * 100:.0f}%,最差的一笔 {min(per) * 100:.0f}%(各字分别扣除整体平移)", "ok": min(per) >= 0.9})
        elif c["label"].startswith("墨迹偏离目标笔画"):
            c.update({"value": f"平均 {m['ink_dev_mean_mm']:.2f} mm,95% {m['ink_dev_p95_mm']:.2f} mm,最大 {m['ink_dev_max_mm']:.2f} mm;各字整体平移(mm,已扣除;来自笔尖沿笔杆 {nib_err_m * 1000:.0f} mm 感知误差在各自倾角下的投影):{sh_txt}",
                      "ok": m["ink_dev_mean_mm"] < 1.5 and m["ink_dev_p95_mm"] < 3.0})


def per_char(cl, log, hold, names, chars, char_strokes, postures, cfg, pen_b, elbow_b, res) -> list:
    m = cl.m
    dd = mujoco.MjData(m)
    idx = np.arange(0, len(log["t"]), 5)
    t = log["t"][idx]
    dt = float(t[1] - t[0]) if len(t) > 1 else 1.0
    nib, axis, elbow_y, q = [], [], [], []
    nib_bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "nib")
    for i in idx:
        dd.qpos[:] = log["qpos"][i]
        mujoco.mj_kinematics(m, dd)
        nib.append(dd.xpos[nib_bid].copy()); axis.append(dd.xmat[pen_b].reshape(3, 3)[:, 0].copy()); elbow_y.append(float(dd.xpos[elbow_b][1])); q.append(log["qpos"][i][:7].copy())
    nib, axis, elbow_y, q = map(np.array, (nib, axis, elbow_y, q))
    f_nib = log["watch"][idx][:, 0]
    on = f_nib > 0.15
    n_edge = int(round(0.3 / dt))
    u_tool = hold["pen_tool"][1] if hold.get("pen_tool") is not None else None
    out = []
    for n, ch in zip(names, chars):
        req = hold["req"].get(n)
        if req is None:
            out.append({"path": n, "char": ch, "requested": None, "realized": None, "verdict": {}, "line": f"{n}「{ch}」:没有发过这条路径"})
            continue
        sel = (t >= req["t0"]) & (t <= req["t0"] + req["T"] + 1.0)
        on_c = sel & on
        mid = on_c.copy()
        for sh in range(1, n_edge + 1):
            mid[sh:] &= on_c[:-sh]; mid[:-sh] &= on_c[sh:]
        if not on_c.any():
            out.append({"path": n, "char": ch, "requested": req, "realized": None, "verdict": {"speed": False, "force": False, "pen": False, "arm": False},
                        "line": f"{n}「{ch}」:路径发了但没有墨迹"})
            continue
        both = mid[1:] & mid[:-1] if mid.any() else on_c[1:] & on_c[:-1]
        v = np.linalg.norm(np.diff(nib, axis=0), axis=1)[both] / dt
        v_real = float(v.mean()) if len(v) else float("nan")           # 笔画中段的平均行笔速度(和时间表里落笔段的平均速度比)
        f_mid = f_nib[mid] if mid.any() else f_nib[on_c]
        u_mean = axis[on_c].mean(0); u_mean /= np.linalg.norm(u_mean)
        tilt_real = math.degrees(math.acos(float(np.clip(-u_mean[2], -1, 1))))
        h = PAPER[0].T @ (u_mean * [1, 1, 0]); az_real = math.degrees(math.atan2(h[1], h[0]))
        pen_err = None
        if req["R_req"] is not None and u_tool is not None:
            u_req = req["R_req"] @ u_tool
            pen_err = math.degrees(math.acos(float(np.clip(u_req @ u_mean, -1, 1))))
            h = PAPER[0].T @ (u_req * [1, 1, 0]); tilt_req, az_req = math.degrees(math.acos(float(np.clip(-u_req[2], -1, 1)))), math.degrees(math.atan2(h[1], h[0]))
        else:
            tilt_req = az_req = None
        ey = float(elbow_y[on_c].mean())
        q_err = None
        arm_label = None
        if req["posture"]:
            js = sorted(req["posture"])
            q_err = float(np.mean([abs(q[on_c, j - 1].mean() - req["posture"][j]) for j in js]))
            arm_label = min(postures, key=lambda k_: sum(abs(postures[k_]["q"][j - 1] - req["posture"][j]) for j in js))
        cov = float(np.mean([(W.nearest(S.densify(s_, 0.0005), res["ink"][:, :2]) * 1000 < 2.0).mean() for s_ in char_strokes[n]])) if len(res["ink"]) else 0.0
        sched = req.get("sched_speed", float("nan"))
        nib_pp_z = ((nib[sel] - PAPER[1]) @ PAPER[0])[:, 2] if sel.any() else np.zeros(1)
        # 抬笔高度:这个字时间窗里笔尖离纸的最高点(笔画之间抬起来的高度);关节范围:时间窗里该关节的最大越界量
        on_idx = np.nonzero(on_c)[0]
        hover_real = float(np.max(nib_pp_z[(np.nonzero(sel)[0] > on_idx[0]) & (np.nonzero(sel)[0] < on_idx[-1])]) - hold.get("z0", 0.0)) if len(on_idx) > 2 else float("nan")
        jr = req.get("joint_range"); jr_viol = None
        if jr:
            qj = q[sel, jr["joint"] - 1]
            jr_viol = float(max(0.0, float(qj.max() - jr["ub"]), float(jr["lb"] - qj.min())))
        verdict = {"speed": bool(np.isfinite(sched) and 0.75 <= v_real / sched <= 1.25),
                   **({"hover": bool(np.isfinite(hover_real) and abs(hover_real - req["hover_m"]) <= max(0.004, 0.3 * req["hover_m"]))} if req.get("hover_m") else {}),
                   **({"joint_range": bool(jr_viol is not None and jr_viol <= math.radians(2.0))} if jr else {}),
                   "force": bool(abs(float(f_mid.mean()) - req["press_n"]) <= max(0.5, 0.25 * req["press_n"])),
                   "pen": bool(pen_err is not None and pen_err <= 3.0),
                   "arm": bool(q_err is not None and (q_err <= 0.2 or (arm_label and abs(ey - float(postures[arm_label]["elbow"][1])) <= 0.03)))}
        realized = {"speed_mm_s": v_real * 1000, "sched_speed_mm_s": sched * 1000, "force_mid_mean_n": float(f_mid.mean()), "force_mid_std_n": float(f_mid.std()),
                    "force_in_band_frac": float((np.abs(f_mid - req["press_n"]) <= 0.5).mean()), "force_in_1n_frac": float((np.abs(f_mid - req["press_n"]) <= 1.0).mean()), "tilt_deg": tilt_real, "azimuth_deg": az_real, "pen_err_deg": pen_err,
                    "elbow_y_m": ey, "q1": float(q[on_c, 0].mean()), "q3": float(q[on_c, 2].mean()), "q_err_rad": q_err, "coverage_2mm": cov, "write_s": float(t[on_c][-1] - t[on_c][0]),
                    "hover_m": hover_real, "joint_range_viol_rad": jr_viol,
                    "joint_range_q_minmax": [float(q[sel, jr["joint"] - 1].min()), float(q[sel, jr["joint"] - 1].max())] if jr else None}
        requested = {"speed_scale": req["speed_scale"], "nominal_speed_mm_s": cfg["v_draw"] * req["speed_scale"] * 1000, "press_n": req["press_n"], "rotvec": req["rotvec"], "ori_frame": req["ori_frame"],
                     "tilt_deg": tilt_req, "azimuth_deg": az_req, "posture": req["posture"], "arm_label": arm_label,
                     "elbow_y_m": float(postures[arm_label]["elbow"][1]) if arm_label else None, "hover_m": req.get("hover_m"), "joint_range": jr}
        mark = lambda k_: "✓" if verdict[k_] else "✗"
        line = (f"{n}「{ch}」 速度{mark('speed')} 要 ×{req['speed_scale']:g}(时间表 {sched * 1000:.1f} mm/s)做出 {v_real * 1000:.1f} mm/s | "
                f"笔压{mark('force')} 要 {req['press_n']:g} N 做出 {f_mid.mean():.2f}±{f_mid.std():.2f} N(±0.5 N 内 {realized['force_in_band_frac'] * 100:.0f}%) | "
                f"笔姿态{mark('pen')} 要 倾角 {tilt_req if tilt_req is None else round(tilt_req, 1)}° 方位 {az_req if az_req is None else round(az_req)}° 做出 {tilt_real:.1f}° / {az_real:+.0f}°(差 {pen_err if pen_err is None else round(pen_err, 1)}°) | "
                f"位形{mark('arm')} 要「{arm_label}」(手肘 y {requested['elbow_y_m'] if requested['elbow_y_m'] is None else round(requested['elbow_y_m'], 3)})做出 手肘 y {ey:+.3f},关节差 {q_err if q_err is None else round(q_err, 3)} rad | "
                + (f"抬笔{mark('hover')} 要 {req['hover_m'] * 100:.1f} cm 做出 {hover_real * 100:.1f} cm | " if "hover" in verdict else "")
                + (f"关节范围{mark('joint_range')} 关节 {jr['joint']} 要在 [{math.degrees(jr['lb']):+.0f}°, {math.degrees(jr['ub']):+.0f}°] 做出 [{math.degrees(realized['joint_range_q_minmax'][0]):+.1f}°, {math.degrees(realized['joint_range_q_minmax'][1]):+.1f}°] | " if jr else "")
                + f"覆盖 {cov * 100:.0f}%")
        out.append({"path": n, "char": ch, "requested": requested, "realized": realized, "verdict": verdict, "line": line})
    return out


def plot_intents(out: Path, per: list, text: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    plt.rcParams["font.sans-serif"] = [next((f.name for f in font_manager.fontManager.ttflist if "Sans CJK" in f.name), "DejaVu Sans"), "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    rows = [c for c in per if c.get("realized")]
    if not rows:
        return
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.8))
    labels = [f"{c['path']}「{c['char']}」" for c in rows]
    x = np.arange(len(rows)); wdt = 0.36
    panels = [("行笔速度 (mm/s)", [c["realized"]["sched_speed_mm_s"] for c in rows], [c["realized"]["speed_mm_s"] for c in rows]),
              ("笔画中段笔压 (N)", [c["requested"]["press_n"] for c in rows], [c["realized"]["force_mid_mean_n"] for c in rows]),
              ("笔杆离竖直 (°)", [c["requested"]["tilt_deg"] or 0 for c in rows], [c["realized"]["tilt_deg"] for c in rows]),
              ("手肘 y (m)", [c["requested"]["elbow_y_m"] or 0 for c in rows], [c["realized"]["elbow_y_m"] for c in rows])]
    for ax, (title, want, got) in zip(axs, panels):
        ax.bar(x - wdt / 2, want, wdt, label="规格里要的", color="#b8bcc4"); ax.bar(x + wdt / 2, got, wdt, label="做出来的", color="#2a6fbb")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9); ax.set_title(title, fontsize=10); ax.grid(alpha=0.2, axis="y")
    axs[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"「{text}」每个字:规格里要的 vs 做出来的", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "intents.png", dpi=130)
    plt.close(fig)




# ───────────────────────────────────────────────────────────── 演示视频:每帧叠「大脑要的」和「做出来的」,墨迹粗细按笔压画
def _cjk_font(size: int):
    from matplotlib import font_manager
    from PIL import ImageFont
    for f in font_manager.fontManager.ttflist:
        if "CJK" in f.name and ("Sans" in f.name or "sans" in f.name):
            try:
                return ImageFont.truetype(f.fname, size)
            except OSError:
                continue
    return ImageFont.load_default()


def render_demo(out: Path, fps: int = 25, speed: float = 2.0, view: str = "front") -> None:
    """把一次运行渲染成演示视频 write_demo.mp4:前置视角 + 顶部两行叠字(大脑这份规格要的 / 实时做到的)+ 墨迹半径按笔压画(1 N 细、4 N 粗)。"""
    from PIL import Image, ImageDraw

    from cost_layers.robot import load_scene
    from render_llm import write_video
    J = json.loads((out / "write.json").read_text(encoding="utf-8"))
    cfg, L = J["cfg"], np.load(out / "write_log.npz")
    m, d, _ = load_scene(cubes={}, visual=True, customize=pen_builder(cfg["k_nib"], cfg["yaw"]))
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    pen_b, nib_b, elbow_b = bid("pen"), bid("nib"), bid("fr3_link4")
    t, qpos, Wt = L["t"], L["qpos"], L["watch"]
    nib, axis, elbow_y = np.zeros((len(t), 3)), np.zeros((len(t), 3)), np.zeros(len(t))
    for i in range(len(t)):
        d.qpos[:] = qpos[i]; mujoco.mj_kinematics(m, d)
        nib[i], axis[i], elbow_y[i] = d.xpos[nib_b], d.xmat[pen_b].reshape(3, 3)[:, 0], d.xpos[elbow_b][1]
    dt = float(t[1] - t[0]); k_v = max(1, int(round(0.25 / dt)))
    v_nib = np.concatenate([np.zeros(k_v), np.linalg.norm(nib[k_v:] - nib[:-k_v], axis=1) / (k_v * dt)])
    # 大脑指令的时间线:每份被采用的规格从它的 t 起生效
    chars = J.get("text", ""); per = {c["path"]: c for c in J.get("per_char", [])}
    hand_of = {f: lab for lab, f, *_ in PEN_POSES}
    segs = []
    for r in J["records"]:
        if not r.get("accepted") or not r.get("spec"):
            continue
        sp = r["spec"]; pth = next((x for x in sp.get("terms", []) if isinstance(x, dict) and str(x.get("path", "")).startswith("write_")), None)
        if pth is not None and pth["path"] in J.get("requests", {}):
            rq = J["requests"][pth["path"]]; i_ = int(pth["path"].split("_")[1]) - 1
            pc = per.get(pth["path"], {}).get("requested") or {}
            jr = rq.get("joint_range")
            txt = (f"第 {i_ + 1} 字「{chars[i_] if i_ < len(chars) else '?'}」 速度 ×{rq['speed_scale']:g}({cfg['v_draw'] * rq['speed_scale'] * 1000:.0f} mm/s) | 笔压 {rq['press_n']:g} N | "
                   f"{hand_of.get(rq.get('ori_frame'), '书写')}握笔" + (f"(直立 {-math.degrees(rq['rotvec'][1]):.0f}°)" if rq.get("rotvec") and abs(rq["rotvec"][1]) > 1e-3 else "")
                   + f" | 位形 {pc.get('arm_label') or '-'} | 抬笔 {rq.get('hover_m', 0.01) * 100:.0f} cm"
                   + (f" | 关节 {jr['joint']} 限 [{math.degrees(jr['lb']):+.0f}°,{math.degrees(jr['ub']):+.0f}°]" if jr else ""))
        else:
            txt = (sp.get("intent") or "")[:46]
        segs.append((float(r["t"]), txt))
    segs.sort()
    r_ = mujoco.Renderer(m, 720, 1280)
    cam = mujoco.MjvCamera()
    az, el, dist = W.VIEWS[view]
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.52, -0.06, TABLE_Z + 0.04], dist * 0.8, az, el      # 比通用视角再近一点,字占画面更大
    ink3 = L["ink"] @ PAPER[0].T + PAPER[1]; ink3[:, 2] = PAPER[1][2] + 0.0004
    ink_t, ink_f = L["ink_t"], L["ink_f"]
    font, font_s = _cjk_font(26), _cjk_font(22)
    step = max(1, int(round(speed / fps / dt)))
    frames = []
    for i in range(0, len(t), step):
        d.qpos[:] = qpos[i]; mujoco.mj_forward(m, d)
        r_.update_scene(d, cam)
        sel = ink_t <= t[i]
        pts, fs = ink3[sel], ink_f[sel]
        stride = max(1, len(pts) // max(1, r_.scene.maxgeom - r_.scene.ngeom - 1) + 1)
        for p_, f_ in zip(pts[::stride], fs[::stride]):
            g = r_.scene.geoms[r_.scene.ngeom]; r_.scene.ngeom += 1
            rad = 0.0006 + 0.00035 * float(np.clip(f_, 0.0, 5.0))            # 墨迹半径随笔压:1 N ≈ 1 mm,4 N ≈ 2 mm
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([rad, 0, 0]), p_, np.eye(3).flatten(), np.array([0.05, 0.05, 0.1, 1.0], np.float32))
        img = Image.fromarray(r_.render().copy()).convert("RGBA")
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0)); dr = ImageDraw.Draw(ov)
        cmd = next((txt for ts, txt in reversed(segs) if ts <= t[i] + 1e-6), "")
        u = axis[i]; tilt = math.degrees(math.acos(float(np.clip(-u[2], -1, 1)))); h = PAPER[0].T @ (u * [1, 1, 0]); azm = math.degrees(math.atan2(h[1], h[0]))
        q1 = math.degrees(qpos[i][0])
        live = (f"实测  行笔 {v_nib[i] * 1000:5.1f} mm/s | 笔压 {Wt[i, 0]:4.2f} N | 笔杆离竖直 {tilt:4.1f}° 方位 {azm:+4.0f}° | 手肘 y {elbow_y[i]:+.3f} m | 关节 1 {q1:+5.1f}°")
        dr.rectangle([0, 0, img.size[0], 96], fill=(0, 0, 0, 150))
        dr.text((14, 8), "大脑指令  " + cmd, font=font, fill=(255, 220, 120, 255))
        dr.text((14, 54), live, font=font_s, fill=(170, 230, 255, 255))
        dr.rectangle([0, img.size[1] - 34, img.size[0], img.size[1]], fill=(0, 0, 0, 120))
        dr.text((14, img.size[1] - 30), f"t = {t[i]:5.1f} s  ×{speed:g}    墨迹粗细 = 笔压    大脑(LLM)写代价规格 → 采样规划器 → 阻抗执行器", font=font_s, fill=(230, 230, 230, 255))
        frames.append(np.asarray(Image.alpha_composite(img, ov).convert("RGB")))
    Image.fromarray(frames[-1]).save(out / "write_demo_final.png")
    write_video(out / "write_demo.mp4", frames, fps)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", default="山水木", help="要写的三个字")
    ap.add_argument("--intents", default=None, help="每个字的要求(JSON 文件,列表,每项 speed/force_n/pen/arm);不给用 DEFAULT_INTENTS")
    ap.add_argument("--source", choices=("llm", "oracle"), default="llm")
    ap.add_argument("--model", default=cost_llm_model())
    ap.add_argument("--height", type=float, default=0.05)
    ap.add_argument("--press", type=float, default=2.0, help="没写 press_n 时的默认笔压")
    ap.add_argument("--k-nib", type=float, default=4000.0)
    ap.add_argument("--grip-force", type=float, default=40.0)
    ap.add_argument("--tilt", type=float, default=60.0)
    ap.add_argument("--v-draw", type=float, default=0.01, help="speed_scale = 1 时的行笔速度(m/s)")
    ap.add_argument("--accel", type=float, default=0.2)
    ap.add_argument("--hover", type=float, default=0.010)
    ap.add_argument("--nib-err", type=float, default=0.0)
    ap.add_argument("--z-err", type=float, default=-0.0015)
    ap.add_argument("--touch", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--touch-margin", type=float, default=0.5)
    ap.add_argument("--soft-k", type=float, default=600.0)
    ap.add_argument("--lever-ub", type=float, default=0.0, help="grasp_lever 上界(默认 0 = 不加这一项):10-12 查明它会让规划器在朝机器人方向行笔时把笔转直 3–4°,笔压 2 → 6 N")
    ap.add_argument("--mu-grip", type=float, default=None)
    ap.add_argument("--friction-ff", type=float, default=0.9, help="执行器的关节摩擦前馈比例(0 = 不补):补掉横向滞后经关节摩擦折射出的竖直力")
    # ── 2026-10-12 晚「每笔落笔探到力再走」+ 硬接触对照真机的执行器设置(在 sim_write.py 上调出来的:硬笔尖 5 N/mm、笔尖误差 3 mm 下带内 99–100%)
    ap.add_argument("--probe", action=argparse.BooleanOptionalAction, default=False, help="每笔落笔探到力再走(sim.ClosedLoop.press_on)")
    ap.add_argument("--probe-below", type=float, default=0.003); ap.add_argument("--probe-slow-mm", type=float, default=3.5); ap.add_argument("--probe-v-land", type=float, default=3.0)
    ap.add_argument("--probe-force", type=float, default=0.8); ap.add_argument("--probe-settle", type=float, default=1.0); ap.add_argument("--probe-dmax-mm", type=float, default=4.0)
    ap.add_argument("--probe-gain", type=float, default=None); ap.add_argument("--probe-rate-mm-s", type=float, default=3.0); ap.add_argument("--probe-track-gain", type=float, default=1.0)
    ap.add_argument("--probe-end-dwell", type=float, default=0.5)
    ap.add_argument("--probe-zon-mm", type=float, default=None, help="探到力:从纸面上方这么多 mm 起盯力(默认慢落段顶 + 0.5;仿真取 8.5,笔在指间转了也探得到)")
    ap.add_argument("--path-sigma", type=float, default=0.002, help="路径项 sigma(探到力模式下大模型写的也收到它;硬接触要 0.0005,2 mm 是死区)")
    ap.add_argument("--k-trans", type=float, default=None, help="执行器平移刚度 N/m(对照真机 4000)")
    ap.add_argument("--d-scale", type=float, default=None)
    ap.add_argument("--joint-friction-scale", type=float, default=None, help="模型关节干摩擦倍率(对照真机 0.3)")
    ap.add_argument("--friction-eps", type=float, default=0.02, help="摩擦前馈的 tanh 速度尺度(rad/s);大一点更平滑、慢速时补得少")
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-calls", type=int, default=45)
    ap.add_argument("--video", action="store_true", help="跑完渲染前置视角视频 write.mp4")
    ap.add_argument("--demo-video", action="store_true", help="改成渲染带叠字的演示视频 write_demo.mp4")
    ap.add_argument("--out", default=None)
    ap.add_argument("--render-demo", default=None, help="只把已有的一次运行(结果目录)渲染成带叠字的演示视频 write_demo.mp4,不跑仿真")
    args = ap.parse_args()
    if args.render_demo:
        render_demo(Path(args.render_demo))
        print(f"演示视频在 {args.render_demo}/write_demo.mp4")
        return 0
    intents = json.loads(Path(args.intents).read_text(encoding="utf-8")) if args.intents else DEFAULT_INTENTS
    cfg = {"height": args.height, "press": args.press, "k_nib": args.k_nib, "grip_force": args.grip_force, "tilt": args.tilt, "v_draw": args.v_draw, "hover": args.hover,
           "path_sigma": args.path_sigma, "path_weight": 5.0, "accel": args.accel, "nib_err": args.nib_err, "z_err": args.z_err, "yaw": math.radians(args.yaw), "seed": args.seed,
           "max_calls": args.max_calls, "video": args.video or args.demo_video, "demo_video": args.demo_video, "touch": args.touch, "touch_margin": args.touch_margin, "recipe": "full",
           "soft_k": args.soft_k, "soft_axis": "z", "trail": False, "lever_ub": args.lever_ub, "mu_grip": args.mu_grip, "friction_ff": args.friction_ff, "friction_eps": args.friction_eps,
           "probe": bool(args.probe), "probe_below": args.probe_below, "probe_slow_mm": args.probe_slow_mm, "probe_v_land": args.probe_v_land, "probe_force": args.probe_force,
           "probe_settle": args.probe_settle, "probe_dmax_mm": args.probe_dmax_mm, "probe_gain": args.probe_gain, "probe_rate_mm_s": args.probe_rate_mm_s, "probe_track_gain": args.probe_track_gain,
           "probe_zon_mm": args.probe_zon_mm, "probe_end_dwell": args.probe_end_dwell,
           "k_trans": args.k_trans, "d_scale": args.d_scale, "joint_friction_scale": args.joint_friction_scale}
    llm = make_llm(args.model, thinking=True, timeout_s=120.0, min_interval=0.0) if args.source == "llm" else None
    out = Path(args.out or f"results/write3/{time.strftime('%m%d_%H%M%S')}_{args.source}")
    try:
        res = run(cfg, args.text, intents, args.source, llm, out)
    except QuotaExhausted as e:
        print(f"Gemini 限额用完:{str(e)[:200]}")
        return 3
    print(f"结果在 {out}/")
    return 0 if res["success"] and res["intent_ok"] == res["intent_total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
