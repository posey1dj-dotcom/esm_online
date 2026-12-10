#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RoboTwin 2.0 的长程任务(场景、随机布局、判定都用 run_robotwin.py 里重建的)+ 新流程:给工具、不给步骤。

和 run_robotwin.py(老循环:每 0.5 s 问一次大模型、只有通用说明书)的差别 —— 就是 2026-10-05 真机写字那套流程搬到仿真里:
    · 停稳才问:一份规格一直沿用到机械臂停稳(最多 6 s)才再问大模型,一个回合几十次调用,而不是两百次。
    · 给工具:每个物体一个现成的抓取姿态 grasp:名字(工具朝下、两指对着方块的一对侧面;程序算的),大模型不用自己算转角。
    · 姿态只许写成「和某个坐标系重合」;没写位置 / 姿态的规格,程序替它保持原样;夹爪动作的结果每次明说。
    · 写了 done 先按任务的判定核对实测状态:通过才结束,没通过把没过的那几条告诉它。
    · 所有物体的位姿每次都给(全部可见,没有相机)。没有示教,没有分步指令;任务只有一句话(加判定标准)。
大模型调用默认走 Gemini(密钥 ~/.config/gemini/api_key);--model 以 deepseek 开头时走 DeepSeek(密钥在环境变量 API_deepseek)。

    MUJOCO_GL=egl .venv/bin/python run_robotwin_tools.py --tasks stack_blocks_three --seeds 0 [--model gemini-flash-lite-latest] [--device cuda:1]
记录:results/robotwin/<时间>_tools_<模型>/{<任务>_seed<种子>.json(含每次问答), <…>_log.npz, summary.json};渲染用 render_robotwin.py。
"""
from __future__ import annotations

import argparse
import os
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np

from cost_layers.config import make_loop
from cost_layers.llm import cost_llm_model, SYSTEM_PROMPT, Gemini, OpenAIChat, QuotaExhausted, make_llm, parse_reply, state_message
from cost_layers.sim import quat_wxyz, rot_log
from robotwin_cabinet import task_put_object_cabinet
from robotwin_chain import CHAIN_TASKS
from robotwin_pads import task_move_stapler_pad, task_place_mouse_pad
from run_robotwin import BUILDERS, TABLE

TASKS = {**BUILDERS, "put_object_cabinet": task_put_object_cabinet,      # 柜子任务单独放在 robotwin_cabinet.py,不动 run_robotwin.py
         "move_stapler_pad": task_move_stapler_pad, "place_mouse_pad": task_place_mouse_pad,   # 官方榜上 VLA 成功率最低的几个,在 robotwin_pads.py
         **CHAIN_TASKS}                                                                        # 串联起来的更长任务(10-06),在 robotwin_chain.py

WINDOW = 0.5

TOOLS_DOC = """
## 这次的情况(和上面说的不一样的地方,以这里为准)
- 你写的一份规格会一直沿用,直到机械臂停稳(最多 6 秒)才会再来问你。所以一份规格只做一步:写清楚「到哪里、保持什么」。
- 所有物体的位姿每次都给你:输入里「可用坐标系」的 object:名字 是此刻实测的(原点在物体中心);物体被夹着移动时它跟着变。
- 现成的抓取姿态 grasp:名字(每个物体一个,只用来写姿态):工具竖直朝下、两指正好对着这个方块的一对侧面时的姿态
  (方块有四个等价的朝向,给的是离现在的工具姿态最近的那个)。
- 姿态目标不要自己算旋转向量 / 四元数:ori 的 target 一律写 [0, 0, 0],用 frame 选要和哪个姿态重合
  (grasp:名字;保持这一刻的姿态用 tool;工具竖直朝下、不绕竖直轴转用 start_tool)。写了别的整份会被拒绝。
- 夹爪:"gripper": {"width": 0.08} 张开,{"width": 0, "force": 20} 合上;只在要改变夹爪状态的那一份规格里写。夹没夹住看输入里「夹爪」那一行和「现场的补充信息」。
  合爪只在这一刻手臂已经停稳、TCP 已经在物体中心上(水平 10 mm、竖直 8 mm 以内)、姿态对着它的侧面时才执行,否则不执行并告诉你差多少;所以「下降」和「合爪」要分两份写。
- 写 done 之后程序会按任务的判定核对实测状态:通过才结束;没通过会告诉你哪一条没过,继续做。
- 规划器不会绕开别的物体:TCP 是沿直线走向位置目标的。

## 通用的物理常识
- 夹着东西要水平移动之前,先竖直抬高到比桌上别的东西都高(已经叠起来的也算)再走;放下时先到目标正上方,再竖直下降。
- 松开之前,物体要已经落在支撑面上,或者离它只有几毫米;在高处松开会摔歪、弹开。
- 手指有厚度、张开时两指相距 8 cm:张开的夹爪下降到一个物体上时,手指可能压到紧挨着它的别的物体。
"""

# 第零档(2026-10-06 加的对照,「不给任何技能」):没有抓取姿态、没有合爪 / 张爪检查、没有接触报告、没有工作记忆、没有任务专属的工具和事实,
# 姿态目标由模型自己算(允许写旋转向量);只保留协议性的东西:停稳才问、真值位姿、夹爪指令的写法、done 的核对。
TOOLS_DOC_0 = """
## 这次的情况(和上面说的不一样的地方,以这里为准)
- 你写的一份规格会一直沿用,直到机械臂停稳(最多 6 秒)才会再来问你。所以一份规格只做一步:写清楚「到哪里、保持什么」。
- 所有物体的位姿每次都给你:输入里「可用坐标系」的 object:名字 是此刻实测的(原点在物体中心,x、y 轴沿方块的边,z 轴朝上);物体被夹着移动时它跟着变。
- 没有现成的抓取姿态:姿态目标要你自己写(ori 的 target 可以写绕 frame 各轴的旋转向量;frame 可以是 base、tool、start_tool、surface:table 或任何 object:名字)。
  工具竖直朝下、不绕竖直轴转的姿态是 start_tool。
- 夹爪:"gripper": {"width": 0.08} 张开,{"width": 0, "force": 20} 合上;只在要改变夹爪状态的那一份规格里写。指令照写的执行,程序不做任何检查。夹没夹住看输入里「夹爪」那一行。
- 写 done 之后程序会按任务的判定核对实测状态:通过才结束;没通过会告诉你哪一条没过,继续做。
- 规划器不会绕开别的物体:TCP 是沿直线走向位置目标的。
"""

# 第三版多给的工具(2026-10-05 第二版九局的失败里看出来缺的):接触报告、第二种抓取朝向、直线路径预检。--level 2 时不给。
TOOLS_DOC_3 = """
## 另外两样工具
- 「现场的补充信息」里的「接触」一行:此刻夹爪 / 手臂碰着什么(夹着的物体不算)、压力多大。手臂停住了却没到你写的位置,多半就是被那个东西挡住了:
  继续往同一个方向压没有用,要换一个不被挡的走法(比如换抓取朝向,或者先把挡路的东西挪开)。
- 每个方块还有第二个抓取姿态 grasp2:名字:比 grasp:名字 绕竖直轴多转 90°,夹的是另一对侧面。方块旁边紧挨着别的东西、张开的手指会压到它时,换这个朝向。
- 规格交给规划器之前,程序会先算 TCP 的直线路径:途中手指或夹着的物体会碰到别的方块的,整份不用,并告诉你碰到谁。
- 每一份规格执行完,程序会告诉你执行期间机械臂碰到过什么(一闪而过的也算)。撞得重(合力超过 15 N)会触发接触保护:手臂原地停住,
  并且朝那个方向被挡住,要先往回退开 1 cm 以上才能再动。机械臂不只是手指:夹爪机身和上面的手腕连杆也会撞到东西。
"""

# 第四版:程序维护的工作记忆(感知是实时的:每一轮都拿得到所有物体的三维位姿,程序据此把「发生过什么」记下来,每一轮给模型看)。
TOOLS_DOC_4 = """
## 工作记忆(程序实时更新的,不是你写的)
- 输入里「工作记忆」一段是程序根据每一轮实测到的所有物体位姿自动记的:开局时各物体在哪;之后按时间发生了什么
  (夹住 / 松开在哪 / 哪个物体被碰动了多少 / 哪份规格没被采用 / 合爪没执行 / done 没通过 / 手臂连续几份规格没动)。
- 它比你自己的备忘可靠:两者不一致时以工作记忆为准。同一件事已经失败过两次,就不要再原样做第三次,换一个做法。
- 张爪也有前提:夹着方块时,方块底面离它正下方的支撑面超过 1.5 cm 就不执行(防止在半空松手),并告诉你还差多少;
  正下方什么都没有,说明它在桌子外面。物体掉下桌子就够不到了,这一局直接结束。
"""


def tool_down(yaw: float) -> np.ndarray:
    """工具朝下、工具 x 轴在水平面里朝 yaw 方向(两指沿工具 y 轴开合)。"""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


RZ90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])     # 绕工具轴转 90°


def grasp_frame(R_obj: np.ndarray, p_obj: np.ndarray, R_tool: np.ndarray):
    """方块的抓取姿态:工具朝下,工具 x 沿方块的一条边;四个等价朝向里取离现在工具朝向最近的。"""
    yaw_o = math.atan2(R_obj[1, 0], R_obj[0, 0])
    yaw_t = math.atan2(R_tool[1, 0], R_tool[0, 0])
    k = round((yaw_t - yaw_o) / (math.pi / 2))
    return tool_down(yaw_o + k * math.pi / 2), p_obj.copy()


def run_episode(tname: str, seed: int, llm, args, out: Path) -> dict:
    task = TASKS[tname](seed)
    name = f"{tname}_seed{seed}"
    names = list(task["scene"]["cubes"])
    half = {n: float(task["scene"]["cubes"][n]["half"]) for n in names}
    shape = {n: ("长 {:.1f} × 宽 {:.1f} × 高 {:.1f} cm".format(*(200 * float(v) for v in task["scene"]["cubes"][n]["size"])) if task["scene"]["cubes"][n].get("size") is not None
                 else f"边长 {2 * half[n] * 100:.1f} cm") for n in names}                # 长方体(不是方块)的写三个边长
    extras = dict(task.get("extra_graspables", {}))                       # 方块之外还能夹的东西(比如抽屉把手):名字 -> 夹持方向上的半厚度
    half.update({n: float(v) for n, v in extras.items()})
    grasp_names = names + list(extras)
    cl = make_loop("tuned", frames=dict(task.get("frames", {})), strict_terms=True, scene=task.get("scene"), device=args.device)
    p0, R0 = (a.copy() for a in cl.tcp())
    cl.extra_frames.update({"start": (np.eye(3), p0), "start_tool": (R0, p0)})
    live = task["live_frames"]
    ctx = {"p0": p0, "R0": R0}
    lv0 = args.level == 0                                                   # 第零档:不给任何技能
    lv3 = args.level >= 3
    lv4 = args.level >= 4
    system = SYSTEM_PROMPT + (TOOLS_DOC_0 if lv0 else TOOLS_DOC + (TOOLS_DOC_3 if lv3 else "") + (TOOLS_DOC_4 if lv4 else "") + ("\n## 这个任务多出来的工具和事实\n" + task["tools_doc"] if task.get("tools_doc") else ""))
    (out / f"system_prompt_{tname}.txt").write_text(system, encoding="utf-8")
    is_robot = cl.m.body_rootid[cl.m.geom_bodyid] == cl.m.body_rootid[cl.m.site_bodyid[mujoco.mj_name2id(cl.m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")]]
    geom_label = task.get("geom_labels") or (lambda n: None)
    geom_names = [mujoco.mj_id2name(cl.m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(cl.m.ngeom)]
    hits, mj_step0 = {}, mujoco.mj_step                                     # 这一份规格执行期间机械臂碰到过什么:几何体名字 -> 最大压力 N

    def watched_step(mm, dd, *a, **k):
        res = mj_step0(mm, dd, *a, **k)
        if dd is cl.d and dd.ncon:
            w6 = np.zeros(6)
            for i in range(dd.ncon):
                c = dd.contact[i]
                if is_robot[c.geom1] == is_robot[c.geom2]:
                    continue
                mujoco.mj_contactForce(mm, dd, i, w6)
                nm = geom_names[c.geom2 if is_robot[c.geom1] else c.geom1]
                if abs(w6[0]) > hits.get(nm, 0.0):
                    hits[nm] = abs(float(w6[0]))
        return res

    def label_of(nm: str) -> str:
        base = nm[:-5] if nm.endswith("_geom") else nm
        return f"object:{base}" if base in names else "桌面" if nm == "table" else geom_label(nm) or nm

    def hits_during(skip: set) -> dict:
        """执行期间碰到过的(夹着的 / 正在夹的不算):名字 -> 最大压力。"""
        found = {}
        for nm, f in hits.items():
            base = nm[:-5] if nm.endswith("_geom") else nm
            if base in skip or any(x in extras and base.startswith(x) for x in skip if x):
                continue
            lb = label_of(nm)
            found[lb] = max(found.get(lb, 0.0), f)
        return {k_: v for k_, v in found.items() if v > 8.0}
    ang = lambda Ra, Rb: float(np.rad2deg(np.linalg.norm(rot_log(Ra.T @ Rb))))
    to_table = lambda x: TABLE[0].T @ (np.asarray(x, float) - TABLE[1])
    print(f"\n━━ {name}(新流程,{args.model}):{task['text'][:120]}…", flush=True)

    mem = {"init": None, "events": [], "still": 0}                          # 程序维护的工作记忆
    tracked = task.get("tracked", {})                                       # 任务里要跟踪的标量(比如抽屉拉出量):名字 -> (函数(cl) -> 数值, 单位, 变化多少才记)

    def remember(text: str) -> None:
        mem["events"].append(f"t={cl.t:.1f}s {text}")

    def memory_message(frames: dict) -> str:
        L = ["", "## 工作记忆(程序根据实测位姿自动记的)", "开局时各物体的中心(surface:table 坐标,m):"
             + ";".join(f"object:{n} {np.round(to_table(p_), 3).tolist()}" for n, p_ in mem["init"].items())]
        moved = [f"object:{n} 离开局位置 {np.linalg.norm(frames[f'object:{n}'][1] - p_) * 100:.1f} cm" for n, p_ in mem["init"].items()
                 if np.linalg.norm(frames[f"object:{n}"][1] - p_) > 0.01]
        L.append("现在和开局相比:" + (";".join(moved) if moved else "所有物体都还在开局的位置"))
        ev = mem["events"]
        L.append("到现在发生过的事(按时间" + (f",只列最近 16 条,前面还有 {len(ev) - 16} 条" if len(ev) > 16 else "") + "):")
        L.extend(f"{i + 1}. {e}" for i, e in list(enumerate(ev))[-16:]) if ev else L.append("(还没有)")
        return "\n".join(L)

    def snapshot() -> dict:
        p, R = cl.tcp()
        v = cl.log["v"][-1] if len(cl.log["v"]) else np.zeros(6)
        return {"q": cl.d.qpos[:7].copy(), "dq": cl.d.qvel[:7].copy(), "p": p.copy(), "R": R.copy(), "v": np.asarray(v), "p0": p0, "R0": R0,
                "q_min": cl.lim.q_min, "q_max": cl.lim.q_max, "gripper": dict(cl.tcp_state()["gripper"])}

    def all_frames(s: dict) -> dict:
        obj = live(cl)
        tools = {} if lv0 else {f"grasp:{n}": grasp_frame(*obj[f"object:{n}"], s["R"]) for n in names}
        if lv3:
            tools.update({f"grasp2:{n}": (tools[f"grasp:{n}"][0] @ RZ90, tools[f"grasp:{n}"][1]) for n in names})
        if task.get("tool_frames") and not lv0:                           # 任务自带的抓取姿态(比如斜着夹把手)
            tools.update(task["tool_frames"](cl, s, obj))
        cl.extra_frames.update({**obj, **tools})
        return {"base": (np.eye(3), np.zeros(3)), "start": (np.eye(3), p0), "start_tool": (R0, p0), "tool": (s["R"], s["p"]), **task.get("frames", {}), **obj, **tools}

    def held_object(s: dict, frames: dict):
        g = s["gripper"]
        if not (g["width"] > 0.004 and g["force"] > 5.0 and g["target_width"] < 0.01):
            return None
        d = {n: float(np.linalg.norm(frames[f"object:{n}"][1] - s["p"])) for n in grasp_names}
        n = min(d, key=d.get)
        return n if d[n] < 0.04 else None

    z_table = float(TABLE[1][2])

    def gap_below(n: str, frames: dict):
        """夹着的方块底面中心正下方多远有东西(m);什么都没有返回 None。"""
        gid = np.zeros(1, dtype=np.int32)
        pnt = frames[f"object:{n}"][1] - np.array([0.0, 0.0, half[n] + 0.0005])
        dist = mujoco.mj_ray(cl.m, cl.d, pnt, np.array([0.0, 0.0, -1.0]), None, 1, mujoco.mj_name2id(cl.m, mujoco.mjtObj.mjOBJ_BODY, n), gid)
        return None if dist < 0 or pnt[2] - dist < z_table - 0.02 else float(dist)

    def fallen(frames: dict) -> list:
        return [n for n in names if frames[f"object:{n}"][1][2] < z_table - 0.05]

    def touching(held) -> dict:
        """夹爪 / 手臂此刻碰着什么(夹着的那个不算):名字 -> 压力 N。"""
        found, w = {}, np.zeros(6)
        for i in range(cl.d.ncon):
            c = cl.d.contact[i]
            if is_robot[c.geom1] == is_robot[c.geom2]:
                continue
            nm = mujoco.mj_id2name(cl.m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2 if is_robot[c.geom1] else c.geom1)) or ""
            base = nm[:-5] if nm.endswith("_geom") else nm
            if base == held or (held in extras and base.startswith(held)):
                continue
            label = label_of(nm)
            mujoco.mj_contactForce(cl.m, cl.d, i, w)
            found[label] = found.get(label, 0.0) + abs(float(w[0]))
        return {k_: v for k_, v in found.items() if v > 1.0}

    def extra_message(s: dict, frames: dict) -> str:
        L = ["", "## 现场的补充信息"]
        h = held_object(s, frames)
        g = s["gripper"]
        L.append("夹爪里:" + (f"夹着 object:{h}(TCP 离它的中心 {np.linalg.norm(frames[f'object:{h}'][1] - s['p']) * 1000:.0f} mm)" if h else
                             "合上了,但没有夹着任何物体" if g["target_width"] < 0.01 else "张开着,没有夹东西"))
        if lv3:
            hit = touching(h)
            L.append("接触:" + ("、".join(f"夹爪 / 手臂压在 {k_} 上(约 {v:.0f} N)" for k_, v in sorted(hit.items(), key=lambda kv: -kv[1])) if hit else "夹爪和手臂没有碰着别的东西"))
        L.append(f"TCP 在 surface:table 坐标下 {np.round(to_table(s['p']), 4).tolist()}(z 是离桌面的高度)")
        L.append("各物体(surface:table 坐标下的中心,m;z 是中心离桌面的高度):")
        for n in names:
            R_o, p_o = frames[f"object:{n}"]
            rel = s["p"] - p_o
            L.append(f"- object:{n}:{np.round(to_table(p_o), 4).tolist()},{shape[n]};TCP 离它的中心 水平 {np.linalg.norm(rel[:2]) * 1000:.0f} mm、"
                     f"竖直 {rel[2] * 1000:+.0f} mm" + ("" if lv0 else f";现在的工具姿态和 grasp:{n} 相差 {ang(frames[f'grasp:{n}'][0], s['R']):.1f}°"))
        for n in extras:
            rel = s["p"] - frames[f"object:{n}"][1]
            L.append(f"- object:{n}(能夹):{np.round(to_table(frames[f'object:{n}'][1]), 4).tolist()};TCP 离它的中心 水平 {np.linalg.norm(rel[:2]) * 1000:.0f} mm、"
                     f"竖直 {rel[2] * 1000:+.0f} mm" + ("" if lv0 else f";现在的工具姿态和 grasp:{n} 相差 {ang(frames[f'grasp:{n}'][0], s['R']):.1f}°"))
        for k_ in frames:
            if k_.startswith("object:") and k_.split(":", 1)[1] not in grasp_names:
                rel = s["p"] - frames[k_][1]
                L.append(f"- {k_}(只是一个位置,不能夹):{np.round(to_table(frames[k_][1]), 4).tolist()};TCP 离它 水平 {np.linalg.norm(rel[:2]) * 1000:.0f} mm、竖直 {rel[2] * 1000:+.0f} mm")
        if task.get("facts") and not lv0:
            L.extend(task["facts"](cl, s, frames))
        return "\n".join(L)

    def tcp_goal(spec: dict, frames: dict, s: dict):
        """这份规格里各个 pos 的 target 合起来,TCP 最后要去哪(基座系);没写的轴保持现在的值。没有位置目标返回 None。"""
        goal, found = s["p"].copy(), False
        for t in spec.get("terms", []):
            if isinstance(t, dict) and t.get("attr") == "pos" and t.get("mode") == "target" and t.get("point") is None and t.get("frame") in frames and not t.get("path"):
                try:
                    Rf, pf = frames[t["frame"]]
                    local = Rf.T @ (goal - pf)
                    for a, v in zip(t.get("axes", []), np.atleast_1d(np.asarray(t.get("target"), dtype=float))):
                        local["xyz".index(a)] = float(v)
                    goal, found = pf + Rf @ local, True
                except Exception:                                         # noqa: BLE001
                    pass
        return goal if found else None

    def path_reason(spec: dict, frames: dict, s: dict):
        """规划器不避障:TCP 从现在的位置直线走到目标,途中手指 / 夹着的物体会不会碰到别的物体(所有位姿都已知,程序直接算)。"""
        goal = tcp_goal(spec, frames, s)
        if goal is None or float(np.linalg.norm(goal[:2] - s["p"][:2])) < 0.02:      # 没有位置目标,或者基本是竖直移动:不查
            return None
        h = held_object(s, frames)
        if h is not None and h not in names:                                      # 夹着的不是方块(比如抽屉把手):这个检查不适用
            return None
        z_tab = float(TABLE[1][2])
        for n in names:
            if n == h:
                continue
            c, top = frames[f"object:{n}"][1], float(frames[f"object:{n}"][1][2] + half[n])
            r = half[n] * 1.42 + (half[h] * 1.42 + 0.005 if h else 0.05)            # 张开的两指各离 TCP 4 cm,再加手指的厚度
            for u in np.linspace(0.0, 1.0, 41):
                q = s["p"] + u * (goal - s["p"])
                low = float(q[2]) - (half[h] if h else 0.012)                       # 手指尖 / 夹着的方块的最低处
                d_xy = float(np.linalg.norm(q[:2] - c[:2]))
                if d_xy < r and low < top + 0.008:
                    return (f"这份规格会让 TCP 沿直线从 surface:table 下 {np.round(to_table(s['p']), 3).tolist()} 移到 {np.round(to_table(goal), 3).tolist()}"
                            f"(水平 {np.linalg.norm(goal[:2] - s['p'][:2]) * 100:.0f} cm)。途中经过 object:{n} 旁边(离它的中心水平 {d_xy * 1000:.0f} mm)时,"
                            f"{'夹着的 object:' + h if h else '手指'}的最低点离桌面只有 {(low - z_tab) * 100:.1f} cm,而 object:{n} 的顶面离桌面 {(top - z_tab) * 100:.1f} cm:会碰到它"
                            f"(规划器不会自己绕开)。先竖直抬高(x、y 不变)到最低点高过它 1 cm 以上,平移到目标正上方,再竖直下降。")
        return None

    def check_spec(spec: dict, frames: dict, s: dict):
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
                            f"现成的:" + "、".join(k_ for k_ in frames if k_.startswith("grasp")) + ";保持这一刻的姿态用 tool;工具竖直朝下、不转用 start_tool")
        return path_reason(spec, frames, s) if (args.path_check or lv3) else None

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

    records, notes, last, calls, done, aborted, misses, done_fails, first_done_ok = [], [], None, 0, False, None, 0, 0, None
    while not done and aborted is None:
        if calls >= args.max_calls:
            aborted = "调用次数用完"; break
        if cl.t >= args.max_sim:
            aborted = "仿真时间用完"; break
        s = snapshot()
        frames = all_frames(s)
        s["frames"] = frames
        if last is not None:
            last["notes"], notes = notes, []
        if mem["init"] is None:
            mem["init"] = {n: frames[f"object:{n}"][1].copy() for n in grasp_names}
            mem["scalars"] = {k_: float(v[0](cl)) for k_, v in tracked.items()}
        def verdict_message() -> str:
            """只给 Qwen(llm.system_suffix 非空):程序按此刻实测算的任务判定,逐条列出;全部满足就让它写 done(原版评测本来就是每步判定、一满足就结束)。"""
            if not getattr(llm, "system_suffix", ""):
                return ""
            try:                                                           # 第一次问的时候还没有记录(日志是空的),判定算不出来
                cs = [c for c in task["check"](cl.arrays(), ctx) if not str(c["label"]).startswith("(仅记录")]
            except Exception:                                              # noqa: BLE001
                return ""
            bad = [c for c in cs if not c["ok"]]
            return "\n## 任务判定(程序按此刻实测算的)\n" + ("全部满足:现在就写 \"done\": true,不要再碰任何物体。" if not bad else
                                                   "还没满足:" + ";".join(f"{c['label']}(现在 {c['value']})" for c in bad) + "。已经满足的不要再动。")

        msg = state_message(task["text"], calls, args.max_calls, cl.t, s, frames, last).replace(
            "\n写出下一个窗口的规格。", extra_message(s, frames) + (memory_message(frames) if lv4 else "") + verdict_message() + "\n\n写出下一份规格。")
        reply = llm.ask(system, msg)
        calls += 1
        spec, err = (None, reply["error"]) if reply["error"] else parse_reply(reply["text"])
        rec = {"call": calls, "t": cl.t, "latency_s": reply["latency_s"], "prompt": msg, "reply": reply["text"], "error": err, "usage": reply.get("usage"), "spec": spec}
        records.append(rec)
        why = check_spec(spec, frames, s) if spec is not None else None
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
        if spec.get("done"):                                               # 写了 done:先按【现在】的实测状态核对;通过就结束,这一份规格不再执行
            checks = task["check"](cl.arrays(), ctx)
            ok_now = all(c["ok"] for c in checks)
            if first_done_ok is None:
                first_done_ok = ok_now
            if ok_now:
                done = True
                rec.update({"accepted": True, "kind": "done"})
                print(f"   [{calls:>2}] t={cl.t:5.1f}s LLM {reply['latency_s']:4.1f}s 写了 done,核对通过:结束", flush=True)
                break
            done_fails += 1
            notes.append("你写了 done,但按任务的判定还没完成:" + ";".join(f"{c['label']}(现在 {c['value']})" for c in checks if not c["ok"]) + "。继续做。")
            remember("你写了 done,核对没通过:" + ";".join(f"{c['label']}(当时 {c['value']})" for c in checks if not c["ok"]))
            if done_fails >= 4:
                aborted = "四次写 done 但任务没完成"
        own = [t for t in spec["terms"] if isinstance(t, dict)]
        extra_terms, told = guards(own, s)
        h_before = held_object(s, frames)
        # 夹爪指令先过检查(和真机流程一样):已经是这个状态就不重复;合爪要求手臂停稳、TCP 已经在某个物体的中心上、姿态对着它的侧面。
        # 2026-10-05 第一遍:它把「下降到方块中心」和合爪写在同一份规格里,夹爪在方块上方 5 cm 就合上了,合着的手指再压下去把方块挤飞。
        gcmd = spec.get("gripper")
        n_close = None
        if isinstance(gcmd, dict) and "width" in gcmd:
            want_open, is_open = float(gcmd["width"]) >= 0.04, s["gripper"]["target_width"] > 0.04
            if want_open == is_open:
                gcmd = None
            elif lv0:                                                      # 第零档:夹爪指令照写的执行,不检查
                pass
            elif want_open and lv4 and h_before in names and (gap_below(h_before, frames) is None or gap_below(h_before, frames) > 0.015):
                gap = gap_below(h_before, frames)
                why_open = (f"object:{h_before} 的正下方什么都没有(它在桌子外面,或者悬在抽屉、桌面之外)" if gap is None else
                            f"object:{h_before} 的底面离它正下方的支撑面还有 {gap * 100:.1f} cm(要在 1.5 cm 以内)")
                notes.append(f"张爪指令没有执行:{why_open}。现在它的中心在 surface:table 下 {np.round(to_table(frames[f'object:{h_before}'][1]), 3).tolist()}"
                             f"(z 是离桌面的高度)。检查你的位置目标用的是哪个坐标系;先把它降到支撑面上再松。这一份规格里的运动照常执行了。")
                remember(f"张爪没执行:{why_open}")
                gcmd = None
            elif not want_open:
                speed = float(np.linalg.norm(s["v"][:3]))
                n_ = min(grasp_names, key=lambda n: float(np.linalg.norm(frames[f"object:{n}"][1] - s["p"])))
                rel = s["p"] - frames[f"object:{n_}"][1]
                d_ang = min(ang(frames[k_][0], s["R"]) for k_ in (f"grasp:{n_}", f"grasp2:{n_}") if k_ in frames)
                n_close = n_
                if speed > 0.015 or np.linalg.norm(rel[:2]) > 0.010 or abs(rel[2]) > 0.008 or d_ang > 8.0:
                    n_close = None
                    notes.append(f"合爪指令没有执行:合爪的那一刻手臂要已经停稳,TCP 要已经在物体的中心上。现在手臂速度 {speed * 1000:.0f} mm/s,TCP 离最近的 object:{n_} 的中心 "
                                 f"水平 {np.linalg.norm(rel[:2]) * 1000:.0f} mm、竖直 {rel[2] * 1000:+.0f} mm(要在 10 mm、8 mm 以内),姿态和 grasp:{n_} 相差 {d_ang:.1f}°(要在 8° 以内)。"
                                 f"这一份规格里的运动照常执行了;到位停稳之后再单独发合爪。")
                    gcmd = None
                    remember(f"合爪没执行(TCP 离 object:{n_} 水平 {np.linalg.norm(rel[:2]) * 1000:.0f} mm、竖直 {rel[2] * 1000:+.0f} mm,姿态差 {d_ang:.0f}°,速度 {speed * 1000:.0f} mm/s)")
        else:
            gcmd = None
        # 夹着(或正要夹)连在别的东西上的物体(比如抽屉把手)时,放宽接触保护;模型自己写了力项就不动
        if not lv0 and (h_before in extras or n_close in extras) and task.get("hold_guard") and not any(t.get("level") == "tcp_force" for t in own):
            extra_terms.append({"id": "_guard", "level": "tcp_force", "attr": "force_norm", "frame": "tool", "mode": "upper", "ub": float(task["hold_guard"]),
                                "sigma": 1.0, "penalty": "hard"})
        pos_before = {n: frames[f"object:{n}"][1].copy() for n in grasp_names}
        hits.clear()
        n_trips = len(cl.guard_trips)
        if lv3:
            mujoco.mj_step = watched_step
        w = cl.step_window({"intent": spec.get("intent") or "", "terms": own + extra_terms, **({"gripper": gcmd} if gcmd is not None else {})})
        wrec = {"accepted": w["accepted"], "reason": w["reason"], "rejected_terms": [x for x in (w["rejected_terms"] or []) if not str(x[0]).startswith("_")], "warnings": w["warnings"]}
        rec.update(wrec)
        if not w["accepted"]:
            mujoco.mj_step = mj_step0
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
        n_win = 1
        for i in range(11):                                                # 最多再沿用 11 个窗口(共 6 s),停稳了就提前回来;动了夹爪至少等 1 s
            v = cl.log["v"][-1]
            if np.linalg.norm(v[:3]) < 0.004 and np.linalg.norm(v[3:]) < 0.02 and not (grip_cmd and i < 2):
                break
            cl.step_window(None); n_win += 1
        mujoco.mj_step = mj_step0
        s2 = snapshot()
        f2 = all_frames(s2)
        h_after = held_object(s2, f2)
        bumped = hits_during({h_before, h_after}) if lv3 else {}
        trips = cl.guard_trips[n_trips:]
        if trips:
            who = "、".join(f"{k_}(最大约 {v:.0f} N)" for k_, v in sorted(bumped.items(), key=lambda kv: -kv[1])) or "(没认出是什么)"
            notes.append(f"接触保护触发了:这一份规格执行到一半,机械臂撞上了 {who},合力超过 {trips[0]['limit']:.0f} N,已原地停住。朝那个方向已经被挡住:"
                         f"继续往那边走不动,要先往回退开 1 cm 以上,再换一条不碰它的路。撞的时候 TCP 在 surface:table 下 {np.round(to_table(s2['p']), 3).tolist()} 附近。")
        elif bumped:
            notes.append("这一份规格执行期间机械臂碰到过:" + "、".join(f"{k_}(最大约 {v:.0f} N)" for k_, v in sorted(bumped.items(), key=lambda kv: -kv[1])) + "。")
        if grip_cmd:
            g2 = s2["gripper"]
            if g2["target_width"] < 0.01:
                notes.append(f"合爪完成:夹住了 object:{h_after}。" if h_after else "合爪完成:没有夹住任何物体(手指之间是空的,或者物体不在两指中间)。先张开夹爪。")
            else:
                notes.append("夹爪已张开" + (f";object:{h_before} 已经松开。" if h_before else "。"))
        elif h_before and not h_after:
            notes.append(f"注意:object:{h_before} 刚才还夹着,现在不在手里了(滑掉或者被碰掉了)。")
        # —— 工作记忆:这一步之后,按实测的位姿记下发生了什么
        tb = lambda x: np.round(to_table(x), 3).tolist()
        if grip_cmd and s2["gripper"]["target_width"] < 0.01:
            remember(f"合爪:夹住了 object:{h_after}(当时它在 {tb(f2[f'object:{h_after}'][1])})" if h_after else "合爪:没有夹住任何东西")
        elif grip_cmd:
            remember(f"张爪:松开了 object:{h_before},它停在 {tb(f2[f'object:{h_before}'][1])}" if h_before else "张爪(手里本来就没有东西)")
        elif h_before and not h_after:
            remember(f"object:{h_before} 从手里掉了,现在在 {tb(f2[f'object:{h_before}'][1])}")
        elif h_before and h_after == h_before and np.linalg.norm(f2[f"object:{h_before}"][1] - pos_before[h_before]) > 0.01:
            remember(f"夹着 object:{h_before} 从 {tb(pos_before[h_before])} 移到了 {tb(f2[f'object:{h_before}'][1])}")
        gone = fallen(f2)
        for n in grasp_names:                                               # 没夹着却动了:被碰到了
            dn = float(np.linalg.norm(f2[f"object:{n}"][1] - pos_before[n]))
            if n not in (h_before, h_after) and dn > 0.008 and n not in gone:
                remember(f"object:{n} 没被夹着却动了 {dn * 100:.1f} cm(被碰到了),现在在 {tb(f2[f'object:{n}'][1])}")
        for k_, (fn, unit, step) in tracked.items():
            v_ = float(fn(cl))
            if abs(v_ - mem["scalars"][k_]) > step:
                remember(f"{k_}:从 {mem['scalars'][k_]:.1f} 变成 {v_:.1f} {unit}")
                mem["scalars"][k_] = v_
        if trips:
            remember("接触保护触发:机械臂撞上了 " + ("、".join(f"{k_}(约 {v:.0f} N)" for k_, v in bumped.items()) or "某个东西") + f",停在 TCP {tb(s2['p'])}(当时的意图:{spec.get('intent') or '?'})")
        elif bumped:
            remember("执行期间碰到过 " + "、".join(f"{k_}(约 {v:.0f} N)" for k_, v in bumped.items()) + f"(意图:{spec.get('intent') or '?'})")
        hit_now = touching(h_after) if lv3 else {}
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
    log = cl.arrays()
    checks = task["check"](log, ctx)
    ok = all(c["ok"] for c in checks)
    print(f"   ⇒ {'成功' if ok else '失败'}" + (f"(中止:{aborted})" if aborted else "") + f";调用 {calls} 次,仿真 {cl.t:.0f} s,自报完成 {done},误报 done {done_fails} 次", flush=True)
    for c in checks:
        print(f"      {'✓' if c['ok'] else '✗'} {c['label']}:{c['value']}", flush=True)
    lats = [r["latency_s"] for r in records if r.get("latency_s")]
    result = {"task": name, "robotwin_task": tname, "seed": seed, "text": task["text"], "source": "llm_tools", "model": args.model, "success": ok, "aborted": aborted,
              "claimed_done": done, "first_done_correct": first_done_ok, "done_fails": done_fails, "llm_calls": calls, "sim_time_s": cl.t, "windows": len(cl.windows),
              "checks": checks, "latency_s": lats, "specs_rejected": sum(1 for r in records if r.get("accepted") is False), "scene": task.get("scene"),
              "meta": task.get("meta"), "level": args.level, "memory_events": mem["events"], "records": records}
    dump = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    (out / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=dump), encoding="utf-8")
    np.savez_compressed(out / f"{name}_log.npz", **{k_: log[k_][::5] for k_ in ("t", "q", "p", "p_ref", "v", "R", "qpos", "F", "grip", "watch")})
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default=",".join(BUILDERS), help="可选:" + "、".join(TASKS))
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--model", default=cost_llm_model(), help="代价生成模型；默认读取项目 COST_LLM_MODEL；gpt-* 使用官方 OpenAI")
    ap.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True, help="Qwen / DeepSeek 先推理再回答(默认开;关思考的 Qwen 和 DeepSeek 都做不了多步任务)")
    ap.add_argument("--key-file", type=Path, default=None)
    ap.add_argument("--min-interval", type=float, default=2.0, help="两次调用之间至少隔多少秒")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--max-calls", type=int, default=90, help="每个回合最多问多少次")
    ap.add_argument("--max-sim", type=float, default=300.0, help="每个回合最多多少秒仿真时间")
    ap.add_argument("--device", default=None)   # None = cost_layers.default_device()
    ap.add_argument("--path-check", action="store_true", help="规格交给规划器之前,先算 TCP 的直线路径会不会碰到别的物体,会就拒绝并说明(规划器不避障)")
    ap.add_argument("--level", type=int, default=3, choices=[0, 2, 3, 4],
                    help="0 = 不给任何技能(对照);2 = 第二版的工具(tools_flashlite_v2 那一批);3 = 再加接触报告、第二种抓取朝向、直线路径预检;4 = 再加程序实时更新的工作记忆")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    from cost_layers import default_device
    args.device = args.device or default_device()
    out = args.out or Path(__file__).parent / "results" / "robotwin" / f"{time.strftime('%Y%m%d_%H%M%S')}_tools_{args.model}"
    out.mkdir(parents=True, exist_ok=True)
    llm = make_llm(args.model, thinking=args.thinking, timeout_s=args.timeout, min_interval=args.min_interval, key_file=args.key_file)
    if args.model.lower().startswith(('qwen', 'cosmos')) and not os.environ.get('QWEN_NO_RULES'):   # 仿真里给 Qwen 的硬规则(2026-10-08;设 QWEN_NO_RULES=1 关掉做对照)
        from cost_layers.prompt_qwen import QWEN_SIM_RULES
        llm.system_suffix = QWEN_SIM_RULES
    (out / "system_prompt.txt").write_text(SYSTEM_PROMPT + TOOLS_DOC + (TOOLS_DOC_3 if args.level >= 3 else "") + (TOOLS_DOC_4 if args.level >= 4 else ""), encoding="utf-8")
    results = []
    dump = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
    try:
        for tname in [t.strip() for t in args.tasks.split(",") if t.strip()]:
            for seed in [int(x) for x in args.seeds.split(",")]:
                t0 = time.time()
                r = run_episode(tname, seed, llm, args, out)
                r["wall_s"] = time.time() - t0
                results.append(r)
                (out / "summary.json").write_text(json.dumps([{k: v for k, v in x.items() if k != "records"} for x in results], ensure_ascii=False, indent=1, default=dump), encoding="utf-8")
    except QuotaExhausted as e:
        print(f"\n大模型的限额 / 余额用完,停止:{str(e)[:200]}", flush=True)
    print(f"\n=== 汇总(新流程,模型 {args.model},共调用 {llm.calls} 次)===")
    for r in results:
        bad = ";".join(c["label"][:18] for c in r["checks"] if not c["ok"])
        print(f"  {r['task']:<28} {'成功' if r['success'] else '失败'}  调用 {r['llm_calls']:>3}  仿真 {r['sim_time_s']:>4.0f} s  被拒 {r['specs_rejected']:>2}  误报 done {r['done_fails']}  "
              f"用时 {r['wall_s'] / 60:.1f} min" + (f"  中止:{r['aborted']}" if r["aborted"] else "") + (f"  未过:{bad}" if bad else ""))
    print(f"\n记录在 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
