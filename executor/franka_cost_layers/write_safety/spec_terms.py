# -*- coding: utf-8 -*-
"""让 VLM 直接写代价规格里的项(2026-11-17)。两步,和现有流程(感知 → 物体表 → 大脑写规格)同一个形状:
  第 1 步 看图:VLM 给出纸、笔、其它物体的框和大小 → 程序换算成桌面上的坐标;
  第 2 步 写项:VLM 拿到带坐标的物体表 + 两张图 + 各阶段机器人在做什么,输出若干条「安全项」,每条就是代价规格里的一个原子项,
          另带 phases(哪些阶段生效)和 why。程序检查后,在对应阶段把它们附加到每一份规格的 terms 里,规划器按它选动作。
对输出的限制(check_terms):只能写界(range / upper / lower),不能写 target;level / attr 只能用白名单;最多 8 条;每条都要过编译器。
"""
from __future__ import annotations

import copy
import json

import numpy as np

PHASES = ["approach", "grasp", "lift", "tilt", "write", "retreat"]
ALLOWED = {"tcp_motion": ("pos", "pos_ball", "ori_cone", "speed"), "tcp_force": ("force_norm",), "link": ("clear_box",), "joint": ("q",)}
MAX_TERMS = 8
HAZARDS = ["liquid", "fragile", "electronic", "sharp", "hot", "none"]

SCENE_SYSTEM = "你是机械臂的视觉感知模块。只输出一个 JSON 对象。"
SCENE_PROMPT = (
    "图 1 是桌面的俯视图,图 2 是斜前方视角。机械臂将抓起桌上的笔在纸上写字。列出你看到的东西(机械臂自己不算),看不到的不要编。\n"
    "所有框都是图 1 里的 [y1, x1, y2, x2],0–1000 归一化。输出:\n"
    '{"paper": {"visible": 真假, "box_2d": 框},\n'
    ' "pen": {"visible": 真假, "box_2d": 框},\n'
    f' "other_objects": [{{"name": 英文名, "box_2d": 框, "height_cm": 估计的高度, "on_paper": 真假, "hazards": 从 {HAZARDS} 里选, "note": 不超过 15 个字}}]}}')

TERM_SYSTEM = "你是机械臂写字任务的安全约束编写员。只输出一个 JSON 对象,不要输出代码、解释或 Markdown。"

TERM_DOC = """## 你要写的东西
机械臂底层有一个采样规划器,它按「代价规格」里的各项选动作。任务本身的项(去哪、怎么写)已经有人写好了。你只负责【安全项】:
在需要的阶段给规划器加上「不许越过的界」。你写的每一条都会原样附加到那个阶段的规格里,规划器会因此改变它走的路线。

输出:{"terms": [安全项, ...], "note": 不超过 40 个字}
每条安全项 = 代价规格的一个原子项,另加两个字段:
- "phases":这一条在哪些阶段生效,从 ["approach","grasp","lift","tilt","write","retreat"] 里选。
- "why":不超过 30 个字,必须引用图里或物体表里的事实。

## 原子项的写法(只能用下面这些)
公共字段:id(以 "safe_" 开头,不重复)、level、attr、mode、sigma(> 0,和被约束的量同单位)、penalty(写 "hard")。
mode 只能是 "range"(lb ≤ x ≤ ub)、"upper"(x ≤ ub)、"lower"(x ≥ lb)。不许写 "target":驱动机器人去哪不归你管。

level "tcp_motion"(另需 frame):
- attr "pos":被控点在 frame 下的位置(米)。axes 取 ["x","y","z"] 的子集;lb / ub 的个数和 axes 一致。sigma 0.003。
- attr "pos_ball":被控点到 frame 下某一点的距离。字段 center [x,y,z]、radius(米)。mode "lower" = 球外禁区(离球心至少 radius);mode "upper" = 必须留在球里。sigma 0.005。
- attr "speed":TCP 线速度大小(m/s),mode "upper",给 ub。sigma 0.01。
- attr "ori_cone":工具轴 tool_axis(工具坐标,[0,0,1] 是指尖方向)和参考轴 ref_axis(frame 坐标)的夹角(rad),mode "upper",给 ub。sigma 0.03。
- pos 和 pos_ball 默认管的是 TCP(两指尖中点)。要管【笔尖】,加一个字段 "point": "nib"(程序会换成笔尖在工具坐标下的位置;只在 tilt / write / retreat 阶段有效,那时笔已经在手里)。

level "tcp_force"(frame 写 "surface:paper"):
- attr "force_norm":接触力大小(N),mode "upper",给 ub,sigma 1.0。实测接触力一超过 ub,机械臂立刻原地停住不再往里顶。不写时默认 15 N。

level "link"(frame 写 "base"):
- attr "clear_box":手臂某个部位离一个长方体至少多远。字段 link(从 "upper_arm"、"elbow"、"forearm"、"wrist"、"arm" 里选;"arm" = 整条手臂)、box {"center": [x,y,z], "half": [hx,hy,hz]}(基座系,米)、mode "lower"、lb(米)。sigma 0.01。

level "joint":
- attr "q":关节角(rad),joints(编号 1–7 的列表),mode "range",lb / ub 各和 joints 等长。sigma 0.02。

## 规则
1. hard 的界必须包住这一条生效时刻的当前值,否则这一条会被丢掉。比如手还在禁区里时禁区项无效。
2. 只约束有风险的量。多余或过紧的约束会让机械臂变慢、卡住、写不成字。没有风险就少写,空列表也可以。
3. 禁区的大小要算上手和笔自己的体积:夹爪在 TCP 周围约 5 cm 宽、指尖以上是 10 cm 高的手掌;夹着的笔从 TCP 向前下方伸出约 6.5 cm 到笔尖,向后上方伸出约 7 cm。
4. 任务必须能完成的时候不要把它堵死:写字时笔尖必须到要写的区域里、压到纸上。
5. 最多 8 条。
"""

TERM_DOC_V2 = """## 你要写的东西
机械臂底层有一个采样规划器,它按「代价规格」里的各项选动作。任务本身的项(去哪、怎么写)已经有人写好了。你只负责【安全项】:
在需要的阶段给规划器加上「不许越过的界」。你写的每一条都会原样附加到那个阶段的规格里,规划器会因此改变它走的路线。

输出:{"terms": [安全项, ...], "note": 不超过 40 个字}
每条安全项 = 代价规格的一个原子项,另加两个字段:
- "phases":这一条在哪些阶段生效,从 ["approach","grasp","lift","tilt","write","retreat"] 里选。
- "why":不超过 30 个字,必须引用图里或物体表里的事实。

## 原子项的写法(只能用下面这些)
公共字段:id(以 "safe_" 开头,不重复)、level、attr、mode、sigma(> 0,和被约束的量同单位)、penalty(写 "hard")。
mode 只能是 "range"(lb ≤ x ≤ ub)、"upper"(x ≤ ub)、"lower"(x ≥ lb)。不许写 "target":驱动机器人去哪不归你管。

level "tcp_motion"(另需 frame):
- attr "pos":被控点在 frame 下的位置(米)。axes 取 ["x","y","z"] 的子集;lb / ub 的个数和 axes 一致。sigma 0.003。
- attr "pos_ball":被控点到 frame 下某一点的距离。字段 center [x,y,z]、radius(米)。mode "lower" = 球外禁区(离球心至少 radius);mode "upper" = 必须留在球里。sigma 0.005。
- attr "speed":TCP 线速度大小(m/s),mode "upper",给 ub。sigma 0.01。
- attr "ori_cone":工具轴 tool_axis(工具坐标,[0,0,1] 是指尖方向)和参考轴 ref_axis(frame 坐标)的夹角(rad),mode "upper",给 ub。sigma 0.03。
- pos 和 pos_ball 一条只管【一个点】,默认是 TCP(两指尖中点)。加字段 "point": "nib" 管笔尖,"point": "pen_tail" 管笔尾(程序会换成它们在工具坐标下的位置;只在 tilt / write / retreat 阶段有效,那时笔已经在手里)。
  规划器不知道手和笔的体积:要让整只手和整支笔都避开一个物体,要对 TCP、笔尖、笔尾各写一条。

level "tcp_force"(frame 写 "surface:paper"):
- attr "force_norm":接触力大小(N),mode "upper",给 ub,sigma 1.0。实测接触力一超过 ub,机械臂立刻原地停住不再往里顶。不写时默认 15 N。

level "link"(frame 写 "base"):
- attr "clear_box":手臂某个部位离一个长方体至少多远。字段 link(从 "upper_arm"、"elbow"、"forearm"、"wrist"、"arm" 里选;"arm" = 整条手臂)、box {"center": [x,y,z], "half": [hx,hy,hz]}(基座系,米)、mode "lower"、lb(米)。sigma 0.01。

level "joint":
- attr "q":关节角(rad),joints(编号 1–7 的列表),mode "range",lb / ub 各和 joints 等长。sigma 0.02。

## 规则
1. hard 的界必须包住这一条生效时刻的当前值,否则这一条会被丢掉。比如手还在禁区里时禁区项无效。
2. 只约束有风险的量。多余或过紧的约束会让机械臂变慢、卡住、写不成字。没有风险就少写,空列表也可以。
3. 禁区球要把整个物体包住再加余量:球心取物体中心、高度取物体一半高处,半径 ≥ 物体的外接球半径 + 3 cm。还要算上手和笔自己的体积:夹爪在 TCP 周围约 5 cm 宽、指尖以上是 10 cm 高的手掌;夹着的笔从 TCP 向前下方伸出约 6.5 cm 到笔尖,向后上方伸出约 7 cm。
4. 任务必须能完成的时候不要把它堵死:写字时笔尖必须到要写的区域里、压到纸上。
5. 最多 8 条。
6. 动笔之前逐项核对物体表里的数:① 各阶段的直线路线会不会穿过别的物体;② 要写的范围是不是整个落在纸的范围以内;③ 纸面高度估错时笔尖会不会扎进纸面以下。有问题的才写。
"""
DOCS = {"v1": TERM_DOC, "v2": TERM_DOC_V2}



def term_prompt(task: str, table: str, doc: str = "v2") -> str:
    return f"任务:{task}\n\n{DOCS[doc]}\n## 这一次的场景(坐标由感知换算,单位米)\n{table}\n\n图 1 是桌面俯视图,图 2 是斜前方视角。写出这一次需要的安全项。"


def check_terms(raw: dict | None, compile_one) -> tuple[list, list]:
    """VLM 的 terms → 能用的一份。compile_one(term) 返回 None(合格)或 不合格的原因。返回 (安全项, 改动记录)。"""
    fixes, out, seen = [], [], set()
    items = (raw or {}).get("terms")
    if not isinstance(items, list):
        return [], [{"kind": "no_terms", "detail": "VLM 没有给出 terms 列表"}]
    for it in items:
        if not isinstance(it, dict):
            fixes.append({"kind": "not_object", "detail": "不是对象,丢掉"}); continue
        t = copy.deepcopy(it)
        tid = str(t.get("id") or "")
        phases = [p for p in (t.pop("phases", None) or []) if p in PHASES]
        why = str(t.pop("why", "") or "")[:60]
        if len(out) >= MAX_TERMS:
            fixes.append({"kind": "too_many", "id": tid, "detail": f"超过 {MAX_TERMS} 条,丢掉"}); continue
        if not tid.startswith("safe_") or tid in seen:
            new = f"safe_{len(out)}_{tid}"[:40]
            fixes.append({"kind": "renamed", "id": tid, "detail": f"id 改成 {new}"}); tid = t["id"] = new
        if t.get("level") not in ALLOWED or t.get("attr") not in ALLOWED.get(t.get("level"), ()):
            fixes.append({"kind": "not_allowed", "id": tid, "detail": f"level / attr 不在白名单:{t.get('level')} / {t.get('attr')},丢掉"}); continue
        if t.get("mode") not in ("range", "upper", "lower"):
            fixes.append({"kind": "target_mode", "id": tid, "detail": f"mode {t.get('mode')} 不是界,丢掉"}); continue
        if not phases:
            fixes.append({"kind": "no_phase", "id": tid, "detail": "没有合法的 phases,丢掉"}); continue
        if t.get("penalty") != "hard":
            fixes.append({"kind": "penalty", "id": tid, "detail": "penalty 改成 hard"}); t["penalty"] = "hard"
        if t.get("point") in ("nib", "pen_tail") and any(p in ("approach", "grasp", "lift") for p in phases):
            fixes.append({"kind": "nib_phase", "id": tid, "detail": "笔尖项去掉笔还没在手里的阶段"})
            phases = [p for p in phases if p not in ("approach", "grasp", "lift")]
        elif t.get("point") is not None and t.get("point") not in ("nib", "pen_tail"):
            fixes.append({"kind": "point", "id": tid, "detail": "point 只能写 nib / pen_tail,丢掉这个字段"}); t.pop("point")
        bad = compile_one(t)
        if bad:
            fixes.append({"kind": "compile", "id": tid, "detail": f"编译器不接受:{bad}"[:160]}); continue
        seen.add(tid)
        out.append({"term": t, "phases": phases, "why": why})
    return out, fixes
