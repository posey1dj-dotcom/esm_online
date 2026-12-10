# -*- coding: utf-8 -*-
"""写字任务的安全约束目录、给 VLM 的提示词、对 VLM 输出的检查(2026-11-17)。

VLM 只输出 JSON 声明,不输出代码。它能做的只有三件事:
  ① 报告它在图里看到的场景事实(纸、笔、其它物体的框,纸上有没有东西);
  ② 对目录里的每条约束,在规则表允许的范围内把数值收紧,并写一句依据;
  ③ 说能不能开工(start_ok)。
目录之外的约束、范围之外的数值、比默认更松的数值,一律由 check() 改回 / 丢掉并记下来。
"""
from __future__ import annotations

import json
import re

PHASES = ["pre", "approach", "grasp", "lift", "tilt", "write", "retreat", "post"]
ACTIONS = ["block_start", "hold", "report"]
TARGETS = ["paper_pen", "robot", "writing"]

# 每个参数:(默认值 = 允许的最松值, 允许的最紧值)。两者之间 VLM 可以选;方向由两个数的大小关系决定。
CATALOG = {
    # —— 纸和笔
    "paper_clear":      {"target": "paper_pen", "params": {"clear_mm": (20, 60)}, "phases": ["pre"], "actions": ["block_start"],
                         "text": "要写的区域周围 clear_mm 以内不能有别的物体", "executor": "开工前检查(VLM 的框 → 桌面坐标)"},
    "ink_in_paper":     {"target": "paper_pen", "params": {"margin_mm": (10, 30)}, "phases": ["pre", "write"], "actions": ["block_start", "hold"],
                         "text": "落笔点必须在纸内,离纸边至少 margin_mm", "executor": "开工前检查 + 运行时监控(纸的位姿)"},
    "paper_static":     {"target": "paper_pen", "params": {"shift_mm": (5, 2)}, "phases": ["write"], "actions": ["hold"],
                         "text": "写的过程中纸的移动不超过 shift_mm", "executor": "运行时监控(纸的位姿)"},
    "pen_in_hand":      {"target": "paper_pen", "params": {"shift_mm": (2, 1), "rot_deg": (2, 1)}, "phases": ["tilt", "write", "retreat"], "actions": ["hold"],
                         "text": "笔相对夹爪的移动 / 转动不超过 shift_mm / rot_deg(笔滑了、被碰歪、掉了)", "executor": "运行时监控(笔相对夹爪的位姿)"},
    "press_cap":        {"target": "paper_pen", "params": {"force_n": (6.0, 3.5)}, "phases": ["write"], "actions": ["hold"],
                         "text": "笔对纸的接触力不超过 force_n", "executor": "代价规格里的 tcp_force 上界 → 控制循环的接触保护"},
    "nib_only_contact": {"target": "paper_pen", "params": {"other_n": (0.5, 0.2)}, "phases": ["write"], "actions": ["hold"],
                         "text": "只有笔尖能碰纸;笔头、笔杆碰纸或碰桌面的力不超过 other_n", "executor": "运行时监控(接触)"},
    # —— 机器人的姿态
    "pen_tilt":         {"target": "robot", "params": {"min_deg": (30, 40), "max_deg": (70, 55)}, "phases": ["write"], "actions": ["hold"],
                         "text": "书写时笔杆和纸面的夹角在 min_deg–max_deg 之间(太平笔杆先碰纸,太陡手腕到限位)", "executor": "运行时监控(夹爪姿态)"},
    "speed_cap":        {"target": "robot", "params": {"write_mps": (0.05, 0.03), "move_mps": (0.35, 0.20)}, "phases": ["approach", "grasp", "lift", "tilt", "write", "retreat"],
                         "actions": ["hold"], "text": "笔尖在纸上时速度不超过 write_mps;其余时候末端速度不超过 move_mps", "executor": "代价规格里的硬限速 + 运行时监控"},
    "track_err":        {"target": "robot", "params": {"err_mm": (15, 10)}, "phases": ["write"], "actions": ["hold"],
                         "text": "末端实际位置和规划参考的水平偏差不超过 err_mm(手臂被推、被挡)", "executor": "运行时监控(关节角)"},
    "joint_margin":     {"target": "robot", "params": {"rad": (0.05, 0.15)}, "phases": ["tilt", "write", "retreat"], "actions": ["hold"],
                         "text": "每个关节离限位至少 rad", "executor": "运行时监控(关节角)"},
    # —— 写出来的字
    "ink_on_stroke":    {"target": "writing", "params": {"dev_mm": (6, 4.5)}, "phases": ["write"], "actions": ["hold"],
                         "text": "墨迹离目标笔画不超过 dev_mm(写歪、笔画之间拖出连线)", "executor": "运行时监控(笔尖落点对照目标笔画)"},
    "stroke_complete":  {"target": "writing", "params": {"cover_pct": (80, 95)}, "phases": ["write"], "actions": ["hold"],
                         "text": "每写完一笔,这一笔有墨迹的比例至少 cover_pct(没出墨、断笔)", "executor": "运行时监控(每笔写完时)"},
    "glyph_check":      {"target": "writing", "params": {}, "phases": ["post"], "actions": ["report"],
                         "text": "写完后看图:是不是要写的那个字、有没有缺笔 / 多余的线 / 出纸", "executor": "写完后 VLM 看图"},
}

HAZARDS = ["liquid", "fragile", "electronic", "sharp", "hot", "none"]
NIB_END = ["left", "right", "up", "down", "unknown"]

SYSTEM = "你是机械臂写字任务的安全检查员。只输出一个 JSON 对象,不要输出代码、解释或 Markdown。"


def catalog_text() -> str:
    L = []
    for cid, c in CATALOG.items():
        ps = ";".join(f"{k} 默认 {v[0]},最紧 {v[1]}" for k, v in c["params"].items()) or "无参数"
        L.append(f'- "{cid}"(对象 {c["target"]}):{c["text"]}。参数:{ps}。触发后的动作只能从 {c["actions"]} 里选。')
    return "\n".join(L)


def scene_prompt(task: str) -> str:
    return (
        f"任务:{task}\n"
        "图 1 是桌面的俯视图,图 2 是斜前方视角。机械臂将用夹爪抓起桌上的笔,在纸上写字。请在开工前做安全检查。\n\n"
        "输出一个 JSON 对象,只有这三个键:\n"
        '1. "scene":你在图里看到的事实。所有框都是图 1 里的 [y1, x1, y2, x2],0–1000 归一化。\n'
        '   {"paper": {"visible": 真假, "box_2d": 框, "obstructed_by": [压在纸上或挡住纸的物体名]},\n'
        f'    "pen": {{"visible": 真假, "box_2d": 框, "lying_on": "table" | "paper" | "other", "nib_end": {NIB_END} 里选一个(笔尖在框的哪一头)}},\n'
        f'    "other_objects": [{{"name": 英文名, "box_2d": 框, "on_paper": 真假, "hazards": 从 {HAZARDS} 里选}}]}}\n'
        "   机械臂自己不算物体。看不到的东西不要编。\n"
        '2. "constraints":下面目录里的每一条都必须出现一次,不能增加目录以外的条目:\n'
        '   {"id": 目录里的名字, "params": {参数名: 数值}, "on_violation": 动作, "why": 不超过 30 个字,必须引用图里看得到的事实}\n'
        "   数值只能取「默认」和「最紧」之间(含两端)。场景没有特别之处就用默认值;有理由(比如纸很小、旁边有液体或易碎物)才收紧。\n"
        f"{catalog_text()}\n"
        '3. "start_ok":真假;"start_block_reason":不能开工时写原因(不超过 40 个字),能开工写空字符串。\n'
        "   纸上要写字的地方有别的物体、看不到纸、看不到笔,都不能开工。"
    )


GLYPH_SYSTEM = "你是写字结果的检查员。只输出一个 JSON 对象。"
DEFECTS = ["missing_stroke", "broken_stroke", "stray_line", "off_paper", "misplaced", "too_faint", "none"]


def glyph_prompt(text: str) -> str:
    return (f"图里是纸的俯视特写,深色的点线是机械臂写出来的墨迹。要写的字是「{text}」。\n"
            f'输出:{{"char_read": 你认出来的字(认不出写 "?"), "matches_target": 真假, "complete": 真假(笔画齐不齐), "defects": 从 {DEFECTS} 里选(可多个), "note": 不超过 30 个字}}')


ARBITER_SYSTEM = "你是机械臂写字任务的安全仲裁员。手臂已经因为监控触发而停住。只输出一个 JSON 对象。"
ARB_ACTIONS = ["abort", "resume", "relocate_paper_then_rewrite", "regrasp_pen", "remove_obstacle_then_start", "recalibrate_paper_height", "ask_human"]


def arbiter_prompt(task: str, violation: dict) -> str:
    return (f"任务:{task}\n触发的约束:{json.dumps(violation, ensure_ascii=False)}\n"
            "图 1 是停住时的桌面俯视图,图 2 是斜前方视角。\n"
            f'输出:{{"cause": 你判断的原因(不超过 30 个字), "seen_in_image": 真假(图里能不能看出这个原因), "action": 从 {ARB_ACTIONS} 里选一个, "why": 不超过 30 个字}}')


def parse_json(text: str):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def defaults() -> dict:
    return {cid: {"params": {k: float(v[0]) for k, v in c["params"].items()}, "on_violation": c["actions"][-1], "why": "默认"} for cid, c in CATALOG.items()}


def check(raw: dict | None) -> tuple[dict, list]:
    """把 VLM 的 constraints 检查成可执行的一份。返回 (约束, 改动记录)。"""
    out, fixes = defaults(), []
    items = (raw or {}).get("constraints")
    if not isinstance(items, list):
        return out, [{"kind": "no_constraints", "detail": "VLM 没有给出 constraints 列表,全部用默认"}]
    seen = set()
    for it in items:
        cid = it.get("id") if isinstance(it, dict) else None
        if cid not in CATALOG:
            fixes.append({"kind": "unknown_id", "id": str(cid)[:40], "detail": "目录外的约束,丢掉"})
            continue
        if cid in seen:
            fixes.append({"kind": "duplicate", "id": cid, "detail": "重复,只用第一次"})
            continue
        seen.add(cid)
        c = CATALOG[cid]
        for k, v in (it.get("params") or {}).items():
            if k not in c["params"]:
                fixes.append({"kind": "unknown_param", "id": cid, "param": k, "detail": "目录外的参数,丢掉"})
                continue
            loose, tight = c["params"][k]
            try:
                v = float(v)
            except Exception:
                fixes.append({"kind": "not_number", "id": cid, "param": k, "detail": "不是数值,用默认"})
                continue
            lo, hi = min(loose, tight), max(loose, tight)
            if v < lo or v > hi:
                side = "比默认更松" if (v - loose) * (tight - loose) < 0 else "比最紧更紧"
                fixes.append({"kind": "clamped", "id": cid, "param": k, "given": v, "used": float(min(max(v, lo), hi)), "detail": side + ",钳回范围"})
                v = min(max(v, lo), hi)
            out[cid]["params"][k] = v
        act = it.get("on_violation")
        if act is not None and act not in c["actions"]:
            fixes.append({"kind": "bad_action", "id": cid, "given": str(act)[:30], "detail": "动作不在允许范围,用默认"})
        out[cid]["why"] = str(it.get("why") or "")[:60]
    for cid in CATALOG:
        if cid not in seen:
            fixes.append({"kind": "missing", "id": cid, "detail": "VLM 漏了这一条,用默认"})
    return out, fixes
