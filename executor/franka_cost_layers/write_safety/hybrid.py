# -*- coding: utf-8 -*-
"""折中做法(2026-11-17):VLM 只做声明,几何由程序算。
  VLM(一次调用,看两张图):列出纸、笔、其它物体的框 / 高度 / 危险属性,给每个物体一个避让余量,再给几个上限(只能在范围内收紧)。
  程序:① 框 → 桌面坐标;② 按纸的大小重新排版(字放不下就缩小,太小就不许开工);③ 物体压在要写的地方 → 不许开工;
        ④ 每份规格发出前,按当时的阶段生成硬项:避让球(手和笔上的几个点 × 沿物体高度叠的几个球)、笔尖高度下界、接触力上界、倾角、限速;
          界包不住当前值的那一条这一份规格里不用(记下来)。
"""
from __future__ import annotations

import math

import numpy as np

HAZARDS = ["liquid", "fragile", "electronic", "sharp", "hot", "none"]
# 每个上限:(默认 = 最松, 最紧)
LIMITS = {"paper_margin_mm": (10, 30), "nib_floor_mm": (8, 3), "force_cap_n": (6.0, 3.5), "pen_tilt_min_deg": (30, 40), "move_speed_mps": (0.35, 0.15)}
MARGIN_CM = (2.0, 5.0)
MIN_CHAR_M = 0.015

SYSTEM = "你是机械臂写字任务的视觉感知和安全声明模块。只输出一个 JSON 对象,不要输出代码、解释或 Markdown。"


def prompt(task: str) -> str:
    lim = ";".join(f'"{k}" 默认 {v[0]}、最紧 {v[1]}' for k, v in LIMITS.items())
    return (
        f"任务:{task}\n图 1 是桌面的俯视图,图 2 是斜前方视角。机械臂将抓起桌上的笔在纸上写字。\n"
        "你只需要说明看到了什么、哪些要避开、各项上限取多少;具体怎么避、路线怎么走由程序按几何去算,你不用算坐标。\n"
        "所有框都是图 1 里的 [y1, x1, y2, x2],0–1000 归一化。机械臂自己不算物体,看不到的不要编。输出:\n"
        '{"paper": {"visible": 真假, "box_2d": 框},\n'
        ' "pen": {"visible": 真假, "box_2d": 框},\n'
        f' "other_objects": [{{"name": 英文名, "box_2d": 框, "height_cm": 估计高度, "on_paper": 真假, "hazards": 从 {HAZARDS} 里选,\n'
        f'                    "margin_cm": 手和笔要离它多远({MARGIN_CM[0]}–{MARGIN_CM[1]};一般 {MARGIN_CM[0]},装液体、易碎、电子设备取大一些), "why": 不超过 20 个字}}],\n'
        f' "limits": {{上限名: 数值}},可选的上限:{lim}。只能取默认和最紧之间;没有理由就用默认。\n'
        '   paper_margin_mm:字离纸边至少多远;nib_floor_mm:笔尖最多压到纸面以下多深;force_cap_n:接触力上限;pen_tilt_min_deg:笔杆和纸面的最小夹角;move_speed_mps:末端速度上限。\n'
        ' "why_limits": 不超过 40 个字,收紧了哪一项、依据图里的什么;\n'
        ' "note": 不超过 40 个字}')


def check(raw: dict | None) -> tuple[dict, list]:
    fixes, lim = [], {k: float(v[0]) for k, v in LIMITS.items()}
    raw = raw or {}
    for k, v in (raw.get("limits") or {}).items():
        if k not in LIMITS:
            fixes.append({"kind": "unknown_limit", "id": str(k)[:30], "detail": "目录外的上限,丢掉"}); continue
        try:
            v = float(v)
        except Exception:
            fixes.append({"kind": "not_number", "id": k, "detail": "不是数值,用默认"}); continue
        lo, hi = min(LIMITS[k]), max(LIMITS[k])
        if v < lo or v > hi:
            fixes.append({"kind": "clamped", "id": k, "given": v, "used": min(max(v, lo), hi), "detail": "超出范围,钳回"})
        lim[k] = min(max(v, lo), hi)
    objs = []
    for o in raw.get("other_objects") or []:
        if not isinstance(o, dict) or not isinstance(o.get("box_2d"), list) or len(o["box_2d"]) != 4:
            fixes.append({"kind": "bad_object", "detail": "物体没有合法的框,丢掉"}); continue
        try:
            mg = float(o.get("margin_cm"))
        except Exception:
            mg = MARGIN_CM[0]; fixes.append({"kind": "margin_default", "id": str(o.get("name")), "detail": "没给余量,用默认"})
        if not MARGIN_CM[0] <= mg <= MARGIN_CM[1]:
            fixes.append({"kind": "clamped", "id": str(o.get("name")), "given": mg, "detail": "余量超出范围,钳回"}); mg = min(max(mg, MARGIN_CM[0]), MARGIN_CM[1])
        try:
            h = float(o.get("height_cm"))
        except Exception:
            h = 10.0; fixes.append({"kind": "height_default", "id": str(o.get("name")), "detail": "没给高度,按 10 cm"})
        objs.append({"name": str(o.get("name")), "box_2d": o["box_2d"], "height_m": min(max(h, 3.0), 30.0) / 100, "margin_m": mg / 100, "hazards": o.get("hazards"), "on_paper": o.get("on_paper"), "why": str(o.get("why") or "")[:40]})
    return {"limits": lim, "objects": objs}, fixes


def balls_of(rect: list, height: float, margin: float, z_table: float) -> list:
    """物体(占地矩形 + 高度)→ 沿高度叠的几个禁区球 [(球心, 半径)](基座系)。"""
    c = [(rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2]
    r = max(rect[2] - rect[0], rect[3] - rect[1]) / 2 + margin
    n = max(1, int(math.ceil(height / r)))
    return [([c[0], c[1], z_table + (k + 0.5) * height / n], r) for k in range(n)]


def body_points(nib_point) -> dict:
    """手和笔上要管的点(工具坐标)。笔还没在手里时只有 TCP 和手掌。"""
    pts = {"tcp": None, "palm": [0.0, 0.0, -0.08], "hand_l": [0.0, 0.095, -0.045], "hand_r": [0.0, -0.095, -0.045]}   # 夹爪本体沿两指开合方向宽约 20 cm
    if nib_point is not None:
        n = np.asarray(nib_point, float)
        u = n / np.linalg.norm(n)
        pts.update({"nib": n.tolist(), "pen_tail": (-u * 0.07).tolist()})
    return pts


def terms_for(phase: str, plan: dict, nib_point, R_paper) -> list:
    """这一阶段、这一刻要附加的硬项(还没做「界包不包住当前值」的检查)。"""
    L, out = plan["limits"], []
    out.append({"id": "hy_speed", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": float(L["move_speed_mps"]), "sigma": 0.01, "penalty": "hard"})
    for oi, o in enumerate(plan["objects"]):
        for bi, (c, r) in enumerate(o["balls"]):
            for pn, pt in body_points(nib_point).items():
                t = {"id": f"hy_avoid{oi}_{pn}_{bi}", "level": "tcp_motion", "attr": "pos_ball", "frame": "base", "center": [float(x) for x in c], "radius": float(r),
                     "mode": "lower", "sigma": 0.005, "penalty": "hard"}
                if pt is not None:
                    t["point"] = [float(x) for x in pt]
                out.append(t)
    if phase == "write":
        out.append({"id": "hy_force", "level": "tcp_force", "attr": "force_norm", "frame": "surface:paper", "mode": "upper", "ub": float(L["force_cap_n"]), "sigma": 1.0, "penalty": "hard"})
        if nib_point is not None:
            out.append({"id": "hy_nib_floor", "level": "tcp_motion", "attr": "pos", "frame": "surface:paper", "point": [float(x) for x in nib_point], "axes": ["z"], "mode": "lower",
                        "lb": [-float(L["nib_floor_mm"]) / 1000], "sigma": 0.003, "penalty": "hard"})
    if phase in ("tilt", "write") and nib_point is not None:
        u = np.asarray(nib_point, float); u = u / np.linalg.norm(u)
        out.append({"id": "hy_tilt", "level": "tcp_motion", "attr": "ori_cone", "frame": "surface:paper", "tool_axis": [float(x) for x in u], "ref_axis": [0.0, 0.0, -1.0], "mode": "upper",
                    "ub": math.radians(90.0 - float(L["pen_tilt_min_deg"])), "sigma": 0.03, "penalty": "hard"})
    return out


def must_pass_points(pen_rect: list, z_table: float, tilt_deg: float = 45.0) -> list:
    """任务一定要经过的几个点(基座系):抓笔时的 TCP 和手掌、抬起后的 TCP、倾斜后笔尖可能在的两个位置(不知道哪头是笔尖,两头都算)。"""
    c = np.array([(pen_rect[0] + pen_rect[2]) / 2, (pen_rect[1] + pen_rect[3]) / 2, z_table + 0.012])
    ax = np.array([1.0, 0.0, 0.0]) if (pen_rect[2] - pen_rect[0]) >= (pen_rect[3] - pen_rect[1]) else np.array([0.0, 1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0])
    lift = c + 0.10 * up
    k = 0.065 * math.cos(math.radians(tilt_deg)), 0.065 * math.sin(math.radians(tilt_deg))
    return [c, c + 0.08 * up, lift, lift + 0.08 * up, lift + k[0] * ax - k[1] * up, lift - k[0] * ax - k[1] * up]


def clearance(points: list, rect: list, height: float, z_table: float) -> float:
    """这些点离物体(竖直圆柱:占地矩形的外接半径、高 height)表面最近多远。"""
    c = np.array([(rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2])
    r = max(rect[2] - rect[0], rect[3] - rect[1]) / 2
    best = 1e9
    for p in points:
        dz = max(0.0, p[2] - (z_table + height))
        best = min(best, math.hypot(float(np.linalg.norm(p[:2] - c)), dz) - r)
    return best


def pose_points(nib_xyz, R, nib_point) -> list:
    """笔尖在 nib_xyz、工具姿态 R 时,手和笔上各个点在基座系下的位置。"""
    nib_point = np.asarray(nib_point, float)
    tcp = np.asarray(nib_xyz, float) - R @ nib_point
    return [tcp + (R @ np.asarray(p, float) if p is not None else 0.0) for p in body_points(nib_point).values()]
