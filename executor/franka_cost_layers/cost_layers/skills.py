# -*- coding: utf-8 -*-
"""上层 skill(2026-10-21):写在规格的 "skills" 列表里,编译时展开成原子项(compile_spec 开头调 expand_skills)。

track_pose —— 让「被控对象」跟踪「目标位姿」,两者都可以是外部位姿(ext_pose.py):
    {"skill": "track_pose",
     "controlled": "tcp" | "ext:名字",      被控对象:默认 TCP;ext:名字 = 外部测到的坐标系(夹着的物体尖、工具尖),规划器按 TCP · 在线估计的 T_tcp→body 预测它
     "target": "ext:名字" | 任一坐标系,     目标:外部坐标系会每个规划周期刷新并沿视野外推(跟随移动目标);也可以是 object:… / surface:… / base
     "standoff_m": 0.05,                    停在目标「外面」多远(米,默认 0):沿 approach_axis 的反方向退出这么多。正数 = 在外面,0 = 到位
     "approach_axis": [0, 0, 1],            在目标坐标系下「往里推进」的方向(默认目标的 z 轴);插孔、扫码时就是插入 / 光线射向目标的方向
     "offset_m": [x, y, z],                 另外的位置偏移(目标坐标系下,默认 0)
     "orient": "match" | "free" | "axis",   姿态:match = 被控对象的坐标系和目标坐标系重合(再转 offset_rotvec);free = 不管姿态;
                                            axis = 只对齐一根轴(controlled_axis 对准目标坐标系的 target_axis,其余自由)
     "offset_rotvec": [rx, ry, rz],         match 时在目标坐标系下再转这么多(弧度,默认 0)
     "controlled_axis": [0, 0, 1], "target_axis": [0, 0, 1],      axis 时用
     "pos_tol_m": 0.002, "ori_tol_deg": 2,  容差:sigma 取它的 1/3、权重 weight(默认 4)
     "match_velocity": false,               跟随移动目标时,速度也跟上(加一项相对目标坐标系的线速度 = 0,减少滞后)
     "speed_max": 0.1,                      TCP 速度上限(m/s,hard;可选)
     "id": "trk"}                           生成的原子项 id 前缀
"""
from __future__ import annotations

import numpy as np


def _track_pose(sk: dict, frames: dict, k: int) -> tuple:
    terms, notes = [], []
    pre = str(sk.get("id") or f"trk{k}")
    tgt = sk.get("target")
    if not tgt or tgt not in frames:
        return None, [], f"track_pose 的 target {tgt!r} 不是已有的坐标系(外部的写 ext:名字;现在有 {sorted(frames)})"
    ctrl = sk.get("controlled", "tcp")
    body = None
    if ctrl not in (None, "tcp", "tool"):
        if not str(ctrl).startswith("ext:") or ctrl not in frames:
            return None, [], f"track_pose 的 controlled 要写 tcp 或已有的外部坐标系 ext:名字,不是 {ctrl!r}"
        body = ctrl
    off = np.asarray(sk.get("offset_m", [0.0, 0.0, 0.0]), dtype=float)
    if off.shape != (3,) or np.linalg.norm(off) > 0.5:
        return None, [], "offset_m 要 3 个数(米),离目标不超过 0.5 m"
    ax = np.asarray(sk.get("approach_axis", [0.0, 0.0, 1.0]), dtype=float)
    if ax.shape != (3,) or np.linalg.norm(ax) < 1e-6:
        return None, [], "approach_axis 要 3 个数的非零向量(目标坐标系下往里推进的方向)"
    standoff = float(sk.get("standoff_m", 0.0))
    if not -0.05 <= standoff <= 0.5:
        return None, [], "standoff_m 要在 -0.05 到 0.5 米之间(正数 = 停在目标外面)"
    off = off - standoff * ax / np.linalg.norm(ax)          # 2026-10-21:大模型拿 offset_m 的正负号写反过(z 朝孔里时把「孔口外 2 cm」写成 +0.02),改用语义明确的 standoff
    pos_tol = float(sk.get("pos_tol_m", 0.002))
    ori_tol = np.radians(float(sk.get("ori_tol_deg", 2.0)))
    w = float(sk.get("weight", 4.0))
    b = {"body": body} if body else {}
    terms.append({"id": f"{pre}_pos", "level": "tcp_motion", "attr": "pos", "frame": tgt, "axes": ["x", "y", "z"], "mode": "target",
                  "target": off.tolist(), "sigma": max(pos_tol / 3.0, 2e-4), "weight": w, **b})
    orient = sk.get("orient", "match")
    if orient == "match":
        rv = np.asarray(sk.get("offset_rotvec", [0.0, 0.0, 0.0]), dtype=float)
        terms.append({"id": f"{pre}_ori", "level": "tcp_motion", "attr": "ori", "frame": tgt, "axes": ["rx", "ry", "rz"], "mode": "target",
                      "target": rv.tolist(), "sigma": max(ori_tol / 3.0, 1e-3), "weight": w, **b})
    elif orient == "axis":
        ca = np.asarray(sk.get("controlled_axis", [0, 0, 1]), dtype=float)
        ta = np.asarray(sk.get("target_axis", [0, 0, 1]), dtype=float)
        terms.append({"id": f"{pre}_axis", "level": "tcp_motion", "attr": "ori_cone", "frame": tgt, "ref_axis": ta.tolist(), "tool_axis": ca.tolist(),
                      "mode": "upper", "ub": float(ori_tol), "sigma": max(ori_tol / 3.0, 1e-3), "penalty": sk.get("axis_penalty", "quadratic"), "weight": w, **b})
    elif orient != "free":
        return None, [], f"orient 只能是 match / axis / free,不是 {orient!r}"
    if sk.get("match_velocity") and str(tgt).startswith("ext:"):
        terms.append({"id": f"{pre}_vel", "level": "tcp_motion", "attr": "lin_vel", "frame": tgt, "axes": ["x", "y", "z"], "mode": "target",
                      "target": [0.0, 0.0, 0.0], "sigma": 0.01, "weight": 0.5 * w, **b})
    if sk.get("speed_max") is not None:
        terms.append({"id": f"{pre}_speed", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper",
                      "ub": float(sk["speed_max"]), "sigma": 0.01, "penalty": "hard"})
    notes.append(f"skill track_pose → {len(terms)} 项:{'外部 ' + body if body else 'TCP'} 跟踪 {tgt}" + (f",偏移 {np.round(off, 4).tolist()}" if np.any(off) else ""))
    return terms, notes, None


AIM_FROM = {"side", "above", "below"}


def _aim(sk: dict, frames: dict, k: int) -> tuple:
    """aim(2026-10-21):「用 tool 从某一边、隔多远对着 at」,大模型不用碰坐标轴。tool 的工作方向约定为它自己坐标系的 +z(扫码枪光线、笔尖、插头插入方向);
    from = side:从 tool 现在所在的水平方位照过去(水平);above:从上往下;below:从下往上。方向在编译这份规格时定下来,之后不再变,展开成 track_pose(orient axis)。"""
    tool, at = sk.get("tool", "tcp"), sk.get("at")
    if not at or at not in frames:
        return None, [], f"aim 的 at {at!r} 不是已有的坐标系(现在有 {sorted(frames)})"
    if tool in ("tcp", "tool"):
        tool_f = frames.get("tool")
    elif tool in frames and str(tool).startswith("ext:"):
        tool_f = frames[tool]
    else:
        return None, [], f"aim 的 tool 要写 tcp 或已有的外部坐标系 ext:名字,不是 {tool!r}"
    side = str(sk.get("from", "side"))
    if side not in AIM_FROM:
        return None, [], f"aim 的 from 只能是 {sorted(AIM_FROM)},不是 {side!r}"
    R_at, p_at = frames[at]
    if side == "side":
        d = np.asarray(tool_f[1], float) - np.asarray(p_at, float) if tool_f is not None else np.zeros(3)
        d[2] = 0.0
        if np.linalg.norm(d) < 0.02:
            return None, [], "aim from side:tool 现在几乎在 at 的正上 / 正下方,水平方位定不下来;先把 tool 移到 at 的侧面,或者改用 above / below"
        beam = -d / np.linalg.norm(d)                         # 光线方向(基座系):从 tool 那一侧水平射向 at
    else:
        beam = np.array([0.0, 0.0, -1.0 if side == "above" else 1.0])
    a = (np.asarray(R_at, float).T @ beam).round(4).tolist()  # 换到 at 的坐标系下
    dist = float(sk.get("distance_m", 0.05))
    fine = str(sk.get("precision", "normal")) == "fine"
    trk = {"skill": "track_pose", "id": sk.get("id") or f"aim{k}", "controlled": tool if tool not in ("tool",) else "tcp", "target": at,
           "orient": "axis", "controlled_axis": [0, 0, 1], "target_axis": a, "approach_axis": a, "standoff_m": dist,
           "pos_tol_m": 0.004 if fine else 0.01, "ori_tol_deg": 3 if fine else 8, "match_velocity": str(at).startswith("ext:"),
           "axis_penalty": "quadratic"}                         # huber 在大角度时拉力太弱:位置先到、姿态卡在半路(2026-10-21 回放 scan_object,光线偏 65° 不再转)
    if sk.get("speed_max") is not None:
        trk["speed_max"] = sk["speed_max"]
    terms, notes, err = _track_pose(trk, frames, k)
    if err:
        return None, [], err
    notes.append(f"skill aim:{tool} 从 {side} 隔 {dist * 100:.1f} cm 对着 {at}(工作方向 基座系 {np.round(beam, 2).tolist()})")
    return terms, notes, None


SKILLS = {"track_pose": _track_pose, "aim": _aim}

AIM_DOC = """
## aim skill(这次开着)
要「拿着的东西对准另一个东西」(扫码枪对盒子、笔尖对纸上一点、插头对插孔)时,写一条 aim 就够了,不用写坐标轴、偏移或姿态目标:
{"skills": [{"skill": "aim", "tool": "ext:名字 或 tcp", "at": "ext:名字 或别的坐标系", "from": "side" | "above" | "below", "distance_m": 0.05, "precision": "normal" | "fine"}]}
- tool:拿在手里、用来对准的那个东西(它的工作方向由系统知道:扫码枪就是光线方向)。at:要对准的东西。
- from:side = 从 tool 现在所在的那一侧水平地对过去;above = 从上往下;below = 从下往上。distance_m:tool 停在 at 外面多远(米)。
- 系统会实时跟着 at 走(它在动也行),并把 tool 的工作方向对准 at。方向在这份规格生效时定下来;想换方向就再写一份。
- aim 写在要动的那只手下面;那只手的 terms 可以为空。另一只手照常写 terms。
"""


def expand_skills(spec: dict, frames: dict) -> tuple:
    """返回 (展开后的规格, 说明, 错误列表)。原有的 terms 保留,skill 生成的项接在后面。"""
    out = dict(spec)
    terms = list(spec.get("terms") or [])
    notes, bad = [], []
    for k, sk in enumerate(spec.get("skills") or []):
        if not isinstance(sk, dict) or sk.get("skill") not in SKILLS:
            bad.append(f"未知的 skill:{sk.get('skill') if isinstance(sk, dict) else sk!r}(可用:{sorted(SKILLS)})"); continue
        t, n, err = SKILLS[sk["skill"]](sk, frames, k)
        if err:
            bad.append(err); continue
        terms += t
        notes += n
    out["terms"] = terms
    out.pop("skills", None)
    return out, notes, bad


# ───────────────────────────────────────── 给大模型看的说明(挂了外部位姿时才接到系统提示后面;run_real_llm.py --ext-udp / --ext-static)
EXT_POSE_DOC = """
## 外部位姿与 track_pose skill(这次开着)
这次除了 TCP 运动学,还有「外部位姿」:由相机 / 别的程序以 30 Hz 以上实时测出、或者人工指定的坐标系,名字是 ext:名字。
输入里「外部坐标系」一节列出每一个:它此刻的位姿、相对 TCP 的位置、速度、离最近一次测量过了多久,以及它能不能当被控对象。
外部坐标系有两种用法,可以同时用:
- 当【目标】:frame 写 "ext:名字"。和别的坐标系不同,它不是窗口开始时冻结的,规划器每 20 ms 按最新测量刷新,目标在动时还会沿规划视野往前预测。
  所以跟一个会动的目标时,写一次「pos 在 ext:目标 下 target [0,0,0]」就会一直跟着走,不用每个窗口重算坐标。
- 当【被控对象】:原子项里加 "body": "ext:名字"(用在 pos / pos_ball / ori / ori_cone / lin_vel 上)。这一项控制的不再是 TCP,而是那个外部测到的东西
  (比如夹着的钥匙尖、笔尖、插头)。规划器在线估计它相对 TCP 的位姿,所以抓偏了、在指间转了一点都没关系,对准的是它真实的位置。
  只有夹在手里、跟着手一起动的东西才能当被控对象(输入里会标「可以当被控对象」和相对 TCP 的估计稳不稳)。

要「把 A 精确对准 B」时优先用 skill,写在规格的 "skills" 列表里(和 "terms" 并列,terms 可以为空或写别的约束),它会展开成上面那些项:
{"skills": [{"skill": "track_pose",
   "controlled": "tcp" 或 "ext:名字",      被控对象,默认 tcp
   "target": "ext:名字" 或别的坐标系名,     目标
   "standoff_m": 0.02,                      停在目标外面多远(米,正数 = 外面,0 = 到位)。不用管坐标轴朝哪,程序沿推进方向的反方向退
   "approach_axis": [0, 0, 1],              目标坐标系下「往里推进」的方向,默认目标的 z 轴(输入里写了外部坐标系 z 轴朝哪;插孔 / 扫码时 z 一般就是插入 / 光线方向)
   "offset_m": [x, y, z],                   另外的偏移(目标坐标系下,米),一般不写
   "orient": "match" | "axis" | "free",     match = 被控对象的坐标系和目标坐标系完全重合;axis = 只让 controlled_axis 对准 target_axis(其余随意);free = 不管姿态
   "offset_rotvec": [rx, ry, rz],           match 时在目标坐标系下再转这么多(弧度),一般不写
   "controlled_axis": [0,0,1], "target_axis": [0,0,1],     axis 时用
   "pos_tol_m": 0.002, "ori_tol_deg": 2,    容差(精细对准写 0.001 / 1)
   "match_velocity": false,                 目标在动时写 true:速度也跟上,滞后更小
   "speed_max": 0.05,                       可选:TCP 限速(m/s)。靠近目标的最后一段建议 0.02–0.05
   "id": "align"}]}
用法要点:
- 精细对准分两步:先 standoff_m 写 0.01–0.03 停在外面对准、等误差稳定在容差内,再把 standoff_m 改成 0(插到底就写负的插入深度,如 -0.015)慢慢推进去(speed_max 0.02)。不要一步直接插到底。
- 外部坐标系的「离最近测量」超过 0.15 s 就是过期了(被挡住 / 跟丢):目标会停在最后看到的位置,被控对象的估计也不再更新。这时不要继续推进,先停住(terms 写保持当前位置)等它恢复。
- skill 生成的项会和你写的 terms 一起生效;同一个量不要在 terms 里再写一个冲突的目标。
"""


def ext_status_text(hub, R_tcp, p_tcp) -> str:
    """每次提问时附在状态后面:外部坐标系各自的情况。"""
    if hub is None or not hub.tracks:
        return ""
    lines = ["", "## 外部坐标系(实时;frame / body 写 ext:名字)"]
    for name in sorted(hub.tracks):
        try:
            R, p, v, w, fresh = hub.pose(name)
        except KeyError:
            continue
        tr = hub.tracks[name]
        age = hub.age(name)
        rel = R_tcp.T @ (p - p_tcp)
        kind = "人工指定的固定位姿" if tr.static else (f"固连在 ext:{tr.parent} 上" if tr.parent else f"实时测量,离最近一次 {age * 1000:.0f} ms" + ("" if fresh else "(已过期!)"))
        line = (f"- ext:{name}:{kind};原点(基座系){np.round(p, 4).tolist()},z 轴 {np.round(R[:, 2], 3).tolist()};"
                f"在 TCP 坐标下 {np.round(rel, 4).tolist()}(距 {np.linalg.norm(rel) * 1000:.0f} mm)")
        sp = float(np.linalg.norm(v))
        if sp > 0.003:
            line += f";在动,速度 {sp * 1000:.0f} mm/s"
        est = hub.bodies.get(name)
        if est is not None and est.n >= 5 and not tr.static and tr.parent is None:
            if est.resid_p < 0.003 and est.resid_r < np.radians(2):     # 相对 TCP 不动:是夹在手里的东西
                line += f";相对 TCP 固定(最近偏差 {est.resid_p * 1000:.1f} mm / {np.degrees(est.resid_r):.1f}°),可以当被控对象 body"
            else:
                line += f";相对 TCP 不固定(偏差 {est.resid_p * 1000:.0f} mm),不是夹在手里的东西,不能当被控对象"
        lines.append(line)
    return "\n".join(lines)
