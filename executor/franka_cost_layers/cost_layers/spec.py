# -*- coding: utf-8 -*-
"""Cost Spec(LLM 每个窗口输出的那份 JSON)的校验与编译 —— 设计文档 §2、§6.3、§9.1。

compile_spec(spec, frames, limits) -> CompiledSpec
    · 结构性错误按 §6.3 的规则处理:拒绝单项 / 拒绝整份 / 裁剪并告警。
    · 通过的原子项编译成求值时直接用的数值(numpy),cost.py 再搬到 GPU 上。
    · 第 3 层(tcp_force)的原子项也编译成求值用的数值;同时定出这个窗口的【力轴】(CompiledSpec.force_axis)。
    · gripper 字段(文档 §10.3 建议的独立字段)解析成 {"width": 米, "force": 牛},由执行层直接执行,不进代价函数。

文档没有写明、这里做了取舍的地方(都在返回的 notes 里列出,验证报告会带上):
    1. target+range 写成一个原子项时只有一组 sigma / weight,这里两部分共用。
    2. ori 的 target 没有规定写法:接受旋转向量(3 个数)或四元数 wxyz(4 个数),相对 frame。
    3. frame = "tool" 对位置/姿态量的含义:取【窗口开始时刻】的 TCP 位姿并冻结。
    4. pos_ball 的字段名:center(frame 下的球心)、radius。默认 upper(留在球里);mode 写 lower 就是球外禁区(离球心至少 radius)。
    5. 力的符号:F 是机器人【对环境】施加的力。frame 是 surface 时,z 轴是表面的外法向,z 方向的力写成「压向表面为正」
       (文档 §9.3 的示例就是这样写的:压 8 N 写 target 8);x、y 是沿表面的切向力。frame 是 tool 时,z 方向的力是沿工具 z 轴
       往前推的力。
    6. 力轴:只支持一根 —— surface 的 z(法向)或 tool 的 z。只要这根轴上有 force 项(target 或范围都算),它就是力轴,
       执行器在这根轴上用低刚度。surface 的 x、y 上的 force 项只能写范围,按摩擦模型预测。
    7. 力位互补比文档严一点:位置 target 的方向和力轴夹角小于 60° 就算冲突,不要求是同一个 frame。
    8. torque 没有预测模型(v0.1 不开放力矩目标,接触模型也不给力矩),只做校验,求值恒为 0。

文档之外加的两个通用字段(2026-10-05,写字 / 画线这类「工具尖沿一条线走」的任务用;不写时行为和原来完全一样):
    9. point(pos / pos_ball 可用):被控点在工具坐标下的位置 [x,y,z](米)。写了它,这一项管的就不是 TCP,而是固连在工具上的
       这个点(比如夹着的笔的笔尖)。
   10. profile = "path"(只用于 pos 的 target):目标沿一条折线走。折线写在 waypoints(frame 下,每个点的分量个数和 axes 一致),
       或者写 path = 名字(从 compile_spec 的 paths 里取,取到的是 {"waypoints", "speed", "frame"});speed 是速度上限(m/s,一个数,
       或每个路点一个数 = 走到这个点的那一段的速度),accel 是加减速上限(m/s²)。编译时把【当前值】接在折线最前面,按
       「两端停住、拐角减速、梯形速度」配好时间(path_timing)。这份规格沿用多少个窗口,目标就沿着折线走多久,走完停在终点。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

LEVELS = {"joint": ("q", "dq", "tau_act", "tau_ext"),
          "tcp_motion": ("pos", "pos_ball", "ori", "ori_cone", "lin_vel", "ang_vel", "speed"),
          "tcp_force": ("force", "force_norm", "torque", "friction_ratio", "grasp_lever"),
          # 2026-10-24 连杆层(位形级要求,见 link_geom.py):另需 link = 部位名;几何写在 box / cone / axis 里,frame 默认 base
          # 2026-10-28 joint_pos:第 joint 个关节的轴心(连杆 joint 坐标系原点)在基座系下的 axis 坐标,不需要 link
          "link": ("clear_box", "clear_cone", "part_pos", "part_top", "joint_pos")}
LINK_PARTS = ("upper_arm", "elbow", "forearm", "wrist", "arm")
MODES = ("target", "range", "target+range", "upper", "lower")
PENALTIES = ("quadratic", "huber", "hard")
AXES = {"x": 0, "y": 1, "z": 2, "rx": 0, "ry": 1, "rz": 2}
VECTOR_ATTRS = {"pos": "xyz", "lin_vel": "xyz", "ori": "rot", "ang_vel": "rot", "force": "xyz", "torque": "rot"}
PRIORITY = {"task": 10.0, "preference": 1.0}
MAX_TERMS = 24


@dataclass
class Term:
    id: str
    level: str
    attr: str
    kind: str                       # "target" | "deadzone"(range / upper / lower 都编译成死区)
    idx: np.ndarray                 # 选中的分量:关节下标 或 轴下标
    target: np.ndarray | None
    lb: np.ndarray | None           # 死区下界(没有则 -inf)
    ub: np.ndarray | None
    sigma: float
    gain: float                     # π · w
    penalty: str
    timing: str                     # running | terminal
    profile: str                    # hold | ramp_from_current
    t_ramp: float
    frame: str | None = None
    extra: dict = field(default_factory=dict)       # ori_cone 的轴、pos_ball 的球心等


@dataclass
class CompiledSpec:
    ok: bool
    terms: list
    warnings: list
    rejected_terms: list            # [(id, 原因)]
    reject_reason: str | None       # 整份被拒的原因
    notes: list
    intent: str = ""
    skipped_l3: list = field(default_factory=list)
    gripper: object = None          # None 或 {"width": 米, "force": 牛}
    force_axis: object = None       # None 或 {"frame": 名字, "n": 压入方向(基座系单位向量), "F_des": 目标力或 None}


def quat_to_rotvec(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    ang = 2.0 * np.arccos(np.clip(w, -1.0, 1.0))
    s = np.sqrt(max(1.0 - w * w, 0.0))
    return np.zeros(3) if s < 1e-9 else np.array([x, y, z]) / s * ang


MAX_WAYPOINTS = 4000


def so3_log_np(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 → 旋转向量(numpy)。"""
    cos = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    ang = float(np.arccos(cos))
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v * (0.5 if ang < 1e-6 else ang / (2.0 * np.sin(ang)))


def path_timing(pts: np.ndarray, speed: np.ndarray, accel: float = 0.2, dt: float = 0.01, corner_min: float = 0.15, corner_deg: float = 75.0, extra: np.ndarray | None = None):
    """折线 pts (n, nd) 配时间:speed[i] 是走到第 i 个点的那一段的速度上限(speed[0] 不用)。两端速度为 0;中间的拐点按转角减速
    (转角 0 不减,>= corner_deg 时降到 corner_min 倍);每段内梯形加减速,不超过 accel。返回 (t (m,), x (m, nd), 总时长),按 dt 取样。
    extra (n, k):随路点一起给的别的量(比如拖笔姿态的转角,见 strokes.trail_yaw),按同一段、同一进度线性插值,作为第 4 个返回值 (m, k)。"""
    keep = [0] + [i for i in range(1, len(pts)) if np.linalg.norm(pts[i] - pts[i - 1]) > 1e-6]   # 去掉重合的点
    pts, speed = pts[keep], speed[keep]
    ex = None if extra is None else np.asarray(extra, float)[keep]
    n = len(pts)
    if n < 2:
        out = (np.array([0.0, dt]), np.repeat(pts[:1], 2, 0), 0.0)
        return out if ex is None else out + (np.repeat(ex[:1], 2, 0),)
    seg = np.diff(pts, axis=0)
    L = np.linalg.norm(seg, axis=1)
    cap = speed[1:]                                              # 每段的速度上限
    v = np.zeros(n)
    for i in range(1, n - 1):
        turn = np.degrees(np.arccos(np.clip(seg[i - 1] @ seg[i] / (L[i - 1] * L[i]), -1.0, 1.0)))
        v[i] = min(cap[i - 1], cap[i]) * float(np.clip(1.0 - turn / corner_deg, corner_min, 1.0))
    for i in range(n - 1):                                       # 加速够不够得着
        v[i + 1] = min(v[i + 1], np.sqrt(v[i] ** 2 + 2.0 * accel * L[i]))
    for i in range(n - 2, -1, -1):                               # 减速来不来得及
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2.0 * accel * L[i]))
    ts, xs, t0, exs = [np.array([0.0])], [pts[:1]], 0.0, [None if ex is None else ex[:1]]
    for i in range(n - 1):
        v0, v1 = v[i], v[i + 1]
        vp = max(min(cap[i], np.sqrt((2.0 * accel * L[i] + v0 ** 2 + v1 ** 2) / 2.0)), v0, v1, 1e-6)
        ta, td = (vp - v0) / accel, (vp - v1) / accel
        sa, sd = (vp ** 2 - v0 ** 2) / (2.0 * accel), (vp ** 2 - v1 ** 2) / (2.0 * accel)
        tc = max(L[i] - sa - sd, 0.0) / vp
        T = ta + tc + td
        tau = np.append(np.arange(dt, T, dt), T) if T > dt else np.array([T])
        s = np.where(tau < ta, v0 * tau + 0.5 * accel * tau ** 2,
                     np.where(tau < ta + tc, sa + vp * (tau - ta), L[i] - (v1 * (T - tau) + 0.5 * accel * (T - tau) ** 2)))
        frac = np.clip(s / L[i], 0.0, 1.0)[:, None]
        ts.append(t0 + tau); xs.append(pts[i] + frac * seg[i])
        if ex is not None:
            exs.append(ex[i] + frac * (ex[i + 1] - ex[i]))
        t0 += T
    out = (np.concatenate(ts), np.concatenate(xs), float(t0))
    return out if ex is None else out + (np.concatenate(exs),)


def compile_spec(spec: dict, frames: dict, limits, paths: dict | None = None) -> CompiledSpec:
    """frames: 感知这一刻能提供的坐标系,{"base": (R, p), "tool": (R, p), "object:xxx": (R, p), "surface:xxx": (R, p)}。
    paths: 可以按名字引用的折线(取舍 10),{名字: {"waypoints": (n,3), "speed": 数或 (n,), "frame": 名字, "accel": 数(可选)}}。"""
    warnings, rejected, notes, terms, skipped = [], [], [], [], []
    if spec.get("skills"):                                # 2026-10-21:上层 skill(比如 track_pose)先展开成原子项,见 cost_layers/skills.py
        from .skills import expand_skills
        spec, sk_notes, sk_bad = expand_skills(spec, frames)
        notes += sk_notes
        if sk_bad:
            return CompiledSpec(False, [], warnings, rejected, "skill 展开失败:" + ";".join(sk_bad), notes)
    raw = spec.get("terms")
    if not isinstance(raw, list):
        return CompiledSpec(False, [], warnings, rejected, "terms 不是列表", notes)
    if len(raw) > MAX_TERMS:
        return CompiledSpec(False, [], warnings, rejected, f"原子项数量 {len(raw)} > {MAX_TERMS}", notes)

    pos_target_axes, force_target_axes = set(), set()      # (frame, 轴) —— 力位互补检查用
    force_frames, force_axis_terms, f_des = set(), [], None  # 力项用到的 frame;落在力轴(z)上的 force 项;力轴上的目标力
    force_point = None                                      # 力轴上的接触点(工具坐标),None = TCP
    for n, t in enumerate(raw):
        if not isinstance(t, dict):
            rejected.append((f"#{n}", "原子项不是 JSON 对象")); continue
        tid = str(t.get("id", f"#{n}"))
        bad = lambda why: rejected.append((tid, why))
        try:
            level, attr, mode = t.get("level"), t.get("attr"), t.get("mode")
            if mode is None and (t.get("path") is not None or t.get("waypoints") is not None):     # 2026-10-12:沿路径走的项漏写 mode,意思没有歧义
                warnings.append(f"{tid}: 沿路径走的项漏写 mode,已按 target 处理"); mode = "target"
            need = ["level", "attr", "mode", "sigma"] + (["frame"] if level in ("tcp_motion", "tcp_force") else [])
            missing = [k for k in need if (mode if k == "mode" else t.get(k)) is None]
            if missing:
                bad(f"必填字段缺失: {missing}"); continue
            if level not in LEVELS or attr not in LEVELS[level]:
                bad(f"未知的 level/attr: {level}/{attr}"); continue
            if mode == "path" and (t.get("path") is not None or t.get("waypoints") is not None):   # 2026-10-12:大模型常把「沿路径走」写成 mode "path",意思没有歧义,按 target + profile path 收
                warnings.append(f"{tid}: mode 应为 target(profile path),已按 target 处理"); mode = "target"
            if mode not in MODES:
                bad(f"未知的 mode: {mode}"); continue
            try:
                sigma = float(t["sigma"])
            except (TypeError, ValueError):
                bad("sigma 不是数"); continue
            if not sigma > 0:
                bad("sigma <= 0"); continue
            frame = t.get("frame")
            if level == "link" and frame is None:
                frame = "base"
            if level != "joint":
                if frame not in frames:
                    bad(f"frame 不存在: {frame}"); continue
                if level == "tcp_force" and not (frame == "tool" or str(frame).startswith("surface:")):
                    bad("力项的 frame 必须是 surface 或 tool"); continue
            w = float(t.get("weight", 1.0))
            if not 0.1 <= w <= 10.0:
                warnings.append(f"{tid}: weight {w} 超出 [0.1, 10],已截断"); w = float(np.clip(w, 0.1, 10.0))
            penalty = t.get("penalty", "quadratic")
            timing, profile = t.get("timing", "running"), t.get("profile", "hold")
            if t.get("path") is not None or t.get("waypoints") is not None:   # 给了折线就是要沿它走,profile 漏写也按 "path" 处理
                profile = "path"
            priority = t.get("priority", "task")
            if penalty not in PENALTIES or timing not in ("running", "terminal") or priority not in PRIORITY \
                    or profile not in ("hold", "ramp_from_current", "path"):
                bad("penalty / timing / profile / priority 取值不合法"); continue
            t_ramp = float(t.get("t_ramp", 0.15))

            # —— 连杆层:部位 + 几何(换到基座系)
            link_g = None
            if level == "link":
                part = "arm" if attr == "joint_pos" else t.get("link")
                if part not in LINK_PARTS:
                    bad(f"link 应为 {LINK_PARTS} 之一"); continue
                Rf, pf = (np.asarray(a, dtype=float) for a in frames[frame])
                link_g = {"part": part}
                if attr == "clear_box":
                    box = t.get("box")
                    if not isinstance(box, dict) or np.size(box.get("center")) != 3 or np.size(box.get("half")) != 3:
                        bad('clear_box 要写 box: {"center": [x,y,z], "half": [hx,hy,hz], "yaw": 弧度(可选)}(frame 坐标)'); continue
                    yaw = float(box.get("yaw", 0.0))
                    Rb = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
                    link_g.update({"center": pf + Rf @ np.asarray(box["center"], float), "half": np.asarray(box["half"], float), "R": Rf @ Rb})
                    if mode not in ("lower", "range"):
                        bad("clear_box 只支持 lower / range(离长方体至少多远)"); continue
                elif attr == "clear_cone":
                    cone = t.get("cone")
                    if not isinstance(cone, dict) or np.size(cone.get("apex")) != 3 or np.size(cone.get("look")) != 3 or cone.get("half_deg") is None:
                        bad('clear_cone 要写 cone: {"apex": [x,y,z], "look": [x,y,z], "half_deg": 度}(frame 坐标)'); continue
                    apex, look = pf + Rf @ np.asarray(cone["apex"], float), pf + Rf @ np.asarray(cone["look"], float)
                    link_g.update({"apex": apex, "look": look, "half_deg": float(cone["half_deg"])})
                    if mode not in ("lower", "range"):
                        bad("clear_cone 只支持 lower / range"); continue
                elif attr == "part_pos":
                    ax = t.get("axis")
                    if ax not in ("x", "y", "z"):
                        bad("part_pos 要写 axis: x / y / z(基座系)"); continue
                    if frame != "base":
                        bad("part_pos 只支持 frame = base"); continue
                    link_g["axis"] = "xyz".index(ax)
                elif attr == "joint_pos":
                    ax, jn = t.get("axis"), t.get("joint")
                    nj = len(limits.q_min)
                    if ax not in ("x", "y", "z") or not isinstance(jn, (int, float)) or float(jn) != int(jn) or not 1 <= int(jn) <= nj:
                        bad(f"joint_pos 要写 joint: 1..{nj} 和 axis: x / y / z(基座系)"); continue
                    if frame != "base":
                        bad("joint_pos 只支持 frame = base"); continue
                    link_g.update({"axis": "xyz".index(ax), "joint": int(jn) - 1})
                else:                                                   # part_top:部位最高点的 z(基座系)
                    if mode not in ("upper", "range"):
                        bad("part_top 只支持 upper / range"); continue
                    if frame != "base":
                        bad("part_top 只支持 frame = base"); continue
            # —— 选中的分量
            if level == "joint":
                joints = t.get("joints")
                joints = [joints] if isinstance(joints, int) else joints
                nj = len(limits.q_min)                                     # 关节个数:FR3 7,ARX X5 6
                if not joints or any(not (1 <= int(j) <= nj) for j in joints):
                    bad(f"joints 缺失或不在 1..{nj}"); continue
                idx = np.array([int(j) - 1 for j in joints])
            elif attr in VECTOR_ATTRS:
                axes = t.get("axes")
                legal = ("x", "y", "z") if VECTOR_ATTRS[attr] == "xyz" else ("rx", "ry", "rz")
                if not axes and attr == "pos" and t.get("path") is not None:                     # 2026-10-12:引用现成的三维路径时漏写 axes → xyz
                    warnings.append(f"{tid}: 沿现成路径走的 pos 项漏写 axes,已按 [x,y,z] 处理"); axes = ["x", "y", "z"]
                if not axes or any(a not in legal for a in axes):
                    bad(f"axes 缺失或不合法(应为 {legal} 的子集)"); continue
                idx = np.array([AXES[a] for a in axes])
            else:
                idx = np.array([0])
            nd = len(idx)

            def vec(key):
                v = t.get(key)
                if v is None:
                    return None
                v = np.atleast_1d(np.asarray(v, dtype=float))
                return np.full(nd, v[0]) if v.size == 1 else v

            target, lb, ub = vec("target"), vec("lb"), vec("ub")
            extra = {} if link_g is None else {"link": link_g}
            if attr == "ori":                                     # 取舍 2:目标姿态的写法
                tq = t.get("target")
                if tq is not None:
                    tq = np.asarray(tq, dtype=float)
                    if tq.size not in (3, 4):
                        bad("ori 的 target 应为旋转向量(3)或四元数 wxyz(4)"); continue
                    extra["R_target_rotvec"] = quat_to_rotvec(tq) if tq.size == 4 else tq
                target = np.zeros(nd)                             # 残差本身就是相对目标姿态的旋转向量
            if attr == "ori_cone":
                ref, tool = t.get("ref_axis"), t.get("tool_axis", [0, 0, 1])
                if ref is None:
                    bad("ori_cone 缺 ref_axis"); continue
                if np.size(ref) != 3 or np.size(tool) != 3 or np.linalg.norm(ref) < 1e-9 or np.linalg.norm(tool) < 1e-9:
                    bad("ref_axis / tool_axis 应为 3 个数的非零向量"); continue
                extra = {"ref_axis": np.asarray(ref, float) / np.linalg.norm(ref), "tool_axis": np.asarray(tool, float) / np.linalg.norm(tool)}
                if mode not in ("upper", "range"):
                    bad("ori_cone 只支持 upper / range"); continue
                lb = None if mode == "upper" else lb
            if attr == "pos_ball":
                c, r = t.get("center"), t.get("radius", t.get("ub"))
                if c is None or r is None:
                    bad("pos_ball 缺 center / radius"); continue
                if np.size(c) != 3 or not float(r) > 0:
                    bad("pos_ball 的 center 应为 3 个数,radius 应大于 0"); continue
                if mode == "lower":                                     # 2026-10-21:球外禁区(离 center 至少 radius),比如两只手之间留空
                    extra, ub, lb = {"center": np.asarray(c, float)}, None, np.array([float(r)])
                else:
                    extra, ub, lb, mode = {"center": np.asarray(c, float)}, np.array([float(r)]), None, "upper"
            if attr == "speed" and mode not in ("upper", "range"):
                bad("speed 只支持 upper / range"); continue
            if t.get("body") is not None:                         # 2026-10-21:被控的不是 TCP,而是外部测到的坐标系(ext:名字),见 ext_pose.py
                b = str(t["body"])
                if not b.startswith("ext:") or b not in frames:
                    bad(f"body 要写已有的外部坐标系 ext:名字;现在有:{[k for k in frames if k.startswith('ext:')]}"); continue
                if attr not in ("pos", "pos_ball", "ori", "ori_cone", "lin_vel") or t.get("point") is not None:
                    bad("body 只能用在 pos / pos_ball / ori / ori_cone / lin_vel 上,且不能和 point 同时写"); continue
                extra["body"] = b.split(":", 1)[1]
            if t.get("point") is not None:                        # 取舍 9:被控点不是 TCP,而是工具上的另一个点
                pt = np.asarray(t["point"], dtype=float)
                if attr not in ("pos", "pos_ball", "ori", "grasp_lever", "force") or pt.shape != (3,) or not np.all(np.isfinite(pt)) or np.linalg.norm(pt) > 0.3:
                    bad("point 只能用在 pos / pos_ball / grasp_lever / force(以及沿路径走的 ori)上,写工具坐标下的 [x,y,z](米,离 TCP 不超过 0.3)"); continue
                extra["point"] = pt                                # 2026-10-24:force 项的 point = 接触点(笔尖)在工具坐标下的位置,接触模型的表面估计按它换算到 TCP
            if attr == "grasp_lever":                             # 2026-10-11:抓点力臂系数(米) = |(R·point) × f̂|,f̂ 是纸对笔尖合力的方向(法向 − μ·切向速度方向)
                if mode != "upper":
                    bad("grasp_lever 只支持 upper"); continue
                if "point" not in extra:
                    bad("grasp_lever 要写 point(笔尖在工具坐标下的位置)"); continue
                mu_ = float(t.get("mu", 0.4))
                if not 0.0 <= mu_ <= 1.5:
                    bad("grasp_lever 的 mu 应在 0–1.5"); continue
                extra["mu"] = mu_
            if profile == "path" and attr == "ori":               # 2026-10-11:姿态沿路径变(拖笔:笔杆的倾斜方位跟着笔画方向转,见 strokes.trail_yaw)
                if mode != "target" or t.get("path") is None:
                    bad('ori 的 profile "path" 只支持 mode "target" + 现成路径名 "path"'); continue
                named = (paths or {}).get(str(t["path"]))
                if named is None or named.get("rot") is None or named.get("R0") is None:
                    bad(f"路径 {t['path']} 没有姿态信息(rot / R0),ori 不能沿它走"); continue
                if named.get("frame") not in (None, frame):
                    bad(f"path {t['path']} 是在 {named.get('frame')} 下给的,frame 要和它一致"); continue
                wp_, spd_ = np.asarray(named["waypoints"], float), np.atleast_1d(np.asarray(named.get("speed", 0.05), float))
                spd_ = np.full(len(wp_), spd_[0]) if spd_.size == 1 else spd_
                rot_ = np.asarray(named["rot"], float).reshape(len(wp_), -1)
                # 时间表要和同一份规格里沿这条路径走的 pos 项完全一致:同样把被控点现在的位置接在最前面(point 取本项的,没有就取那个 pos 项的)
                pt_o = extra.get("point")
                if pt_o is None:
                    pt_o = next((np.asarray(o.get("point"), float) for o in raw if isinstance(o, dict) and o.get("path") == t["path"] and o.get("point") is not None), np.zeros(3))
                if "tool" in frames:
                    Rf, pf = (np.asarray(a, dtype=float) for a in frames[frame])
                    Rt, pt_ = (np.asarray(a, dtype=float) for a in frames["tool"])
                    now = (pt_ + Rt @ pt_o - pf) @ Rf
                    R_now = Rf.T @ Rt @ np.asarray(named["R0"], float).T @ Rf     # 目标姿态 = Rf·Exp(r)·Rfᵀ·R0;现在的姿态对应的 r(frame 坐标)→ 起点的旋转向量
                    r_now = so3_log_np(R_now)
                    wp_, spd_, rot_ = np.vstack([now, wp_]), np.concatenate([spd_[:1], spd_]), np.vstack([r_now[: rot_.shape[1]] if rot_.shape[1] == 3 else r_now[2:3], rot_])
                pt_t, _, T_, ex_ = path_timing(wp_, spd_, float(named.get("accel", 0.2)), extra=rot_)
                if named.get("rot_rate"):
                    from .strokes import rate_limit
                    ex_ = np.stack([rate_limit(ex_[:, k], pt_t, float(named["rot_rate"])) for k in range(ex_.shape[1])], 1)
                if ex_.shape[1] == 1:                             # 只给了绕 z 的转角
                    ex_ = np.concatenate([np.zeros((len(ex_), 2)), ex_], 1)
                extra.update({"path_t": pt_t, "path_rot": ex_, "R0": np.asarray(named["R0"], float), "path_T": T_})
                target = np.zeros(nd)
                extra.pop("point", None)
            elif profile == "path":                               # 取舍 10:目标沿折线走
                if attr != "pos" or mode != "target":
                    bad('profile "path" 只能用在 pos 的 target 上'); continue
                wp, spd, acc = t.get("waypoints"), t.get("speed"), t.get("accel")
                if t.get("path") is not None:
                    named = (paths or {}).get(str(t["path"]))
                    if named is None:
                        bad(f"path 不存在: {t['path']}(可用:{sorted(paths or {})})"); continue
                    if named.get("frame") not in (None, frame) or nd != 3:
                        bad(f"path {t['path']} 是在 {named.get('frame')} 下给的 xyz 折线,frame 和 axes 要和它一致"); continue
                    wp, spd, acc = named["waypoints"], (named.get("speed") if spd is None else spd), (named.get("accel") if acc is None else acc)
                wp = np.asarray(wp if wp is not None else [], dtype=float)
                if wp.ndim == 1 and nd == 1:
                    wp = wp[:, None]
                if wp.ndim != 2 or wp.shape[1] != nd or not 1 <= len(wp) <= MAX_WAYPOINTS or not np.all(np.isfinite(wp)):
                    bad(f"waypoints 应为 1–{MAX_WAYPOINTS} 个点、每个点 {nd} 个数(和 axes 一致)"); continue
                spd = np.atleast_1d(np.asarray(0.05 if spd is None else spd, dtype=float))
                spd = np.full(len(wp), spd[0]) if spd.size == 1 else spd
                if spd.shape != (len(wp),) or np.any(spd <= 0) or np.any(spd > 0.5):
                    bad("speed 应为一个数,或和 waypoints 一样多的数(每个都在 0–0.5 m/s)"); continue
                if t.get("speed_scale") is not None:                 # 2026-10-12:整条路径的速度倍率(现成路径的速度已配好,大模型只说快慢)
                    scale = float(t["speed_scale"])
                    if not 0.1 <= scale <= 4.0:
                        bad("speed_scale 应在 0.1–4"); continue
                    spd = np.clip(spd * scale, 1e-4, 0.5)
                    extra["speed_scale"] = scale
                acc = float(0.2 if acc is None else acc)
                if not 0.01 <= acc <= 2.0:
                    bad("accel 应在 0.01–2 m/s²"); continue
                extra["path_raw"] = {"frame": frame, "idx": tuple(int(i) for i in idx), "point": tuple(np.round(extra.get("point", np.zeros(3)), 6).tolist()),
                                     "wp": wp.copy(), "spd": spd.copy(), "acc": acc}    # 续接用(sim.ClosedLoop.path_resume):和上一份规格的同一条折线比对
                if "tool" in frames:                              # 把当前值接在最前面:从现在的位置走向第一个路点
                    Rf, pf = (np.asarray(a, dtype=float) for a in frames[frame])
                    Rt, pt_ = (np.asarray(a, dtype=float) for a in frames["tool"])
                    now = ((pt_ + Rt @ extra.get("point", np.zeros(3)) - pf) @ Rf)[idx]
                    wp, spd = np.vstack([now, wp]), np.concatenate([spd[:1], spd])
                extra["path_t"], extra["path_x"], extra["path_T"] = path_timing(wp, spd, acc)
                target = wp[-1].copy()

            # —— 模式需要的数值齐不齐
            for key, val in (("target", target), ("lb", lb), ("ub", ub)):
                if val is not None and len(val) != nd:
                    bad(f"{key} 的长度 {len(val)} 与选中的分量数 {nd} 不符"); val = "bad"; break
            else:
                val = None
            if val == "bad":
                continue
            if mode in ("target", "target+range") and target is None:
                bad("mode 含 target 但没给 target"); continue
            if mode in ("range", "target+range") and (lb is None or ub is None):
                bad("mode 含 range 但没给 lb / ub"); continue
            if mode == "upper" and ub is None or mode == "lower" and lb is None:
                bad(f"mode = {mode} 但没给对应的界"); continue
            if lb is not None and ub is not None and np.any(lb >= ub):
                bad("lb >= ub"); continue

            # —— 第 1 层:力矩不允许 target;范围裁剪到硬件限位
            if level == "joint":
                if attr in ("tau_act", "tau_ext") and mode in ("target", "target+range"):
                    if lb is None or ub is None:
                        bad("力矩项不允许 target,且没有可用的 range"); continue
                    warnings.append(f"{tid}: 第 1 层 {attr} 不允许 target,已改为 range"); mode, target = "range", None
                lo, hi = {"q": (limits.q_min[idx], limits.q_max[idx]), "dq": (-limits.dq_max[idx], limits.dq_max[idx]),
                          "tau_act": (-limits.tau_max[idx], limits.tau_max[idx]), "tau_ext": (-limits.tau_max[idx], limits.tau_max[idx])}[attr]
                for name, val in (("lb", lb), ("ub", ub), ("target", target)):
                    if val is not None and (np.any(val < lo - 1e-9) or np.any(val > hi + 1e-9)):
                        warnings.append(f"{tid}: {name} 超出硬件限位,已裁剪")
                lb = None if lb is None else np.clip(lb, lo, hi)
                ub = None if ub is None else np.clip(ub, lo, hi)
                target = None if target is None else np.clip(target, lo, hi)
                if lb is not None and ub is not None and np.any(lb >= ub):
                    bad("裁剪到硬件限位后 lb >= ub"); continue

            # —— 力位互补:记下哪些 (frame, 轴) 上有位置目标 / 力目标
            if level == "tcp_motion" and attr == "pos" and mode in ("target", "target+range"):
                pos_target_axes |= {(frame, int(i)) for i in idx}
            if level == "tcp_force" and attr == "force" and mode in ("target", "target+range"):
                force_target_axes |= {(frame, int(i)) for i in idx}
            if level == "tcp_force":
                if attr in ("force", "force_norm") and sigma < 1.0:   # 力的 sigma 太小等于把力环增益调得很高,会振荡
                    warnings.append(f"{tid}: 力的 sigma {sigma} 太小,已改为 1.0 N")
                    sigma = 1.0
                if attr == "force":
                    on_axis = 2 in idx                             # z:surface 的法向 / tool 的前向,唯一支持的力轴
                    if str(frame) == "tool" and np.any(idx != 2):
                        bad("frame = tool 时 force 只支持 z 轴(沿工具往前推)"); continue
                    if mode in ("target", "target+range") and np.any(idx != 2):
                        bad("表面 x、y 方向的力是摩擦力,只能写 range / upper / lower,不能写 target"); continue
                    if on_axis:
                        force_axis_terms.append(tid)
                        if mode in ("target", "target+range"):
                            f_des = float(target[list(idx).index(2)])
                        if extra.get("point") is not None:
                            force_point = extra["point"]
                elif attr == "force_norm" and mode not in ("range", "upper"):
                    bad("force_norm 只支持 range / upper"); continue
                elif attr == "friction_ratio" and mode != "upper":
                    bad("friction_ratio 只支持 upper"); continue
                elif attr == "grasp_lever":
                    pass                                           # 纯几何量,不占力轴、不算力项的 frame
                elif attr == "torque":
                    if mode not in ("range", "upper"):
                        bad("torque 只支持 range / upper(v0.1 不开放力矩目标)"); continue
                    warnings.append(f"{tid}: torque 没有预测模型,这一项恒为 0")
                if attr != "grasp_lever":
                    force_frames.add(frame)

            common = dict(id=tid, level=level, attr=attr, idx=idx, sigma=sigma, gain=PRIORITY[priority] * w, penalty=penalty,
                          timing=timing, profile=profile, t_ramp=t_ramp, frame=frame, extra=extra)
            if mode in ("target", "target+range"):
                tgt = dict(common)
                if penalty == "hard":                         # hard 是「出界即大罚」;用在 target 上残差永远不为零,等于永远在罚
                    warnings.append(f"{tid}: hard 只能用于 range / upper / lower,target 部分已按 quadratic 处理")
                    tgt["penalty"] = "quadratic"
                terms.append(Term(kind="target", target=target, lb=None, ub=None, **tgt))
            if mode in ("range", "target+range", "upper", "lower"):
                terms.append(Term(kind="deadzone", target=None, lb=lb if mode != "upper" else None,
                                  ub=ub if mode != "lower" else None, **{**common, "id": tid + ("/range" if mode == "target+range" else "")}))
            if mode == "target+range":
                notes.append(f"{tid}: target+range 的两部分共用同一组 sigma / weight")
            if frame == "tool" and attr in ("pos", "pos_ball", "ori", "ori_cone"):
                notes.append(f"{tid}: frame=tool 取窗口开始时刻的 TCP 位姿并冻结")

        except (TypeError, ValueError, KeyError, AttributeError, IndexError, ZeroDivisionError) as e:
            bad(f"字段类型或格式不对: {type(e).__name__}: {e}")

    clash = pos_target_axes & force_target_axes
    if clash:
        return CompiledSpec(False, [], warnings, rejected, f"力位冲突:{sorted(clash)} 上同时有 pos target 和 force target", notes)
    if len(force_frames) > 1:
        return CompiledSpec(False, [], warnings, rejected, f"力项用了多个 frame {sorted(force_frames)},一个窗口只支持一个", notes)
    force_axis = None
    if force_axis_terms:
        frame = next(iter(force_frames))
        Rf = np.asarray(frames[frame][0], dtype=float)
        n = Rf[:, 2] if frame == "tool" else -Rf[:, 2]          # 压入方向:tool 是 +z,surface 是 -z(z 为外法向)
        for fr, i in pos_target_axes:                           # 力位互补(取舍 7):位置 target 的方向不能和力轴接近平行
            if abs(float(np.asarray(frames[fr][0], dtype=float)[:, i] @ n)) > 0.5:
                return CompiledSpec(False, [], warnings, rejected,
                                    f"力位冲突:{fr} 的 {'xyz'[i]} 方向有 pos target,而这个方向是力轴({frame} 的 z)。力轴上不能再写位置 target", notes)
        force_axis = {"frame": frame, "n": n, "F_des": f_des, "origin": np.asarray(frames[frame][1], dtype=float), "terms": force_axis_terms, "point": force_point}
    gripper = spec.get("gripper")
    if gripper is not None:
        try:
            if isinstance(gripper, str):
                gripper = {"open": {"width": 0.08}, "close": {"width": 0.0}}[gripper.strip().lower()]
            gripper = {"width": float(np.clip(float(gripper["width"]), 0.0, 0.08)), "force": float(np.clip(float(gripper.get("force", 20.0)), 1.0, 70.0))}
        except (KeyError, TypeError, ValueError, AttributeError):
            rejected.append(("gripper", 'gripper 应写成 {"width": 米, "force": 牛} 或 "open" / "close"'))
            gripper = None
    return CompiledSpec(True, terms, warnings, rejected, None, sorted(set(notes)), intent=str(spec.get("intent", "")),
                        skipped_l3=skipped, gripper=gripper, force_axis=force_axis)
