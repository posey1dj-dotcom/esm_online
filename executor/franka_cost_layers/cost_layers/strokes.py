# -*- coding: utf-8 -*-
"""把「要写 / 要画的内容」变成笔尖要走的折线 —— 给代价规格里 profile = "path" 的项用(spec.py 取舍 10)。

    glyph(ch)                          一个字的笔画(单位字框里的折线,x 向右、y 向上)和字宽
    layout(items, height, …)           一串内容(文字 / 自己给的折线)排版到纸面上,返回笔画列表(米,纸面坐标)
    pen_path(strokes, depth, …)        笔画列表 → 带抬笔 / 落笔的三维折线和每段的速度(纸面坐标系,z 朝外)

笔画数据(都是「单线」字形,即笔尖走的中心线,不是轮廓):
    · 汉字:data/hanzi_medians.json,取自 makemeahanzi 的 graphics.txt 的 medians 字段(9574 个字,字形来自文鼎开放字体,
      Arphic Public License)。坐标系是 1024 的字框,左上 (0, 900)、右下 (1024, -124)。
    · 英文、数字、标点:data/futural.jhf(Hershey 单线字体 Roman Simplex,ASCII 32–126)。
没有收录的字符(中文标点、生僻字……)由字体库 fonts.py 补(2026-10-20;原来报 KeyError):默认从文鼎 PL 中楷的轮廓抽中心线。
换字体(楷体 / 文楷 / 仿宋 / 宋体 / 黑体 / 自己给的字体文件):glyph、layout 的 font / latin 参数,见 fonts.py。
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
LATIN_CAP, LATIN_BASE = 0.70, 0.14            # 英文大写字母的高度、基线离字框底边的距离(字框高度为 1)


@lru_cache(maxsize=1)
def _hanzi() -> dict:
    return json.loads((DATA / "hanzi_medians.json").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _hershey() -> dict:
    """{字符: (笔画列表, 字宽)};Hershey 的坐标以字母 'R' 为零点,y 向下,大写字母占 y = -12…9。"""
    out, s = {}, LATIN_CAP / 21.0
    lines = [ln for ln in (DATA / "futural.jhf").read_text().splitlines() if ln.strip()]
    for code, ln in zip(range(32, 127), lines):
        left, right = ord(ln[8]) - 82, ord(ln[9]) - 82
        strokes, cur = [], []
        for a, b in zip(ln[10::2], ln[11::2]):
            if a == " " and b == "R":                              # 抬笔
                strokes.append(cur); cur = []
            else:
                cur.append([(ord(a) - 82 - left) * s, LATIN_BASE + (9 - (ord(b) - 82)) * s])
        strokes.append(cur)
        out[chr(code)] = ([np.array(k) for k in strokes if len(k) >= 2], (right - left) * s)
    return out


def glyph(ch: str, font: str | None = None, latin: str | None = None):
    """-> (笔画列表 [每条 (n,2)],字宽)。字框高度为 1,左下角是 (0, 0)。
    font / latin 都不给 = 原来的字库(makemeahanzi + Hershey Roman Simplex),没收录的字退到字体库的楷体;给了就整套用 fonts.glyph。"""
    from . import fonts
    if font is not None or latin is not None:
        return fonts.glyph(ch, font, latin)
    if ch in _hershey():
        return _hershey()[ch]
    med = _hanzi().get(ch)
    if med is None:
        return fonts.glyph(ch, "kai")
    return [np.array([[x / 1024.0, (y + 124.0) / 1024.0] for x, y in m]) for m in med], 1.0


def densify(poly: np.ndarray, step: float) -> np.ndarray:
    """折线上每隔不超过 step 插一个点(形状不变)。"""
    out = [poly[:1]]
    for a, b in zip(poly[:-1], poly[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out.append(a + (b - a) * (np.arange(1, n + 1) / n)[:, None])
    return np.concatenate(out)


def layout(items: list, height: float, width_max: float = 0.20, height_max: float = 0.20, spacing: float = 0.08, line_gap: float = 0.25,
           font: str | None = None, latin: str | None = None):
    """items:[{"text": "…"}(可以带换行)或 {"strokes": [[[u,v],…],…], "width": 占几个字宽}(自己给的折线,单位字框 0–1)]。
    height:一个字框的高度(米)。排成若干行,整体居中在纸面坐标原点;超出 width_max × height_max 就整体缩小。
    font / latin:字体(见 glyph);不限字数、自动换行分页的排版在 typeset.py。
    返回 (笔画列表 [每条 (n,2),米],实际用的字高,[每一笔属于哪个字符])。"""
    lines, cur = [[]], 0.0
    for it in items:
        if it.get("strokes") is not None:
            w = float(it.get("width", 1.0))
            lines[-1].append(([np.asarray(s, dtype=float) for s in it["strokes"] if len(s) >= 2], w, "图形"))
            continue
        for ch in str(it.get("text", "")):
            if ch == "\n":
                lines.append([])
            elif ch.isspace():
                lines[-1].append(([], 1.0 if ch == "\u3000" else 0.5, " "))
            else:
                g, w = glyph(ch, font, latin)
                lines[-1].append((g, w, ch))
    strokes, owners, widths = [], [], []
    for li, line in enumerate(lines):
        x = 0.0
        for g, w, ch in line:
            for s in g:
                strokes.append(s + [x, -li * (1.0 + line_gap)]); owners.append(ch)
            x += w + spacing
        widths.append(max(x - spacing, 0.0))
    if not strokes:
        raise ValueError("没有可写的内容")
    W, H = max(widths), len(lines) + (len(lines) - 1) * line_gap
    scale = min(height, width_max / W, height_max / H)
    centre = np.array([W / 2.0, 1.0 - H / 2.0])
    return [(s - centre) * scale for s in strokes], scale, owners


def pen_path(strokes: list, depth: float = 0.003, hover: float = 0.010, v_draw: float = 0.02, v_travel: float = 0.08, v_plunge: float = 0.02,
             step: float = 0.004, tip_radius: float = 0.0, land_z: float | None = None, v_land: float = 0.003, dwell: float = 0.0, pre_dwell: float = 0.0,
             end_dwell: float = 0.0, v_lift: float | None = None):
    """笔画(纸面坐标 xy,米)→ 笔尖的三维折线:每一笔 = 起点上方 hover → 落到 -depth(笔尖名义上压进纸面这么深)→ 沿笔画走 → 抬到 hover。
    折线说的是被控点(笔尖球心)的位置:tip_radius 是它到笔尖最低点的距离,所有高度都加上它。
    land_z(2026-10-08,默认 None = 和原来一样):落笔时先以 v_plunge 降到纸面上方 land_z,最后这一截(含压进纸面的深度)改用 v_land 慢慢落,
    免得硬接触下一头扎进去(真机 13–20 mm/s 落笔,0.1 s 里就顶出十几牛,笔压闭环来不及退)。
    dwell(2026-10-08,默认 0 = 和原来一样):每一笔落到书写深度之后原地停这么多秒再开始走(真机的笔压闭环在这段时间里把笔压调好,见 real.py press_on 的 mode="hold")。
    路径没有「停」这种段,做法是在落点正下方 0.02 mm 处加一个点,用 0.02 mm / dwell 的速度走过去。
    pre_dwell(2026-10-11,默认 0):每一笔在起点上方 hover 处先停这么多秒再落(拖笔姿态要先把笔杆转到这一笔的方向;见 trail_yaw)。
    end_dwell(2026-10-12 晚,默认 0):每一笔走到终点后原地停这么多秒再抬(探到力模式:快笔时规划器参考落后时间表 0.5–1 s,按时抬笔会把笔画尾巴切掉)。
    返回 (waypoints (n,3), speed (n,):走到每个点的那一段的速度, [每一笔在 waypoints 里的下标范围])。"""
    pts, spd, spans = [], [], []
    for s in strokes:
        s = densify(np.asarray(s, dtype=float), step)
        pts.append([s[0, 0], s[0, 1], hover + tip_radius]); spd.append(v_travel)
        if pre_dwell > 0.0:
            pts.append([s[0, 0], s[0, 1], hover + tip_radius - 2.0e-5]); spd.append(2.0e-5 / pre_dwell)
        slow = land_z is not None and 0.0 < land_z < hover
        if slow:
            pts.append([s[0, 0], s[0, 1], land_z + tip_radius]); spd.append(v_plunge)
        a = len(pts)
        for i, (x, y) in enumerate(s):
            pts.append([x, y, tip_radius - depth]); spd.append(v_draw)
            if i == 0 and dwell > 0.0:
                pts.append([x, y, tip_radius - depth - 2.0e-5]); spd.append(2.0e-5 / dwell)
        spd[a] = v_land if slow else v_plunge
        if end_dwell > 0.0:
            pts.append([s[-1, 0], s[-1, 1], tip_radius - depth - 2.0e-5]); spd.append(2.0e-5 / end_dwell)
        spans.append((a, len(pts)))
        pts.append([s[-1, 0], s[-1, 1], hover + tip_radius]); spd.append(v_plunge if v_lift is None else v_lift)   # v_lift(2026-10-13,默认 None = 和原来一样用 v_plunge):写完一笔抬笔的速度
    return np.array(pts), np.array(spd), spans


# ───────────────────────────────────────────────────────────── 拖笔姿态(2026-10-11,写字力度三层改造的第 2 层)
# 纸对笔尖的合力 = 法向力 + 摩擦力(摩擦反着笔尖的运动方向)。笔杆轴线和这个合力重合时,合力穿过抓点,对夹爪的力矩为零,笔就不会在指间转。
# 书写倾角(笔杆离竖直多少度)由几何定死(笔杆、手指不能碰纸),这里只调【倾斜的方位】:让笔尖那头在运动方向的前面(笔被「拖」着走)。
# 量化:倾角 θ、摩擦系数 μ 时,力矩 ∝ L·N·|sin θ − μ cos θ|(拖)对 L·N·|sin θ + μ cos θ|(推);θ = 30°、μ = 0.4 时相差 5.5 倍。
def trail_yaw(wp: np.ndarray, h0: np.ndarray, yaw_max: float = math.radians(100.0), z_on: float = 0.0005, look_ahead: float = 0.004, per_stroke: bool = True,
              yaw_min: float | None = None) -> np.ndarray:
    """每个路点上笔杆该绕纸面法向(z)转多少(rad),使笔尖在抓点的【前方】(运动方向)。
    wp:笔尖折线(纸面坐标,z 朝外);h0:现在的书写姿态下「抓点 → 笔尖」的水平方向(纸面坐标,单位向量);
    yaw_max:转角限制(关节 7 的行程有限,超出的方向只能部分对齐);z_on:高度低于它的点算落笔段。
    落笔段的点取该点往前 look_ahead 米内的切向(拐角处提前转);抬笔 / 落笔 / 悬空的点用下一笔开头的方向(落笔前先转好)。
    per_stroke(默认 True,2026-10-11 仿真后改):一笔之内方位不变,取这一笔的总方向(起点到终点的弦);转动只发生在抬笔的时候。
      行笔中转手会把姿态跟踪误差折成笔尖的位置误差(力臂 65 mm × 0.05 rad = 3 mm),笔压反而忽大忽小(仿真里峰值 11 N);弯笔画上力臂稍大,但笔压稳。"""
    n = len(wp)
    psi = np.full(n, np.nan)
    down = wp[:, 2] <= z_on
    a0 = math.atan2(h0[1], h0[0])
    lo = -yaw_max if yaw_min is None else yaw_min                           # 转角范围可以不对称(由手臂能到的位形区间定,见 sim_write.yaw_interval)
    if per_stroke:
        i = 0
        while i < n:
            if not down[i]:
                i += 1; continue
            j = i
            while j + 1 < n and down[j + 1]:
                j += 1
            d = wp[j, :2] - wp[i, :2]
            if np.linalg.norm(d) < 1e-6 and j > i:                           # 起点和终点重合(封闭的笔画):用前半段的方向
                d = wp[(i + j) // 2, :2] - wp[i, :2]
            if np.linalg.norm(d) > 1e-6:
                a = math.atan2(d[1], d[0]) - a0
                psi[i:j + 1] = float(np.clip((a + math.pi) % (2 * math.pi) - math.pi, lo, yaw_max))
            i = j + 1
        last = 0.0
        for i in range(n - 1, -1, -1):
            if np.isnan(psi[i]):
                psi[i] = last
            else:
                last = psi[i]
        return np.nan_to_num(psi)
    for i in range(n):
        if not down[i]:
            continue
        j, acc = i, 0.0
        while j + 1 < n and down[j + 1] and acc < look_ahead:          # 往前看一小段(拐角处提前转)
            acc += float(np.linalg.norm(wp[j + 1, :2] - wp[j, :2])); j += 1
        d = wp[j, :2] - wp[i, :2] if j > i else (wp[i, :2] - wp[i - 1, :2] if i > 0 and down[i - 1] else np.zeros(2))
        if np.linalg.norm(d) < 1e-6:
            continue
        a = math.atan2(d[1], d[0]) - a0
        psi[i] = float(np.clip((a + math.pi) % (2 * math.pi) - math.pi, lo, yaw_max))
    # 没定下来的点(抬笔、悬空、原地停):用后面第一个定了的,末尾用前面的;全都没有就 0
    last = 0.0
    for i in range(n - 1, -1, -1):
        if np.isnan(psi[i]):
            psi[i] = last
        else:
            last = psi[i]
    for i in range(1, n):                                                 # 极短的落笔段(单点)可能仍是 nan 之外的 0:保持连续性,后向填完就够了
        pass
    return np.nan_to_num(psi)


def rate_limit(x: np.ndarray, t: np.ndarray, rate: float) -> np.ndarray:
    """按时间采样的标量序列限斜率(前向 + 后向各一遍,目标本身就变得机械臂跟得上)。"""
    y = np.asarray(x, float).copy()
    for k in range(1, len(y)):
        dt = max(float(t[k] - t[k - 1]), 1e-9)
        y[k] = y[k - 1] + float(np.clip(y[k] - y[k - 1], -rate * dt, rate * dt))
    for k in range(len(y) - 2, -1, -1):
        dt = max(float(t[k + 1] - t[k]), 1e-9)
        y[k] = y[k + 1] + float(np.clip(y[k] - y[k + 1], -rate * dt, rate * dt))
    return y


def resultant_lever(u: np.ndarray, tilt_from_vertical: float, mu: float, psi: float) -> float:
    """几何核对用:笔杆单位向量 u(抓点 → 笔尖)相对纸的合力方向 f̂ = normalize(ẑ − μ·v̂) 的「力臂系数」|u × f̂|(每牛每米力臂)。
    psi:笔尖相对运动方向的方位差(0 = 笔尖在前,π = 笔尖在后)。"""
    v = np.array([math.cos(psi), math.sin(psi), 0.0])
    f = np.array([0.0, 0.0, 1.0]) - mu * v
    f /= np.linalg.norm(f)
    return float(np.linalg.norm(np.cross(u, f)))
