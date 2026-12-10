# -*- coding: utf-8 -*-
"""排版(2026-10-20):不限字数 —— 按字高自动换行、分页,横排 / 竖排,中文标点避头尾。给 write_agent.py 用。

    typeset(items, char_h, page_w, page_h, font=…, direction="h" | "v", …) -> [页, …]
        items:和 strokes.layout 一样([{"text": …} 或 {"strokes": …, "width": …}]),也可以直接给一个字符串。
        每页 {"strokes": [每条 (n,2),米,纸面坐标], "owners": [每一笔属于哪个字], "cells": [每个字 {"ch", "line", "strokes": [i0, i1), "box": [x0,y0,x1,y1], "pre": 前面是不是空白}],
              "lines": [[该行 / 列第一个 cell 号, 最后一个 + 1], …], "text": 这一页的字}
    纸面坐标和 strokes.layout 相同:x = 字的右方、y = 字的上方,页面中心是原点(write_real_llm_full.py 的 --paper 就是这个点)。
    只有一页时整块内容居中在原点(和 strokes.layout 一样);多页时每页从页面左上角(竖排:右上角)开始排,页与页之间位置一致。
"""
from __future__ import annotations

import math

import numpy as np

from . import strokes as S

NO_START = set("，。、；：？！）】》〉」』”’…—～·,.;:?!)]}%")             # 不放在行首的
NO_END = set("（【《〈「『“‘([{")                                        # 不放在行尾的
V_ROTATE = set("（）【】《》〈〉「」『』—…～()[]{}<>-_~")                       # 竖排时转 90° 的
V_CORNER = set("，。、．,.")                                              # 竖排时挪到格子右上角的


def _is_word(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch in "'-_")


def _units(items, font, latin):
    """内容 → 排版单元 [(kind, 字符, 笔画, 字宽)];kind: "g" 字 / "sp" 空白 / "nl" 换行。"""
    if isinstance(items, str):
        items = [{"text": items}]
    out = []
    for it in items:
        if it.get("strokes") is not None:
            out.append(("g", "图形", [np.asarray(s, float) for s in it["strokes"] if len(s) >= 2], float(it.get("width", 1.0))))
            continue
        for ch in str(it.get("text", "")):
            if ch == "\n":
                out.append(("nl", ch, [], 0.0))
            elif ch == "\r":
                continue
            elif ch.isspace():
                out.append(("sp", ch, [], 1.0 if ch == "　" else 0.5))
            else:
                g, w = S.glyph(ch, font, latin)
                out.append(("g", ch, g, float(w)))
    return out


def _rot(g, about=(0.5, 0.5)):
    """顺时针转 90°(竖排用的括号、破折号)。"""
    c = np.asarray(about)
    return [np.column_stack([(s[:, 1] - c[1]), -(s[:, 0] - c[0])]) + c for s in g]


def _break_lines(units, wmax: float, spacing: float, indent: float):
    """横排断行:([[单元号, …], …], {段首行的行号})。英文单词整体换行(单词本身比一行还长才拆),中文标点避头尾。"""
    lines, cur, x = [], [], 0.0
    firsts = set()
    para_start = True

    def width_of(idx):
        return sum(units[i][3] for i in idx) + spacing * max(len(idx) - 1, 0)

    i = 0
    while i < len(units):
        kind, ch, g, w = units[i]
        if kind == "nl":
            lines.append(cur); cur, x, para_start = [], 0.0, True
            i += 1; continue
        if kind == "sp" and not cur:                                        # 行首的空白不要(段首缩进另算)
            i += 1; continue
        if not cur and para_start and indent > 0:
            x = indent; firsts.add(len(lines))
        para_start = False
        j = i + 1
        if kind == "g" and _is_word(ch):                                    # 一个英文单词作为整体
            while j < len(units) and units[j][0] == "g" and _is_word(units[j][1]):
                j += 1
        word = list(range(i, j))
        add = width_of(word) + (spacing if cur else 0.0)
        if cur and x + add > wmax + 1e-9:
            if len(word) > 1 and width_of(word) > wmax:                    # 单词比整行还长:按字母拆
                word = [i]; j = i + 1; add = units[i][3] + spacing
                if x + add <= wmax + 1e-9:
                    cur.append(i); x += add; i = j; continue
            if units[i][1] in NO_START and len(cur) > 1:                    # 避头:把上一行最后一个字一起带下来
                carry = cur.pop()
                lines.append(cur); cur = [carry]; x = units[carry][3]
            else:
                lines.append(cur); cur, x = [], 0.0
            if kind == "sp" and not cur:                                   # 换行处的空白丢掉
                i += 1; continue
            add = width_of(word) + (spacing if cur else 0.0)
        cur.extend(word); x += add; i = j
        if cur and units[cur[-1]][1] in NO_END and i < len(units) and units[i][0] == "g":
            nxt_w = units[i][3] + spacing
            if x + nxt_w > wmax + 1e-9 and len(cur) > 1:                    # 避尾:开括号不留在行尾
                carry = cur.pop()
                lines.append(cur); cur = [carry]; x = units[carry][3]
    if cur:
        lines.append(cur)
    while lines and not lines[-1]:
        lines.pop()
    return lines, firsts


def typeset(items, char_h: float, page_w: float, page_h: float, font: str | None = None, latin: str | None = None, direction: str = "h",
            spacing: float = 0.08, line_gap: float = 0.35, indent: float = 0.0, center_single: bool = True) -> list:
    """见模块说明。spacing / line_gap / indent 都以字高为单位。"""
    if char_h <= 0 or page_w < char_h or page_h < char_h:
        raise ValueError(f"字高 {char_h * 100:.1f} cm 放不进 {page_w * 100:.1f} × {page_h * 100:.1f} cm 的版面")
    units = _units(items, font, latin)
    if not any(u[0] == "g" for u in units):
        raise ValueError("没有可写的内容")
    pitch = 1.0 + line_gap
    if direction == "v":
        per_line = max(1, int((page_h / char_h + spacing) // (1.0 + spacing)))   # 一列放几个字
        cols, cur = [], []
        for k, (kind, ch, g, w) in enumerate(units):
            if kind == "nl":
                cols.append(cur); cur = []; continue
            if kind == "sp" and not cur:
                continue
            if len(cur) >= per_line:
                if ch in NO_START and len(cur) > 1:
                    carry = cur.pop(); cols.append(cur); cur = [carry]
                else:
                    cols.append(cur); cur = []
                if kind == "sp":
                    continue
            cur.append(k)
        if cur:
            cols.append(cur)
        lines, firsts = [c for c in cols], set()
        n_fit = max(1, int((page_w / char_h + line_gap) // pitch))
    else:
        lines, firsts = _break_lines(units, page_w / char_h, spacing, indent)
        n_fit = max(1, int((page_h / char_h + line_gap) // pitch))
    pages_lines = [(k, lines[k:k + n_fit]) for k in range(0, len(lines), n_fit)] or [(0, [])]
    pages = []
    for l0, pl in pages_lines:
        strokes, owners, cells, spans = [], [], [], []
        for li, line in enumerate(pl):
            a = len(cells)
            pos, pre = (indent if l0 + li in firsts else 0.0), ""
            for k in line:
                kind, ch, g, w = units[k]
                if direction == "v":
                    cw, gg = 1.0, g
                    if ch in V_ROTATE:
                        gg = _rot(g)
                    elif ch in V_CORNER:
                        gg = [s + [0.55, 0.55] for s in g]
                    elif w < 0.95:
                        gg = [s + [(1.0 - w) / 2.0, 0.0] for s in g]          # 窄字(英文、数字)在列里居中
                    ox, oy = -li * pitch - 1.0, -pos - 1.0                  # 以「右上角」为原点:列向左排,字向下排
                    adv = 1.0 + spacing
                else:
                    cw, gg = w, g
                    ox, oy = pos, -li * pitch - 1.0                         # 以「左上角」为原点:字向右排,行向下排
                    adv = w + spacing
                i0 = len(strokes)
                for s in gg:
                    strokes.append(np.asarray(s, float) + [ox, oy]); owners.append(ch)
                if kind == "g":
                    cells.append({"ch": ch, "line": li, "strokes": [i0, len(strokes)], "box": [ox, oy, ox + cw, oy + 1.0], "pre": pre})
                pre = " " if kind == "sp" else ""
                pos += adv
            spans.append([a, len(cells)])
        pages.append({"strokes": strokes, "owners": owners, "cells": cells, "lines": spans,
                      "text": "\n".join("".join(units[k][1] for k in line) for line in pl)})
    # 放到纸面上(米)
    hw, hh = page_w / 2.0 / char_h, page_h / 2.0 / char_h
    for pg in pages:
        if not pg["strokes"]:
            continue
        if len(pages) == 1 and center_single:
            allp = np.vstack([np.array(c["box"]).reshape(2, 2) for c in pg["cells"]])
            shift = -(allp.min(0) + allp.max(0)) / 2.0
        else:
            shift = np.array([hw, hh]) if direction == "v" else np.array([-hw, hh])
        pg["strokes"] = [(s + shift) * char_h for s in pg["strokes"]]
        for c in pg["cells"]:
            b = np.array(c["box"]).reshape(2, 2)
            c["box"] = ((b + shift) * char_h).ravel().round(5).tolist()
    return pages


def pages_summary(pages: list) -> str:
    return ";".join(f"第 {k + 1} 页 {len(p['cells'])} 字 / {len(p['strokes'])} 笔 / {len(p['lines'])} 行" for k, p in enumerate(pages))
