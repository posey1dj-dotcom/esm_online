# -*- coding: utf-8 -*-
"""图像 → 笔画(2026-10-20):照片 / 卡通 / 线稿变成笔尖要走的折线,给 draw_agent.py 用。

    capture(camera, out_dir)                        从固定相机 ZED / 腕部 D435 的常驻采集服务拍一张(BGR)
    subject_mask(img, box)                          主体掩码:SAM2 常驻服务(/tmp/fr3_openvocab.sock)优先,没开就用 GrabCut
    line_image(img, style, detail, mask)            线稿二值图(墨 = 1):
        · "lineart":图本身就是线稿 / 简笔画 / 字 —— 深色的墨直接取出来(大津阈值,深浅自动判断)
        · "edges":照片 / 卡通 —— 双边滤波 → Canny(阈值按 detail 定)→ 连上小缺口 → 去掉碎线;有掩码时只留主体附近,外加主体轮廓
        · "outline":只画主体轮廓,外加少量最强的内部边(detail 越高越多)
    vectorize(binary, min_len_px)                   二值图 → 中心线折线(像素坐标 x 右 y 下;和字体库共用 fonts.centerlines)
    order_strokes(strokes, join_px)                 排顺序(最近邻 + 可翻转方向 + 2-opt 改进)、首尾很近的接成一笔,少抬笔、少空走
    fit(strokes, size_m, page_w, page_h)            像素 → 纸面坐标(米,x 右 y 上,居中在原点),长边 = size_m 且不超出版面
    prune_to_budget(strokes, seconds_fn, budget_s)  写不完就先丢最短的笔画
    render(strokes, …)                              把笔画画成图(给大模型自检、给人看)
"""
from __future__ import annotations

import base64
import json
import os
import socket
from pathlib import Path

import cv2
import numpy as np

from . import fonts as F

ZED_SOCK = "/tmp/fr3_zed_capture.sock"
D435_SOCK = "/tmp/fr3_d435_capture.sock"
SAM_SOCK = "/tmp/fr3_openvocab.sock"


# ───────────────────────────────────────────────────────────── 取图
def _request(sock_path: str, req: dict, timeout_s: float = 120.0) -> dict:
    """常驻服务的协议:一行 JSON 请求、一行 JSON 回复(perception_stack/…/runtime/worker_protocol.py)。"""
    if not os.path.exists(sock_path):
        raise ConnectionError(f"没有服务在 {sock_path} 上监听(先 bash start_services.sh)")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as c:
        c.settimeout(timeout_s)
        c.connect(sock_path)
        c.sendall((json.dumps(req) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = c.recv(1 << 20)
            if not chunk:
                break
            buf += chunk
    if not buf:
        raise ConnectionError(f"{sock_path} 没有回复")
    return json.loads(buf.decode("utf-8").split("\n", 1)[0])


def capture(camera: str, out_dir: Path) -> np.ndarray:
    """camera: "zed"(固定相机,看整张桌子)/ "wrist"(腕部 D435,看手臂下方)。返回 BGR。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    if camera == "zed":
        rep = _request(ZED_SOCK, {"output_dir": str(out_dir), "stereo": False, "lean": False, "resettle_frames": 2}, 60.0)
        f = out_dir / "rgb.png"
    elif camera == "wrist":
        rep = _request(D435_SOCK, {"output_dir": str(out_dir), "frames": 1}, 60.0)
        d = Path(rep.get("best_frame_dir") or out_dir)
        cands = [p for p in sorted(d.glob("*.png")) if any(k in p.name for k in ("rgb", "color"))] or sorted(d.glob("*.png"))
        f = cands[0] if cands else d / "rgb.png"
    else:
        raise ValueError(f"不认识的相机 {camera}")
    if rep.get("ok") is False:
        raise RuntimeError(f"拍照失败:{rep}")
    img = cv2.imread(str(f))
    if img is None:
        raise RuntimeError(f"拍照没有得到图片({f})")
    return img


# ───────────────────────────────────────────────────────────── 主体
def subject_mask(img: np.ndarray, box: list, work_dir: Path | None = None) -> tuple:
    """box = [x1, y1, x2, y2](像素)。返回 (掩码 uint8 0/1, 用的方法)。"""
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if work_dir is not None and os.path.exists(SAM_SOCK):
        try:
            work_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(work_dir / "rgb.png"), img)
            rep = _request(SAM_SOCK, {"frame_dir": str(work_dir), "points": [{"name": "subject", "x": (x1 + x2) / 2, "y": (y1 + y2) / 2, "box": [x1, y1, x2, y2]}],
                                      "return_masks": True}, 120.0)
            if rep.get("ok", True) and rep.get("masks_png_b64"):
                m = cv2.imdecode(np.frombuffer(base64.b64decode(rep["masks_png_b64"][0]), np.uint8), cv2.IMREAD_GRAYSCALE)
                if m is not None and m.shape == (h, w) and (m > 0).sum() > 0.05 * (x2 - x1) * (y2 - y1):
                    return (m > 0).astype(np.uint8), "SAM2"
        except Exception:                                                  # noqa: BLE001   服务不在 / 出错:退到 GrabCut
            pass
    bx, by = max(2, int(0.02 * w)), max(2, int(0.02 * h))                 # GrabCut 要框外有背景可学:框贴着图边时往里收一点
    x1, y1, x2, y2 = max(x1, bx), max(y1, by), min(x2, w - bx), min(y2, h - by)
    mask = np.zeros((h, w), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(img, mask, (x1, y1, max(1, x2 - x1), max(1, y2 - y1)), bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
        m = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    except cv2.error:
        m = np.zeros((h, w), np.uint8)
    if m.sum() < 0.05 * (x2 - x1) * (y2 - y1):                            # 分不出来:整个框都算
        m[:] = 0; m[y1:y2, x1:x2] = 1
        return m, "框"
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)  # 只留最大的一块,补洞
    if n > 1:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        m = (lab == k).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    return m, "GrabCut"


# ───────────────────────────────────────────────────────────── 线稿
def _resize_long(img: np.ndarray, long_px: int) -> tuple:
    h, w = img.shape[:2]
    s = long_px / max(h, w)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=interp), s


def _drop_small(b: np.ndarray, min_px: int) -> np.ndarray:
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_px
    return keep[lab].astype(np.uint8)


def line_image(img: np.ndarray, style: str = "edges", detail: float = 0.5, mask: np.ndarray | None = None, crop: list | None = None) -> dict:
    """-> {"binary": 线稿(墨 = 1), "scale": 线稿像素 / 原图像素, "offset": 裁剪左上角(原图像素), "gray": 裁剪后的灰度(给预览)}。
    crop = [x1, y1, x2, y2](原图像素):先裁到主体框(四周留 4% 边)。detail ∈ [0, 1]:越大线越多越细碎。"""
    detail = float(np.clip(detail, 0.0, 1.0))
    H, W = img.shape[:2]
    x1, y1, x2, y2 = (0, 0, W, H) if crop is None else crop
    mx, my = 0.04 * (x2 - x1), 0.04 * (y2 - y1)
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(W, x2 + mx)), int(min(H, y2 + my))
    sub = img[y1:y2, x1:x2]
    msub = None if mask is None else mask[y1:y2, x1:x2]
    long_px = 720 if style == "lineart" else int(280 + 360 * detail)      # 工作分辨率:照片细节越多越大;线稿一律高分辨率(线要描得准)
    sub, s = _resize_long(sub, long_px)
    if msub is not None:
        msub = cv2.resize(msub, (sub.shape[1], sub.shape[0]), interpolation=cv2.INTER_NEAREST)
    gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY) if sub.ndim == 3 else sub
    min_px = int(round(long_px * (0.05 - 0.035 * detail)))                # 比这短的碎线不要
    if style == "lineart":
        g = cv2.GaussianBlur(gray, (3, 3), 0)
        t = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
        b = ((g < t) if g.mean() > 127 else (g > t)).astype(np.uint8)       # 浅底深线(常见)取暗的;深底浅线取亮的
        if msub is not None and msub.mean() < 0.98:
            b &= cv2.dilate(msub, np.ones((5, 5), np.uint8))
        b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        b = _drop_small(b, 4)                                              # 线稿里的短线(太阳光芒、点)都是有意画的,只去噪点
    else:
        sm = cv2.bilateralFilter(sub, 9, 60, 7) if sub.ndim == 3 else gray
        g = cv2.cvtColor(sm, cv2.COLOR_BGR2GRAY) if sm.ndim == 3 else sm
        g = cv2.GaussianBlur(g, (0, 0), 1.6 - 1.0 * detail)
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        mag = np.hypot(gx, gy)                                             # 和 Canny(L2 梯度、3×3 Sobel)同一个量纲
        if msub is not None and msub.mean() < 0.98:
            ref = mag[cv2.dilate(msub, np.ones((5, 5), np.uint8)) > 0]     # 阈值只看主体附近,背景再乱也不影响
        else:
            ref = mag.ravel()
        strong = (3.0 + 13.0 * detail) if style == "edges" else (1.5 + 4.0 * detail)   # 梯度最强的百分之几算「强边」
        hi = max(float(np.percentile(ref, 100.0 - strong)), 20.0)
        e = (cv2.Canny(g, 0.4 * hi, hi, L2gradient=True) > 0).astype(np.uint8)
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))   # 连上 1–2 像素的缺口
        if msub is not None and msub.mean() < 0.98:
            near = cv2.dilate(msub, np.ones((5, 5), np.uint8))
            e &= near
            cnts, _ = cv2.findContours(msub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            sil = np.zeros_like(e)
            cv2.drawContours(sil, cnts, -1, 1, 1)
            sil[:3, :] = sil[-3:, :] = 0; sil[:, :3] = sil[:, -3:] = 0       # 主体被画面边缘截断的地方不是轮廓,不画那条边
            e = np.maximum(e, sil)
        b = _drop_small(e, min_px)
    return {"binary": b.astype(np.uint8), "scale": s, "offset": [x1, y1], "gray": gray}


# ───────────────────────────────────────────────────────────── 矢量化
def _len(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def ink_box(img: np.ndarray, pad: float = 0.02) -> list | None:
    """线稿 / 简笔画的墨所在的外接框 [x1, y1, x2, y2](原图像素);图是空白返回 None。"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    t = cv2.threshold(cv2.GaussianBlur(g, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    ink = ((g < t) if g.mean() > 127 else (g > t)).astype(np.uint8)
    ink = _drop_small(ink, 6)
    ys, xs = np.nonzero(ink)
    if len(xs) == 0:
        return None
    h, w = g.shape
    px, py = pad * w, pad * h
    return [max(0, xs.min() - px), max(0, ys.min() - py), min(w, xs.max() + px), min(h, ys.max() + py)]


def vectorize(b: np.ndarray, min_len_px: float = 6.0, eps_px: float = 0.9, keep_dots: bool = False) -> list:
    """线稿二值图 → [每条 (n,2) 像素坐标 (x 右, y 下)]。keep_dots:比 min_len_px 短的小墨块(眼睛、标点)留成一个点(两点的极短线)。"""
    out = []
    for c in F.centerlines(b, spur=1.6, pair_deg=40.0):
        if len(c) >= 5:
            sm = c.copy()
            sm[1:-1] = (c[:-2] + 2 * c[1:-1] + c[2:]) / 4.0
            c = sm
        if _len(c) < min_len_px:
            if keep_dots:
                m = c.mean(0)
                out.append(np.array([[m[1] - 0.5, m[0]], [m[1] + 0.5, m[0]]]))
            continue
        c = F._rdp(c, eps_px)
        out.append(c[:, ::-1].astype(float))                              # (y,x) → (x,y)
    return out


def order_strokes(strokes: list, join_px: float = 0.0, start=None) -> list:
    """最近邻排顺序(每一笔可以倒着画)+ 2-opt 改进空走;前一笔终点和后一笔起点相距 < join_px 的接成一笔。"""
    if not strokes:
        return []
    S = [np.asarray(s, float) for s in strokes]
    n = len(S)
    starts = np.array([s[0] for s in S]); ends = np.array([s[-1] for s in S])
    used = np.zeros(n, bool)
    cur = np.array(start, float) if start is not None else np.array([starts[:, 0].min(), starts[:, 1].min()])
    seq = []
    for _ in range(n):
        d0 = np.linalg.norm(starts - cur, axis=1); d1 = np.linalg.norm(ends - cur, axis=1)
        d0[used] = d1[used] = np.inf
        i0, i1 = int(np.argmin(d0)), int(np.argmin(d1))
        if d0[i0] <= d1[i1]:
            seq.append((i0, False)); used[i0] = True; cur = ends[i0]
        else:
            seq.append((i1, True)); used[i1] = True; cur = starts[i1]
    P = [S[i][::-1] if r else S[i] for i, r in seq]

    def gap(a, b):
        return float(np.linalg.norm(P[a][-1] - P[b][0]))
    if n <= 600:                                                           # 2-opt:把一段顺序整体倒过来(段内每笔也倒向),空走变短就采用
        improved, rounds = True, 0
        while improved and rounds < 6:
            improved, rounds = False, rounds + 1
            for i in range(0, n - 2):
                for j in range(i + 2, n):
                    a_end, b_start = P[i][-1], P[i + 1][0]
                    c_end = P[j][-1]
                    d_next = P[j + 1][0] if j + 1 < n else None
                    old = np.linalg.norm(a_end - b_start) + (np.linalg.norm(c_end - d_next) if d_next is not None else 0.0)
                    new = np.linalg.norm(a_end - c_end) + (np.linalg.norm(b_start - d_next) if d_next is not None else 0.0)
                    if new < old - 1e-9:
                        P[i + 1:j + 1] = [p[::-1] for p in P[i + 1:j + 1][::-1]]
                        improved = True
    out = [P[0]]
    for p in P[1:]:
        if join_px > 0 and np.linalg.norm(out[-1][-1] - p[0]) < join_px:
            out[-1] = np.vstack([out[-1], p[1:] if np.allclose(out[-1][-1], p[0]) else p])
        else:
            out.append(p)
    return out


def travel(strokes: list) -> tuple:
    """(落笔总长, 空走总长),和输入同单位。"""
    down = sum(_len(s) for s in strokes)
    air = sum(float(np.linalg.norm(a[-1] - b[0])) for a, b in zip(strokes[:-1], strokes[1:]))
    return down, air


def fit(strokes_px: list, size_m: float, page_w: float, page_h: float, margin: float = 0.004) -> tuple:
    """像素(x 右 y 下)→ 纸面(米,x 右 y 上),整体居中在原点;长边 = size_m,但不超出版面(四周留 margin)。返回 (笔画, 实际宽, 实际高)。"""
    allp = np.vstack(strokes_px)
    lo, hi = allp.min(0), allp.max(0)
    wh = np.maximum(hi - lo, 1e-9)
    s = min(size_m / max(wh), (page_w - 2 * margin) / wh[0], (page_h - 2 * margin) / wh[1])
    c = (lo + hi) / 2.0
    out = [np.column_stack([(p[:, 0] - c[0]) * s, -(p[:, 1] - c[1]) * s]) for p in strokes_px]
    return out, float(wh[0] * s), float(wh[1] * s)


def clean_paper(strokes_m: list, min_len_m: float = 0.0015, eps_m: float = 0.00025, dot_m: float = 0.0) -> list:
    """按纸上的尺寸再收拾一遍:比 min_len_m 短的线不要(dot_m > 0 时改成一个这么长的小横点,眼睛这类点要留)、化简到 eps_m。"""
    out = []
    for s in strokes_m:
        if _len(s) < min_len_m:
            if dot_m > 0:
                c = np.asarray(s, float).mean(0)
                out.append(np.array([c - [dot_m / 2, 0.0], c + [dot_m / 2, 0.0]]))
            continue
        out.append(F._rdp(np.asarray(s, float), eps_m))
    return out


def prune_to_budget(strokes: list, seconds_fn, budget_s: float) -> tuple:
    """写不完就按长度从短到长丢笔画(保持原来的顺序),直到 seconds_fn(笔画) ≤ budget_s。返回 (笔画, 丢了几笔)。"""
    t = seconds_fn(strokes)
    if t <= budget_s or len(strokes) <= 1:
        return strokes, 0
    order = np.argsort([_len(s) for s in strokes])
    lo, hi = 0, len(strokes) - 1                                           # 二分:丢掉最短的 k 笔
    while lo < hi:
        k = (lo + hi) // 2
        drop = set(order[:k].tolist())
        if seconds_fn([s for i, s in enumerate(strokes) if i not in drop]) <= budget_s:
            hi = k
        else:
            lo = k + 1
    drop = set(order[:lo].tolist())
    return [s for i, s in enumerate(strokes) if i not in drop], lo


def render(strokes: list, size_px: int = 512, flip_y: bool = True, lw: int = 2, pad: int = 16) -> np.ndarray:
    """笔画画成白底黑线的图(BGR)。flip_y:输入是 y 向上的纸面坐标。"""
    if not strokes:
        return np.full((size_px, size_px, 3), 255, np.uint8)
    allp = np.vstack(strokes)
    lo, hi = allp.min(0), allp.max(0)
    wh = np.maximum(hi - lo, 1e-9)
    s = (size_px - 2 * pad) / max(wh)
    W, H = int(wh[0] * s) + 2 * pad, int(wh[1] * s) + 2 * pad
    img = np.full((H, W, 3), 255, np.uint8)
    for p in strokes:
        q = (np.asarray(p) - lo) * s + pad
        if flip_y:
            q[:, 1] = H - q[:, 1]
        cv2.polylines(img, [np.round(q).astype(np.int32)], False, (0, 0, 0), lw, cv2.LINE_AA)
    return img
