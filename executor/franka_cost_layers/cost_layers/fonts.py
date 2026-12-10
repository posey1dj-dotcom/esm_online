# -*- coding: utf-8 -*-
"""字体库(2026-10-20):写字用的「单线」字形(笔尖走的中心线),按字体取。

    glyph(ch, font="kai", latin=None)   -> (笔画列表 [每条 (n,2)], 字宽);字框高 1、左下角 (0,0),和 strokes.glyph 同一套坐标
    coverage(text, font, latin)         -> {字: 来源};来源是 None 的字写不了
    resolve(font) / describe()           字体名(中文名、别名、file:路径)→ 字体 id;列出可用字体
    prebuild(chars, font, workers)       预先把一批字算好存进缓存(tools/build_font_cache.py 用)

字形来源:
  · 楷体 kai:汉字用 makemeahanzi 的 medians(字形就是文鼎楷体,笔顺、笔画方向都是对的);它没收录的(中文标点、生僻字)从 AR PL UKai(文鼎 PL 中楷)的轮廓抽中心线。
  · 其它中文字体(文楷、仿宋、宋体、黑体、自己给的 TTF / OTF / TTC)从轮廓抽中心线:渲染 → 细化(Zhang-Suen)→ 拆成「交叉点 / 端点 + 线段」的图 →
    剪掉笔画端头的毛刺、并掉十字交叉处的两个近邻交叉点 → 在每个交叉点把走向最顺的两段接成一笔。
    makemeahanzi 收录了的字,按它的笔顺和方向给这些笔排序、定方向(每一笔归到离它最近的那一笔 median);没收录的按「先上后下、先左后右,横从左往右、竖从上往下」。
  · 英文、数字、ASCII 标点:Hershey 单线字体(几种风格,data/hershey/*.jhf),或者 "ttf" = 用这个中文字体自带的西文字形(同样抽中心线)。
  · 一个字体里没有的字依次退到:这个字体的 fallback → 楷体 → Droid Sans Fallback;都没有才报 KeyError。
抽出来的结果缓存在 data/fonts/cache/<字体 id>.json(第一次用到某个字时算,一个字 20–60 ms;进程退出时写盘)。

字体文件的许可:霞鹜文楷、朱雀仿宋是 SIL OFL 1.1;文鼎 PL 楷 / 明是 Arphic Public License;Noto CJK 是 OFL;Hershey 字体是公有领域。
"""
from __future__ import annotations

import atexit
import json
import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
CACHE_DIR = DATA / "fonts" / "cache"
CACHE_VERSION = 6                                                 # 抽中心线的算法改了就加 1,旧缓存作废
SYS = Path("/usr/share/fonts")
R_PX = 256                                                        # 渲染时一个字框(em)多少像素
BASE = 0.12                                                       # 基线离字框底边(字框高 1);CJK 字体的 em 框通常是 -0.12…0.88 em

FONTS = {
    "kai": {"name": "楷体", "note": "文鼎楷体,makemeahanzi 笔顺(默认;标点 / 生僻字取文鼎 PL 中楷)", "medians": True,
            "ttf": [(SYS / "truetype/arphic/ukai.ttc", 0)], "latin": "hershey:futural"},
    "wenkai": {"name": "霞鹜文楷", "note": "LXGW WenKai,偏手写的楷体,收字 4 万多", "ttf": [(DATA / "fonts/LXGWWenKai-Regular.ttf", 0)], "latin": "ttf"},
    "fangsong": {"name": "仿宋", "note": "朱雀仿宋(技术预览版,收字 1.2 万,缺的字退到楷体)", "ttf": [(DATA / "fonts/ZhuqueFangsong-Regular.ttf", 0)],
                 "latin": "ttf", "fallback": "kai"},
    "song": {"name": "宋体", "note": "思源宋体 Light(没有时用文鼎 PL 明体)", "ttf": [(SYS / "opentype/noto/NotoSerifCJK-Light.ttc", 2),
                                                                         (SYS / "opentype/noto/NotoSerifCJK-Regular.ttc", 2), (SYS / "truetype/arphic/uming.ttc", 0)],
             "latin": "ttf"},
    "hei": {"name": "黑体", "note": "思源黑体 Light(没有时用 Droid Sans Fallback)", "ttf": [(SYS / "opentype/noto/NotoSansCJK-Light.ttc", 2),
                                                                             (SYS / "opentype/noto/NotoSansCJK-Regular.ttc", 2), (SYS / "truetype/droid/DroidSansFallbackFull.ttf", 0)],
            "latin": "hershey:futural"},
}
ALIASES = {"楷": "kai", "楷体": "kai", "楷书": "kai", "正楷": "kai", "kaiti": "kai",
           "文楷": "wenkai", "霞鹜文楷": "wenkai", "手写楷": "wenkai", "lxgw": "wenkai",
           "仿宋": "fangsong", "仿宋体": "fangsong", "朱雀仿宋": "fangsong",
           "宋": "song", "宋体": "song", "明体": "song", "衬线": "song", "serif": "song", "songti": "song",
           "黑": "hei", "黑体": "hei", "无衬线": "hei", "sans": "hei", "heiti": "hei"}
LATIN = {"futural": "无衬线简笔(默认)", "rowmans": "罗马简笔", "timesr": "Times 衬线(双线)", "scripts": "英文手写体", "cursive": "英文花体", "gothiceng": "哥特体"}
LATIN_ALIASES = {"手写": "scripts", "手写体": "scripts", "连笔": "scripts", "花体": "cursive", "哥特": "gothiceng", "哥特体": "gothiceng",
                 "衬线": "timesr", "罗马": "rowmans", "无衬线": "futural"}
LAST_RESORT = (SYS / "truetype/droid/DroidSansFallbackFull.ttf", 0)


# ───────────────────────────────────────────────────────────── 字体名
def resolve(font: str | None) -> str:
    """字体名 → 字体 id。None / "" = kai。"file:路径[#序号]" = 自己给的字体文件(TTC 用 #序号 选第几个)。"""
    if not font:
        return "kai"
    f = str(font).strip()
    if f.startswith("file:"):
        path, _, idx = f[5:].partition("#")
        p = Path(path).expanduser().resolve()
        if not p.is_file():
            raise KeyError(f"字体文件不存在:{p}")
        fid = f"file_{p.stem}_{int(idx or 0)}"
        FONTS.setdefault(fid, {"name": p.stem, "note": f"自己给的字体文件 {p}", "ttf": [(p, int(idx or 0))], "latin": "ttf", "fallback": "kai"})
        return fid
    if f in FONTS:
        return f
    if f.lower() in FONTS:
        return f.lower()
    if f in ALIASES or f.lower() in ALIASES:
        return ALIASES.get(f, ALIASES.get(f.lower()))
    raise KeyError(f"没有「{font}」这个字体;可用:" + "、".join(f"{k}({v['name']})" for k, v in FONTS.items() if not k.startswith("file_")))


def resolve_latin(latin: str | None, fid: str) -> str:
    """西文字形来源:"hershey:<名字>" 或 "ttf"。None = 这个字体的默认。"""
    if not latin:
        return FONTS[fid]["latin"]
    s = str(latin).strip()
    if s == "ttf" or s.startswith("hershey:"):
        return s
    s = LATIN_ALIASES.get(s, s)
    if s in LATIN:
        return "hershey:" + s
    raise KeyError(f"没有「{latin}」这种西文字形;可用:ttf(用中文字体自带的)、" + "、".join(f"{k}({v})" for k, v in LATIN.items()))


def available(fid: str) -> bool:
    spec = FONTS[fid]
    return bool(spec.get("medians")) or any(Path(p).is_file() for p, _ in spec.get("ttf", []))


def describe() -> str:
    L = []
    for k, v in FONTS.items():
        if k.startswith("file_"):
            continue
        L.append(f"  {k:9s} {v['name']}:{v['note']}" + ("" if available(k) else "  【字体文件不在,不可用】"))
    L.append("  file:<路径>[#序号]  自己给的 TTF / OTF / TTC")
    L.append("西文(--latin):ttf(用中文字体自带的)、" + "、".join(f"{k}({v})" for k, v in LATIN.items()))
    return "\n".join(L)


# ───────────────────────────────────────────────────────────── 数据源
@lru_cache(maxsize=1)
def _medians() -> dict:
    return json.loads((DATA / "hanzi_medians.json").read_text(encoding="utf-8"))


def _median_glyph(ch: str):
    med = _medians().get(ch)
    if med is None:
        return None
    return [np.array([[x / 1024.0, (y + 124.0) / 1024.0] for x, y in m]) for m in med]


@lru_cache(maxsize=None)
def _hershey(name: str) -> dict:
    """{字符: (笔画列表, 字宽)},和 strokes._hershey 同样的换算(大写字母高 0.70,基线 0.14)。"""
    from .strokes import LATIN_BASE, LATIN_CAP
    f = DATA / "hershey" / f"{name}.jhf"
    if not f.is_file():
        f = DATA / f"{name}.jhf"
    out, s = {}, LATIN_CAP / 21.0
    lines = [ln for ln in f.read_text().splitlines() if ln.strip()]
    for code, ln in zip(range(32, 127), lines):
        left, right = ord(ln[8]) - 82, ord(ln[9]) - 82
        strokes, cur = [], []
        for a, b in zip(ln[10::2], ln[11::2]):
            if a == " " and b == "R":
                strokes.append(cur); cur = []
            else:
                cur.append([(ord(a) - 82 - left) * s, LATIN_BASE + (9 - (ord(b) - 82)) * s])
        strokes.append(cur)
        out[chr(code)] = ([np.array(k) for k in strokes if len(k) >= 2], (right - left) * s)
    return out


@lru_cache(maxsize=None)
def _cmap(path: str, index: int) -> frozenset:
    from fontTools.ttLib import TTFont
    try:
        f = TTFont(path, fontNumber=index, lazy=True)
        return frozenset(f.getBestCmap() or {})
    except Exception:                                                  # noqa: BLE001   坏文件 / 不认识的格式:当它什么字都没有
        return frozenset()


@lru_cache(maxsize=None)
def _pil_font(path: str, index: int):
    from PIL import ImageFont
    return ImageFont.truetype(path, R_PX, index=index)


# ───────────────────────────────────────────────────────────── 缓存
_CACHE: dict = {}
_DIRTY: set = set()


def _cache(key: str) -> dict:
    if key not in _CACHE:
        d = {}
        f = CACHE_DIR / f"{key}.json"
        if f.is_file():
            try:
                raw = json.loads(f.read_text(encoding="utf-8"))
                if raw.get("v") == CACHE_VERSION:
                    d = raw.get("glyphs", {})
            except Exception:                                          # noqa: BLE001
                d = {}
        _CACHE[key] = d
    return _CACHE[key]


def save_cache() -> None:
    for key in list(_DIRTY):
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            f = CACHE_DIR / f"{key}.json"
            old = {}
            if f.is_file():                                            # 别的进程可能也加了字:合并
                try:
                    raw = json.loads(f.read_text(encoding="utf-8"))
                    old = raw.get("glyphs", {}) if raw.get("v") == CACHE_VERSION else {}
                except Exception:                                      # noqa: BLE001
                    old = {}
            old.update(_CACHE[key])
            tmp = f.with_name(f"{f.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps({"v": CACHE_VERSION, "glyphs": old}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            os.replace(tmp, f)
            _DIRTY.discard(key)
        except OSError:
            pass


atexit.register(save_cache)


def _src_key(path, index: int) -> str:
    return f"{Path(path).stem}_{index}"


def _ttf_glyph(path, index: int, ch: str, order_by_medians: bool = True):
    """从字体文件取一个字的中心线(带缓存)。字体里没有这个字返回 None。"""
    path = str(path)
    if ord(ch) not in _cmap(path, index):
        return None
    key = _src_key(path, index)
    c = _cache(key)
    if ch not in c:
        strokes, w = skeleton_glyph(_pil_font(path, index), ch, _median_glyph(ch) if order_by_medians else None)
        c[ch] = {"s": [np.round(s, 4).tolist() for s in strokes], "w": round(float(w), 4)}
        _DIRTY.add(key)
    e = c[ch]
    return [np.asarray(s, float) for s in e["s"]], float(e["w"])


# ───────────────────────────────────────────────────────────── 取字
def source(ch: str, font: str | None = "kai", latin: str | None = None, _seen: tuple = ()):
    """这个字从哪来:("medians", None) / ("hershey", 名字) / ("ttf", (路径, 序号)) / None(写不了)。"""
    fid = resolve(font)
    lat = resolve_latin(latin, fid)
    spec = FONTS[fid]
    if 32 <= ord(ch) < 127:
        if lat.startswith("hershey:") and ch in _hershey(lat.split(":", 1)[1]):
            return ("hershey", lat.split(":", 1)[1])
        for p, i in spec.get("ttf", []):
            if Path(p).is_file() and ord(ch) in _cmap(str(p), i):
                return ("ttf", (str(p), i))
        if ch in _hershey("futural"):
            return ("hershey", "futural")
    if spec.get("medians") and ch in _medians():
        return ("medians", None)
    for p, i in spec.get("ttf", []):
        if Path(p).is_file() and ord(ch) in _cmap(str(p), i):
            return ("ttf", (str(p), i))
    for fb in (spec.get("fallback"), "kai"):
        if fb and fb != fid and fb not in _seen:
            r = source(ch, fb, None, _seen + (fid,))
            if r is not None:
                return r
    p, i = LAST_RESORT
    if p.is_file() and ord(ch) in _cmap(str(p), i):
        return ("ttf", (str(p), i))
    return None


def glyph(ch: str, font: str | None = "kai", latin: str | None = None):
    """-> (笔画列表 [每条 (n,2)], 字宽)。字框高 1,左下角 (0,0)。没有这个字报 KeyError。"""
    src = source(ch, font, latin)
    if src is None:
        raise KeyError(f"字库里没有「{ch}」(字体 {resolve(font)})")
    kind, arg = src
    if kind == "hershey":
        return _hershey(arg)[ch]
    if kind == "medians":
        return _median_glyph(ch), 1.0
    g = _ttf_glyph(arg[0], arg[1], ch)
    if g is None:
        raise KeyError(f"字库里没有「{ch}」")
    return g


def coverage(text: str, font: str | None = "kai", latin: str | None = None) -> dict:
    """{字: 来源说明 或 None};空白字符不列。"""
    out = {}
    for ch in dict.fromkeys(text):
        if ch.isspace():
            continue
        s = source(ch, font, latin)
        out[ch] = None if s is None else (s[0] if s[1] is None else f"{s[0]}:{s[1] if s[0] == 'hershey' else Path(s[1][0]).stem}")
    return out


def prebuild(chars: str, font: str | None, workers: int = 1, progress=None) -> int:
    """把 chars 里需要抽中心线的字算好、存进缓存。返回新算了几个字。"""
    todo = {}
    for ch in dict.fromkeys(chars):
        if ch.isspace():
            continue
        s = source(ch, font)
        if s and s[0] == "ttf":
            key = _src_key(*s[1])
            if ch not in _cache(key):
                todo.setdefault(s[1], []).append(ch)
    n = 0
    for (path, idx), lst in todo.items():
        key = _src_key(path, idx)
        if workers > 1 and len(lst) > 50:
            from concurrent.futures import ProcessPoolExecutor
            chunks = [lst[k::workers] for k in range(workers)]
            with ProcessPoolExecutor(workers) as ex:
                for part in ex.map(_build_chunk, [(path, idx, c) for c in chunks]):
                    _cache(key).update(part); n += len(part)
                    if progress:
                        progress(n)
        else:
            for ch in lst:
                _ttf_glyph(path, idx, ch); n += 1
                if progress and n % 100 == 0:
                    progress(n)
        _DIRTY.add(key)
        save_cache()
    return n


def _build_chunk(a):
    path, idx, chars = a
    out = {}
    for ch in chars:
        try:
            s, w = skeleton_glyph(_pil_font(path, idx), ch, _median_glyph(ch))
            out[ch] = {"s": [np.round(x, 4).tolist() for x in s], "w": round(float(w), 4)}
        except Exception:                                              # noqa: BLE001
            pass
    return out


# ───────────────────────────────────────────────────────────── 轮廓 → 中心线
_N8 = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))     # P2…P9(顺时针,从正上开始;y 向下)


def _thin(b: np.ndarray) -> np.ndarray:
    """Zhang-Suen 细化(向量化)。"""
    I = np.pad(b.astype(np.uint8), 1)
    while True:
        changed = False
        for step in (0, 1):
            C = I[1:-1, 1:-1]
            nb = [I[1 + dy:I.shape[0] - 1 + dy, 1 + dx:I.shape[1] - 1 + dx] for dy, dx in _N8]
            B = sum(n.astype(np.int16) for n in nb)
            A = sum(((nb[k] == 0) & (nb[(k + 1) % 8] == 1)).astype(np.int16) for k in range(8))
            P2, P4, P6, P8 = nb[0], nb[2], nb[4], nb[6]
            m = ((P2 * P4 * P6) == 0) & ((P4 * P6 * P8) == 0) if step == 0 else ((P2 * P4 * P8) == 0) & ((P2 * P6 * P8) == 0)
            D = (C == 1) & (B >= 2) & (B <= 6) & (A == 1) & m
            if D.any():
                C[D] = 0; changed = True
        if not changed:
            break
    return I[1:-1, 1:-1].astype(bool)


def _neighbours(sk: np.ndarray, y: int, x: int) -> list:
    H, W = sk.shape
    return [(y + dy, x + dx) for dy, dx in _N8 if 0 <= y + dy < H and 0 <= x + dx < W and sk[y + dy, x + dx]]


def _despur_staircase(sk: np.ndarray) -> np.ndarray:
    """细化后的「台阶」像素(和两个正交邻居连成直角、去掉不影响连通)删掉,保证线是 1 像素宽,邻居数才能当度数用。"""
    sk = sk.copy()
    ys, xs = np.nonzero(sk)
    for y, x in zip(ys, xs):
        nb = [(dy, dx) for dy, dx in _N8 if 0 <= y + dy < sk.shape[0] and 0 <= x + dx < sk.shape[1] and sk[y + dy, x + dx]]
        if len(nb) < 2:
            continue
        s = set(nb)
        if not (((-1, 0) in s and (0, 1) in s) or ((0, 1) in s and (1, 0) in s) or ((1, 0) in s and (0, -1) in s) or ((0, -1) in s and (-1, 0) in s)):
            continue
        # 去掉中间这个像素之后,邻居们是否仍然 8 连通(只看 3×3 内部)
        comp, seen = 0, set()
        for p in nb:
            if p in seen:
                continue
            comp += 1; stack = [p]; seen.add(p)
            while stack:
                a = stack.pop()
                for q in nb:
                    if q not in seen and max(abs(q[0] - a[0]), abs(q[1] - a[1])) == 1:
                        seen.add(q); stack.append(q)
        if comp == 1:
            sk[y, x] = False
    return sk


def _arclen(p: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) if len(p) > 1 else 0.0


def _rdp(p: np.ndarray, eps: float) -> np.ndarray:
    if len(p) < 3:
        return p
    a, b = p[0], p[-1]
    d = b - a
    n = np.linalg.norm(d)
    dist = np.abs(np.cross(d, p - a)) / n if n > 1e-9 else np.linalg.norm(p - a, axis=1)
    k = int(np.argmax(dist))
    if dist[k] > eps:
        return np.vstack([_rdp(p[:k + 1], eps)[:-1], _rdp(p[k:], eps)])
    return np.vstack([a, b])


def _graph(sk: np.ndarray):
    """骨架 → (节点坐标列表 [(y,x)], 边列表 [[n0, n1, (k,2) 像素路径 (y,x)]])。"""
    import cv2
    H, W = sk.shape
    deg = np.zeros_like(sk, dtype=np.int16)
    for dy, dx in _N8:
        sh = np.zeros_like(sk)
        sh[max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, dx)] = sk[max(0, dy):H - max(0, -dy), max(0, dx):W - max(0, -dx)]
        deg += sh
    deg = np.where(sk, deg, 0)
    junction = sk & (deg >= 3)
    nodes, node_of = [], {}
    nlab, lab = cv2.connectedComponents(junction.astype(np.uint8), connectivity=8)
    for k in range(1, nlab):
        ys, xs = np.nonzero(lab == k)
        nid = len(nodes); nodes.append((float(ys.mean()), float(xs.mean())))
        for y, x in zip(ys, xs):
            node_of[(int(y), int(x))] = nid
    edges, visited, direct = [], set(), set()
    for y, x in zip(*np.nonzero(sk & (deg <= 1))):
        nid = len(nodes); node_of[(int(y), int(x))] = nid; nodes.append((float(y), float(x)))
        if deg[y, x] == 0:                                             # 孤立的一个像素(圆点细化的结果):一条原地的边,后面补成一小段
            edges.append([nid, nid, np.array([nodes[nid], nodes[nid]])])
    for p in sorted(node_of):
        n0 = node_of[p]
        for q in _neighbours(sk, *p):
            if q in node_of:
                n1 = node_of[q]
                if n1 != n0 and (min(n0, n1), max(n0, n1)) not in direct:
                    direct.add((min(n0, n1), max(n0, n1)))
                    edges.append([n0, n1, np.array([nodes[n0], nodes[n1]])])
                continue
            if q in visited:
                continue
            path, prev, cur, n1 = [p, q], p, q, None
            visited.add(q)
            while True:
                cand = [r for r in _neighbours(sk, *cur) if r != prev and r not in visited and not (r in node_of and node_of[r] == n0 and len(path) < 4)]
                hit = [r for r in cand if r in node_of]
                if hit:
                    path.append(hit[0]); n1 = node_of[hit[0]]; break
                cand = [r for r in cand if r not in node_of]
                if not cand:
                    break
                nxt = max(cand, key=lambda r: (r[0] - prev[0]) ** 2 + (r[1] - prev[1]) ** 2)
                visited.add(nxt); path.append(nxt); prev, cur = cur, nxt
            if n1 is None:                                             # 走到头了却不是节点(不该常见):就地加一个端点
                n1 = len(nodes); nodes.append((float(cur[0]), float(cur[1])))
            pts = np.array(path, float)
            pts[0], pts[-1] = nodes[n0], nodes[n1]
            edges.append([n0, n1, pts])
    # 没有节点的闭环(「口」「。」细化后可能是一个圈)
    rest = {(int(y), int(x)) for y, x in zip(*np.nonzero(sk))} - visited - set(node_of)
    while rest:
        s = min(rest)
        path, prev, cur = [s], None, s
        rest.discard(s)
        while True:
            cand = [r for r in _neighbours(sk, *cur) if r in rest]
            if not cand:
                break
            nxt = cand[0] if prev is None else max(cand, key=lambda r: (r[0] - prev[0]) ** 2 + (r[1] - prev[1]) ** 2)
            rest.discard(nxt); path.append(nxt); prev, cur = cur, nxt
        nid = len(nodes); nodes.append((float(s[0]), float(s[1])))
        pts = np.array(path + [s], float)
        edges.append([nid, nid, pts])
    return nodes, edges


def _degrees(edges, n_nodes: int) -> np.ndarray:
    d = np.zeros(n_nodes, int)
    for a, b, _ in edges:
        d[a] += 1; d[b] += 1
    return d


def _merge_deg2(edges, n_nodes: int):
    """度为 2 的节点两边的边接成一条(自环按度 2 算,不并)。增量维护关联表,图像那种上万条边也是线性的。"""
    edges = [list(e) for e in edges]
    alive = [True] * len(edges)
    inc = {}
    for i, (u, v, _) in enumerate(edges):
        inc.setdefault(u, []).append(i); inc.setdefault(v, []).append(i)
    stack = [n for n, l in inc.items() if len(l) == 2]
    while stack:
        n = stack.pop()
        l = [i for i in inc.get(n, []) if alive[i]]
        inc[n] = l
        if len(l) != 2 or l[0] == l[1]:
            continue
        i, j = l
        ei, ej = edges[i], edges[j]
        pi = ei[2] if ei[1] == n else ei[2][::-1]                      # 以 n 结尾
        pj = ej[2] if ej[0] == n else ej[2][::-1]                      # 以 n 开头
        u = ei[0] if ei[1] == n else ei[1]
        v = ej[1] if ej[0] == n else ej[0]
        alive[i] = alive[j] = False
        edges.append([u, v, np.vstack([pi, pj[1:]])]); alive.append(True)
        k = len(edges) - 1
        inc[n] = []
        for m in (u, v):
            inc[m] = [x for x in inc.get(m, []) if alive[x]] + [k]
        for m in {u, v}:
            if len(inc[m]) == 2:
                stack.append(m)
    return [e for e, ok in zip(edges, alive) if ok]


def centerlines(b: np.ndarray, spur: float = 1.4, pair_deg: float = 50.0) -> list:
    """二值图(墨 = 1)→ 中心线笔画 [每条 (k,2) 像素坐标 (y,x)]:细化 → 线段图 → 剪毛刺 → 并近邻交叉点 → 交叉点处把走向最顺的两段接成一笔。
    字形和图像线稿(sketch.py)共用。spur:毛刺长度阈值(× 交叉点处半笔宽);pair_deg:两段方向差在这个角度以内才接成一笔。"""
    import cv2
    b = (np.asarray(b) > 0).astype(np.uint8)
    if b.sum() == 0:
        return []
    dt = cv2.distanceTransform(b, cv2.DIST_L2, 5)
    sk = _despur_staircase(_thin(b.astype(bool)))
    nlab, lab, _, cen = cv2.connectedComponentsWithStats(b, connectivity=8)
    has = np.zeros(nlab, bool)
    has[np.unique(lab[sk])] = True
    for k in range(1, nlab):                                           # 细化会把小圆点(省略号、问号的点)整个削掉:没剩骨架的墨块补回中心一个像素
        if not has[k]:
            ys, xs = np.nonzero(lab == k)
            j = int(np.argmin((ys - cen[k][1]) ** 2 + (xs - cen[k][0]) ** 2))
            sk[ys[j], xs[j]] = True
    nodes, edges = _graph(sk)
    n_nodes = len(nodes)
    width_at = lambda n: float(dt[min(dt.shape[0] - 1, int(round(nodes[n][0]))), min(dt.shape[1] - 1, int(round(nodes[n][1])))])
    # 1) 剪毛刺:一头是端点、一头是交叉点、比交叉点处的笔画宽度短的边(笔画端头、拐角的笔锋细化出来的小分叉)
    for _ in range(4):
        d = _degrees(edges, n_nodes)
        keep, cut = [], False
        for e in edges:
            a_, b_, p = e
            if a_ != b_ and ((d[a_] == 1 and d[b_] >= 3) or (d[b_] == 1 and d[a_] >= 3)):
                j = b_ if d[a_] == 1 else a_
                if _arclen(p) < spur * width_at(j) + 3.0:
                    cut = True; continue
            keep.append(e)
        edges = _merge_deg2(keep, n_nodes)
        if not cut:
            break
    # 2) 十字交叉细化成两个相距很近的交叉点:连接它们的短边缩成一个点(并查集,一遍并完)
    for _ in range(3):
        d = _degrees(edges, n_nodes)
        short = {k for k, (a_, b_, p) in enumerate(edges) if a_ != b_ and d[a_] >= 3 and d[b_] >= 3 and _arclen(p) < 1.3 * max(width_at(a_), width_at(b_)) + 1.0}
        if not short:
            break
        par = list(range(n_nodes))

        def root(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        for k in short:
            par[root(edges[k][0])] = root(edges[k][1])
        grp = {}
        for n in range(n_nodes):
            grp.setdefault(root(n), []).append(n)
        for r, mem in grp.items():
            if len(mem) > 1:
                nodes[r] = (float(np.mean([nodes[m][0] for m in mem])), float(np.mean([nodes[m][1] for m in mem])))
        new = []
        for k, (u, v, p) in enumerate(edges):
            if k in short:
                continue
            u2, v2 = root(u), root(v)
            p = p.copy()
            p[0], p[-1] = nodes[u2], nodes[v2]
            new.append([u2, v2, p])
        edges = _merge_deg2(new, n_nodes)
    # 3) 交叉点上把走向最顺的两段配成一对(一笔穿过交叉点)
    def out_dir(p, at_start: bool, w: float):
        q = p if at_start else p[::-1]
        L = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        k = int(np.searchsorted(L, min(L[-1] * 0.5, 2.0 * w + 6.0)))
        v = q[min(k, len(q) - 1)] - q[0]
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else np.zeros(2)
    ends = {}                                                          # 节点 → [(边号, 是否起点端)]
    for i, (u, v, p) in enumerate(edges):
        ends.setdefault(u, []).append((i, True)); ends.setdefault(v, []).append((i, False))
    pair = {}
    for n, lst in ends.items():
        if len(lst) < 3:
            if len(lst) == 2 and lst[0][0] != lst[1][0]:
                pair[lst[0]] = lst[1]; pair[lst[1]] = lst[0]
            continue
        w = width_at(n)
        dirs = {e: out_dir(edges[e[0]][2], e[1], w) for e in lst}
        cands = sorted(((float(np.degrees(np.arccos(np.clip(-dirs[x] @ dirs[y], -1, 1)))), x, y) for ii, x in enumerate(lst) for y in lst[ii + 1:]
                        if x[0] != y[0]), key=lambda t: t[0])
        for ang, x, y in cands:
            if ang > pair_deg:
                break
            if x not in pair and y not in pair:
                pair[x] = y; pair[y] = x
    # 4) 沿配对把边连成笔画
    used, chains = set(), []

    def walk(i: int, fwd: bool):
        pts = []
        while i not in used:
            used.add(i)
            p = edges[i][2] if fwd else edges[i][2][::-1]
            pts.append(p if not pts else p[1:])
            nxt = pair.get((i, not fwd))                               # 从这条边的出口端接下去
            if nxt is None:
                break
            i, fwd = nxt[0], nxt[1]
        return np.vstack(pts)
    for i in range(len(edges)):                                        # 先从「有一头没配对」的边开始
        if i in used:
            continue
        if (i, True) not in pair:
            chains.append(walk(i, True))
        elif (i, False) not in pair:
            chains.append(walk(i, False))
    for i in range(len(edges)):                                        # 剩下的都在圈里
        if i not in used:
            chains.append(walk(i, True))
    return chains


def skeleton_glyph(pil_font, ch: str, medians=None):
    """用 PIL 字体渲染一个字,抽中心线。返回 (笔画列表(字框坐标), 字宽)。medians:makemeahanzi 的笔画(有就按它排笔顺、定方向)。"""
    import cv2
    from PIL import Image, ImageDraw
    R = R_PX
    pad = R // 4
    adv = float(pil_font.getlength(ch)) / R
    Wc = int(max(1.0, adv) * R) + 2 * pad
    img = Image.new("L", (Wc, R + 2 * pad), 0)
    ImageDraw.Draw(img).text((pad, pad + (1.0 - BASE) * R), ch, font=pil_font, fill=255, anchor="ls")
    a = np.asarray(img)
    b = (a > 110).astype(np.uint8)
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    if b.sum() == 0:
        return [], adv
    chains = centerlines(b)
    # 5) 像素 → 字框坐标,平滑、化简
    strokes = []
    for c in chains:
        if len(c) >= 5:
            sm = c.copy()
            sm[1:-1] = (c[:-2] + 2 * c[1:-1] + c[2:]) / 4.0
            c = sm
        c = _rdp(c, 0.7)                                               # 很短的(冒号、句点这类圆点细化成一两个像素)下面补成一小段,不能丢
        uv = np.column_stack([(c[:, 1] - pad) / R, 1.0 - (c[:, 0] - pad) / R])
        if len(uv) == 1 or _arclen(uv) < 1e-4:                        # 点:给一小段
            uv = np.array([uv[0] - [0.006, 0.006], uv[0] + [0.006, 0.006]])
        strokes.append(uv)
    return _order(strokes, medians), max(adv, 0.3)


def _seg_dist(pts: np.ndarray, poly: np.ndarray):
    """每个点到折线的距离和最近点的弧长位置。"""
    if len(poly) == 1:
        return np.linalg.norm(pts - poly[0], axis=1), np.zeros(len(pts))
    a, b = poly[:-1], poly[1:]
    ab = b - a
    L = np.linalg.norm(ab, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(L)])
    t = np.clip(((pts[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum(L ** 2, 1e-12)[None], 0, 1)
    proj = a[None] + t[..., None] * ab[None]
    d = np.linalg.norm(pts[:, None, :] - proj, axis=-1)
    k = np.argmin(d, axis=1)
    r = np.arange(len(pts))
    return d[r, k], cum[k] + t[r, k] * L[k]


def _order(strokes: list, medians) -> list:
    """给笔画排笔顺、定方向。"""
    if not strokes:
        return strokes
    if medians:
        keyed = []
        for s in strokes:
            L = _arclen(s)
            n = max(2, int(L / 0.01) + 1)
            cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))])
            smp = np.column_stack([np.interp(np.linspace(0, cum[-1], n), cum, s[:, k]) for k in (0, 1)]) if cum[-1] > 0 else s
            best = None
            for mi, m in enumerate(medians):
                d, par = _seg_dist(smp, m)
                if best is None or d.mean() < best[0]:
                    best = (float(d.mean()), mi, par)
            _, mi, par = best
            if len(par) > 1 and par[-1] < par[0] - 0.01:                # 方向和 median 相反:倒过来
                s, par = s[::-1], par[::-1]
            keyed.append(((mi, float(par.min())), s))
        keyed.sort(key=lambda t: t[0])
        return [s for _, s in keyed]
    out = []
    for s in strokes:
        d = s[-1] - s[0]
        if abs(d[0]) >= 1.5 * abs(d[1]):
            if d[0] < 0:
                s = s[::-1]                                            # 横:从左往右
        elif d[1] > 0:
            s = s[::-1]                                                # 竖 / 撇 / 点:从上往下
        out.append(s)
    out.sort(key=lambda s: (round((1.0 - float(s[:, 1].max())) / 0.12), float(s[:, 0].min())))
    return out
