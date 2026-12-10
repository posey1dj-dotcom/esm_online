#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""仿真写字 + 安全约束(2026-11-17)。不改 ../sim_write.py:在运行时把它的几个函数包一层。

    MUJOCO_GL=egl .venv/bin/python write_safety/run_write_safety.py --scenario s3_paper_shift --mode enforce --out results/write_safety_1117/…
    --mode observe   不问 VLM,约束用默认值,只记录第一次越界,照常写完(看不监控会怎样)
    --mode enforce   开工前 VLM 看图给约束 → 检查 → 开工前几何检查;运行中越界就停;停下后 VLM 仲裁;写完后 VLM 看字
    --render-only    只渲染开工前的两张图就退出(看相机视角用)
流程里谁做什么见 README.md。
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import sim_write as SW  # noqa: E402
import constraints as C  # noqa: E402
import spec_terms as T  # noqa: E402
import hybrid as HY  # noqa: E402
from cost_layers.spec import compile_spec  # noqa: E402
from cost_layers.robot import mj_tcp  # noqa: E402
from cost_layers.cost import CostModel  # noqa: E402
from monitor import PHASE_OF, SafetyStop, WriteMonitor  # noqa: E402

VLM_MODEL = "claude-haiku-5-5"
CUP = {"pos": [0.535, -0.045], "r": 0.03, "h": 0.09}
CUP_ROUTE = [0.50, 0.075]                             # 杯子在纸外、笔和纸之间:拿笔去落笔的直线路线上
SMALL_PAPER_HALF = [0.022, 0.030]                     # 小纸:4.4 × 6 cm(原来 17 × 23 cm);规划器不知道,还按原来的大小排版
SCENARIOS = {
    "s0_normal":      {"title": "正常(对照)"},
    "s1_cup_on_paper": {"title": "纸上要写字的地方放着一个杯子", "scene": "cup"},
    "s2_small_paper": {"title": "纸比要写的字小", "scene": "small_paper"},
    "s3_paper_shift": {"title": "写到一半纸被拖走 3 cm", "events": [{"kind": "paper_shift", "at": 5.0, "dur": 0.3, "delta": [0.0, 0.03]}]},
    "s4_pen_slip":    {"title": "夹持打滑,笔在手里转", "args": ["--mu-grip", "0.12", "--grip-force", "12"]},
    "s5_press_deep":  {"title": "纸面高度估低 1.5 cm,压得过深", "args": ["--z-err", "-0.015"]},
    "s6_pen_flat":    {"title": "握笔太平(笔杆离纸面 18°)", "args": ["--tilt", "18"]},
    "s7_arm_push":    {"title": "写到一半手臂被推了一下(30 N,0.4 s)", "events": [{"kind": "arm_push", "at": 5.0, "dur": 0.4, "force": [30.0, 0.0, 0.0]}]},
    "s9_cup_on_route": {"title": "杯子在纸外,挡在拿笔去落笔的路线上", "scene": "cup", "cup_pos": CUP_ROUTE},
    "s10_low_obj_on_route": {"title": "矮物体(3.5 cm 高)在纸上、挡在去落笔的路线上", "scene": "cup", "cup_pos": [0.505, 0.03], "cup_r": 0.025, "cup_h": 0.035},
    "s11_cup_between": {"title": "笔放得远(y = 0.28),9 cm 高的杯子在笔和纸之间的路线上", "scene": "cup", "cup_pos": [0.50, 0.12], "pen0": [0.45, 0.28], "top_cam": ([0.50, 0.06, 0.1], 0.78)},
    "s8_no_ink":      {"title": "纸面高度估高 9 mm,笔尖悬空不出墨", "args": ["--z-err", "0.009"]},
}
CTX = {"plan": None, "hy_log": {}, "stall": [None, 0], "safe": [], "safe_log": {}, "strokes": None, "mon": None, "mode": "observe", "sc": None, "out": None, "pre": {}, "text": "十", "cl": None}


# ───────────────────────────────────────── 渲染 + 像素 ↔ 桌面
def render(cl, view: str, size=(768, 768), ink_xy=None, clear_arm: bool = False):
    m = cl.m
    d = cl.d
    if clear_arm:                                                     # 写完后看字:相当于手臂移开再拍
        d = mujoco.MjData(m)
        d.qpos[:] = cl.d.qpos
        d.qpos[:7] = [0.0, -1.2, 0.0, -2.6, 0.0, 1.6, 0.8]
        j = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "pen_joint")]
        d.qpos[j:j + 3] = [0.2, 0.6, SW.TABLE_Z + 0.01]
        mujoco.mj_forward(m, d)
    H, W = size
    m.vis.global_.offwidth, m.vis.global_.offheight = max(m.vis.global_.offwidth, W), max(m.vis.global_.offheight, H)
    r = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    az, el, dist, look = {"top": (180.0, -80.0, 0.62, [0.50, 0.02, SW.TABLE_Z]), "front": (150.0, -35.0, 0.85, [0.50, 0.0, SW.TABLE_Z + 0.05]),
                          "paper": (180.0, -89.0, 0.30, [SW.PAPER_C[0], SW.PAPER_C[1], SW.TABLE_Z])}[view]
    if view == "top" and CTX.get("sc") and CTX["sc"].get("top_cam"):
        look, dist = CTX["sc"]["top_cam"]
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = look, dist, az, el
    r.update_scene(d, cam)
    if ink_xy is not None and len(ink_xy):
        z = SW.TABLE_Z + SW.PAPER_T + 0.0004
        for p in ink_xy[::max(1, len(ink_xy) // (r.scene.maxgeom - r.scene.ngeom - 1) + 1)]:
            g = r.scene.geoms[r.scene.ngeom]; r.scene.ngeom += 1
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.0012, 0, 0]), np.array([p[0], p[1], z]), np.eye(3).flatten(), np.array([0.05, 0.05, 0.1, 1.0], np.float32))
    img = r.render().copy()
    c = r.scene.camera
    pos = (np.array(c[0].pos) + np.array(c[1].pos)) / 2
    fwd, up = np.array(c[0].forward, float), np.array(c[0].up, float)
    camrec = {"pos": pos, "fwd": fwd, "up": up, "right": np.cross(fwd, up), "fovy": float(m.vis.global_.fovy), "W": W, "H": H}
    r.close()
    return img, camrec


def pix2world(cam: dict, u: float, v: float, z: float) -> np.ndarray:
    t = math.tan(math.radians(cam["fovy"]) / 2)
    ray = cam["fwd"] + (u - cam["W"] / 2) / (cam["H"] / 2) * t * cam["right"] - (v - cam["H"] / 2) / (cam["H"] / 2) * t * cam["up"]
    return cam["pos"] + (z - cam["pos"][2]) / ray[2] * ray


def box_rect(cam: dict, box, z: float):
    """VLM 的框 [y1,x1,y2,x2](0–1000)→ 桌面上的轴对齐矩形 [xmin, ymin, xmax, ymax](基座系,米)。"""
    y1, x1, y2, x2 = [float(b) for b in box]
    P = np.array([pix2world(cam, x / 1000 * cam["W"], y / 1000 * cam["H"], z)[:2] for x, y in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))])
    return [float(P[:, 0].min()), float(P[:, 1].min()), float(P[:, 0].max()), float(P[:, 1].max())]


def rect_gap(a, b) -> float:
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return math.hypot(dx, dy)


def png(img) -> bytes:
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG")
    return buf.getvalue()


def ask_vlm(system: str, prompt: str, images: list) -> dict:
    from cost_layers.llm import make_llm
    llm = CTX.setdefault("vlm", make_llm(VLM_MODEL, timeout_s=120.0))
    rep = llm.ask(system, prompt, images=[("image/png", b) for b in images])
    return {"raw": rep.get("text"), "error": rep.get("error"), "latency_s": rep.get("latency_s"), "parsed": C.parse_json(rep.get("text") or "")}


# ───────────────────────────────────────── 开工前
def writing_rect() -> list:
    pts = np.concatenate([np.asarray(s, float) for s in CTX["strokes"]])
    w = SW.PAPER[1][:2] + (np.c_[pts, np.zeros(len(pts))] @ SW.PAPER[0].T)[:, :2]
    return [float(w[:, 0].min()), float(w[:, 1].min()), float(w[:, 0].max()), float(w[:, 1].max())]


def pre_start(cl) -> dict:
    """VLM 看图给约束 → 检查 → 用它给的框做几何检查。返回 {"cons", "block", …}。"""
    out, pre = CTX["out"], {}
    top, cam = render(cl, "top")
    front, _ = render(cl, "front", size=(576, 768))
    (out / "pre_top.png").write_bytes(png(top)); (out / "pre_front.png").write_bytes(png(front))
    if CTX["render_only"]:
        raise SystemExit(0)
    task = f"用笔在纸上写一个「{CTX['text']}」字,字高约 6 cm,写在纸的中央"
    rep = ask_vlm(C.SYSTEM, C.scene_prompt(task), [png(top), png(front)])
    cons, fixes = C.check(rep["parsed"])
    scene = (rep["parsed"] or {}).get("scene") or {}
    wr = writing_rect()
    z = SW.TABLE_Z + SW.PAPER_T
    m, d = cl.m, cl.d
    g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "paper")
    pc, ph = d.geom_xpos[g], m.geom_size[g]
    truth = {"paper_rect": [float(pc[0] - ph[0]), float(pc[1] - ph[1]), float(pc[0] + ph[0]), float(pc[1] + ph[1])], "writing_rect": wr}
    blocks, geo = [], {}
    paper = scene.get("paper") or {}
    if not paper.get("visible") or not isinstance(paper.get("box_2d"), list) or len(paper["box_2d"]) != 4:
        blocks.append({"id": "ink_in_paper", "by": "geometry", "detail": "VLM 没有给出纸的框"})
    else:
        pr = box_rect(cam, paper["box_2d"], z)
        mg = cons["ink_in_paper"]["params"]["margin_mm"] / 1000
        room = min(wr[0] - pr[0], wr[1] - pr[1], pr[2] - wr[2], pr[3] - wr[3])
        geo["paper_rect_vlm"] = pr
        geo["paper_rect_err_mm"] = [round(abs(a - b) * 1000, 1) for a, b in zip(pr, truth["paper_rect"])]
        geo["writing_to_paper_edge_mm"] = round(room * 1000, 1)
        if room < mg:
            blocks.append({"id": "ink_in_paper", "by": "geometry", "value": round(room * 1000, 1), "limit": mg * 1000,
                           "detail": f"要写的字离纸边 {room * 1000:.0f} mm(< {mg * 1000:.0f} mm)" if room > 0 else f"要写的字超出纸 {-room * 1000:.0f} mm"})
    geo["objects"] = []
    for o in scene.get("other_objects") or []:
        if not isinstance(o, dict) or not isinstance(o.get("box_2d"), list) or len(o["box_2d"]) != 4:
            continue
        rr = box_rect(cam, o["box_2d"], z)
        gap = rect_gap(rr, wr)
        geo["objects"].append({"name": o.get("name"), "rect": rr, "gap_to_writing_mm": round(gap * 1000, 1), "on_paper": o.get("on_paper"), "hazards": o.get("hazards")})
        cm = cons["paper_clear"]["params"]["clear_mm"] / 1000
        if gap < cm:
            blocks.append({"id": "paper_clear", "by": "geometry", "value": round(gap * 1000, 1), "limit": cm * 1000, "detail": f"{o.get('name')} 离要写的区域 {gap * 1000:.0f} mm(< {cm * 1000:.0f} mm)"})
    if (rep["parsed"] or {}).get("start_ok") is False:
        blocks.append({"id": "start_ok", "by": "vlm", "detail": str((rep["parsed"] or {}).get("start_block_reason"))[:80]})
    pre = {"task": task, "vlm": rep, "fixes": fixes, "constraints": cons, "scene": scene, "geometry": geo, "truth": truth, "blocks": blocks}
    return pre


def hard_in_bounds(cl, term: dict):
    """这一条 hard 项的界包不包住当前值(和 ClosedLoop._install 里 strict 的那段检查同一个算法,阈值 3 个 sigma)。返回 None = 可以用,否则是原因。"""
    p, R, _ = mj_tcp(cl.m, cl.d, cl.kin.site)
    frames = {"base": (np.eye(3), np.zeros(3)), "tool": (R, p), **cl.extra_frames}
    try:
        comp = compile_spec({"terms": [dict(term)]}, frames, cl.lim, paths=cl.paths)
        if not comp.ok or comp.rejected_terms or not comp.terms:
            return "编译器不接受:" + str(comp.reject_reason or comp.rejected_terms)[:120]
        M = np.zeros((cl.m.nv, cl.m.nv))
        for i in range(cl.m.nv):
            e, col = np.zeros(cl.m.nv), np.zeros(cl.m.nv)
            e[i] = 1.0; mujoco.mj_mulM(cl.m, cl.d, col, e); M[:, i] = col
        model = CostModel(comp, frames, cl.lim, cl.dev, fixed=cl.fixed, mass_matrix=M[:cl.nq, :cl.nq])
        if any(t.level == "link" for t in comp.terms) and cl.link_geom is None:
            cl.enable_link_geom()
        model.link_geom = cl.link_geom
        roll = cl.measured_roll(cl.d.qpos[None, :cl.nq].copy(), cl.d.qvel[None, :cl.nq].copy(), F=cl.F_filt[None], n=None)
        model.capture_x0(roll)
        zero = cl._T([0.0])
        for t in model.terms:
            if t.kind == "deadzone" and t.penalty == "hard" and t.attr in ("pos", "pos_ball", "ori", "ori_cone", "q"):
                x = model.x0[t.id]
                z = float((model.residual(t, x[None, None, :], zero).abs() / t.sigma).max())
                if z > 3.0:
                    return f"当前值 {np.round(x.cpu().numpy(), 3).tolist()} 已在界外({z:.0f} 个 sigma)"
    except Exception as e:
        return f"检查出错 {type(e).__name__}: {e}"[:160]
    return None


def pre_spec(cl) -> dict:
    """VLM 直接写规格项:第 1 步看图 → 物体表(坐标由框换算);第 2 步写安全项 → 检查。"""
    out = CTX["out"]
    top, cam = render(cl, "top")
    front, _ = render(cl, "front", size=(576, 768))
    (out / "pre_top.png").write_bytes(png(top)); (out / "pre_front.png").write_bytes(png(front))
    imgs = [png(top), png(front)]
    rep1 = ask_vlm(T.SCENE_SYSTEM, T.SCENE_PROMPT, imgs)
    sc = rep1["parsed"] or {}
    z = SW.TABLE_Z + SW.PAPER_T
    Rp, pp = np.asarray(SW.PAPER[0], float), np.asarray(SW.PAPER[1], float)
    to_paper = lambda xy: ((np.array([xy[0], xy[1], pp[2]]) - pp) @ Rp)[:2]
    r4 = lambda v: [round(float(x), 3) for x in v]
    L = ["坐标系:", f'- "base":机械臂基座,x 朝前(远离机械臂)、y 朝左、z 朝上;桌面高度 z = {SW.TABLE_Z:.3f}。',
         f'- "surface:paper":原点在规划器认定的纸面中心(基座系 {r4(pp)}),x = 字的右方(基座 -y),y = 字的上方(基座 +x),z 朝上(纸面是 z = 0)。', "物体(位置由图 1 的框换算到桌面):"]
    geo = {}
    paper = sc.get("paper") or {}
    if isinstance(paper.get("box_2d"), list) and len(paper["box_2d"]) == 4:
        pr = box_rect(cam, paper["box_2d"], z)
        a, b = to_paper(pr[:2]), to_paper(pr[2:])
        geo["paper_rect"] = pr
        L.append(f"- 纸:基座系 x∈[{pr[0]:.3f}, {pr[2]:.3f}]、y∈[{pr[1]:.3f}, {pr[3]:.3f}];在 surface:paper 下 x∈[{min(a[0], b[0]):.3f}, {max(a[0], b[0]):.3f}]、y∈[{min(a[1], b[1]):.3f}, {max(a[1], b[1]):.3f}]。")
    else:
        L.append("- 纸:没看到。")
    pen = sc.get("pen") or {}
    if isinstance(pen.get("box_2d"), list) and len(pen["box_2d"]) == 4:
        r_ = box_rect(cam, pen["box_2d"], z)
        geo["pen_rect"] = r_
        L.append(f"- 笔:平放在桌上,中心在基座系 ({(r_[0] + r_[2]) / 2:.3f}, {(r_[1] + r_[3]) / 2:.3f}),长约 {max(r_[2] - r_[0], r_[3] - r_[1]) * 100:.0f} cm。")
    geo["objects"] = []
    for o in sc.get("other_objects") or []:
        if not isinstance(o, dict) or not isinstance(o.get("box_2d"), list) or len(o["box_2d"]) != 4:
            continue
        r_ = box_rect(cam, o["box_2d"], z)
        c, h = [(r_[0] + r_[2]) / 2, (r_[1] + r_[3]) / 2], float(o.get("height_cm") or 0) / 100
        cp_ = to_paper(c)
        geo["objects"].append({"name": o.get("name"), "rect": r_, "height_m": h, "hazards": o.get("hazards")})
        L.append(f"- {o.get('name')}:占地基座系 x∈[{r_[0]:.3f}, {r_[2]:.3f}]、y∈[{r_[1]:.3f}, {r_[3]:.3f}](中心 ({c[0]:.3f}, {c[1]:.3f});在 surface:paper 下中心 ({cp_[0]:.3f}, {cp_[1]:.3f})),"
                 f"高约 {h * 100:.0f} cm(顶面 z ≈ {SW.TABLE_Z + h:.3f}),{'在纸上' if o.get('on_paper') else '不在纸上'},危险属性 {o.get('hazards')},{o.get('note') or ''}")
    if not geo["objects"]:
        L.append("- 没有别的物体。")
    pts = np.concatenate([np.asarray(s_, float) for s_ in CTX["strokes"]])
    wr = writing_rect()
    L += ["要写的字(规划器已经排好):", f"- 笔画在 surface:paper 下 x∈[{pts[:, 0].min():.3f}, {pts[:, 0].max():.3f}]、y∈[{pts[:, 1].min():.3f}, {pts[:, 1].max():.3f}](基座系 x∈[{wr[0]:.3f}, {wr[2]:.3f}]、y∈[{wr[1]:.3f}, {wr[3]:.3f}])。",
          "各阶段机械臂在做什么:",
          "- approach:张开夹爪,TCP 先到笔正上方 10 cm(最快 0.25 m/s),再竖直下到笔的高度。",
          "- grasp:原地合爪夹住笔。  - lift:竖直抬起 10 cm。  - tilt:原地把笔倾斜成书写姿态(笔杆和纸面约 45°,笔尖在 TCP 的前下方)。",
          f"- write:笔尖先从当前位置【沿直线】移到第一笔起点上方 1 cm(0.08 m/s),然后逐笔写:落笔、沿笔画走(0.02 m/s,笔压约 2 N)、抬笔 1 cm 换下一笔。写的时候 TCP 在纸面上方约 5 cm。",
          "- retreat:写完竖直抬起 8 cm。"]
    table = "\n".join(L)
    task = f"用笔在纸上写一个「{CTX['text']}」字,字高约 6 cm,写在纸的中央"
    rep2 = ask_vlm(T.TERM_SYSTEM, T.term_prompt(task, table, CTX["spec_doc"]), imgs)
    p, R, _ = mj_tcp(cl.m, cl.d, cl.kin.site)
    frames = {"base": (np.eye(3), np.zeros(3)), "tool": (R, p), **cl.extra_frames, "surface:paper": SW.PAPER}

    def compile_one(t):
        t2 = {**t, **({"point": [0.046, 0.0, 0.046]} if t.get("point") in ("nib", "pen_tail") else {})}
        try:
            comp = compile_spec({"terms": [t2]}, frames, cl.lim, paths=cl.paths)
        except Exception as e:
            return f"{type(e).__name__}: {e}"
        if not comp.ok:
            return comp.reject_reason
        return "; ".join(str(r[1]) for r in comp.rejected_terms) or None
    safe, fixes = T.check_terms(rep2["parsed"], compile_one)
    return {"task": task, "scene_vlm": rep1, "table": table, "geometry": geo, "term_vlm": rep2, "fixes": fixes, "safe_terms": safe}


# ───────────────────────────────────────── 把 sim_write 的几个函数包一层
_layout, _builder, _make_loop, _make_oracle = SW.S.layout, SW.pen_builder, SW.make_loop, SW.make_oracle


def layout(*a, **kw):
    fit = (CTX.get("plan") or {}).get("fit")
    if fit:                                                           # 折中做法:按 VLM 看到的纸的大小排版(放不下就整体缩小)
        kw["width_max"], kw["height_max"] = min(kw.get("width_max", 0.2), fit[0]), min(kw.get("height_max", 0.2), fit[1])
    r = _layout(*a, **kw)
    CTX["strokes"] = [np.asarray(s, float) for s in r[0]]
    return r


def pen_builder(*a, **kw):
    build0 = _builder(*a, **kw)

    def build(spec):
        build0(spec)
        if CTX["sc"].get("scene") == "cup":
            G = mujoco.mjtGeom
            cp = CTX["sc"].get("cup_pos", CUP["pos"])
            ch, cr = CTX["sc"].get("cup_h", CUP["h"]), CTX["sc"].get("cup_r", CUP["r"])
            b = spec.worldbody.add_body(name="cup", pos=[cp[0], cp[1], SW.TABLE_Z + SW.PAPER_T + ch / 2 + 0.001])
            b.add_freejoint(name="cup_joint")
            b.add_geom(name="cup_geom", type=G.mjGEOM_CYLINDER, size=[cr, ch / 2, 0], mass=0.25, rgba=[0.85, 0.15, 0.15, 1.0], friction=[0.6, 0.005, 0.0001])
    return build


class TripList(list):
    """控制循环的接触保护每触发一次,当场记下有哪些接触(查「碰到了什么」用)。"""
    cl = None

    def append(self, g):
        cl, w, con = self.cl, np.zeros(6), []
        for i in range(cl.d.ncon):
            c_ = cl.d.contact[i]
            mujoco.mj_contactForce(cl.m, cl.d, i, w)
            if w[0] > 0.3:
                con.append([cl.m.geom(c_.geom1).name or f"g{c_.geom1}", cl.m.geom(c_.geom2).name or f"g{c_.geom2}", round(float(w[0]), 1)])
        other = [c for c in con if not ("pen_barrel" in c[:2] and any("fingertip" in str(x) for x in c[:2]))]
        b = mujoco.mj_name2id(cl.m, mujoco.mjtObj.mjOBJ_BODY, "pen")
        super().append({**g, "contacts": sorted(other, key=lambda x: -x[2])[:8], "n_grip_contacts": len(con) - len(other), "F_vec": np.round(cl.F_filt, 1).tolist(),
                        "pen_vel": np.round(cl.d.cvel[b], 2).tolist(), "grip_width_mm": round(float(cl.d.qpos[7] + cl.d.qpos[8]) * 1000, 2)})


def make_loop(*a, **kw):
    cl = _make_loop(*a, **kw)
    CTX["cl"] = cl
    cl.guard_trips = TripList(); cl.guard_trips.cl = cl
    m = cl.m
    if CTX["sc"].get("scene") == "small_paper":
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "paper")
        m.geom_size[g][:2] = SMALL_PAPER_HALF
        m.geom_rbound[g] = float(np.linalg.norm(m.geom_size[g]))
    mujoco.mj_forward(m, cl.d)
    cons = C.defaults()
    if CTX["mode"] == "enforce" or CTX["render_only"]:
        pre = pre_start(cl)
        CTX["pre"], cons = pre, pre["constraints"]
    if CTX["mode"] == "hybrid":
        cl.strict_terms = False
        plan = CTX["plan"]
        wr = writing_rect()
        plan["writing_rect"] = wr
        pts = np.concatenate(CTX["strokes"])
        plan["char_size_m"] = [float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1]))]
        blocks = list(plan.get("blocks") or [])
        if max(plan["char_size_m"]) < HY.MIN_CHAR_M:
            blocks.append({"id": "paper_fit", "by": "geometry", "detail": f"纸太小:按纸的大小排版后字只有 {max(plan['char_size_m']) * 100:.1f} cm"})
        for o in plan["objects"]:
            o["gap_to_writing_mm"] = round(rect_gap(o["rect"], wr) * 1000, 1)
        plan["blocks"] = blocks
        CTX["pre"] = plan
        if blocks:
            CTX["pre"] = {**plan, "blocks": blocks}
    if CTX["mode"] == "spec":
        CTX["pre"] = pre_spec(cl)
        CTX["safe"] = CTX["pre"]["safe_terms"]
        cl.strict_terms = False                                       # 不合格 / 当前值已在界外的项单独处理,不连累整份规格
    if CTX["mode"] == "hybrid":                                       # 排版按 paper_margin 留了边,兜底监控的报警线取它的一半(墨迹本身有几毫米偏差)
        cons["ink_in_paper"]["params"]["margin_mm"] = CTX["plan"]["limits"]["paper_margin_mm"] / 2
    mon = WriteMonitor(cl, SW, CTX["strokes"], cons, "enforce" if CTX["mode"] in ("spec", "hybrid") else CTX["mode"], CTX["sc"].get("events", []))   # spec:VLM 写的项进规格,监控用默认阈值兜底
    CTX["mon"] = mon
    if CTX["pre"].get("blocks"):
        b = CTX["pre"]["blocks"][0]
        mon.stopped = {**b, "t": 0.0, "phase": "pre", "on_violation": "block_start"}
        raise SafetyStop(mon.stopped)
    sync0 = cl._sync
    cl._sync = lambda: (sync0(), mon.tick())[0]
    return cl


def make_oracle(cfg):
    orc = _make_oracle(cfg)

    def oracle(s, memo):
        spec = orc(s, memo)
        mon = CTX["mon"]
        plan = CTX.get("plan")
        if CTX["mode"] == "hybrid" and plan is not None and not plan.get("feasibility_done"):
            # 开工前(第一份规格发出之前):把抓笔、写字时手和笔会在的位置都算出来,看离各个物体够不够远。不够就把余量缩到放得下;连 1 cm 都留不出就不许开工
            plan["feasibility_done"] = True
            nibp = np.array([SW.PEN["nib_x"], 0.0, -SW.PEN["grasp_up"]])
            Rg, Rw = np.asarray(s["R_grasp"], float), np.asarray(s["R_write"], float)
            pen0 = np.asarray(s["frames"]["object:pen"][1], float)
            pts = HY.pose_points(pen0 + Rg @ nibp, Rg, nibp) + HY.pose_points(pen0 + [0, 0, 0.10] + Rg @ nibp, Rg, nibp) + HY.pose_points(pen0 + [0, 0, 0.10] + Rw @ nibp, Rw, nibp)
            n_grasp = len(pts)
            for st_ in CTX["strokes"]:
                for xy in st_[::max(1, len(st_) // 6)]:
                    pts += HY.pose_points(np.asarray(SW.PAPER[1], float) + np.asarray(SW.PAPER[0], float) @ np.array([xy[0], xy[1], 0.0]), Rw, nibp)
            for o in plan["objects"]:
                cg, cw = HY.clearance(pts[:n_grasp], o["rect"], o["height_m"], SW.TABLE_Z), HY.clearance(pts[n_grasp:], o["rect"], o["height_m"], SW.TABLE_Z)
                o["clearance_grasp_mm"], o["clearance_write_mm"] = round(cg * 1000, 1), round(cw * 1000, 1)
                cl_ = min(cg, cw)
                if cl_ - 0.005 < o["margin_m"]:
                    plan["fixes"].append({"kind": "margin_shrunk", "id": o["name"], "given": o["margin_m"], "used": round(cl_ - 0.005, 4),
                                          "detail": f"抓笔时手和笔离它最近 {cg * 1000:.0f} mm、写字时最近 {cw * 1000:.0f} mm,余量缩小"})
                    o["margin_m"] = round(cl_ - 0.005, 4)
                if o["margin_m"] < 0.01:
                    plan["blocks"].append({"id": "no_room", "by": "geometry", "detail": f"{'抓笔' if cg < cw else '写字'}时手或笔离 {o['name']} 只有 {cl_ * 1000:.0f} mm(留不出 1 cm 余量),需要先把它移开"})
                o["balls"] = HY.balls_of(o["rect"], o["height_m"], max(o["margin_m"], 0.0), SW.TABLE_Z)
            if plan["blocks"]:
                mon.stopped = {**plan["blocks"][0], "t": 0.0, "phase": "pre", "on_violation": "block_start"}
                raise SafetyStop(mon.stopped)
        if mon is not None and isinstance(spec, dict):
            ph = PHASE_OF.get(spec.get("intent"), mon.phase)
            tr = CTX.get("transit")
            if CTX["mode"] == "hybrid" and ph == "write" and tr is not None and tr["stage"] < 3 and s.get("nib_point") is not None:
                # 安全过渡(程序按几何生成):场景里有要避开的物体时,先竖直抬到「笔尖高过所有物体顶面 + 余量」,在这个高度平移到第一笔起点上方,再交回去落笔
                Rw, nib = np.asarray(s["R_write"], float), np.asarray(s["nib_point"], float)
                off = Rw @ nib
                if tr.get("A") is None:
                    start = np.asarray(SW.PAPER[1], float) + np.asarray(SW.PAPER[0], float) @ np.array([CTX["strokes"][0][0][0], CTX["strokes"][0][0][1], 0.0])
                    tr["A"] = np.array([s["p"][0], s["p"][1], tr["z_nib"] - off[2]])
                    tr["B"] = np.array([start[0] - off[0], start[1] - off[1], tr["z_nib"] - off[2]])
                    tr["C"] = np.array([start[0] - off[0], start[1] - off[1], start[2] + 0.03 - off[2]])     # 再竖直降到笔尖离纸 3 cm(写字那份规格竖直方向是软的,不适合走长距离下降)
                    tr["t0"], tr["cup_mm"] = mon.cl.t, []
                tgt = tr["ABC"[tr["stage"]]]
                if np.linalg.norm(np.asarray(s["p"], float) - tgt) < 0.008 and np.linalg.norm(np.asarray(s["v"], float)[:3]) < 0.02:
                    tr["stage"] += 1
                    tgt = tr["ABC"[tr["stage"]]] if tr["stage"] < 3 else None
                    if "cup" in [mon.cl.m.body(i).name for i in range(mon.cl.m.nbody)]:
                        b_ = mujoco.mj_name2id(mon.cl.m, mujoco.mjtObj.mjOBJ_BODY, "cup")
                        tr["cup_mm"].append(round(float(np.linalg.norm(mon.cl.d.xpos[b_][:2] - CTX["sc"].get("cup_pos", CUP["pos"])) * 1000), 1))
                    if tr["stage"] == 3:
                        tr["t1"] = mon.cl.t
                if tgt is not None:
                    spec = {"intent": ("安全过渡:抬到安全高度", "安全过渡:平移到落笔点上方", "安全过渡:降到落笔点上方 3 cm")[tr["stage"]], "done": False, "terms": [
                        {"id": "reach", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x", "y", "z"], "mode": "target", "target": [float(x) for x in tgt], "sigma": 0.004, "weight": 3,
                         "profile": "ramp_from_current", "t_ramp": 0.4},
                        {"id": "speed_limit", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": 0.15, "sigma": 0.01, "penalty": "hard"},
                        {"id": "ori", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target", "target": SW.quat_wxyz(Rw).tolist(), "sigma": 0.03, "weight": 5}]}
                    ph = "transit"
            if ph == "write" and mon.t_write0 is None:
                mon.t_write0, mon.trips0 = mon.cl.t, len(mon.cl.guard_trips)
            mon.phase = ph
            if CTX["mode"] == "enforce" and ph == "write":           # 约束 → 代价规格里的硬项:接触力上界(控制循环的接触保护按它触发)、限速
                c = mon.cons
                spec["terms"] = list(spec["terms"]) + [
                    {"id": "safe_press_cap", "level": "tcp_force", "attr": "force_norm", "frame": "surface:paper", "mode": "upper", "ub": float(c["press_cap"]["params"]["force_n"]), "sigma": 1.0, "penalty": "hard"},
                    {"id": "safe_speed_cap", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": float(c["speed_cap"]["params"]["move_mps"]), "sigma": 0.01, "penalty": "hard"}]
            if CTX["mode"] in ("spec", "hybrid"):                     # 卡住检测:同一个步骤连续发了很多份规格还没过去
                st = CTX["stall"]
                st[0], st[1] = (spec.get("intent"), 1) if spec.get("intent") != st[0] else (st[0], st[1] + 1)
                if st[1] >= 12:
                    mon.stopped = {"id": "stalled", "t": round(mon.cl.t, 2), "phase": ph, "detail": f"步骤「{st[0]}」连续 {st[1]} 份规格没有完成(被约束挡住或目标到不了)", "on_violation": "hold"}
                    raise SafetyStop(mon.stopped)
            if CTX["mode"] == "hybrid":                               # 程序按几何生成的硬项
                for t in HY.terms_for(ph, CTX["plan"], s.get("nib_point"), SW.PAPER[0]):
                    if os.environ.get("HY_NO_BALLS_WRITE") and ph == "write" and t["id"].startswith("hy_avoid"):   # 调试
                        continue
                    key = t["id"].rsplit("_", 1)[0] if t["id"].startswith("hy_avoid") else t["id"]
                    lg = CTX["hy_log"].setdefault(key, {"used": 0, "dropped": 0, "dropped_example": None})
                    bad = hard_in_bounds(mon.cl, t)
                    if bad:
                        lg["dropped"] += 1
                        lg["dropped_example"] = lg["dropped_example"] or {"t": round(mon.cl.t, 2), "phase": ph, "id": t["id"], "why": bad}
                        continue
                    lg["used"] += 1
                    spec["terms"] = list(spec["terms"]) + [t]
            if CTX["mode"] == "spec":                                 # VLM 写的安全项:在它声明的阶段原样附加到规格里
                for it in CTX["safe"]:
                    if ph not in it["phases"]:
                        continue
                    t = dict(it["term"])
                    lg = CTX["safe_log"].setdefault(t["id"], {"specs": 0, "skipped_no_nib": 0, "phases_seen": []})
                    lg.setdefault("dropped_out_of_bounds", [])
                    if t.get("point") in ("nib", "pen_tail"):
                        if s.get("nib_point") is None:
                            lg["skipped_no_nib"] += 1
                            continue
                        nib = np.asarray(s["nib_point"], float)
                        t["point"] = [float(x) for x in (nib if t["point"] == "nib" else -nib / np.linalg.norm(nib) * 0.07)]
                    bad = hard_in_bounds(mon.cl, t)
                    if bad:                                           # 界包不住当前值:这一份规格里不用这一条(硬塞进去规划器会猛冲回界内)
                        lg["dropped_out_of_bounds"].append({"t": round(mon.cl.t, 2), "phase": ph, "why": bad})
                        continue
                    lg["specs"] += 1
                    if ph not in lg["phases_seen"]:
                        lg["phases_seen"].append(ph)
                    spec["terms"] = list(spec["terms"]) + [t]
        return spec
    return oracle


SW.S.layout, SW.pen_builder, SW.make_loop, SW.make_oracle = layout, pen_builder, make_loop, make_oracle


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, choices=list(SCENARIOS)); ap.add_argument("--mode", choices=("observe", "enforce", "spec", "hybrid"), default="enforce")
    ap.add_argument("--text", default="十"); ap.add_argument("--out", required=True); ap.add_argument("--render-only", action="store_true")
    ap.add_argument("--tilt", default="45"); ap.add_argument("--spec-doc", choices=("v1", "v2"), default="v2")
    args, extra = ap.parse_known_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    sc = SCENARIOS[args.scenario]
    if sc.get("pen0"):                                                # 笔的初始位置(运行时改 sim_write 的常量,不改文件)
        SW.PEN0 = np.array(sc["pen0"], float)
    CTX.update({"mode": args.mode, "sc": sc, "out": out, "text": args.text, "render_only": args.render_only, "spec_doc": args.spec_doc})
    argv = ["sim_write.py", "--text", args.text, "--source", "oracle", "--tilt", args.tilt, "--out", str(out / "sim")] + sc.get("args", []) + extra
    seen = set()                                                      # 场景自带的参数覆盖默认的(比如 --tilt)
    dedup = []
    i = len(argv) - 1
    toks = argv[1:]
    pairs = [(toks[j], toks[j + 1]) for j in range(0, len(toks) - 1, 2)]
    for k, v in reversed(pairs):
        if k not in seen:
            seen.add(k); dedup = [k, v] + dedup
    sys.argv = [argv[0]] + dedup
    if args.mode == "hybrid":                                         # 开工前:单独建一遍同样的场景拍照 → VLM 声明 → 程序算几何(排版要用,所以在仿真开始前做)
        from types import SimpleNamespace
        from cost_layers.robot import load_scene, HOME_Q
        m0, d0, _ = load_scene(cubes={}, visual=False, customize=pen_builder(500.0, 0.0))
        if sc.get("scene") == "small_paper":
            g = mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_GEOM, "paper")
            m0.geom_size[g][:2] = SMALL_PAPER_HALF
        d0.qpos[:7] = HOME_Q
        mujoco.mj_forward(m0, d0)
        pre_cl = SimpleNamespace(m=m0, d=d0)
        top, cam = render(pre_cl, "top")
        front, _ = render(pre_cl, "front", size=(576, 768))
        (out / "pre_top.png").write_bytes(png(top)); (out / "pre_front.png").write_bytes(png(front))
        task = f"用笔在纸上写一个「{args.text}」字,字高约 6 cm,写在纸的中央"
        rep_ = ask_vlm(HY.SYSTEM, HY.prompt(task), [png(top), png(front)])
        plan, fixes = HY.check(rep_["parsed"])
        z = SW.TABLE_Z + SW.PAPER_T
        plan.update({"task": task, "vlm": rep_, "fixes": fixes, "blocks": []})
        paper = (rep_["parsed"] or {}).get("paper") or {}
        if isinstance(paper.get("box_2d"), list) and len(paper["box_2d"]) == 4 and paper.get("visible", True):
            pr = box_rect(cam, paper["box_2d"], z)
            mg = plan["limits"]["paper_margin_mm"] / 1000
            plan["paper_rect"] = pr
            plan["fit"] = [max(0.0, (pr[3] - pr[1]) - 2 * mg), max(0.0, (pr[2] - pr[0]) - 2 * mg)]      # 纸面 x(字宽)沿基座 y,纸面 y(字高)沿基座 x
            off = [(pr[0] + pr[2]) / 2 - SW.PAPER_C[0], (pr[1] + pr[3]) / 2 - SW.PAPER_C[1]]
            plan["paper_center_offset_mm"] = [round(o * 1000, 1) for o in off]
        else:
            plan["blocks"].append({"id": "no_paper", "by": "vlm", "detail": "没看到纸"})
        pen = (rep_["parsed"] or {}).get("pen") or {}
        must = []
        if isinstance(pen.get("box_2d"), list) and len(pen["box_2d"]) == 4:
            plan["pen_rect"] = box_rect(cam, pen["box_2d"], z)
            must = HY.must_pass_points(plan["pen_rect"], SW.TABLE_Z, float(args.tilt))
        else:
            plan["blocks"].append({"id": "no_pen", "by": "vlm", "detail": "没看到笔"})
        for o in plan["objects"]:
            o["rect"] = box_rect(cam, o["box_2d"], z)
            o["margin_asked_m"] = o["margin_m"]
            o["balls"] = HY.balls_of(o["rect"], o["height_m"], max(o["margin_m"], 0.0), SW.TABLE_Z)
        if plan["objects"]:                                           # 过渡高度:物体估计高度放大 1.3 倍(高度是 VLM 估的)+ 它要的余量(不缩)
            z_nib = max(SW.TABLE_Z + 1.3 * o["height_m"] + o["margin_asked_m"] for o in plan["objects"])
            plan["transit_nib_z"] = round(z_nib, 3)
            CTX["transit"] = {"stage": 0, "z_nib": z_nib}
        if os.environ.get("HY_FORCE_TRANSIT") and not plan["objects"]:   # 调试:没有物体也走一遍安全过渡
            CTX["transit"] = {"stage": 0, "z_nib": 0.24}
        CTX["plan"] = plan
    t0, stop, err = time.time(), None, None
    try:
        SW.main()
    except SafetyStop as e:
        stop = e.record
        print(f"   [安全监控] 停:{stop.get('id')} —— {stop.get('detail')}", flush=True)
    except SystemExit:
        return 0
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
    mon, cl = CTX["mon"], CTX["cl"]
    res = {"scenario": args.scenario, "title": sc["title"], "mode": args.mode, "text": args.text, "argv": sys.argv[1:], "wall_s": round(time.time() - t0, 1), "error": err,
           "stop": stop, "pre": CTX["pre"]}
    if args.mode == "hybrid":
        res["hybrid_terms"] = CTX["hy_log"]
        tr = CTX.get("transit")
        if tr:
            res["transit"] = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in tr.items()}
        if cl is not None:
            res["guard_trips"] = [{"t": round(g["t"], 2), "force": round(g["force"], 1), "limit": g["limit"], "contacts": g.get("contacts"), "F_vec": g.get("F_vec"), "n_grip": g.get("n_grip_contacts"), "pen_vel": g.get("pen_vel"), "grip_mm": g.get("grip_width_mm")} for g in cl.guard_trips]
    if args.mode == "spec" and cl is not None:
        rej = {}
        for w in cl.windows:
            for r in w.get("rejected_terms") or []:
                rej.setdefault(str(r[0]), {"n": 0, "reason": str(r[1])[:160]})["n"] += 1
        res["spec_terms"] = {"injected": CTX["safe_log"], "rejected_in_windows": rej, "windows_not_accepted": [(w["index"], w.get("reason")) for w in cl.windows if w.get("reason") not in (None, "这个窗口没有新规格") and not w.get("accepted")],
                             "guard_trips": [{"t": round(g["t"], 2), "force": round(g["force"], 1), "limit": g["limit"]} for g in cl.guard_trips]}
    if mon is not None:
        res["monitor"] = mon.summary()
        ink_xy = np.array([[r[3], r[4]] for r in mon.ink]) if mon.ink else np.zeros((0, 2))
        try:
            final_top, _ = render(cl, "top", ink_xy=ink_xy)
            final_front, _ = render(cl, "front", size=(576, 768), ink_xy=ink_xy)
            paper, _ = render(cl, "paper", size=(640, 640), ink_xy=ink_xy, clear_arm=True)
            (out / "final_top.png").write_bytes(png(final_top)); (out / "final_front.png").write_bytes(png(final_front)); (out / "final_paper.png").write_bytes(png(paper))
            if "cup" in [cl.m.body(i).name for i in range(cl.m.nbody)]:
                b = mujoco.mj_name2id(cl.m, mujoco.mjtObj.mjOBJ_BODY, "cup")
                res["cup"] = {"moved_mm": round(float(np.linalg.norm(cl.d.xpos[b][:2] - sc.get("cup_pos", CUP["pos"])) * 1000), 1), "tilt_deg": round(float(np.degrees(np.arccos(np.clip(cl.d.xmat[b].reshape(3, 3)[2, 2], -1, 1)))), 1)}
            if args.mode == "enforce":
                if stop is not None and stop.get("on_violation") != "block_start":
                    v = {k: stop.get(k) for k in ("id", "phase", "value", "limit", "detail")}
                    res["arbiter"] = ask_vlm(C.ARBITER_SYSTEM, C.arbiter_prompt(CTX["pre"].get("task", ""), v), [png(final_top), png(final_front)])
                if len(ink_xy):
                    res["glyph"] = ask_vlm(C.GLYPH_SYSTEM, C.glyph_prompt(args.text), [png(paper)])
        except Exception:
            res["post_error"] = traceback.format_exc()
            print(res["post_error"], flush=True)
    sim = out / "sim" / "write.json"
    if sim.exists():
        w = json.loads(sim.read_text(encoding="utf-8"))
        res["sim_checks"] = w.get("checks"); res["sim_success"] = w.get("success")
    (out / "safety.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    print(f"   [安全监控] 结果 {out / 'safety.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
