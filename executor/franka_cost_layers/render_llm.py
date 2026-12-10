#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 run_llm.py 跑完的一轮渲染成视频:每个任务一个 MP4,外加一个把所有任务接在一起的 all_tasks.mp4。

    MUJOCO_GL=egl .venv/bin/python render_llm.py results/llm/gemini_zero_run6 [--speed 0.5] [--tasks reach,line] [--fps 30]

画面:左边是整台机械臂,右上是 TCP 附近的近景,右下是文字(任务、时间、Gemini 当前这份规格的意图、实测量、最后的判定)。
三维里的标记:橙色线 = TCP 实际走过的轨迹;绿色 = 任务要求到的位置 / 方向;灰色小球 = 起点;蓝色短杆 = 法兰到 TCP(没装夹爪的任务)。
带夹爪的任务(press / wipe / pick)用结果里记的场景重建夹爪、桌面和方块,文字里多一行夹爪开度、夹持力和压桌面的力。
回放的是仿真里实测的关节角(每 5 ms 一个点),不是重新仿真。
"""
from __future__ import annotations

import argparse
import json
import math
import textwrap
from pathlib import Path

import av
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cost_layers.robot import FR3_XML, TABLE_Z, TCP_OFFSET, load_scene, mj_tcp

W_MAIN, W_SIDE, H = 800, 480, 720
FONT_FILE = next((p for p in ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"] if Path(p).exists()), None)
font = lambda size: ImageFont.truetype(FONT_FILE, size) if FONT_FILE else ImageFont.load_default()
GREEN, ORANGE, BLUE, GRAY, RED = [0.15, 0.8, 0.3, 0.55], [1.0, 0.55, 0.1, 1.0], [0.2, 0.45, 0.95, 1.0], [0.6, 0.6, 0.6, 0.8], [0.9, 0.2, 0.2, 1.0]
Rz = lambda a: np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
Ry = lambda a: np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
BOX = (Rz(np.deg2rad(30.0)), np.array([0.45, 0.15, 0.25]))


def build_model():
    """在 FR3 模型上加地面、灯光和离屏缓冲区大小(原模型只有机械臂)。"""
    spec = mujoco.MjSpec.from_file(str(FR3_XML))
    spec.visual.global_.offwidth, spec.visual.global_.offheight = max(W_MAIN, W_SIDE), H
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, width=256, height=1536,
                     rgb1=[0.62, 0.70, 0.80], rgb2=[0.16, 0.19, 0.25])
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=512, height=512,
                     rgb1=[0.86, 0.87, 0.89], rgb2=[0.78, 0.79, 0.82])
    mat = spec.add_material(name="grid", texrepeat=[8, 8], reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2.0, 2.0, 0.05], material="grid", contype=0, conaffinity=0)
    spec.worldbody.add_light(pos=[0.6, -0.8, 1.8], dir=[-0.2, 0.4, -1.0], diffuse=[0.5, 0.5, 0.5], castshadow=True)
    m = spec.compile()
    return m, mujoco.MjData(m), mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")


class Scene:
    """往渲染场景里加标记用的小工具。"""

    def __init__(self, scene):
        self.s = scene

    def _new(self):
        g = self.s.geoms[self.s.ngeom]
        self.s.ngeom += 1
        return g

    def sphere(self, pos, radius, rgba):
        if self.s.ngeom < self.s.maxgeom:
            mujoco.mjv_initGeom(self._new(), mujoco.mjtGeom.mjGEOM_SPHERE, np.array([radius, 0, 0]), np.asarray(pos, float), np.eye(3).flatten(), np.asarray(rgba, np.float32))

    def box(self, pos, R, half, rgba):
        if self.s.ngeom < self.s.maxgeom:
            mujoco.mjv_initGeom(self._new(), mujoco.mjtGeom.mjGEOM_BOX, np.asarray(half, float), np.asarray(pos, float), np.asarray(R, float).flatten(), np.asarray(rgba, np.float32))

    def line(self, a, b, radius, rgba):
        if self.s.ngeom < self.s.maxgeom and np.linalg.norm(np.asarray(b) - np.asarray(a)) > 1e-6:
            g = self._new()
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.asarray(rgba, np.float32))
            mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, np.asarray(a, float), np.asarray(b, float))


def markers(task: str, sc: Scene, p0, R0, p, R) -> None:
    """各任务「要求到哪」的绿色标记。"""
    if task == "reach":
        sc.sphere(p0 + [0.08, 0, 0], 0.008, GREEN)
    elif task == "line":
        sc.line(p0, p0 + [0, 0.08, 0], 0.0015, GREEN); sc.sphere(p0 + [0, 0.08, 0], 0.008, GREEN)
    elif task == "tilt":                                     # 目标工具轴方向(绿)对当前工具轴(红),从 TCP 往前延长 12 cm
        sc.line(p0, p0 + 0.12 * (Ry(np.deg2rad(12.0)) @ R0)[:, 2], 0.003, GREEN)
        sc.line(p, p + 0.12 * R[:, 2], 0.0025, RED)
    elif task == "joint":                                    # 第 7 轴转 = 工具绕自身 z 轴转:画工具 x 轴(红)和目标方向(绿)
        sc.line(p0, p0 + 0.08 * (R0 @ Rz(1.30 - 0.785))[:, 0], 0.003, GREEN)
        sc.line(p, p + 0.08 * R[:, 0], 0.003, RED)
    elif task == "box":
        sc.box(BOX[1] - BOX[0] @ [0, 0, 0.02], BOX[0], [0.04, 0.03, 0.02], [0.75, 0.6, 0.35, 1.0])
        for i, c in enumerate(([0.9, 0.2, 0.2, 1], [0.2, 0.75, 0.2, 1], [0.2, 0.3, 0.95, 1])):
            sc.line(BOX[1], BOX[1] + 0.05 * BOX[0][:, i], 0.002, c)
        sc.sphere(BOX[1] + [0, 0, 0.10], 0.008, GREEN)
    elif task == "press":
        sc.sphere([0.45, 0.05, TABLE_Z], 0.006, GREEN)
    elif task == "wipe":
        sc.line([0.40, 0.0, TABLE_Z + 0.001], [0.52, 0.0, TABLE_Z + 0.001], 0.002, GREEN)
        sc.sphere([0.52, 0.0, TABLE_Z], 0.005, GREEN)
    elif task == "pick":
        sc.box([0.45, -0.12, TABLE_Z + 0.0005], np.eye(3), [0.03, 0.03, 0.0005], GREEN)
    elif task == "seq":
        wps = [p0 + [0, 0, 0.05], p0 + [0, 0.06, 0.05], p0]
        for a, b in zip([p0] + wps[:-1], wps):
            sc.line(a, b, 0.0015, GREEN)
        for w in wps[:2]:
            sc.sphere(w, 0.007, GREEN)


def panel(title, text, lines, checks, verdict) -> np.ndarray:
    img = Image.new("RGB", (W_SIDE, H // 2), (24, 26, 32))
    d = ImageDraw.Draw(img)
    d.text((16, 10), title, font=font(22), fill=(255, 255, 255))
    y = 44
    for ln in textwrap.wrap(text, 29)[:3]:
        d.text((16, y), ln, font=font(14), fill=(190, 195, 205)); y += 19
    y += 6
    for ln, color in lines:
        d.text((16, y), ln, font=font(16), fill=color); y += 23
    if checks is not None:
        y += 4
        d.text((16, y), verdict, font=font(19), fill=(110, 230, 140) if "成功" in verdict else (255, 120, 110)); y += 28
        for c in checks[:6]:
            label = c["label"].split("(")[0].split("(")[0]
            value = c["value"].split("(")[0].split(",")[0]
            d.text((16, y), ("✓ " if c["ok"] else "✗ ") + label + ":" + value, font=font(13), fill=(170, 220, 180) if c["ok"] else (255, 150, 140)); y += 18
    return np.asarray(img)


NAMES = {"reach": "点到点", "line": "匀速直线", "tilt": "原地倾斜", "joint": "关节目标", "box": "移到物体上方", "seq": "三步序列",
         "press": "压住桌面", "wipe": "压着擦桌面", "pick": "抓取并放置"}
ZOOM = {"press": ([0.45, 0.05, TABLE_Z + 0.05], 0.60), "wipe": ([0.46, 0.0, TABLE_Z + 0.05], 0.65), "pick": ([0.45, -0.01, TABLE_Z + 0.07], 0.80)}


def render_task(run: Path, task: str, speed: float, fps: int):
    res = json.loads((run / f"{task}.json").read_text(encoding="utf-8"))
    log = np.load(run / f"{task}_log.npz")
    scene = res.get("scene")
    if scene is not None:                                     # 带夹爪 / 桌面 / 方块:按结果里记的场景重建,回放完整的 qpos
        m, d, _ = load_scene(visual=True, **scene)
        site = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
        Q = log["qpos"]
    else:
        m, d, site = build_model()
        Q = log["q"]
    r_main, r_zoom = mujoco.Renderer(m, H, W_MAIN), mujoco.Renderer(m, H // 2, W_SIDE)
    t = log["t"]
    model = res.get("model") or "gemini-flash-lite-latest"
    who = ("Gemini" if "gemini" in model else "DeepSeek" if "deepseek" in model else model) if res.get("source", "llm") == "llm" else "手写规格"
    specs = []                                                # (生效时刻, 第几份, 意图)
    for r in res["records"]:
        if isinstance(r.get("windows"), list):                   # run_llm.run_task 的记录:每份规格带它跑过的窗口
            w = r["windows"][-1]
            if r.get("spec") and w["accepted"]:
                specs.append((w["t"], len(specs) + 1, r["spec"].get("intent", "")))
        elif r.get("spec") and r.get("accepted"):                 # run_robotwin_tools.py 的记录:一次调用一条,t 是采用的时刻
            specs.append((r["t"], len(specs) + 1, r["spec"].get("intent", "")))
    cam_main = mujoco.MjvCamera(); cam_main.lookat[:] = [0.22, 0.02, 0.36]; cam_main.distance, cam_main.azimuth, cam_main.elevation = 1.45, 135, -16
    cam_zoom = mujoco.MjvCamera(); cam_zoom.distance, cam_zoom.azimuth, cam_zoom.elevation = 0.50, 125, -24
    if scene is not None:
        cam_main.lookat[:] = [0.30, 0.0, 0.25]; cam_main.distance, cam_main.azimuth, cam_main.elevation = 1.55, 140, -20
        cam_zoom.lookat[:], cam_zoom.distance = ZOOM[task]
        cam_zoom.azimuth, cam_zoom.elevation = 150, -22
    name = NAMES[task]
    n = int(math.ceil(t[-1] / speed * fps)) + 1
    frames, trace = [], []
    tail = int(1.5 * fps)                                     # 结尾停 1.5 秒显示判定
    for f in range(n + tail):
        ts = min(f * speed / fps, t[-1])
        i = min(int(np.searchsorted(t, ts)), len(t) - 1)
        d.qpos[:len(Q[i])] = Q[i]
        mujoco.mj_forward(m, d)
        flange = d.site_xpos[site].copy()
        p, R, _ = mj_tcp(m, d, site)
        if f == 0:
            p0, R0 = p.copy(), R.copy()
            if scene is None:
                cam_zoom.lookat[:] = p0 + {"box": (BOX[1] + [0, 0, 0.1] - p0) / 2, "reach": np.array([0.04, 0, 0]), "line": np.array([0, 0.04, 0]),
                                           "seq": np.array([0, 0.03, 0.025])}.get(task, np.zeros(3))
                if task == "box":
                    cam_zoom.distance = 0.80
        if f < n and (not trace or np.linalg.norm(p - trace[-1]) > 0.002):
            trace.append(p.copy())
        views = []
        for rd, cam, thick in ((r_main, cam_main, 0.003), (r_zoom, cam_zoom, 0.0015)):
            rd.update_scene(d, camera=cam)
            sc = Scene(rd.scene)
            markers(task, sc, p0, R0, p, R)
            sc.sphere(p0, 0.004, GRAY)
            if scene is None:
                sc.line(flange, p, 0.006, BLUE); sc.sphere(p, 0.009, BLUE)
            for a, b in zip(trace[:-1], trace[1:]):
                sc.line(a, b, thick, ORANGE)
            views.append(rd.render())
        cur = [s for s in specs if s[0] <= ts + 1e-9]
        dp = (p - p0) * 1000
        tilt = np.rad2deg(np.linalg.norm(mujoco_rotvec(R0.T @ R)))
        lines = [(f"t = {ts:5.2f} s" + (f"(画面 {speed:g}× 速度)" if speed != 1 else ""), (255, 255, 255))]
        if scene is not None:
            lines += [(f"TCP 离桌面 {(p[2] - TABLE_Z) * 100:5.1f} cm   压桌面的力 {max(0.0, -log['F'][i][2]):4.1f} N", (255, 200, 120)),
                      (f"夹爪开度 {log['grip'][i][0] * 1000:4.0f} mm   夹持力 {log['grip'][i][1]:4.1f} N", (255, 200, 120))]
        else:
            lines += [(f"TCP 位移  x {dp[0]:6.1f}  y {dp[1]:6.1f}  z {dp[2]:6.1f} mm", (255, 200, 120)),
                      (f"姿态相对起点转了 {tilt:5.2f}°   第 7 轴 {Q[i][6]:.3f} rad", (255, 200, 120))]
        lines.append(((f"{who} 第 {cur[-1][1]} 份规格:" if cur else f"等 {who} 的第一份规格(保持不动)"), (150, 200, 255)))
        if cur:
            lines += [(ln, (150, 200, 255)) for ln in textwrap.wrap(cur[-1][2], 27)[:2]]
        done = f >= n - 1
        calls = f",{who} 调用 {res['llm_calls']} 次" if who != "手写规格" else ""
        side = np.vstack([views[1], panel(f"{name}({task})", res["text"], lines, res["checks"] if done else None,
                                          ("判定:成功" if res["success"] else "判定:失败") + f"   用时 {res['sim_time_s']:.1f} s{calls}")])
        frames.append(np.hstack([views[0], side]))
    r_main.close(); r_zoom.close()
    return frames


def mujoco_rotvec(R: np.ndarray) -> np.ndarray:
    q, v = np.zeros(4), np.zeros(3)
    mujoco.mju_mat2Quat(q, R.flatten()); mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def write_video(path: Path, frames, fps: int) -> None:
    with av.open(str(path), "w") as c:
        st = c.add_stream("libx264", rate=fps)
        st.width, st.height, st.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
        st.options = {"crf": "20", "preset": "medium"}
        for fr in frames:
            for pkt in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")):
                c.mux(pkt)
        for pkt in st.encode():
            c.mux(pkt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--tasks", default="reach,line,tilt,joint,box,seq,press,wipe,pick")
    ap.add_argument("--speed", type=float, default=0.5, help="画面速度相对仿真时间的倍数")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args()
    out = args.run / "video"
    out.mkdir(exist_ok=True)
    everything = []
    for task in [x.strip() for x in args.tasks.split(",") if x.strip()]:
        if not (args.run / f"{task}.json").exists():
            continue
        frames = render_task(args.run, task, args.speed, args.fps)
        write_video(out / f"{task}.mp4", frames, args.fps)
        Image.fromarray(frames[-1]).save(out / f"{task}_end.png")
        for k in (1, 2, 3):
            Image.fromarray(frames[len(frames) * k // 4]).save(out / f"{task}_q{k}.png")
        everything += frames
        print(f"{task}: {len(frames)} 帧,{len(frames) / args.fps:.1f} s → {out / (task + '.mp4')}")
    if everything:
        write_video(out / "all_tasks.mp4", everything, args.fps)
        print(f"全部任务:{len(everything) / args.fps:.1f} s → {out / 'all_tasks.mp4'}")
    write_index(args.run, out, args.speed)
    return 0


def write_index(run: Path, out: Path, speed: float) -> None:
    """video/index.html:把这一轮已经渲染出来的视频排在一页里。"""
    cards = []
    for task, name in NAMES.items():
        if not (out / f"{task}.mp4").exists() or not (run / f"{task}.json").exists():
            continue
        r = json.loads((run / f"{task}.json").read_text(encoding="utf-8"))
        who = f"{r.get('model') or 'gemini-flash-lite-latest'} 调用 {r['llm_calls']} 次" if r.get("source", "llm") == "llm" else "手写规格"
        cards.append(f'<section><h2>{name} <small>{task} · {"成功" if r["success"] else "失败"} · 仿真用时 {r["sim_time_s"]:.1f} s · {who}</small></h2><p>{r["text"]}</p>'
                     f'<video src="{task}.mp4" controls loop muted playsinline></video></section>')
    html = f"""<!doctype html><html lang="zh"><meta charset="utf-8"><title>{run.name}</title>
<style>body{{font-family:"Noto Sans CJK SC",sans-serif;background:#16181d;color:#e6e8ec;margin:0;padding:24px;}}
h1{{font-size:20px}}h2{{font-size:17px;margin:0 0 4px}}small{{color:#9aa3b2;font-weight:400}}p{{color:#b8c0cc;margin:0 0 8px;font-size:14px}}
main{{display:grid;grid-template-columns:repeat(auto-fit,minmax(560px,1fr));gap:24px}}video{{width:100%;border-radius:6px;background:#000}}</style>
<h1>{run.name}(画面 {speed:g}× 速度)</h1><main>{''.join(cards)}</main></html>"""
    (out / "index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
