#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""仿真(2026-10-22):在【移动的纸】上写字 —— 动态实验之前,先看感知精度要到多少才够。

纸是一块 mocap 薄板(会动,和笔尖有真实接触和摩擦);笔尖在纸的坐标系 ext:paper 里沿 S 形曲线走,同时压着纸面保持法向力。
纸的位姿按「相机」的条件喂给规划器(ExtPoseHub):帧率、延迟、位置 / 姿态噪声、丢帧、固定偏差(外参误差);评价用纸的【真实】位姿,
把笔尖压着纸走过的点(墨迹)换到纸面坐标下,量它离目标曲线多远 —— 相当于真机上写完扫描纸面。

    MUJOCO_GL=egl .venv/bin/python sim_moving_paper.py --v 0.02 --cam d435            # 一次
    MUJOCO_GL=egl .venv/bin/python sim_moving_paper.py --sweep --out results/moving_paper/sweep
    MUJOCO_GL=egl .venv/bin/python sim_moving_paper.py --render results/moving_paper/<一次运行>

--cam:truth(1 kHz、无延迟、无噪声)/ d435(30 Hz、40 ms、0.5 mm、0.3°)/ poor(15 Hz、80 ms、1.5 mm、1°、丢 10% 帧)/ static(对照:不看相机,
      曲线写在纸【开始时】的位置上,也就是纸动了规划器不知道)。各项也可以单独用 --rate / --lat / --noise-p / --noise-r / --drop / --bias 覆盖。
--motion:translate(沿 --dir 方向匀速平移)/ rotate(绕纸中心匀速转,--omega)/ wander(平滑随机游走,模拟人手推纸,均速约 --v)。
纸只在跟踪阶段动(之前的接近、下压都在静止的纸上做),法向始终是桌面 z,所以力轴还是 surface:table 的 z。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

import sim_curve_force as SCF                                         # 圆头杆工具、逆解;导入时把 TCP 移到球心(和那个脚本一致)
from cost_layers.config import make_loop
from cost_layers.ext_pose import ExtPoseHub, _rot_exp
from cost_layers.robot import TABLE_Z, load_scene, mj_tcp
from cost_layers.sim import quat_wxyz
from cost_layers.spec import path_timing

WINDOW = 0.5
TIP_R = SCF.TIP_R
PAPER_HALF = [0.20, 0.25, 0.001]                                      # 纸板半边长(米):够它平移 15 cm 还在笔下
SURF_Z = TABLE_Z + 2 * PAPER_HALF[2]                                  # 纸面高度
P0 = np.array([0.50, 0.0, SURF_Z])                                    # 纸的坐标原点(开始时),坐标轴和基座平行
SURF = "surface:table"
CAMS = {"truth": dict(rate=1000.0, lat=0.0, noise_p=0.0, noise_r=0.0, drop=0.0),
        "d435": dict(rate=30.0, lat=0.040, noise_p=0.0005, noise_r=0.3, drop=0.0),
        "poor": dict(rate=15.0, lat=0.080, noise_p=0.0015, noise_r=1.0, drop=0.10),
        "static": dict(rate=0.0, lat=0.0, noise_p=0.0, noise_r=0.0, drop=0.0)}


def builder(spec):
    SCF.tool_builder(spec)
    b = spec.worldbody.add_body(name="paper", mocap=True, pos=[P0[0], P0[1], TABLE_Z + PAPER_HALF[2]])
    b.add_geom(name="paper_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=PAPER_HALF, rgba=[0.96, 0.96, 0.93, 1.0],
               friction=[0.3, 0.005, 0.0001], priority=1)


def curve(n: int = 61, half_len: float = 0.05, amp: float = 0.03):
    x = np.linspace(-half_len, half_len, n)
    return np.stack([x, amp * np.sin(np.pi * (x + half_len) / half_len)], 1)


class Paper:
    """纸的真实位姿(基座系):t < t0 静止在 P0,之后按 motion 动。"""

    def __init__(self, motion: str, v: float, direction: float, omega: float, seed: int):
        self.motion, self.v, self.omega, self.t0 = motion, v, omega, None
        self.u = np.array([math.cos(math.radians(direction)), math.sin(math.radians(direction)), 0.0])
        if motion == "wander":                                        # 几个低频正弦叠加的速度场,均速约 v
            r = np.random.default_rng(seed)
            self.f = r.uniform(0.15, 0.6, (3, 2)); self.ph = r.uniform(0, 2 * math.pi, (3, 2)); self.a = r.uniform(0.5, 1.0, (3, 2))

    def pose(self, t: float):
        s = 0.0 if self.t0 is None else max(0.0, t - self.t0)
        if self.motion == "translate":
            return np.eye(3), P0 + self.v * s * self.u
        if self.motion == "rotate":
            return _rot_exp(np.array([0.0, 0.0, self.omega * s])), P0.copy()
        p = P0.copy()                                                 # wander:速度的积分有解析式
        for k in range(3):
            w = 2 * math.pi * self.f[k]
            p[:2] += self.v / 1.6 * self.a[k] * (np.sin(w * s + self.ph[k]) - np.sin(self.ph[k])) / w
        return np.eye(3), p


def attach(cl, hub, paper: Paper, cam: dict, rng):
    """每个物理步之前把纸摆到真实位姿;到了相机的发布时刻,把 lat 之前那一刻的位姿加噪声 / 偏差喂给 hub(丢帧的就不喂)。"""
    mid = cl.m.body("paper").mocapid[0]
    st = {"next": 0.0, "fed": 0, "dropped": 0}
    bias_p = np.asarray(cam.get("bias_p", [0, 0, 0]), float)
    orig = cl._advance

    def adv(steps, dt, wi):
        for _ in range(steps):
            R, p = paper.pose(cl.t)
            cl.d.mocap_pos[mid] = p - np.array([0, 0, PAPER_HALF[2]])
            cl.d.mocap_quat[mid] = quat_wxyz(R)
            if cam["rate"] > 0:
                while cl.t >= st["next"]:
                    t_m = st["next"] - cam["lat"]
                    if t_m >= 0:
                        if rng.random() < cam["drop"]:
                            st["dropped"] += 1
                        else:
                            Rm, pm = paper.pose(t_m)
                            hub.feed("paper", _rot_exp(rng.normal(0, math.radians(cam["noise_r"]), 3)) @ Rm,
                                     pm + bias_p + rng.normal(0, cam["noise_p"], 3), t_m)
                            st["fed"] += 1
                    st["next"] += 1.0 / cam["rate"]
            orig(1, dt, wi)
    cl._advance = adv
    return st


def run(a, out: Path) -> dict:
    cam = {**CAMS[a.cam], **{k: getattr(a, k) for k in ("rate", "lat", "noise_p", "noise_r", "drop") if getattr(a, k) is not None}}
    cam["bias_p"] = [a.bias / math.sqrt(2), a.bias / math.sqrt(2), 0.0]
    rng = np.random.default_rng(a.seed)
    cl = make_loop("tuned", scene={"cubes": {}, "customize": builder}, strict_terms=True)
    cl.extra_frames[SURF] = (np.eye(3), P0.copy())
    # 接触保护阈值:默认 15 N。开始行笔那一下的静摩擦尖峰会超过它,而保护立的「挡板」要沿实测力方向退开 5 mm 才撤(sim.py _advance)——
    # 那一下的力主要是切向的,笔沿法向退多少都撤不掉,结果整段被往上推着悬空。这里放到 --f-safe(默认 25 N,真机 Franka 自己的反射 20 N),峰值力照样记在结果里。
    cl.f_safe = a.f_safe
    hub = ExtPoseHub(clock=lambda: cl.t, **({"max_age_s": a.max_age} if a.max_age is not None else {}))
    cl.attach_ext(hub)
    paper = Paper(a.motion, a.v, a.dir, a.omega, a.seed)
    hub.feed("paper", *paper.pose(0.0), 0.0)
    # cam = static(对照):曲线直接写在静止的桌面坐标系里(= 纸开始时的位置),纸动了规划器不知道
    st = attach(cl, hub, paper, cam, rng)

    wp = curve()
    T_path = path_timing(wp, np.full(len(wp), a.speed), a.accel)[2]
    R_v = SCF.lean_R(0.0, 1.0)                                         # 笔竖直朝下
    q_now = cl.d.qpos[:7].copy()
    hover = 0.03
    q_pre = SCF.ik(cl.m, cl.kin.site, cl.lim, P0 + np.array([wp[0, 0], wp[0, 1], TIP_R + hover]), R_v, q_now)
    if q_pre is None:
        raise RuntimeError("起点上方逆解不出来")
    ori = {"id": "ori", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target",
           "target": quat_wxyz(R_v).tolist(), "sigma": 0.03, "weight": 4}
    slow = {"id": "slow", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": 0.25, "sigma": 0.01, "penalty": "hard"}
    press = {"id": "press", "level": "tcp_force", "attr": "force", "frame": SURF, "axes": ["z"], "mode": "target", "target": float(a.force), "sigma": 2.0, "weight": 3}
    hold_depth = {"id": "hold_depth", "level": "tcp_motion", "attr": "lin_vel", "frame": SURF, "axes": ["z"], "mode": "target", "target": 0.0,
                  "sigma": 0.003, "weight": 2.0, "priority": "task"}
    xy0 = {"id": "xy", "level": "tcp_motion", "attr": "pos", "frame": SURF, "axes": ["x", "y"], "mode": "target", "target": wp[0].tolist(), "sigma": 0.003, "weight": 4}
    go = {"intent": "关节空间去起点上方", "gripper": "open", "terms": [
        {"id": "qgo", "level": "joint", "attr": "q", "joints": [1, 2, 3, 4, 5, 6, 7], "mode": "target", "target": q_pre.tolist(), "sigma": 0.03, "weight": 4,
         "profile": "ramp_from_current", "t_ramp": 3.0}, slow]}
    settle = {"intent": "对准起点上方 3 cm", "terms": [
        {"id": "above", "level": "tcp_motion", "attr": "pos", "frame": SURF, "axes": ["x", "y", "z"], "mode": "target",
         "target": [float(wp[0, 0]), float(wp[0, 1]), TIP_R + hover], "sigma": 0.003, "weight": 4}, ori, slow]}
    # 压纸的两种做法:force = 第 3 层 force target(力轴在桌面 z);probe = 写字链路(write_real_llm_full.py)用的 press_on ——
    # 位置参考压到纸面以下 3 mm,执行层碰到纸后按实测力调压深(sim.ClosedLoop.press_on,和真机 real.py 的 probe 同一套逻辑)
    depth = {"id": "depth", "level": "tcp_motion", "attr": "pos", "frame": SURF, "axes": ["z"], "mode": "target", "target": TIP_R - 0.003, "sigma": 0.003, "weight": 4}
    if a.press == "force":
        press_s = {"intent": f"在起点压到 {a.force:g} N", "terms": [{**press, "profile": "ramp_from_current", "t_ramp": 0.2}, xy0, ori]}
        hold = [press, hold_depth]
    else:
        press_s = {"intent": "在起点落笔", "terms": [{**depth, "profile": "ramp_from_current", "t_ramp": 1.0}, xy0, ori]}
        hold = [depth]
    track = {"window_ms": 500, "intent": "笔尖在移动的纸上沿曲线写,压着纸面", "terms": [
        {"id": "curve", "level": "tcp_motion", "attr": "pos", "frame": SURF if a.cam == "static" else "ext:paper", "axes": ["x", "y"], "mode": "target", "profile": "path",
         "waypoints": np.round(wp, 5).tolist(), "speed": a.speed, "accel": a.accel, "sigma": 0.003, "weight": 5},
        ori] + hold}
    lift = {"intent": "抬起 5 cm", "terms": [
        {"id": "up", "level": "tcp_motion", "attr": "lin_vel", "frame": "base", "axes": ["z"], "mode": "target", "target": 0.05, "sigma": 0.01, "weight": 4},
        ori, slow]}

    marks = {}
    n_track = int(math.ceil((T_path + a.tail) / WINDOW))
    for name, spec, n_win in (("go", go, 8), ("settle", settle, 3), ("press", press_s, 12), ("track", track, n_track), ("lift", lift, 2)):
        if name == "track":
            paper.t0 = cl.t                                           # 纸从这一刻开始动
        t0 = cl.t
        if name == "press" and a.press == "probe":
            cl.press_on(n=[0.0, 0.0, -1.0], point=[0.0, 0.0, TIP_R], z_on=SURF_Z + 0.002, z_off=SURF_Z + 0.004, F_des=a.force, settle=1.0,
                        track_gain=a.track_gain)
        if name == "lift" and a.press == "probe":
            cl.press_off()
        if name == "press":                                           # 压到力稳定(最近 0.5 s 平均在目标 ±25% 内)才开始写,最多 6 s
            for k in range(n_win):
                cl.step_window(spec if k == 0 else None)
                Lp = cl.arrays(); sel = Lp["t"] > cl.t - WINDOW
                if k >= 1 and abs(float(-Lp["F"][sel, 2].mean()) - a.force) < 0.25 * a.force:
                    break
            n_win = k + 1
        else:
            cl.run([spec] + [None] * (n_win - 1))
        w = cl.windows[-n_win]
        marks[name] = [t0, cl.t]
        if not w["accepted"]:
            raise RuntimeError(f"{name} 的规格没被采用:{w['reason']} {w['rejected_terms']}")
        if not a.quiet:
            print(f"[{name}] {t0:.1f}–{cl.t:.1f} s  警告={w['warnings']}  保护触发={sum(len(x.get('guard', [])) for x in cl.windows[-n_win:])}", flush=True)

    L = cl.arrays()
    t, tip, Fz = L["t"], L["p"], -L["F"][:, 2]
    m = (t >= marks["track"][0] + 0.05) & (t <= marks["track"][0] + T_path)
    ink = m & (Fz > 1.0) & (tip[:, 2] < SURF_Z + TIP_R + 0.002)
    loc = np.zeros((len(t), 2))                                       # 笔尖在【真实】纸面坐标下的位置
    for i in np.where(m)[0]:
        R, p = paper.pose(t[i])
        loc[i] = (R.T @ (tip[i] - p))[:2]
    dense = curve(4001)
    idx = np.where(ink)[0][::5]
    err = np.array([np.linalg.norm(dense - loc[i], axis=1).min() for i in idx]) * 1000 if len(idx) else np.array([np.nan])
    seen = np.array([np.argmin(np.linalg.norm(dense - loc[i], axis=1)) for i in idx]) if len(idx) else np.array([0])
    cover = len(np.unique(seen // 40)) / 100.0                        # 曲线分 100 段,墨迹到过几段(漏写的部分会让它变小)
    _, p_end = paper.pose(marks["track"][0] + T_path + a.tail)
    res = {"cam": cam, "cam_name": a.cam, "motion": a.motion, "v": a.v, "omega": a.omega, "speed": a.speed, "force": a.force, "seed": a.seed,
           "T_path": T_path, "paper_moved_mm": float(np.linalg.norm(p_end - P0) * 1000),
           "ink_err_mm": {"mean": float(np.nanmean(err)), "p95": float(np.nanpercentile(err, 95)), "max": float(np.nanmax(err))},
           "coverage": cover, "contact_lost_ms": int((m & ~ink).sum()),
           "force_N": {"mean": float(Fz[m].mean()), "std": float(Fz[m].std()), "min": float(Fz[m].min()), "max": float(Fz[m].max())},
           "guard_trips": len(cl.guard_trips), "frames_fed": st["fed"], "frames_dropped": st["dropped"],
           "plan_ms_median": float(np.median(cl.plan_ms[3:])), "ext_lead_end_s": float(cl.ext_lead), "marks": marks}
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    pp = np.array([np.r_[paper.pose(tt)[1], math.atan2(paper.pose(tt)[0][1, 0], paper.pose(tt)[0][0, 0])] for tt in t[::5]])
    np.savez_compressed(out / "log.npz", t=t[::5], qpos=L["qpos"][::5], tip=tip[::5], Fz=Fz[::5], ink=ink[::5], loc=loc[::5], paper=pp, wp=wp)
    if not a.quiet:
        print(json.dumps({k: v for k, v in res.items() if k not in ("marks",)}, ensure_ascii=False, indent=1), flush=True)
    return res


# (相机, 运动, 纸速, 角速度, 在相机预设上改哪些量)
SWEEP = ([("static", "translate", v, 0.0, {}) for v in (0.01, 0.03)]
         + [(c, "translate", v, 0.0, {}) for c in ("truth", "d435", "poor") for v in (0.0, 0.01, 0.02, 0.03, 0.05)]
         + [(c, "rotate", 0.0, w, {}) for c in ("truth", "d435", "poor") for w in (0.1, 0.3)]
         + [(c, "wander", 0.02, 0.0, {}) for c in ("truth", "d435", "poor")]
         # 感知退化,一次只动一个量(其余按 d435),纸 2 cm/s 平移
         + [("d435", "translate", 0.02, 0.0, {"lat": x}) for x in (0.1, 0.2, 0.3)]
         + [("d435", "translate", 0.02, 0.0, {"noise_p": x}) for x in (0.001, 0.002, 0.004)]
         + [("d435", "translate", 0.02, 0.0, {"rate": x}) for x in (15.0, 10.0, 5.0)]
         + [("d435", "translate", 0.02, 0.0, {"drop": x}) for x in (0.2, 0.5)]
         + [("d435", "translate", 0.02, 0.0, {"bias": x}) for x in (0.002, 0.005)])


def sweep(a, out: Path) -> None:
    rows = []
    si, sn = (int(x) for x in a.shard.split("/"))
    done = out / (f"rows_{si}.jsonl" if sn > 1 else "rows.jsonl")
    have = set()
    if done.exists():
        for line in done.read_text(encoding="utf-8").splitlines():
            r = json.loads(line); rows.append(r); have.add(r["tag"])
    for ci, (cam, motion, v, w, ov) in enumerate(SWEEP):
        if ci % sn != si:
            continue
        for seed in range(a.seeds):
            tag = f"{cam}_{motion}_v{v:g}_w{w:g}" + "".join(f"_{k}{x:g}" for k, x in ov.items()) + f"_s{seed}"
            if tag in have:
                continue
            b = argparse.Namespace(**{**vars(a), "cam": cam, "motion": motion, "v": v, "omega": w, "seed": seed, "quiet": True, **ov})
            try:
                r = run(b, out / tag)
                row = {"tag": tag, "cam": cam, "motion": motion, "v": v, "omega": w, "ov": ov, "seed": seed, "err_mean": r["ink_err_mm"]["mean"],
                       "err_p95": r["ink_err_mm"]["p95"], "coverage": r["coverage"], "lost_ms": r["contact_lost_ms"],
                       "F_std": r["force_N"]["std"], "F_max": r["force_N"]["max"], "guard": r["guard_trips"]}
            except Exception as e:                                    # noqa: BLE001 —— 记下来接着扫
                row = {"tag": tag, "cam": cam, "motion": motion, "v": v, "omega": w, "ov": ov, "seed": seed, "error": str(e)[:300]}
            if a.videos and seed == 0 and "error" not in row:
                try:
                    render(out / tag)
                except Exception as e:                                # noqa: BLE001
                    print(f"[render] {tag}: {e}", flush=True)
            rows.append(row)
            with done.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(json.dumps(row, ensure_ascii=False), flush=True)


def render(out: Path, fps: int = 25) -> None:
    """左:斜上方看整体(纸在动);右:纸面坐标下的墨迹(灰 = 目标曲线,橙 = 墨迹)。"""
    from PIL import Image, ImageDraw

    from render_llm import font, write_video
    res, L = json.loads((out / "result.json").read_text(encoding="utf-8")), np.load(out / "log.npz")
    m, d, _ = load_scene(cubes={}, visual=True, customize=builder)
    r1 = mujoco.Renderer(m, 720, 800)
    cam = mujoco.MjvCamera()
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.50, 0.05, TABLE_Z + 0.08], 1.0, -60.0, -32.0
    t, ink, loc, pp, wp = L["t"], L["ink"], L["loc"], L["paper"], L["wp"]
    mid = m.body("paper").mocapid[0]
    dense = curve(400)
    S, cx, cy = 3200.0, 1040, 360                                     # 右侧画布:1 m = S 像素
    step = max(1, int(round(1.0 / fps / (t[1] - t[0]))))
    frames = []
    for i in range(0, len(t), step):
        d.qpos[:] = L["qpos"][i]
        d.mocap_pos[mid] = pp[i, :3] - np.array([0, 0, PAPER_HALF[2]])
        d.mocap_quat[mid] = [math.cos(pp[i, 3] / 2), 0, 0, math.sin(pp[i, 3] / 2)]
        mujoco.mj_forward(m, d)
        r1.update_scene(d, cam)
        th = pp[i, 3]; Rz = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        for j in np.where(ink[: i + 1])[0][::3]:                     # 墨迹跟着纸走
            if r1.scene.ngeom >= r1.scene.maxgeom:
                break
            g = r1.scene.geoms[r1.scene.ngeom]; r1.scene.ngeom += 1
            xy = pp[i, :2] + Rz @ loc[j]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.0018, 0, 0]), np.r_[xy, SURF_Z + 0.0005], np.eye(3).flatten(),
                                np.array([0.1, 0.1, 0.12, 1.0], np.float32))
        img = Image.new("RGB", (1280, 720), (24, 27, 33))
        img.paste(Image.fromarray(r1.render()), (0, 0))
        dr = ImageDraw.Draw(img)
        dr.rectangle((820, 140, 1260, 580), fill=(245, 245, 240))
        dr.line([(cx + S * x, cy - S * y) for x, y in dense], fill=(170, 170, 170), width=6)
        pts = [(cx + S * loc[j, 0], cy - S * loc[j, 1]) for j in np.where(ink[: i + 1])[0][::2]]
        for x, y in pts:
            dr.ellipse((x - 2, y - 2, x + 2, y + 2), fill=(230, 110, 20))
        dr.text((16, 12), f"t = {t[i]:5.1f} s   纸 {res['motion']} v={res['v'] * 100:g} cm/s ω={res['omega']:g} rad/s   相机 {res['cam_name']}",
                font=font(22), fill=(255, 255, 255))
        dr.text((820, 100), f"纸面坐标下的墨迹:均误差 {res['ink_err_mm']['mean']:.2f} mm,p95 {res['ink_err_mm']['p95']:.2f} mm", font=font(18), fill=(235, 235, 235))
        frames.append(np.asarray(img))
    Image.fromarray(frames[-1]).save(out / "final.png")
    write_video(out / "moving_paper.mp4", frames, fps)
    print(f"视频在 {out / 'moving_paper.mp4'}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cam", default="d435", choices=sorted(CAMS))
    ap.add_argument("--motion", default="translate", choices=("translate", "rotate", "wander"))
    ap.add_argument("--v", type=float, default=0.02, help="纸的速度(m/s;wander 时是大约的均速)")
    ap.add_argument("--dir", type=float, default=90.0, help="平移方向(度,基座系,0 = +x 向前,90 = +y 向左)")
    ap.add_argument("--omega", type=float, default=0.2, help="rotate 时的角速度(rad/s)")
    ap.add_argument("--speed", type=float, default=0.03, help="笔尖在纸面上的书写速度(m/s)")
    ap.add_argument("--accel", type=float, default=0.2)
    ap.add_argument("--force", type=float, default=4.0)
    ap.add_argument("--press", default="probe", choices=("probe", "force"), help="压纸的做法(见 run 里的注释)")
    ap.add_argument("--track-gain", type=float, default=0.5, help="probe:行笔中按力继续调压深的增益(相对落笔时的倍数)")
    ap.add_argument("--max-age", type=float, default=None, help="外部位姿多久没更新算过期(秒,默认 ExtPoseHub 的 0.15)")
    ap.add_argument("--f-safe", type=float, default=25.0, help="接触保护阈值(N)")
    ap.add_argument("--tail", type=float, default=1.0, help="写完之后再跟着纸压多久(秒)")
    for k in ("rate", "lat", "noise_p", "noise_r", "drop"):
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=None)
    ap.add_argument("--bias", type=float, default=0.0, help="纸位姿的固定位置偏差(米,沿 xy 对角线;模拟外参误差)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=2, help="--sweep 时每个条件跑几个种子")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--videos", action="store_true", help="--sweep 时每个条件的第 0 个种子渲染视频")
    ap.add_argument("--shard", default="0/1", help="--sweep 分几个进程并行跑:i/n 只跑第 i 份(各写 rows_i.jsonl)")
    ap.add_argument("--out", default="results/moving_paper/run")
    ap.add_argument("--render", default=None)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if a.render:
        render(Path(a.render)); return 0
    if a.sweep:
        sweep(a, Path(a.out)); return 0
    run(a, Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
