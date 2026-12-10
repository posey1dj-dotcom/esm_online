#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""仿真:工具尖端沿桌面上一条 S 形曲线走,同时 ①压着桌面保持法向力 ②速度一段慢一段快 ③工具从「向左躺」逐渐翻到「向右躺」。
代价规格 → MPPI → 力矩执行器 → MuJoCo FR3(和 run_validation.py 的第 3 层测试同一套闭环,配置用真机那套 tuned)。

    MUJOCO_GL=egl .venv/bin/python sim_curve_force.py [--tilt 40] [--force 6] [--slow 0.02] [--fast 0.06] [--out results/curve_force/名字]
    MUJOCO_GL=egl .venv/bin/python sim_curve_force.py --render results/curve_force/名字      # 只把已有的一次运行渲染成视频

工具:一根固连在手上的圆头杆(球头半径 8 mm,球心在指尖中心前方 5 cm),夹爪张开、杆在两指中间;TCP 取在球心。
圆头的好处是倾斜时接触点始终在球心正下方。
整段跟踪只用【一份】规格(track_spec),后面的窗口都沿用它:
    curve  位置 target,profile = path,只管桌面内的 x、y;每个路点带自己的速度上限
    press  桌面 z 方向的 force target(这根轴就成了力轴,上面不再写位置)
    roll   姿态 target = 向右躺,ramp_from_current,t_ramp = 整条路径的时长
    hold_depth  桌面 z 方向的速度 target = 0:不让参考沿力轴往下沉(原因见 run 里的注释)
跟踪之前的三步(关节空间去起点上方 → 笛卡尔收尾 → 压到目标力)和之后的抬起各是一份规格。
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import mujoco
import numpy as np

import cost_layers.robot as RB
from cost_layers.config import make_loop
from cost_layers.robot import TABLE_Z, load_scene, mj_tcp
from cost_layers.sim import quat_wxyz
from cost_layers.spec import path_timing

WINDOW = 0.5
TIP_D, TIP_R = 0.05, 0.008                                           # 球心在指尖中心前方多远(工具 z);球头半径
# TCP 取在球心(真机上相当于把末端坐标系设到工具尖端),只在这个进程里生效。TCP 留在指尖中心、球心用 point 去管的话,倾斜时
# 「接触时 TCP 离桌面多高」跟着倾角变(5 cm × cosθ),而接触模型认为表面在 TCP 坐标里是不动的:翻到一半压力失控(峰值 52 N)后脱离、再也没压回去。
Z_FINGER = float(RB.TCP_OFFSET[2])
RB.TCP_OFFSET = RB.TCP_OFFSET + np.array([0.0, 0.0, TIP_D])
POINT = [0.0, 0.0, 0.0]
ORIGIN = np.array([0.50, 0.0, TABLE_Z])                              # surface:table 的原点(基座系),坐标轴和基座平行
SURF = "surface:table"


def tool_builder(spec):
    """在手上固连一根圆头杆(不参与夹持,夹爪保持张开)。"""
    G = mujoco.mjtGeom
    hand = next(b for b in spec.bodies if b.name.startswith("hand_") and b.parent.name == spec.site("attachment_site").parent.name)
    z_tcp = Z_FINGER
    hand.add_geom(name="rod", type=G.mjGEOM_CAPSULE, size=[0.005, 0, 0], fromto=[0, 0, 0.05, 0, 0, z_tcp + TIP_D], mass=0.02, rgba=[0.25, 0.27, 0.30, 1.0],
                  contype=0, conaffinity=0)
    hand.add_geom(name="tip", type=G.mjGEOM_SPHERE, size=[TIP_R, 0, 0], pos=[0, 0, z_tcp + TIP_D], mass=0.005, rgba=[0.95, 0.35, 0.10, 1.0])


def curve(n: int = 81, half_len: float = 0.10, amp: float = 0.06):
    """桌面坐标下的 S 形曲线:沿 x 走 2·half_len,y 是一个完整的正弦。"""
    x = np.linspace(-half_len, half_len, n)
    return np.stack([x, amp * np.sin(np.pi * (x + half_len) / half_len)], 1)


def lean_R(deg: float, y_sign: float) -> np.ndarray:
    """工具姿态(基座系):尖端朝下,杆身向左(基座 +y)倒 deg 度(负 = 向右)。工具 y(两指连线)沿基座 ±x,倾斜绕它转,张开的手指不会碰桌面。"""
    a = math.radians(deg)
    z = np.array([0.0, -math.sin(a), -math.cos(a)])
    y = np.array([y_sign, 0.0, 0.0])
    return np.stack([np.cross(y, z), y, z], 1)


def lean_of(R: np.ndarray) -> np.ndarray:
    """从姿态读出向左倒了多少度。R (..., 3, 3)。"""
    return np.degrees(np.arctan2(-R[..., 1, 2], -R[..., 2, 2]))


def rot_log(R):
    c = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    return a / (2.0 * math.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def ik(m, site, lim, p_t, R_t, q0, iters=300):
    """阻尼最小二乘逆解,从 q0 出发(用来沿路径做连续性检查,所以只走离 q0 最近的那一支)。返回 q 或 None。"""
    d = mujoco.MjData(m)
    q = np.array(q0, dtype=float)
    for _ in range(iters):
        d.qpos[:7] = q
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        p, R, J = mj_tcp(m, d, site)
        e = np.concatenate([p_t - p, rot_log(R_t @ R.T)])
        if np.linalg.norm(e[:3]) < 3e-4 and np.linalg.norm(e[3:]) < 1.5e-3:
            return q
        J = J[:, :7]
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
        q = np.clip(q + np.clip(dq, -0.12, 0.12), lim.q_min + 0.02, lim.q_max - 0.02)
    return None


def check_branch(m, site, lim, wp, tilt, y_sign, q_seed):
    """沿整条路径(位置 + 逐点的倾角)连续解逆解:返回 (起点关节角, 全程离限位最近多少 rad),走不通返回 (None, -1)。"""
    q, q_first, margin = q_seed, None, 9.0
    for k, w in enumerate(wp):
        R = lean_R(tilt * (1.0 - 2.0 * k / (len(wp) - 1)), y_sign)
        c = ORIGIN + np.array([w[0], w[1], TIP_R])
        q = ik(m, site, lim, c - R @ np.array(POINT), R, q)
        if q is None:
            return None, -1.0
        q_first = q.copy() if q_first is None else q_first
        margin = min(margin, float(np.minimum(q - lim.q_min, lim.q_max - q).min()))
    return q_first, margin


def run(args, out: Path) -> dict:
    cl = make_loop("tuned", scene={"cubes": {}, "customize": tool_builder}, strict_terms=True)
    cl.extra_frames[SURF] = (np.eye(3), ORIGIN.copy())
    wp = curve()
    n = len(wp)
    seg = np.minimum(np.arange(n) * 4 // n, 3)                           # 四段:慢 / 快 / 慢 / 快
    speed = np.where(seg % 2 == 0, args.slow, args.fast)
    T_path = path_timing(wp, speed, args.accel)[2]

    # —— 事先沿整条路径查关节构型连不连得上(MPPI 只看 0.5 s,自己绕不出限位死角),两种夹爪朝向里挑离限位远的
    q_now = cl.d.qpos[:7].copy()
    best = None
    for y_sign in (1.0, -1.0):
        for dq7 in (0.0, -math.pi / 2, math.pi / 2):
            seed = q_now.copy(); seed[6] = np.clip(seed[6] + dq7, cl.lim.q_min[6] + 0.1, cl.lim.q_max[6] - 0.1)
            q0, margin = check_branch(cl.m, cl.kin.site, cl.lim, wp, args.tilt, y_sign, seed)
            if q0 is not None and (best is None or margin > best[2]):
                best = (y_sign, q0, margin)
    if best is None:
        raise RuntimeError("整条路径的关节构型连不上:把 --tilt 调小或者挪曲线的位置")
    y_sign, q_start, margin = best
    print(f"[plan] 路径 {T_path:.1f} s;夹爪朝向 y_sign={y_sign:+.0f},全程离关节限位最近 {math.degrees(margin):.0f}°", flush=True)
    R_left, R_right = lean_R(args.tilt, y_sign), lean_R(-args.tilt, y_sign)
    d = mujoco.MjData(cl.m); d.qpos[:7] = q_start; mujoco.mj_kinematics(cl.m, d); mujoco.mj_comPos(cl.m, d)
    hover = 0.03                                                          # 起点上方:球心比接触时高这么多
    p_s, R_s, _ = mj_tcp(cl.m, d, cl.kin.site)
    q_pre = ik(cl.m, cl.kin.site, cl.lim, p_s + np.array([0, 0, hover]), R_s, q_start)

    ori = lambda R, **kw: {"id": "ori", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target",
                           "target": quat_wxyz(R).tolist(), "sigma": 0.03, "weight": 4, **kw}
    xy = lambda p: {"id": "xy", "level": "tcp_motion", "attr": "pos", "frame": SURF, "axes": ["x", "y"], "mode": "target",
                    "target": [float(p[0]), float(p[1])], "sigma": 0.003, "weight": 4}
    slow = {"id": "slow", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": 0.25, "sigma": 0.01, "penalty": "hard"}
    press = {"id": "press", "level": "tcp_force", "attr": "force", "frame": SURF, "axes": ["z"], "mode": "target", "target": float(args.force), "sigma": 2.0, "weight": 3}

    # 力轴上「参考压进表面多深」和「前馈力多大」对代价是等价的(压力 = k·深度 + 前馈),没有这一项时参考以约 5 mm/s 一直往下沉
    # (12 s 沉了 9 cm),前馈反过来往上拉到限幅,压力失控一次(峰值 93 N),快段尖端走走停停。位置 target 不能写在力轴上,速度可以:
    # 让参考在法向上别动。只放在已经压上之后的跟踪规格里 —— 它同样会拦住「往下找表面」,下压那一步带着它就压不下去;
    # 跟踪途中万一脱离,也得换一份不带它的规格才能重新压上(这次运行里没有发生)。偏好级 / σ 5 mm/s 时拦不住下沉,要用任务级。
    hold_depth = {"id": "hold_depth", "level": "tcp_motion", "attr": "lin_vel", "frame": SURF, "axes": ["z"], "mode": "target", "target": 0.0, "sigma": args.hold_sigma,
                  "weight": args.hold_weight, "priority": args.hold_priority}
    go_spec = {"intent": "关节空间去曲线起点上方,摆成向左躺", "gripper": "open", "terms": [
        {"id": "qgo", "level": "joint", "attr": "q", "joints": [1, 2, 3, 4, 5, 6, 7], "mode": "target", "target": q_pre.tolist(), "sigma": 0.03, "weight": 4,
         "profile": "ramp_from_current", "t_ramp": 3.0}, slow]}
    settle_spec = {"intent": "球心对准曲线起点上方 3 cm,姿态向左躺", "terms": [
        {"id": "above", "level": "tcp_motion", "attr": "pos", "frame": SURF, "axes": ["x", "y", "z"], "mode": "target",
         "target": [float(wp[0, 0]), float(wp[0, 1]), TIP_R + hover], "sigma": 0.003, "weight": 4}, ori(R_left), slow]}
    press_spec = {"intent": f"在起点压到 {args.force:g} N,姿态向左躺", "terms": [{**press, "profile": "ramp_from_current", "t_ramp": 0.2}, xy(wp[0]), ori(R_left)]}
    track_spec = {"window_ms": 500, "intent": "尖端沿曲线走(慢/快/慢/快),全程压着桌面,同时从向左躺翻到向右躺", "terms": [
        {"id": "curve", "level": "tcp_motion", "attr": "pos", "frame": SURF, "axes": ["x", "y"], "mode": "target", "profile": "path",
         "waypoints": np.round(wp, 5).tolist(), "speed": speed.tolist(), "accel": args.accel, "sigma": 0.003, "weight": 5},
        press,
        ori(R_right, id="roll", profile="ramp_from_current", t_ramp=round(T_path, 2))] + ([] if args.no_hold_depth else [hold_depth])}
    lift_spec = {"intent": "抬起 6 cm", "terms": [
        {"id": "up", "level": "tcp_motion", "attr": "pos", "frame": SURF, "axes": ["x", "y", "z"], "mode": "target",
         "target": [float(wp[-1, 0]), float(wp[-1, 1]), TIP_R + 0.06], "sigma": 0.003, "weight": 4, "profile": "ramp_from_current", "t_ramp": 1.0}, ori(R_right), slow]}

    phases = [("go", go_spec, 9), ("settle", settle_spec, 3), ("press", press_spec, 6), ("track", track_spec, int(math.ceil((T_path + 1.0) / WINDOW))), ("lift", lift_spec, 4)]
    marks = {}
    for name, spec, n_win in phases:
        t0 = cl.t
        cl.run([spec] + [None] * (n_win - 1))
        w = cl.windows[-n_win]
        marks[name] = [t0, cl.t]
        print(f"[{name}] {t0:.1f}–{cl.t:.1f} s  采用={w['accepted']}  被拒的项={w['rejected_terms']}  警告={w['warnings']}  保护触发={sum(len(x.get('guard', [])) for x in cl.windows[-n_win:])}", flush=True)
        if not w["accepted"]:
            raise RuntimeError(f"{name} 的规格没被采用:{w}")

    log = cl.arrays()
    tip = log["p"] + log["R"] @ np.array(POINT)
    Fz = -log["F"][:, 2]
    lean = lean_of(log["R"])
    t = log["t"]
    m = (t >= marks["track"][0]) & (t <= marks["track"][0] + T_path)
    dense = curve(2001)
    err = np.array([np.linalg.norm(dense - (c[:2] - ORIGIN[:2]), axis=1).min() for c in tip[m][::10]]) * 1000
    v_tip = np.linalg.norm(np.gradient(tip[:, :2], t, axis=0), axis=1)
    v_s = np.convolve(v_tip, np.ones(100) / 100, mode="same")
    prog = np.array([np.argmin(np.linalg.norm(dense - (c[:2] - ORIGIN[:2]), axis=1)) for c in tip]) / 2000.0     # 沿曲线走到了哪(0–1)
    seg_v = [float(v_s[m & (prog > a + 0.06) & (prog < a + 0.19)].mean()) for a in (0.0, 0.25, 0.5, 0.75)]
    pm = np.array(cl.plan_ms[3:])
    res = {"args": vars(args), "T_path": T_path, "marks": marks, "y_sign": y_sign, "limit_margin_deg": math.degrees(margin),
           "path_err_mm": {"mean": float(err.mean()), "p95": float(np.percentile(err, 95)), "max": float(err.max())},
           "force_N": {"target": args.force, "mean": float(Fz[m].mean()), "std": float(Fz[m].std()), "min": float(Fz[m].min()), "max": float(Fz[m].max())},
           "contact_lost_ms": int((~log["contact"][m].astype(bool)).sum()),
           "seg_speed_mm_s": [round(v * 1000, 1) for v in seg_v], "seg_speed_cmd_mm_s": [args.slow * 1000, args.fast * 1000] * 2,
           "lean_deg": {"start": float(lean[m][0]), "mid": float(lean[m][m.sum() // 2]), "end": float(lean[m][-1])},
           "end_xy_err_mm": float(np.linalg.norm(tip[m][-1, :2] - ORIGIN[:2] - wp[-1]) * 1000),
           "guard_trips": len(cl.guard_trips), "plan_ms_median": float(np.median(pm)), "plan_ms_p95": float(np.percentile(pm, 95)),
           "q_margin_run_deg": float(np.degrees(np.minimum(log["q"] - cl.lim.q_min, cl.lim.q_max - log["q"]).min()))}
    out.mkdir(parents=True, exist_ok=True)
    (out / "track_spec.json").write_text(json.dumps(track_spec, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(out / "log.npz", t=t[::5], qpos=log["qpos"][::5], tip=tip[::5], Fz=Fz[::5], lean=lean[::5], v=v_s[::5], contact=log["contact"][::5], wp=wp,
                        f_axis=log["f_axis"][::5], z_ref=log["p_ref"][::5, 2], z=log["p"][::5, 2], dq=log["dq"][::5])
    print(json.dumps({k: v for k, v in res.items() if k not in ("args", "marks")}, ensure_ascii=False, indent=1), flush=True)
    return res


def render(out: Path, fps: int = 25, speed: float = 1.0) -> None:
    """左:斜上方看整体;右上:迎着机械臂正面的近景(看左右倾斜);右下:压力 / 尖端速度 / 倾角三条曲线。绿点 = 目标曲线,橙点 = 尖端压着桌面走过的地方。"""
    from PIL import Image, ImageDraw

    from render_llm import font, write_video
    res, L = json.loads((out / "result.json").read_text(encoding="utf-8")), np.load(out / "log.npz")
    m, d, _ = load_scene(cubes={}, visual=True, customize=tool_builder)
    r1, r2 = mujoco.Renderer(m, 720, 800), mujoco.Renderer(m, 360, 480)
    cam1, cam2 = mujoco.MjvCamera(), mujoco.MjvCamera()
    cam1.lookat[:], cam1.distance, cam1.azimuth, cam1.elevation = [0.47, 0.0, TABLE_Z + 0.10], 1.05, -55.0, -28.0
    cam2.lookat[:], cam2.distance, cam2.azimuth, cam2.elevation = [0.50, 0.0, TABLE_Z + 0.07], 0.55, 180.0, -12.0
    t, tip, Fz, lean, v = L["t"], L["tip"], L["Fz"], L["lean"], L["v"]
    dense = curve(161)
    green = np.c_[dense + ORIGIN[:2], np.full(len(dense), TABLE_Z + 0.0006)]
    ink = (Fz > 1.0) & (tip[:, 2] < TABLE_Z + TIP_R + 0.003)
    a, b = res["marks"]["track"][0], res["marks"]["track"][0] + res["T_path"]
    args = res["args"]

    def dots(scene, pts, rgba, size):
        for p in pts:
            if scene.ngeom >= scene.maxgeom:
                break
            g = scene.geoms[scene.ngeom]; scene.ngeom += 1
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]), p, np.eye(3).flatten(), np.array(rgba, np.float32))

    def plot(dr, box, y, lo, hi, i, title, color, ref=None):
        x0, y0, x1, y1 = box
        dr.rectangle(box, outline=(90, 95, 105))
        X = lambda tt: x0 + (tt - t[0]) / (t[-1] - t[0]) * (x1 - x0)
        Y = lambda yy: y1 - (np.clip(yy, lo, hi) - lo) / (hi - lo) * (y1 - y0)
        dr.rectangle((X(a), y0 + 1, X(b), y1 - 1), fill=(38, 44, 54))
        if ref is not None:
            dr.line([(X(tt), Y(rr)) for tt, rr in ref], fill=(120, 125, 135), width=1)
        dr.line([(X(t[k]), Y(y[k])) for k in range(0, i + 1, 4)] or [(x0, y1)] * 2, fill=color, width=2)
        dr.text((x0 + 6, y0 + 3), f"{title}  {y[i]:.1f}", font=font(15), fill=(235, 235, 235))

    step = max(1, int(round(speed / fps / (t[1] - t[0]))))
    phase_name = {"go": "去起点上方(关节空间)", "settle": "对准起点", "press": "下压到目标力", "track": "沿曲线跟踪", "lift": "抬起"}
    frames = []
    for i in range(0, len(t), step):
        d.qpos[:] = L["qpos"][i]
        mujoco.mj_forward(m, d)
        trail = np.c_[tip[: i + 1][ink[: i + 1]][:, :2], np.full(int(ink[: i + 1].sum()), TABLE_Z + 0.0012)]
        for r, cam in ((r1, cam1), (r2, cam2)):
            r.update_scene(d, cam)
            dots(r.scene, green, [0.15, 0.8, 0.3, 1.0], 0.0016)
            dots(r.scene, trail[::max(1, len(trail) // 1500 + 1)], [1.0, 0.5, 0.05, 1.0], 0.0022)
        img = Image.new("RGB", (1280, 720), (24, 27, 33))
        img.paste(Image.fromarray(r1.render()), (0, 0)); img.paste(Image.fromarray(r2.render()), (800, 0))
        dr = ImageDraw.Draw(img)
        ph = next((phase_name[k] for k, (s, e) in res["marks"].items() if s <= t[i] <= e), "")
        dr.text((16, 12), f"t = {t[i]:5.1f} s   {ph}", font=font(24), fill=(255, 255, 255))
        dr.text((16, 46), "一份规格:path 位置(球心) + 桌面法向 force target + 姿态 ramp;绿 = 目标曲线,橙 = 实际接触轨迹", font=font(16), fill=(225, 225, 225))
        dr.text((812, 8), "正面近景(迎着机械臂看)", font=font(16), fill=(255, 255, 255))
        plot(dr, (812, 372, 1268, 478), Fz, 0, 12, i, "压力 N", (255, 150, 60), ref=[(t[0], args["force"]), (t[-1], args["force"])])
        plot(dr, (812, 488, 1268, 594), v * 1000, 0, 80, i, "尖端速度 mm/s", (90, 190, 255))
        plot(dr, (812, 604, 1268, 710), lean, -60, 60, i, "向左倾角 °", (140, 230, 140), ref=[(t[0], 0.0), (t[-1], 0.0)])
        frames.append(np.asarray(img))
    Image.fromarray(frames[-1]).save(out / "final.png")
    write_video(out / "curve_force.mp4", frames, fps)
    print(f"视频在 {out / 'curve_force.mp4'}({len(frames)} 帧,{len(frames) / fps:.0f} s)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tilt", type=float, default=40.0, help="起点向左倒多少度,终点向右倒同样多")
    ap.add_argument("--force", type=float, default=6.0, help="法向压力目标(N)")
    ap.add_argument("--slow", type=float, default=0.02, help="慢段速度(m/s)")
    ap.add_argument("--fast", type=float, default=0.06, help="快段速度(m/s)")
    ap.add_argument("--accel", type=float, default=0.2)
    ap.add_argument("--hold-sigma", type=float, default=0.003)
    ap.add_argument("--hold-weight", type=float, default=2.0)
    ap.add_argument("--hold-priority", default="task")
    ap.add_argument("--no-hold-depth", action="store_true", help="(对照用)去掉 hold_depth 项")
    ap.add_argument("--out", default="results/curve_force/run")
    ap.add_argument("--render", default=None, help="只把已有的一次运行(结果目录)渲染成视频")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()
    if args.render:
        render(Path(args.render))
        return 0
    out = Path(args.out)
    run(argparse.Namespace(**{k: v for k, v in vars(args).items() if k not in ("render", "no_video", "out")}), out)
    if not args.no_video:
        render(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
