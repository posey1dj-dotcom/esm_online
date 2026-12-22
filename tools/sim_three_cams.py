"""Images for the three-camera monitor from recorded writing episodes (data/sim_normals): replays the robot, renders ZED Mini and ZED 2i at
the recommended places (1080p, depth and colour noise, small calibration errors), draws tags and ink with an ink fault injected, and runs
three_cams.Session on them.  At the first request the arm is taken to lift the pen by 2 cm and hold, so the second look is tested too.

    MUJOCO_GL=egl python tools/sim_three_cams.py ink_L0_十_s1 --fault dry:1.5 [--out dir] [--save-every 20]

Fault: none | dry:<s of writing> | skip:<probability per 0.4 s>.  The robot does not rewrite here (see fake_monitor.py for the closed loop).
Needs the executor's packages (torch, mujoco) and a GL library; about 1-2 s per frame on a CPU renderer."""
import argparse, json, math, os, sys, time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import cv2
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; EX = ROOT / "executor" / "franka_cost_layers"
os.environ.setdefault("BRAINARY_RCS_ASSETS", str(ROOT / "executor" / "rcs_assets"))
sys.path[:0] = [str(ROOT), str(EX)]
import sim_write as SW  # noqa: E402
from cost_layers.config import make_loop  # noqa: E402
from esm_online import percep as PC  # noqa: E402
from esm_online.three_cams import Session  # noqa: E402

CAMS = {"zed2i": {"f": 1066.0, "B": 0.12, "pos": (0.52, 0.52, 0.257), "range": (0.3, 20.0)}, "zedmini": {"f": 1530.0, "B": 0.063, "pos": (0.91, -0.06, 0.327), "range": (0.1, 15.0)}}
W, H = 1920, 1080
TAG_MM, TAG_IN, INK_W, PX = 16.0, 6.0, 1.0, 0.1
PAPER_R0 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def look(pos, target):
    f = np.asarray(target, float) - pos; f /= np.linalg.norm(f); x = np.cross(f, [0, 0, 1.0]); x /= np.linalg.norm(x)
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.stack([x, np.cross(-f, x), -f], 1).flatten()); return list(q)


def quat_R(q):
    R = np.zeros(9); mujoco.mju_quat2Mat(R, np.asarray(q, float)); return R.reshape(3, 3)


def tags_mm():
    hx, hy = SW.PAPER_HALF[1] * 1000, SW.PAPER_HALF[0] * 1000; e, s = TAG_IN, TAG_MM; out = {}
    for i, (cx, cy) in {0: (-hx + e + s / 2, hy - e - s / 2), 1: (hx - e - s / 2, hy - e - s / 2), 2: (hx - e - s / 2, -hy + e + s / 2), 3: (-hx + e + s / 2, -hy + e + s / 2)}.items():
        out[i] = [[cx - s / 2, cy + s / 2], [cx + s / 2, cy + s / 2], [cx + s / 2, cy - s / 2], [cx - s / 2, cy - s / 2]]
    return out


class Scene:
    def __init__(self):
        base = SW.pen_builder(3000.0, 0.0); pc = SW.PAPER[1]

        def custom(spec):
            base(spec); spec.visual.global_.offwidth, spec.visual.global_.offheight = W, H; spec.visual.quality.offsamples = 0; spec.visual.quality.shadowsize = 2048
            for n, c in CAMS.items():
                spec.worldbody.add_camera(name=n, pos=list(c["pos"]), quat=look(np.array(c["pos"]), pc), fovy=math.degrees(2 * math.atan(H / 2 / c["f"])))
            spec.worldbody.add_light(name="top", pos=[0.45, -0.25, 1.4], dir=[0.05, 0.15, -1.0], diffuse=[0.55] * 3, specular=[0.1] * 3, castshadow=True)
        cl = make_loop("tuned", frames={"surface:paper": SW.PAPER}, strict_terms=True, scene={"cubes": {}, "customize": custom}, seed=0)
        self.cl, self.m, self.d = cl, cl.m, cl.d; self.r = mujoco.Renderer(self.m, height=H, width=W)
        self.id = {n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_CAMERA, n) for n in CAMS}; self.tags = tags_mm()
        dct = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11); self.hx, self.hy = SW.PAPER_HALF[1] * 1000, SW.PAPER_HALF[0] * 1000
        cw, ch = int(2 * self.hx / PX), int(2 * self.hy / PX); self.canvas, self.cmask = np.full((ch, cw), 255, np.uint8), np.zeros((ch, cw), np.uint8)
        for i, c in self.tags.items():
            n = int(TAG_MM / PX); u, v = self.px(c[0]); self.canvas[v:v + n, u:u + n] = cv2.aruco.generateImageMarker(dct, i, n, borderBits=1); self.cmask[v:v + n, u:u + n] = 255
        self.rays = {n: np.stack(list(np.meshgrid((np.arange(W) + 0.5 - W / 2) / c["f"], (np.arange(H) + 0.5 - H / 2) / c["f"])) + [np.ones((H, W))], -1).astype(np.float32) for n, c in CAMS.items()}

    def px(self, p):
        return int(round((p[0] + self.hx) / PX)), int(round((self.hy - p[1]) / PX))

    @staticmethod
    def K(n):
        return np.array([[CAMS[n]["f"], 0, W / 2], [0, CAMS[n]["f"], H / 2], [0, 0, 1.0]])

    def pose(self, n):
        return self.d.cam_xmat[self.id[n]].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0]), self.d.cam_xpos[self.id[n]].copy()

    def set(self, qpos):
        self.d.qpos[:] = qpos; mujoco.mj_forward(self.m, self.d)

    def image(self, n, ink_mm, rng):
        r = self.r; r.update_scene(self.d, camera=self.id[n]); rgb = r.render().astype(np.float32)
        r.enable_depth_rendering(); r.update_scene(self.d, camera=self.id[n]); dep = r.render().copy(); r.disable_depth_rendering()
        cv, cm = self.canvas.copy(), self.cmask.copy(); th = int(INK_W / PX)
        if len(ink_mm) > 1:
            p = [self.px(x) for x in ink_mm]
            for a, b, g in zip(p[:-1], p[1:], np.linalg.norm(np.diff(ink_mm, axis=0), axis=1)):
                if g < 1.5:
                    cv2.line(cv, a, b, 25, th, cv2.LINE_AA); cv2.line(cm, a, b, 255, th, cv2.LINE_AA)
        Rc, pc = self.pose(n); Rcp, t = Rc.T @ SW.PAPER[0], Rc.T @ (SW.PAPER[1] - pc)
        A = np.array([[PX / 1000, 0, -self.hx / 1000], [0, -PX / 1000, self.hy / 1000], [0, 0, 1.0]]); Hm = self.K(n) @ np.c_[Rcp[:, 0], Rcp[:, 1], t] @ A
        w = cv2.warpPerspective(cv2.GaussianBlur(cv, (0, 0), 1.5), Hm, (W, H), borderValue=255); a = cv2.warpPerspective(cm, Hm, (W, H), borderValue=0) / 255.0
        zp = float(Rcp[:, 2] @ t) / (self.rays[n] @ Rcp[:, 2]); a = (a * (np.abs(dep - zp) < 0.0015))[..., None]
        rgb = rgb * (1 - a) + rgb * (w[..., None] / 255.0) * a
        rgb = np.clip(rgb + rng.normal(0, 2.0, rgb.shape), 0, 255).astype(np.uint8)
        c = CAMS[n]; dn = (dep + rng.normal(0, 1, dep.shape) * dep ** 2 * 0.15 / (c["f"] * c["B"])).astype(np.float32); dn[(dep < c["range"][0]) | (dep > c["range"][1])] = 0
        return rgb, dn


def askew(qpos, R_ee, p_ee, deg, pivot=0.0045):
    """The pen turned by deg about the line between the fingers (+ = nib higher), as when it was grasped askew."""
    q = np.array(qpos, float); y = R_ee[:, 1]; c = p_ee + R_ee[:, 2] * pivot; Rt = SW.axis_angle(y, math.radians(deg)); R0 = quat_R(q[12:16])
    q[9:12] = c + Rt @ (q[9:12] - c); w = np.zeros(4); mujoco.mju_mat2Quat(w, (Rt @ R0).flatten()); q[12:16] = w
    return q


def config(sc, log_dir):
    return {"log_dir": log_dir, "cameras": {"zedmini": {"mount": "base", "roles": ["paper", "ink"]}, "zed2i": {"mount": "base", "roles": ["pen"]}, "d435": {"mount": "ee", "roles": []}},
            "paper": {"surface_z": float(SW.PAPER[1][2]), "half_x_mm": sc.hx, "half_y_mm": sc.hy, "tags_mm": sc.tags},
            "pen": {"radius_m": SW.PEN["radius"], "nib_x_m": SW.PEN["nib_x"], "back_m": SW.PEN["back"], "front_m": SW.PEN["front"]},
            "contact": {"sign": -1.0, "enter_N": 0.6, "exit_N": 0.35}, "monitor": {}}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("episode"); ap.add_argument("--fault", default="none"); ap.add_argument("--out", default="/tmp/sim3"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tilt", type=float, default=0.0, help="pen grasped askew by this many degrees about the finger line (+ = nib higher)"); ap.add_argument("--stop-only", action="store_true")
    ap.add_argument("--nominal", type=float, default=0.0, help="planned slant of the pen inside the fingers in degrees (45 = nib slanted towards the fingertips); --tilt then counts from there")
    ap.add_argument("--max-tilt", type=float, default=5.0); ap.add_argument("--gate-only", action="store_true", help="end after the pen check, before the first stroke")
    ap.add_argument("--depth-bias", type=float, default=0.0, help="depth scale error, e.g. 0.01 = 1 %% too far"); ap.add_argument("--depth-wave", type=float, default=0.0, help="slowly varying depth error, fraction (1 sigma)")
    ap.add_argument("--save-every", type=int, default=0); ap.add_argument("--stride", type=int, default=1); ap.add_argument("--strokes", default="{}")
    a = ap.parse_args(); rng = np.random.default_rng(a.seed); Path(a.out).mkdir(parents=True, exist_ok=True)
    tr = json.load(open(ROOT / "data/sim_normals/write" / a.episode / "trace.json", encoding="utf-8")); meta = tr["meta"]
    ink = np.array(meta["ink_truth"], float); ink = ink[ink[:, 3] > 0.5]; t0 = ink[0, 0]; kind, _, val = a.fault.partition(":")
    keep = np.ones(len(ink), bool)
    if kind == "dry":
        keep = ink[:, 0] < t0 + float(val)
    elif kind == "skip":
        b = np.floor((ink[:, 0] - t0) / 0.4).astype(int); keep = ~(rng.random(b.max() + 1) < float(val))[b]
    t_miss = float(ink[~keep][0, 0]) if (~keep).any() else None; ink = ink[keep]
    sc = Scene(); sc.set(tr["rows"][0]["qpos"])
    T = {n: PC.perturb(*sc.pose(n), 0.1, 1.0, np.random.default_rng(100 + i)) for i, n in enumerate(CAMS)}
    cfg = config(sc, a.out); cfg["strokes"] = {"stop_only": a.stop_only, **json.loads(a.strokes)}; cfg["pen"]["max_tilt_deg"] = a.max_tilt
    cfg["pen"]["nib_dir_in_ee"] = [math.cos(math.radians(a.nominal)), 0.0, math.sin(math.radians(a.nominal))]; turn = a.tilt - a.nominal
    tag = (f"_nom{a.nominal:g}" if a.nominal else "") + (f"_tilt{a.tilt:g}" if a.tilt else "") + (f"_b{a.depth_bias:g}w{a.depth_wave:g}" if a.depth_bias or a.depth_wave else "")
    s = Session(cfg, {n: sc.K(n) for n in CAMS}, T, {"name": f"{a.episode}_{kind}{val}{tag}", "path_mm": meta["target_mm"], "surface_z": float(SW.PAPER[1][2])})
    if a.tilt:
        s.name_tilt = a.tilt
    tilt_seen = []; specs = sorted(tr["specs"], key=lambda x: x["t"]); si = 0; ms = []; pen_err = []; pen_n = 0; pap = []; req = []; first = None

    wave = {n: cv2.resize(rng.normal(0, 1, (H // 60, W // 60)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) for n in CAMS}

    def feed(t, row_tcp, F, qpos, ph, width=0.016, t_ink=None):          # t_ink: ink written until then (it stops while the pen is lifted)
        nonlocal pen_n
        qpos = askew(qpos, quat_R(row_tcp[3:7]), np.array(row_tcp[:3]), turn) if turn else qpos
        sc.set(qpos); vis = ink[ink[:, 0] <= (t if t_ink is None else t_ink), 1:3] if len(ink) else np.zeros((0, 2))
        im = {n: sc.image(n, vis, rng) for n in CAMS}
        if a.depth_bias or a.depth_wave:                                  # real stereo depth: wrong by a common factor and by slow waves, not only noisy
            im = {n: (rgb, (dep * (1 + a.depth_bias + a.depth_wave * wave[n])).astype(np.float32)) for n, (rgb, dep) in im.items()}
        R, p = quat_R(row_tcp[3:7]), np.array(row_tcp[:3])
        o = s.step(t, im, R, p, np.array(F) + rng.normal(0, 0.1, 3), width); st = o["status"]; ms.append(st["ms_total"])
        if ph in ("lift", "tilt") and st.get("pen_tilt_deg") is not None:
            tilt_seen.append(st["pen_tilt_deg"])
        if ph in ("lift", "tilt", "write", "retreat"):
            pen_n += 1; b = mujoco.mj_name2id(sc.m, mujoco.mjtObj.mjOBJ_BODY, "pen"); ot, at = R.T @ (sc.d.xpos[b] - p), R.T @ sc.d.xmat[b].reshape(3, 3)[:, 0]
            if s.last_pen is not None:
                pen_err.append((np.linalg.norm(s.last_pen[0] - ot) * 1000, math.degrees(math.asin(min(1.0, float(np.linalg.norm(np.cross(s.last_pen[1][:, 0], at))))))))
        if s.P.last_paper is not None:
            pap.append(math.hypot(s.P.last_paper[0] - SW.PAPER[1][0], s.P.last_paper[1] - SW.PAPER[1][1]) * 1000)
        if a.save_every and s.k % a.save_every == 0:
            for n, (rgb, _) in im.items():
                cv2.imwrite(f"{a.out}/{s.name}_{s.k:03d}_{n}.jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        return o
    t_wall = time.time()
    for k, row in enumerate(tr["rows"]):
        t, ph = row["t"], row["phase"]
        while si < len(specs) and specs[si]["t"] <= t + 1e-6:
            s.on_spec(json.loads(json.dumps(specs[si])), specs[si]["t"]); si += 1
        if ph not in ("lift", "tilt", "write", "retreat"):
            continue
        if ph == "write" and s.phase == "tilt":                           # the executor asks before the first stroke: is the pen held as planned?
            s.on_exec({"state": "gate"}, t); prev = tr["rows"][k - 1]
            for j in range(1, 40):
                o = feed(t + 0.001 * j, prev["arms"]["arm"]["tcp"], [0, 0, 0], prev["qpos"], "tilt")
                if o["action"]:
                    req.append(o["action"]); break
            s.exec_state = ""
            if a.gate_only or not o["action"] or o["action"]["action"] != "go":
                break
        s.on_phase(ph)
        if ph == "write" and s.exec_state == "":
            s.on_exec({"state": "writing"}, t)
        arm = row["arms"]["arm"]; o = feed(t, arm["tcp"], arm["F"], row["qpos"], ph)
        if o["action"] and o["action"]["action"] == "stop":
            first = o["action"]; req.append(first); break
        if o["action"]:
            first = o["action"]; req.append(first); q = np.array(row["qpos"], float); tcp = np.array(arm["tcp"], float)
            R, p = quat_R(tcp[3:7]), tcp[:3] + [0, 0, 0.02]; q7 = SW.ik_dls(sc.m, sc.cl.kin.site, sc.cl.lim, p, R, q[:7])
            q[:7] = q7; q[11] += 0.02; q[-3:] = 0.0; tcp[2] += 0.02          # arm and pen 2 cm up, nib spring released
            s.on_exec({"state": "held", "id": first["id"]}, t)
            for j in range(1, 35):
                o = feed(t + 0.1 * j, tcp, [0, 0, 0], q, ph, t_ink=t)
                if o["action"]:
                    req.append(o["action"]); break
            break
    s.close(); pe = np.array(pen_err) if pen_err else np.zeros((0, 2))
    rep = {"episode": a.episode, "fault": a.fault + tag, "frames": s.k, "t_first_missing": t_miss, "pen_tilt_true": a.tilt, "pen_tilt_deg": None if not tilt_seen else [round(float(np.median(tilt_seen)), 2), round(float(np.min(tilt_seen)), 2), round(float(np.max(tilt_seen)), 2)], "requests": [{k: v for k, v in r.items() if k != "text"} for r in req], "strokes": s.mon.stroke_state(),
           "pause_delay_s": None if first is None or t_miss is None else round(first["t"] - t_miss, 2), "pen_found": round(len(pe) / max(1, pen_n), 3), "pen_pos_mm": None if not len(pe) else round(float(np.median(pe[:, 0])), 2),
           "pen_axis_deg": None if not len(pe) else round(float(np.median(pe[:, 1])), 3), "paper_mm": round(float(np.median(pap)), 2) if pap else None, "ms_median": round(float(np.median(ms)), 1), "ms_p95": round(float(np.percentile(ms, 95)), 1), "wall_s": round(time.time() - t_wall)}
    Path(a.out, s.name + ".report.json").write_text(json.dumps(rep, indent=1, default=float), encoding="utf-8"); print(json.dumps(rep, default=float), flush=True)


if __name__ == "__main__":
    main()
