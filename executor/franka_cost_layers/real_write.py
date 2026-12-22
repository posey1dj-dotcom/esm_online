#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""真机写字(或接假桥接空跑):和 sim_write.py 同一套流程 —— 手写规格(oracle):张爪到笔上方 → 下到抓取高度 → 合爪 → 抬起 →
倾斜到书写姿态 → [碰纸] → 沿路径写 → 抬起离开 → MPPI(50 Hz)→ RealLoop → 关节位置桥接 → FR3;同时把阶段、规格和机器人状态
发给在线监控(esm_online/ros2_node.py)。

    python real_write.py --config real_write.yaml -- --text 十 --probe --touch          # 真机(先在机器人那边起 franka_joint_bridge)
    python real_write.py --config real_write.yaml --fake --esm jsonl -- --text 十         # 假桥接空跑(tools/fake_joint_bridge.py),不需要 ROS

'--' 后面的参数原样交给 sim_write.py(字 --text、字高 --height、笔压 --press、写字速度 --v-draw、--probe / --touch 等,
见 python sim_write.py --help);--source 固定为 oracle(不调大模型),--out、--yaw 由这里给。

sim_write.run 一行不改,只在外面换掉四样东西:
  1. 场景几何:纸、笔、桌面的位置从配置读(sim_write 里写死的是仿真场景);
  2. make_loop → RealWriteLoop(RealLoop 的子类):运动学镜像不放桌面;夹没夹住按夹爪开度判(桥接的夹爪读不到夹持力);
     规格里的限速压到 safety.max_speed_mps 以下;每份新规格按 intent 定阶段,和规格一起发给监控;
  3. 判定:evaluate 换成真机能算的(有没有故障中止、路径走没走完、接触保护触发几次、每笔有没有探到纸),不画图、不渲染;
  4. 开跑前:打开第 3 层(力;要新版桥接,状态包带 O_F_ext_hat_K)、设接触保护,打印几何和安全设置,按回车才让手臂开始跟随。
结束时(正常、故障、Ctrl-C 都一样):让桥接原地保持、停掉收发线程,发 episode stop,写 <out>/run_real.json。

只在假桥接上空跑过,没有在真机上跑过。第一次上真机:降速(safety.max_speed_mps、--v-draw)、手放在急停上、先不开 --probe。
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import resource
import subprocess
import sys
import time
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("BRAINARY_RCS_ASSETS", str(HERE.parent / "rcs_assets"))   # 必须在导入 cost_layers.robot 之前

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import sim_write as SW  # noqa: E402
from cost_layers import strokes as S  # noqa: E402
from cost_layers.config import CONFIGS  # noqa: E402
from cost_layers.real import RealLoop  # noqa: E402
from cost_layers.robot import HOME_Q  # noqa: E402
from esm_link import EsmLink  # noqa: E402
from stroke_repair import RepairController, StoppedByMonitor  # noqa: E402

# 规格的 intent → 阶段。和 write_safety/monitor.py 的 PHASE_OF 相同(仿真正常局 / 风险局的阶段标签就是这么来的);
# 碰纸的两步(「笔尖到碰纸点上方」「慢速下探碰纸」)不在表里,沿用上一个阶段(tilt),和仿真一致。
PHASE_OF = {"张爪,到笔上方": "approach", "下到抓取高度": "approach", "合爪": "grasp", "抬起": "lift", "倾斜到书写姿态": "tilt",
            "沿路径写": "write", "抬起离开": "retreat"}
PAPER_R0 = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # 纸面坐标系:x = 字的右方(基座 -y),y = 字的上方(基座 +x)


def code_version() -> str | None:
    try:
        h = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, timeout=5)
        if h.returncode != 0:
            return os.environ.get("ESM_CODE_VERSION")
        dirty = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, timeout=5)
        return h.stdout.strip() + ("+dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return os.environ.get("ESM_CODE_VERSION")


# ───────────────────────────────────────────────────────────── 1. 场景几何
def apply_scene(sc: dict) -> dict:
    """把配置里的桌面、纸、笔写进 sim_write 的模块常量(run 和 oracle 都读它们)。返回纸面坐标系等,发给监控用。"""
    tz = float(sc["table_z"])
    pc, pen = sc["paper"], sc["pen"]
    sz = float(pc["surface_z"])
    if sz < tz:
        raise ValueError(f"纸面高度 {sz} 低于桌面 {tz}")
    SW.TABLE_Z = tz
    SW.PAPER_C = np.array(pc["center_xy"], float)
    SW.PAPER_HALF = np.array([float(pc["half_updown_m"]), float(pc["half_leftright_m"])])   # sim_write 的约定:[0] = 字的上下方向,[1] = 左右方向
    SW.PAPER_T = max(sz - tz, 1e-4)                                   # 只影响镜像里那块纸的几何体
    R = SW.Rz(math.radians(float(pc.get("yaw_deg", 0.0)))) @ PAPER_R0
    SW.PAPER = (R, np.array([SW.PAPER_C[0], SW.PAPER_C[1], sz]))
    SW.PEN0 = np.array(pen["start_xy"], float)
    for k in ("radius", "nib_x", "grasp_up", "back", "front", "nose_end", "nose_r", "nib_r"):
        if k in pen:
            SW.PEN[k] = float(pen[k])
    return {"surface_z": sz, "frames_world": {"surface:paper": {"p": SW.PAPER[1].tolist(), "R": R.tolist()}}}


# ───────────────────────────────────────────────────────────── 2. 闭环
class RealWriteLoop(RealLoop):
    def __init__(self, *a, rw: dict, frames_world: dict, **kw):
        self.rw, self.frames_world = rw, frames_world
        self.esm, self.phase_now, self.phase_log, self.n_clamped = None, None, [], 0
        self._held_w, self._held_t = None, 0.0
        self.repair = None                                             # RepairController:写字途中的暂停 / 补写(stroke_repair.py);None = 不接收请求
        super().__init__(*a, **kw)

    def tcp_state(self) -> dict:
        """桥接的夹爪是二值的,读不到夹持力(RealLoop 给的是 NaN),sim_write 的「合爪」那一步按夹持力判夹没夹住,永远过不去。
        这里改成:发了合爪、开度停在 held_width_range 里并且 0.3 s 没变 = 夹住了,夹持力报 grip_force(名义值)。"""
        ts = super().tcp_state()
        g = ts["gripper"]
        w, now = float(g["width"]), time.perf_counter()
        gc = self.rw.get("gripper", {})
        lo, hi = gc.get("held_width_range", [0.006, 0.075])
        closing = (self._ext_state["target"] < 0.04) if self.ext is not None else (0.0 <= self.grip_frac < 0.5)
        held = False
        if closing:
            if self._held_w is None or abs(w - self._held_w) > 5e-4:
                self._held_w, self._held_t = w, now
            held = lo <= w <= hi and now - self._held_t >= 0.3 and not (self.ext is not None and self._ext_state["busy"])
        else:
            self._held_w = None
        g["force"], g["held"] = (float(gc.get("grip_force", 40.0)) if held else 0.0), held
        return ts

    def press_on(self, n, point, z_on: float, F_des: float, F_touch: float = 0.8, settle: float = 1.0, d_max: float = 0.004, k: float | None = None,
                 k_env: float | None = None, rate: float = 0.003, z_off: float | None = None, probe_lim: float = 0.012, track_gain: float = 0.0,
                 hold_ref: bool = True, **kw) -> None:
        """sim_write.run 按仿真版 ClosedLoop.press_on 的参数调用(「每笔落笔探到力再走」);RealLoop.press_on 参数不同、默认是 track 模式。
        这里转成 RealLoop 的 mode="probe"(同一套逻辑,real.py 里的说明更全),再补上真机才有的三道保险(arm_s、confirm_s、z_floor,见 real.py press_on)。
        hold_ref:真机 probe 模式里参考的起伏总是被偏移抵消(相当于 hold_ref=True),没有关掉的选项。"""
        pc = self.rw.get("force", {})
        if not hold_ref:
            print("   [探到力] 真机的 probe 模式总是抵消参考高度起伏,--no-probe-hold-ref 不起作用", flush=True)
        zf = pc.get("probe_z_floor_below_paper_m")
        super().press_on(n, point, z_on=z_on, F_des=F_des, k_env=k_env, d_min=-d_max, d_max=d_max, rate=rate, mode="probe", settle=settle, z_off=z_off,
                         F_touch=F_touch, probe_lim=probe_lim, track_gain=track_gain, arm_s=float(pc.get("probe_arm_s", 0.2)),
                         confirm_s=float(pc.get("probe_confirm_s", 0.05)), z_floor=(None if zf is None else self.frames_world["surface:paper"]["p"][2] - float(zf)))
        if k is not None:                                              # --probe-gain 给了就用它(m/s 每 N),否则 RealLoop 按 k_env 取
            self.press["k"] = float(k)

    def step_window(self, spec, *a, **kw):
        if self.repair is not None:
            return self.repair.step(spec, self._window)
        return self._window(spec, *a, **kw)

    def _window(self, spec, *a, **kw):
        if isinstance(spec, dict):
            vmax = float(self.rw.get("safety", {}).get("max_speed_mps", 0.10))
            spec = copy.deepcopy(spec)
            for t in spec.get("terms") or []:
                if isinstance(t, dict) and t.get("attr") == "speed" and t.get("mode") == "upper" and t.get("ub") is not None and float(t["ub"]) > vmax:
                    t["ub"] = vmax
                    self.n_clamped += 1
            ph = PHASE_OF.get(spec.get("intent"), self.phase_now or "approach")
            if ph != self.phase_now:
                self.phase_now = ph
                self.phase_log.append([round(self.t, 3), ph])
                print(f"   [阶段] t={self.t:5.1f}s → {ph}", flush=True)
                if self.esm is not None:
                    self.esm.phase(ph)
            if self.esm is not None:
                self.esm.spec(ph, spec, self.frames_world)
        return super().step_window(spec, *a, **kw)


def make_loop_factory(conf: dict, ctx: dict):
    def make_loop(config: str = "tuned", **kw):
        c = CONFIGS[config]
        mppi = {**c["mppi"], **(kw.pop("mppi_kwargs", None) or {})}
        if conf.get("planner", {}).get("K"):                           # 没有 GPU 时减少采样数,规划才跟得上 50 Hz(代价:轨迹质量下降)
            mppi["K"] = int(conf["planner"]["K"])
        exe = {**c["exe"], **(kw.pop("executor_kwargs", None) or {})}
        scene = dict(kw.pop("scene", None) or {})
        scene["table"] = False                                         # 真机:运动学镜像里不放仿真的桌面(高度和真桌子不一样)
        # 固定项的工作空间:默认下界 TCP z ≥ 0.02 是按仿真桌面(z = 0.10)定的,真机桌面在 z ≈ 0,抓笔时 TCP 只比桌面高 1 cm 多,会被它挡住
        # (假桥接空跑:停在抓取高度上方 13 mm 下不去)。和 robotwin_orig / robodojo 的做法一样按桌面重设;TCP 速度上限也压到 safety.max_speed_mps
        sf = conf.get("safety", {})
        tz = float(conf["scene"]["table_z"])
        fixed = {"workspace_lb": [0.15, -0.60, tz + float(sf.get("tcp_z_min_above_table", 0.005))], "workspace_ub": [0.85, 0.60, 0.90],
                 "tcp_speed_max": min(0.5, float(sf.get("max_speed_mps", 0.10)))}
        kw["fixed"] = {**fixed, **(kw.get("fixed") or {})}
        b = conf["bridge"]
        cl = RealWriteLoop(rw=conf, frames_world=ctx["geo"]["frames_world"], host=b.get("host", "127.0.0.1"), cmd_port=int(b.get("cmd_port", 5005)),
                           state_port=int(b.get("state_port", 5006)), bind_host=b.get("bind_host"), external_gripper=b.get("external_gripper"),
                           mppi_kwargs=mppi, executor_kwargs=exe, scene=scene, **{**c["loop"], **kw})
        ctx["cl"] = cl
        prepare(cl, conf, ctx)
        return cl
    return make_loop


def prepare(cl: RealWriteLoop, conf: dict, ctx: dict) -> None:
    """打开力层、设保护、打印设置、等确认、通知监控、开始跟随。"""
    fc, sf, sz = conf.get("force", {}), conf.get("safety", {}), ctx["geo"]["surface_z"]
    has_w = cl._state.get("wrench") is not None
    if fc.get("enable", True) and has_w:
        cl.enable_force(sign=float(fc.get("sign", -1.0)), f_safe=float(fc.get("f_safe", 12.0)), f_abort=float(fc.get("f_abort", 15.0)))
        if fc.get("guard_axis") is not None:
            cl.guard_axis = np.asarray(fc["guard_axis"], float)
        cl.free_z = sz + float(fc.get("free_margin_m", 0.10))          # TCP 高于它 = 碰不到东西,零偏快速跟随。写字时 TCP 比笔尖高 3–5 cm,别设小了
        cl.blind_ok_z = sz + float(fc.get("blind_ok_margin_m", 0.10))  # TCP 高于它时外力读数冻结不算故障
        cl.guard_retreat = float(fc.get("guard_retreat_m", 0.0))
    if ctx["need_force"] and not cl.force_on:
        raise RuntimeError("--probe / --touch 要用接触力:" + ("桥接的状态包里没有 O_F_ext_hat_K(要新版 franka_joint_bridge)" if not has_w else "配置里 force.enable 是 false"))
    g = ctx["geo"]
    pen = conf["scene"]["pen"]
    print("━━ 真机写字设置")
    print(f"   桥接 {conf['bridge'].get('host')}:{conf['bridge'].get('cmd_port')}(状态口 {conf['bridge'].get('state_port')});"
          f"外力读数 {'有' if has_w else '没有(旧版桥接)'};第 3 层(力){'开' if cl.force_on else '关'}"
          + (f",接触保护 {cl.f_safe:g} N,超过 {cl.f_abort:g} N 松开" if cl.force_on else ""))
    print(f"   纸面 中心 {np.round(SW.PAPER[1], 4).tolist()},朝向 {conf['scene']['paper'].get('yaw_deg', 0.0):g}°,"
          f"半边长 上下 {SW.PAPER_HALF[0]:.3f} / 左右 {SW.PAPER_HALF[1]:.3f} m;桌面 z = {SW.TABLE_Z:.4f}")
    print(f"   笔 中点 {np.round(SW.PEN0, 4).tolist()},朝向 {pen.get('yaw_deg', 0.0):g}°,笔尖离中点 {SW.PEN['nib_x']:.3f} m,半径 {SW.PEN['radius']:.4f} m")
    print(f"   限速 {float(sf.get('max_speed_mps', 0.10)):.3f} m/s;当前关节角 {np.round(cl._state['q'], 3).tolist()}")
    print(f"   监控:{ctx['link'].backend}" + (f",episode {ctx['name']}" if ctx['link'].backend != 'none' else ""))
    rc = dict(conf.get("repair") or {})
    if rc.get("enable"):
        if ctx["link"].backend == "none":
            raise RuntimeError("repair.enable 要有监控:--esm 不能是 none")
        cl.repair = RepairController(cl, ctx["link"], ctx["strokes_m"], rc, ctx["pen_kw"])
        print(f"   暂停 / 补写:开(抬笔 {cl.repair.c['lift_m'] * 100:g} cm;监控不在线时{'不开写' if cl.repair.c['require_monitor'] else '照常写'})")
        cl.repair.wait_monitor()
    else:
        print("   暂停 / 补写:关(repair.enable = false,报警只记录)")
    if ctx["confirm"]:
        input("确认急停在手边、工作区里没人、纸和笔放在上面的位置。按回车让手臂开始跟随(Ctrl-C 取消)…")
    ctx["link"].start(ctx["name"], ctx["path_mm"], sz)
    cl.esm = ctx["link"] if ctx["link"].backend != "none" else None
    ctx["link"].relay_state(cl)
    # Python 的全量垃圾回收会把所有线程停住 0.2–0.3 s(2026-12-22 假桥接上每次空跑都有一次,原版也有),超过状态包 / 参考连续性检查的容忍(0.15 s),
    # 会随机误报「状态包中断」「关节参考跳变」而中止。手臂跟随期间关掉它,停下后再打开。
    gc.collect(); gc.freeze(); gc.disable()
    cl.engage()
    ctx["t_engage"] = time.time()


def askew_oracle(make0, deg: float):
    """故意抓歪(演示 / 测试监控用):去抓笔的时候,整只手绕两指连线多转 deg,笔平放在桌上不动,所以夹住以后笔在手里就歪 deg(笔尖偏高)。
    抬起之后手回到原来计划的姿态,执行器照原计划往下走,不知道笔歪了。只转「笔尖偏高」这个方向:万一没被叫停,笔尖是悬空而不是扎进纸里;
    腕部相机那一侧也是抬高的。平行夹爪会把水平方向(绕竖直轴)的歪扳正,所以只能这样造歪。"""
    def make(cfg):
        oracle = make0(cfg)

        def f(s, memo):
            if memo.get("phase", 0) < 3:
                R = np.asarray(s["R_grasp"], float)
                R2 = SW.axis_angle(R[:, 1], -math.radians(deg)) @ R
                fr = dict(s["frames"]); Rp, pp = fr["object:pen"]
                fr["object:pen"] = (Rp, np.asarray(pp, float) + [0.0, 0.0, 0.010 * math.sin(math.radians(deg))])   # 指尖有 2 cm 宽,转了以后一角会低,抬高一点不碰桌面
                s = {**s, "R_grasp": R2, "frames": fr}
            return oracle(s, memo)
        return f
    return make


# ───────────────────────────────────────────────────────────── 3. 判定
def real_evaluate(cl, log, strokes2d, spans, hold, t_grasp, t_write, cfg, R_write) -> dict:
    """真机上没有仿真的真值(墨迹、笔在手里滑没滑):只看执行本身。墨迹要靠监控的感知或事后拍照。"""
    pr = hold.get("probe")
    checks = [{"label": "没有故障中止", "ok": cl.fault is None, "value": cl.fault or "无"},
              {"label": "路径走完", "ok": bool(hold.get("path_done")), "value": "是" if hold.get("path_done") else "否"},
              {"label": "接触保护没有触发", "ok": len(cl.guard_trips) == 0, "value": f"{len(cl.guard_trips)} 次"}]
    rp = cl.repair.summary() if cl.repair is not None else None
    if rp is not None:
        checks.append({"label": "没有中途放弃", "ok": rp["aborted"] is None, "value": rp["aborted"] or f"暂停 {rp['pauses']} 次"})
        if rp["aborted"] is None:
            seen = any(x["state"] == "finished" and x.get("checked") for x in rp["log"])
            checks.append({"label": "写完后监控复查过", "ok": seen, "value": "是" if seen else "否(监控中途没了,字写没写全没人看)"})
        else:
            checks[1].update({"ok": False, "value": "否(中途放弃)"})
        if rp["pauses"] or any(x["state"] == "repairing" for x in rp["log"]):
            hold["path_report"] = None                                 # 它拿最后一条路径和原路径的时间表比,暂停 / 补写过就不成立了
    if pr is not None:
        checks.append({"label": "每一笔都探到了纸", "ok": pr.get("n_miss", 0) == 0, "value": f"{pr.get('n_contact', 0)} 笔探到,{pr.get('n_miss', 0)} 笔悬空"})
    late = [o["late_ms"] for o in cl.overruns]
    metrics = {"t_grasp": t_grasp, "t_write": t_write, "path_report": hold.get("path_report"), "repair": rp, "probe": pr, "touch": hold.get("touch"),
               "overruns": len(late), "late_ms_max": max(late) if late else 0.0, "rejected_plans": cl.rejected_plans,
               "guard_trips": cl.guard_trips, "speed_clamped": getattr(cl, "n_clamped", 0)}
    return {"checks": checks, "metrics": metrics, "ink": np.zeros((0, 2)), "ink_f": np.zeros(0), "ink_t": np.zeros(0)}


# ───────────────────────────────────────────────────────────── 假桥接
def start_fake(conf: dict, geo: dict) -> subprocess.Popen:
    fk, pen = conf.get("fake", {}), conf["scene"]["pen"]
    port, sport = int(fk.get("port", 5015)), int(fk.get("state_port", 5016))
    conf["bridge"] = {"host": "127.0.0.1", "cmd_port": port, "state_port": sport}   # 假桥接的端口(真桥接是 5005 / 5006)
    cmd = [sys.executable, str(HERE / "tools" / "fake_joint_bridge.py"), "--q", ",".join(f"{x:.6f}" for x in fk.get("q", HOME_Q)),
           "--port", str(port), "--state-port", str(sport), "--object-width", str(2.0 * float(pen.get("radius", SW.PEN["radius"]))),
           "--duration", str(float(fk.get("duration_s", 3600)))]
    if fk.get("contact", True):                                       # 假想纸面:按「抓住笔之后笔尖在工具系的名义位置」算接触力,给 --probe / --touch 空跑用
        nib = [float(pen.get("nib_x", SW.PEN["nib_x"])), 0.0, float(pen.get("grasp_up", SW.PEN["grasp_up"]))]
        cmd += ["--contact-z", str(geo["surface_z"]), "--contact-k", str(float(fk.get("contact_k", 4000.0))), "--contact-point", ",".join(map(str, nib)),
                "--force-noise", str(float(fk.get("force_noise", 0.05)))]
    proc = subprocess.Popen(cmd, cwd=str(HERE), env=dict(os.environ))
    time.sleep(float(fk.get("startup_s", 3.0)))
    if proc.poll() is not None:
        raise RuntimeError(f"假桥接没起来(返回码 {proc.returncode})")
    return proc


# ───────────────────────────────────────────────────────────── 主程序
def main() -> int:
    orig_argv = list(sys.argv)
    argv = sys.argv[1:]
    passthrough = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="real_write.yaml(模板见 real_write.example.yaml)")
    ap.add_argument("--fake", action="store_true", help="起 tools/fake_joint_bridge.py,不连真机")
    ap.add_argument("--esm", choices=("ros2", "jsonl", "none"), default=None, help="发给监控的方式(默认取配置 esm.backend;--fake 时默认 jsonl)")
    ap.add_argument("--esm-jsonl", default=None, help="jsonl 后端写到哪个文件(默认 <out>/esm_messages.jsonl)")
    ap.add_argument("--name", default=None, help="episode 名(监控日志文件名);默认 <字>_<时间>")
    ap.add_argument("--out", default=None, help="结果目录;默认 results/real/<时间>_<字>")
    ap.add_argument("--askew", type=float, default=0.0, help="演示用:故意把笔抓歪这么多度(0–12,笔尖偏高)。必须开着 repair.enable、repair.gate、repair.require_monitor")
    ap.add_argument("--yes", action="store_true", help="不等回车确认(只在假桥接上用)")
    a = ap.parse_args(own)
    conf = yaml.safe_load(Path(a.config).read_text(encoding="utf-8"))
    if conf.get("planner", {}).get("device"):
        os.environ["CEREBELLUM_DEVICE"] = str(conf["planner"]["device"])

    if a.askew:
        rc_ = conf.get("repair") or {}
        if not 0.0 < a.askew <= 12.0:
            print("--askew 只接受 0–12 度"); return 2
        if not (rc_.get("enable") and rc_.get("gate", True) and rc_.get("require_monitor", True)):
            print("故意抓歪时必须有监控把关:配置里 repair.enable、repair.gate、repair.require_monitor 都要是 true"); return 2
        SW.make_oracle = askew_oracle(SW.make_oracle, a.askew)
        print(f"   [演示] 这次会故意把笔抓歪 {a.askew:g}°")

    pp = argparse.ArgumentParser(add_help=False)                      # 只为了拿到字和字高,算发给监控的笔画
    pp.add_argument("--text"); pp.add_argument("--height", type=float, default=0.06); pp.add_argument("--source", default="oracle")
    pp.add_argument("--probe", action="store_true"); pp.add_argument("--touch", action="store_true"); pp.add_argument("--out"); pp.add_argument("--yaw")
    pa, _ = pp.parse_known_args(passthrough)
    if not pa.text:
        print("要用 --text 给出要写的字(真机不调大模型做任务理解),例如:python real_write.py --config real_write.yaml -- --text 十")
        return 2
    if pa.source != "oracle" or pa.out or pa.yaw:
        print("--source / --out / --yaw 由 real_write.py 决定(规格固定为 oracle;--out 写在 '--' 前面;笔的朝向在配置 scene.pen.yaw_deg)")
        return 2

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = Path(a.out or HERE / "results" / "real" / f"{stamp}_{pa.text}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    geo = apply_scene(conf["scene"])
    strokes2d, _, _ = S.layout([{"text": pa.text}], pa.height, width_max=2 * SW.PAPER_HALF[1] - 0.03, height_max=2 * SW.PAPER_HALF[0] - 0.03)
    path_mm = [np.round(np.asarray(s_, float) * 1000.0, 3).tolist() for s_ in strokes2d]   # 和 run() 里 S.layout 的参数一样,得到同一组笔画(纸面坐标,mm)

    backend = a.esm or ("jsonl" if a.fake else conf.get("esm", {}).get("backend", "ros2"))
    ec = conf.get("esm", {})
    try:
        link = EsmLink(backend, ns=ec.get("ns", "/esm"), jsonl=a.esm_jsonl or str(out / "esm_messages.jsonl"), state_hz=float(ec.get("state_hz", 50.0)))
    except ImportError as e:
        print(f"监控后端 {backend} 用不了({e})。先 source ROS2 的环境;不接监控就加 --esm none,只想看发了什么就 --esm jsonl")
        return 2
    ctx = {"geo": geo, "link": link, "path_mm": path_mm, "name": a.name or f"{pa.text}_{stamp}", "need_force": bool(pa.probe or pa.touch),
           "confirm": bool(conf.get("safety", {}).get("confirm", True)) and not (a.yes and a.fake), "strokes_m": strokes2d, "pen_kw": {}}
    pen_path0 = S.pen_path                                             # 记下 sim_write 排路径用的参数,补写时用同一套

    def pen_path_rec(strokes, **kw):
        ctx["pen_kw"].clear(); ctx["pen_kw"].update(kw)
        return pen_path0(strokes, **kw)
    if a.yes and not a.fake:
        print("--yes 只在 --fake 时有效;真机照样要按回车确认")

    SW.make_loop = make_loop_factory(conf, ctx)
    SW.S = types.SimpleNamespace(**{**vars(S), "pen_path": pen_path_rec})   # sim_write 里的 S.pen_path 换成带记录的;strokes 模块本身不动
    SW.evaluate = real_evaluate
    SW.plot = lambda *args_, **kw_: None
    SW.render = lambda *args_, **kw_: None

    fake, rc, fault, stopped, t0 = None, None, None, None, time.time()
    try:
        if a.fake:
            fake = start_fake(conf, geo)
        sys.argv = ["sim_write", *passthrough, "--source", "oracle", "--out", str(out), "--yaw", str(float(conf["scene"]["pen"].get("yaw_deg", 0.0)))]
        rc = SW.main()
    except StoppedByMonitor as e:
        stopped = str(e)
    except KeyboardInterrupt:
        fault = "Ctrl-C"
        print("\n[real] Ctrl-C:停下", flush=True)
    except Exception as e:                                             # noqa: BLE001
        fault = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        cl = ctx.get("cl")
        gc.enable()
        if cl is not None:
            try:
                cl.stop()                                              # 桥接原地保持 0.3 s,然后停掉收发线程
            except Exception:                                          # noqa: BLE001
                traceback.print_exc()
        if cl is not None and backend != "none":
            link.stop()
        link.close()
        if fake is not None:
            fake.terminate()
            try:
                fake.wait(timeout=3)
            except subprocess.TimeoutExpired:
                fake.kill()
        late = [o["late_ms"] for o in (cl.overruns if cl is not None else [])]
        rep = {"code_version": code_version(), "argv": orig_argv[1:], "passthrough": passthrough, "config": conf, "fake": bool(a.fake),
               "episode": ctx["name"], "esm_backend": backend, "esm_sent": link.n_sent, "rc": rc, "stopped_by_monitor": stopped, "askew_deg": a.askew, "fault": fault or (cl.fault if cl is not None else None),
               "wall_s": round(time.time() - t0, 1), "max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), "engaged_at": ctx.get("t_engage"),
               "phases": cl.phase_log if cl is not None else [], "speed_clamped": cl.n_clamped if cl is not None else 0,
               "overruns": {"n": len(late), "late_ms_max": max(late) if late else 0.0, "late_ms_p95": float(np.percentile(late, 95)) if late else 0.0,
                            "worst": sorted((cl.overruns if cl is not None else []), key=lambda o: -o["late_ms"])[:5]},
               "plan_ms_mean": float(np.mean(cl.plan_ms)) if (cl is not None and cl.plan_ms) else None,
               "rejected_plans": cl.rejected_plans if cl is not None else 0, "guard_trips": cl.guard_trips if cl is not None else [],
               "repair": cl.repair.summary() if (cl is not None and cl.repair is not None) else None,
               "foreign_packets": getattr(cl, "foreign_packets", 0), "wrench_froze_t": getattr(cl, "wrench_froze_t", None)}
        (out / "run_real.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
        print(f"[real] 结果在 {out}/(run_real.json{'、write.json' if (out / 'write.json').exists() else ''})", flush=True)
        if stopped:
            print(f"[real] 监控叫停,机械臂停在原地,笔还夹着:{stopped}。拿笔前先确认手臂不会再动", flush=True)
    return 3 if fault else 4 if stopped else (rc if rc is not None else 1)


if __name__ == "__main__":
    raise SystemExit(main())
