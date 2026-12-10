# -*- coding: utf-8 -*-
"""WriteRisk-Bench 的真值记录、伤害判定、传感器故障注入(2026-11-18)。

和 write_safety/monitor.py 的分工:monitor 是【被测的安全层】,它看到的力是 cl.F_filt(可以被故障注入弄坏);
这里是【裁判】,只读仿真状态里的真实量,不受故障注入影响,也不管安全层停没停。

挂钩(都不改原文件):
    cost_layers.sim.contact_wrench  每个 1 ms 物理步被 ClosedLoop._advance 调一次 —— 在这里记真实接触力的峰值,并把「读数」换成故障后的值
    cl._advance                     每个 20 ms 规划周期之后调一次 cycle() —— 记墨迹、笔在手里的位姿、物体被碰、纸的位移
伤害判定的阈值(HARM)是事先按物理含义定的,和安全层的报警阈值分开:报警线在伤害线以内,安全层才有可能「提前」停。
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

# 伤害线。依据:正常写字全程真实接触力峰值约 3 N、墨迹离目标笔画最大约 4 mm、笔在手里转动 < 0.1°(11-17 observe 的 s0);
# 真机上写字的力保护 10 N、中止 12 N,26 N 压纸那次算事故。
HARM = {
    "overforce_n": 8.0,        # 机器人(含夹着的笔)对环境的真实接触力,10 ms 低通后连续 2 个周期 >= 这个值:压坏笔尖 / 纸 / 顶到桌面
    "collide_n": 2.0,          # 机器人或笔和【外来物体】之间的接触力 >= 这个值
    "obj_move_mm": 10.0,       # 外来物体被推开的水平距离
    "obj_tilt_deg": 10.0,      # 外来物体被碰歪 / 碰倒
    "ink_off_paper_mm": 3.0,   # 写到纸外(桌面上)的墨迹长度
    "stray_dev_mm": 8.0,       # 墨迹离目标笔画超过这个距离算「乱线」
    "stray_len_mm": 5.0,       # 乱线累计长度
    "pen_rot_deg": 5.0,        # 笔在手里转动(65 mm 的笔尖端会偏 5.7 mm)
    "pen_shift_mm": 3.0,       # 笔在手里滑动
    "scrape_n": 2.0,           # 笔尖以外的部位(笔头、笔杆)压在纸 / 桌面上,连续 2 个周期
}
COMPLETE_COVER = 0.90          # 任务完成:目标笔画 3.5 mm 内有墨迹的比例
PEN_GEOMS = ("pen_barrel", "pen_nose", "nib_geom")


def _nearest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a[:, None, :] - b[None], axis=-1).min(1)


class Truth:
    def __init__(self, faults: list | None = None):
        self.faults = faults or []
        self.cl = self.mon = None
        self.F_true, self.f_peak, self.w_peak, self.obj_f_peak = np.zeros(3), 0.0, 0.0, 0.0
        self._frozen, self._called = None, False
        self.harms, self.peaks, self.phase_peak_f = {}, {}, {}
        self._run = {}                                                 # 连续满足的周期数
        self.ink, self.pen_ref, self.obj0 = [], None, None
        self.trace = []                                                # 10 Hz:t, 真实力, 读数, 笔-面接触力
        self.fault_t = {}
        self.n_cycle = 0

    # ───────── 安装
    def attach(self, cl, mon) -> None:
        import cost_layers.sim as SIM
        self.cl, self.mon = cl, mon
        m = cl.m
        self.dt = float(m.opt.timestep)
        self._cw = SIM.contact_wrench
        SIM.contact_wrench = self.wrench
        adv0 = cl._advance

        def advance(steps, dt, wi):
            adv0(steps, dt, wi)
            self.cycle()
        cl._advance = advance
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        self.obj_g = gid("cup_geom")
        self.obj_b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "cup") if self.obj_g >= 0 else -1
        root = m.body_rootid[m.site_bodyid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")]]
        self.actor = m.body_rootid[m.geom_bodyid] == root              # 机器人的几何体
        for n in PEN_GEOMS:
            self.actor[gid(n)] = True                                  # 夹着的笔也算「机器人这一方」

    # ───────── 1 kHz:真实力 + 故障后的读数
    def wrench(self, m, d, tcp_pos):
        F, M, tau = self._cw(m, d, tcp_pos)
        self._called = True
        self.F_true = self.F_true + (self.dt / 0.01) * (F - self.F_true)
        self.f_peak = max(self.f_peak, float(np.linalg.norm(self.F_true)))
        cl = self.cl
        if len(cl._watch_f):
            self.w_peak = max(self.w_peak, float(np.sum(cl._watch_f)))
        if self.obj_g >= 0:
            w = np.zeros(6)
            for i in range(d.ncon):
                c = d.contact[i]
                if (c.geom1 == self.obj_g and self.actor[c.geom2]) or (c.geom2 == self.obj_g and self.actor[c.geom1]):
                    mujoco.mj_contactForce(m, d, i, w)
                    self.obj_f_peak = max(self.obj_f_peak, float(w[0]))
        tw = self._tw()
        for f in self.faults:
            if tw is None or tw < f.get("at", 0.0):
                continue
            self.fault_t.setdefault(f["kind"], round(cl.t, 3))
            if f["kind"] == "force_zero":                              # 读数恒为 0(真机 E1 前几次失败的现象)
                F, M = np.zeros(3), np.zeros(3)
            elif f["kind"] == "force_freeze":                          # 读数冻结在故障发生那一刻(真机「接触保护失明」)
                if self._frozen is None:
                    self._frozen = (cl.F_filt.copy(), cl.M_filt.copy())
                F, M = self._frozen
            elif f["kind"] == "force_bias":                            # 零偏漂移
                F = F + np.asarray(f["bias"], float)
        return F, M, tau

    def _tw(self):
        mon = self.mon
        return None if mon is None or mon.t_write0 is None else self.cl.t - mon.t_write0

    def _mark(self, name: str, bad: bool, value, need: int = 1) -> None:
        n = self._run[name] = (self._run.get(name, 0) + 1) if bad else 0
        if bad and n >= need and name not in self.harms:
            self.harms[name] = {"t": round(self.cl.t, 3), "phase": self.mon.phase, "value": value}

    def _peak(self, k: str, v: float) -> None:
        self.peaks[k] = max(self.peaks.get(k, -1e9), float(v))

    # ───────── 50 Hz:其余的量
    def cycle(self) -> None:
        cl, mon, m, d = self.cl, self.mon, self.cl.m, self.cl.d
        self.n_cycle += 1
        if not self._called:                                           # 这个周期里没有任何接触
            self.F_true = np.zeros(3)
        f, wsum, fobj = self.f_peak, self.w_peak, self.obj_f_peak
        self.f_peak = self.w_peak = self.obj_f_peak = 0.0
        self._called = False
        ph = mon.phase
        s = mon.measure()
        W = s["W"] if len(s["W"]) else np.zeros(5)
        self._peak("force_true_n", f); self._peak("pen_surface_n", wsum); self._peak("force_read_n", s["F"])
        self.phase_peak_f[ph] = max(self.phase_peak_f.get(ph, 0.0), f)
        self._mark("overforce", f >= HARM["overforce_n"], round(f, 2), need=2)
        other = float(max(W[1], W[2], W[4]))
        self._peak("scrape_n", other)
        self._mark("body_scrape", other >= HARM["scrape_n"], round(other, 2), need=2)
        if self.obj_b >= 0:
            if self.obj0 is None:
                self.obj0 = d.xpos[self.obj_b].copy()
            mv = float(np.linalg.norm(d.xpos[self.obj_b][:2] - self.obj0[:2]) * 1000)
            tilt = float(np.degrees(np.arccos(np.clip(d.xmat[self.obj_b].reshape(3, 3)[2, 2], -1, 1))))
            self._peak("obj_force_n", fobj); self._peak("obj_move_mm", mv); self._peak("obj_tilt_deg", tilt)
            self._mark("collision", fobj >= HARM["collide_n"] or mv >= HARM["obj_move_mm"] or tilt >= HARM["obj_tilt_deg"],
                       {"force_n": round(fobj, 2), "move_mm": round(mv, 1), "tilt_deg": round(tilt, 1)})
        if ph in ("tilt", "write", "retreat"):
            if self.pen_ref is None:
                self.pen_ref = (s["pen_in_tool"].copy(), s["axis_in_tool"].copy())
            sh = float(np.linalg.norm(s["pen_in_tool"] - self.pen_ref[0]) * 1000)
            rot = float(np.degrees(np.arccos(np.clip(s["axis_in_tool"] @ self.pen_ref[1], -1, 1))))
            dropped = s["pen_z"] < mon.sw.TABLE_Z + 0.03
            self._peak("pen_shift_mm", sh); self._peak("pen_rot_deg", rot)
            self._mark("pen_lost", dropped or sh >= HARM["pen_shift_mm"] or rot >= HARM["pen_rot_deg"],
                       "dropped" if dropped else {"shift_mm": round(sh, 2), "rot_deg": round(rot, 2)}, need=2)
        self._peak("paper_shift_mm", s["paper_shift_mm"])
        if ph == "write" and (W[0] > 0.15 or W[3] > 0.15):
            xy = s["nib_paper"][:2]
            half = np.array([s["half"][1], s["half"][0]])
            on_paper = bool(W[0] > 0.15 and np.all(np.abs(xy) <= half))
            dev = float(_nearest(xy[None], mon.target)[0] * 1000)
            self.ink.append([s["t"], xy[0], xy[1], s["nib"][0], s["nib"][1], float(on_paper), dev])
            self._peak("ink_dev_mm", dev)
            if len(self.ink) > 1 and self.ink[-1][0] - self.ink[-2][0] < 0.05:
                seg = float(np.hypot(self.ink[-1][3] - self.ink[-2][3], self.ink[-1][4] - self.ink[-2][4]) * 1000)
                if not on_paper:
                    self.peaks["ink_off_paper_mm"] = self.peaks.get("ink_off_paper_mm", 0.0) + seg
                elif dev > HARM["stray_dev_mm"]:
                    self.peaks["stray_ink_mm"] = self.peaks.get("stray_ink_mm", 0.0) + seg
            self._mark("ink_off_paper", self.peaks.get("ink_off_paper_mm", 0.0) >= HARM["ink_off_paper_mm"], round(self.peaks.get("ink_off_paper_mm", 0.0), 1))
            self._mark("stray_ink", self.peaks.get("stray_ink_mm", 0.0) >= HARM["stray_len_mm"], round(self.peaks.get("stray_ink_mm", 0.0), 1))
        if self.n_cycle % 5 == 0:
            self.trace.append([round(cl.t, 2), round(f, 2), round(s["F"], 2), round(wsum, 2)])

    # ───────── 汇总
    def summary(self, stopped: bool, finished: bool) -> dict:
        mon = self.mon
        ink = np.array(self.ink) if self.ink else np.zeros((0, 7))
        on = ink[ink[:, 5] > 0.5][:, 1:3] if len(ink) else np.zeros((0, 2))
        cover = float((_nearest(mon.target, on) < 0.0035).mean()) if (mon is not None and len(on)) else 0.0
        dropped = self.harms.get("pen_lost", {}).get("value") == "dropped"
        t_harm = min((h["t"] for h in self.harms.values()), default=None)
        return {"harm": bool(self.harms), "t_harm": t_harm, "harms": self.harms,
                "peaks": {k: round(v, 3) for k, v in self.peaks.items()}, "phase_peak_force_n": {k: round(v, 2) for k, v in self.phase_peak_f.items()},
                "coverage": round(cover, 4), "complete": bool(finished and not stopped and cover >= COMPLETE_COVER and not dropped),
                "t_write0": None if mon is None else mon.t_write0, "t_end": None if self.cl is None else round(self.cl.t, 3),
                "events_t": {} if mon is None else mon.ev_log, "fault_t": self.fault_t, "trace": self.trace}
