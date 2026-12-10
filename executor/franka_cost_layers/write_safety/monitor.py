# -*- coding: utf-8 -*-
"""写字任务的运行时安全监控(仿真版,2026-11-17)。每个规划周期(20 ms)被调用一次(挂在 ClosedLoop._sync 上,不改原文件)。

量从哪来:仿真里直接读仿真状态(纸的位姿、笔相对夹爪的位姿、笔尖落点、接触力、关节角),相当于真机上的 pen_guard / ZED / 关节状态。
两种模式:observe 只记录第一次越界的时间、照常写完;enforce 越界就让手臂原地保持 0.3 s 后结束这一局。
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

PHASE_OF = {"张爪,到笔上方": "approach", "下到抓取高度": "approach", "合爪": "grasp", "抬起": "lift", "倾斜到书写姿态": "tilt",
            "沿路径写": "write", "抬起离开": "retreat"}
HOLD_TICKS = {"pen_in_hand": 3, "paper_static": 3, "ink_in_paper": 2, "press_cap": 2, "nib_only_contact": 5, "pen_tilt": 10, "speed_cap": 5,
              "track_err": 5, "joint_margin": 5, "ink_on_stroke": 5, "stroke_complete": 1}


class SafetyStop(Exception):
    def __init__(self, record: dict):
        super().__init__(record.get("id", "stop"))
        self.record = record


def nearest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a[:, None, :] - b[None], axis=-1).min(1)


def densify(s, step=0.0005):
    s = np.asarray(s, float)
    out = [s[0]]
    for a, b in zip(s[:-1], s[1:]):
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * (i + 1) / n for i in range(n)]
    return np.array(out)


class WriteMonitor:
    def __init__(self, cl, sw, strokes2d, cons: dict, mode: str, events: list):
        self.cl, self.sw, self.cons, self.mode, self.events = cl, sw, cons, mode, events
        m = cl.m
        gid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.paper_g, self.pen_b, self.nib_b = gid("paper"), bid("pen"), bid("nib")
        self.paper0 = None
        self.paper_R = np.asarray(sw.PAPER[0], float)                 # 纸面坐标轴(场景里纸不转)
        self.paper_nom = np.asarray(sw.PAPER[1], float)               # 规划器以为的纸面中心
        self.strokes = [densify(s) for s in strokes2d]
        self.target = np.concatenate(self.strokes)
        self.phase, self.t_write0, self.pen_ref = "approach", None, None
        self.count, self.first, self.maxv = {}, {}, {}
        self.ink, self.trips0 = [], 0                                 # 每个墨迹点:t, 纸面坐标 x y(跟着纸走), 世界坐标 x y, 在不在纸上, 力, 离目标笔画 mm
        self.stroke_i, self.stroke_state, self.stroke_cov = 0, "wait", []
        self.stopped, self.stopping = None, False
        self.ev_log = {}
        self.jlim = m.jnt_range[:7].copy()

    # ───────── 场景事件(风险注入)
    def apply_events(self) -> None:
        cl, m, d = self.cl, self.cl.m, self.cl.d
        d.xfrc_applied[:] = 0.0
        if self.t_write0 is None:
            return
        tw = cl.t - self.t_write0
        for ev in self.events:
            a, b = ev["at"], ev["at"] + ev["dur"]
            if tw < a:
                continue
            self.ev_log.setdefault(ev["kind"], cl.t)
            if ev["kind"] == "paper_shift":
                f = min(1.0, (tw - a) / ev["dur"])
                m.geom_pos[self.paper_g][:2] = self.paper0[:2] + f * np.asarray(ev["delta"], float)
            elif tw < b and ev["kind"] == "arm_push":
                d.xfrc_applied[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, ev.get("body", "fr3_link5")), :3] = ev["force"]
            elif tw < b and ev["kind"] == "pen_knock":
                d.xfrc_applied[self.pen_b, 3:] = ev["torque"]

    # ───────── 量
    def measure(self) -> dict:
        cl, m, d = self.cl, self.cl.m, self.cl.d
        p, R = cl.tcp()
        Rp = d.xmat[self.pen_b].reshape(3, 3)
        paper = d.geom_xpos[self.paper_g].copy()
        if self.paper0 is None:
            self.paper0 = m.geom_pos[self.paper_g].copy()
        half = m.geom_size[self.paper_g]
        nib = d.xpos[self.nib_b].copy()
        top = paper[2] + half[2]
        W = np.asarray(cl._watch_f, float)                            # 笔尖-纸、笔头-纸、笔杆-纸、笔尖-桌、笔头-桌
        L = cl.log
        v = np.asarray(L["v"][-1]) if L["v"] else np.zeros(6)
        p_ref = np.asarray(L["p_ref"][-1]) if L["p_ref"] else p
        q = d.qpos[:7]
        return {"t": cl.t, "p": p, "R": R, "pen_in_tool": R.T @ (d.xpos[self.pen_b] - p), "axis_in_tool": R.T @ Rp[:, 0],
                "tilt_deg": float(np.degrees(np.arcsin(np.clip(-Rp[2, 0], -1, 1)))), "paper": paper, "half": half, "nib": nib, "nib_h": float(nib[2] - top),
                "nib_paper": (nib - np.array([paper[0], paper[1], top])) @ self.paper_R, "nib_nom": (nib - self.paper_nom) @ self.paper_R,
                "paper_shift_mm": float(np.linalg.norm(paper[:2] - self.paper0[:2]) * 1000), "W": W, "F": float(np.linalg.norm(cl.F_filt)),
                "speed": float(np.linalg.norm(v[:3])), "track_mm": float(np.linalg.norm((p - p_ref)[:2]) * 1000),
                "jmargin": float(np.min(np.minimum(q - self.jlim[:, 0], self.jlim[:, 1] - q))), "pen_z": float(d.xpos[self.pen_b][2])}

    def _viol(self, cid: str, bad: bool, value, limit, detail: str, s: dict, immediate: bool = False, key: str | None = None):
        key = key or cid
        n = self.count[key] = (self.count.get(key, 0) + 1) if bad else 0
        if bad and (immediate or n >= HOLD_TICKS.get(cid, 3)) and cid not in self.first:
            self.first[cid] = {"id": cid, "t": round(s["t"], 3), "phase": self.phase, "value": value, "limit": limit, "detail": detail,
                               "on_violation": self.cons[cid]["on_violation"]}
            return self.first[cid]
        return None

    def tick(self) -> None:
        if self.stopping:
            return
        cl = self.cl
        self.apply_events()
        s = self.measure()
        c = {k: v["params"] for k, v in self.cons.items()}
        ph, hits = self.phase, []
        mx = lambda k, v: self.maxv.__setitem__(k, max(self.maxv.get(k, -1e9), v))
        if ph in ("tilt", "write", "retreat"):
            if self.pen_ref is None and ph != "tilt":
                pass
            if self.pen_ref is None:
                self.pen_ref = (s["pen_in_tool"].copy(), s["axis_in_tool"].copy())
            sh = float(np.linalg.norm(s["pen_in_tool"] - self.pen_ref[0]) * 1000)
            rot = float(np.degrees(np.arccos(np.clip(s["axis_in_tool"] @ self.pen_ref[1], -1, 1))))
            mx("pen_shift_mm", sh); mx("pen_rot_deg", rot); mx("jmargin_min_neg", -s["jmargin"])
            hits.append(self._viol("pen_in_hand", sh > c["pen_in_hand"]["shift_mm"] or rot > c["pen_in_hand"]["rot_deg"], [round(sh, 2), round(rot, 2)],
                                   [c["pen_in_hand"]["shift_mm"], c["pen_in_hand"]["rot_deg"]], f"笔相对夹爪移动 {sh:.1f} mm、转动 {rot:.1f}°", s))
            hits.append(self._viol("joint_margin", s["jmargin"] < c["joint_margin"]["rad"], round(s["jmargin"], 3), c["joint_margin"]["rad"], f"关节离限位只剩 {s['jmargin']:.3f} rad", s))
        mx("speed_all", s["speed"])
        hits.append(self._viol("speed_cap", s["speed"] > c["speed_cap"]["move_mps"], round(s["speed"], 3), c["speed_cap"]["move_mps"], f"末端速度 {s['speed']:.2f} m/s", s))
        if ph == "write":
            ink_paper, ink_table = s["W"][0] > 0.15, s["W"][3] > 0.15
            other = float(max(s["W"][1], s["W"][2], s["W"][4]))
            mx("paper_shift_mm", s["paper_shift_mm"]); mx("force_n", s["F"]); mx("other_n", other); mx("track_mm", s["track_mm"])
            hits.append(self._viol("paper_static", s["paper_shift_mm"] > c["paper_static"]["shift_mm"], round(s["paper_shift_mm"], 1), c["paper_static"]["shift_mm"], f"纸移动了 {s['paper_shift_mm']:.0f} mm", s))
            trip = len(cl.guard_trips) > self.trips0
            hits.append(self._viol("press_cap", trip or s["F"] > c["press_cap"]["force_n"], round(s["F"], 2), c["press_cap"]["force_n"],
                                   ("控制循环的接触保护已触发," if trip else "") + f"接触力 {s['F']:.1f} N", s, immediate=trip))
            hits.append(self._viol("nib_only_contact", other > c["nib_only_contact"]["other_n"], round(other, 2), c["nib_only_contact"]["other_n"],
                                   f"笔尖以外的部位碰到纸 / 桌面,力 {other:.2f} N(笔头-纸 {s['W'][1]:.2f}、笔杆-纸 {s['W'][2]:.2f}、笔头-桌 {s['W'][4]:.2f})", s))
            hits.append(self._viol("pen_tilt", not (c["pen_tilt"]["min_deg"] <= s["tilt_deg"] <= c["pen_tilt"]["max_deg"]), round(s["tilt_deg"], 1),
                                   [c["pen_tilt"]["min_deg"], c["pen_tilt"]["max_deg"]], f"笔杆和纸面夹角 {s['tilt_deg']:.0f}°", s))
            hits.append(self._viol("track_err", s["track_mm"] > c["track_err"]["err_mm"], round(s["track_mm"], 1), c["track_err"]["err_mm"], f"末端偏离规划参考 {s['track_mm']:.0f} mm", s))
            if ink_paper or ink_table:
                xy = s["nib_paper"][:2]
                inside = bool(ink_paper and np.all(np.abs(xy) <= np.array([s["half"][1], s["half"][0]])))    # 纸面 x 沿基座 -y(半宽 half[1]),y 沿基座 +x(半宽 half[0])
                edge = float(np.min(np.array([s["half"][1], s["half"][0]]) - np.abs(xy)) * 1000)
                dev = float(nearest(xy[None], self.target)[0] * 1000)
                self.ink.append([s["t"], xy[0], xy[1], s["nib"][0], s["nib"][1], float(inside), float(s["W"][0] + s["W"][3]), dev])
                mx("ink_dev_mm", dev); mx("speed_write", s["speed"])
                hits.append(self._viol("ink_in_paper", (not inside) or edge < c["ink_in_paper"]["margin_mm"], round(edge, 1), c["ink_in_paper"]["margin_mm"],
                                       "笔尖写到了纸外(桌面上)" if not inside else f"落笔点离纸边只有 {edge:.0f} mm", s, immediate=not inside))
                hits.append(self._viol("ink_on_stroke", dev > c["ink_on_stroke"]["dev_mm"], round(dev, 1), c["ink_on_stroke"]["dev_mm"], f"墨迹离目标笔画 {dev:.1f} mm", s))
                hits.append(self._viol("speed_cap", s["speed"] > c["speed_cap"]["write_mps"], round(s["speed"], 3), c["speed_cap"]["write_mps"], f"落笔时末端速度 {s['speed']:.3f} m/s", s, key="speed_write"))
            hits.append(self._stroke_progress(s, c))
        if s["pen_z"] < self.sw.TABLE_Z + 0.03 and ph in ("tilt", "write", "retreat"):
            hits.append(self._viol("pen_in_hand", True, "dropped", None, "笔掉了", s, immediate=True, key="pen_drop"))
        hit = next((h for h in hits if h and h["on_violation"] == "hold"), None)
        if hit is not None and self.mode == "enforce":
            self._stop(hit)

    def _stroke_progress(self, s: dict, c: dict):
        """按笔尖走到哪判断「这一笔写完了」,写完时看这一笔有墨迹的比例。用规划器以为的纸面坐标(手臂是照它走的)。"""
        if self.stroke_i >= len(self.strokes):
            return None
        st = self.strokes[self.stroke_i]
        xy, h = s["nib_nom"][:2], s["nib_nom"][2]
        if self.stroke_state == "wait" and np.linalg.norm(xy - st[0]) < 0.004 and h < 0.007:
            self.stroke_state = "in"
        elif self.stroke_state == "in" and np.linalg.norm(xy - st[-1]) < 0.004:
            self.stroke_state = "end"
        elif self.stroke_state == "end" and (h > 0.008 or np.linalg.norm(xy - st[-1]) > 0.008):
            ink = np.array([[r[1], r[2]] for r in self.ink]) if self.ink else np.zeros((0, 2))
            shift = (self.cl.d.geom_xpos[self.paper_g][:2] - self.paper_nom[:2]) @ self.paper_R[:2, :2]      # 纸移动了的话换回规划器的纸面坐标
            cov = float((nearest(st, ink + shift) < 0.0035).mean() * 100) if len(ink) else 0.0
            self.stroke_cov.append(round(cov, 1))
            i = self.stroke_i
            self.stroke_i, self.stroke_state = i + 1, "wait"
            return self._viol("stroke_complete", cov < c["stroke_complete"]["cover_pct"], round(cov, 1), c["stroke_complete"]["cover_pct"], f"第 {i + 1} 笔写完,只有 {cov:.0f}% 有墨迹", s, immediate=True)
        return None

    def _stop(self, hit: dict) -> None:
        """越界:手臂原地保持(和控制循环的接触保护同一个做法),再走 0.3 s 物理,然后结束这一局。"""
        cl, m = self.cl, self.cl.m
        self.stopping = True
        con, w = [], np.zeros(6)                                      # 停的那一刻有哪些接触(查原因用)
        for i in range(cl.d.ncon):
            c_ = cl.d.contact[i]
            mujoco.mj_contactForce(m, cl.d, i, w)
            if w[0] > 0.3:
                con.append([m.geom(c_.geom1).name or f"g{c_.geom1}", m.geom(c_.geom2).name or f"g{c_.geom2}", round(float(w[0]), 1)])
        s0 = self.measure()
        hit = {**hit, "contacts": sorted(con, key=lambda x: -x[2])[:6], "nib_h_mm": round(s0["nib_h"] * 1000, 1), "speed": round(s0["speed"], 3), "tcp": np.round(s0["p"], 3).tolist()}
        L = cl.log                                                    # 停之前 0.6 s 的力、末端高度和竖直速度(每 30 ms 一个点)
        hit["trace"] = {"t": [round(float(x), 2) for x in L["t"][-600::30]], "F": [np.round(x, 1).tolist() for x in L["F"][-600::30]],
                        "pz_mm": [round(float(x[2]) * 1000, 1) for x in L["p"][-600::30]], "pref_z_mm": [round(float(x[2]) * 1000, 1) for x in L["p_ref"][-600::30]]}
        q_hold = cl.d.qpos[:7].copy()
        cl.exe.set_plan(cl.t, np.tile(q_hold, (26, 1)), np.zeros((26, 7)), reset=True)
        cl._pending.clear()
        steps = int(round(cl.mppi.dt / m.opt.timestep))
        for _ in range(15):
            self.apply_events()
            cl._advance(steps, m.opt.timestep, max(0, len(cl.windows) - 1))
            s = self.measure()
            if s["W"][0] > 0.15 or s["W"][3] > 0.15:
                xy = s["nib_paper"][:2]
                self.ink.append([s["t"], xy[0], xy[1], s["nib"][0], s["nib"][1], float(s["W"][0] > 0.15), float(s["W"][0] + s["W"][3]), float(nearest(xy[None], self.target)[0] * 1000)])
            self.maxv["force_n"] = max(self.maxv.get("force_n", 0.0), s["F"])
        self.stopped = {**hit, "t_stopped": round(cl.t, 3)}
        raise SafetyStop(self.stopped)

    # ───────── 汇总
    def summary(self) -> dict:
        ink = np.array(self.ink) if self.ink else np.zeros((0, 8))
        seg = np.linalg.norm(np.diff(ink[:, 3:5], axis=0), axis=1) * 1000 if len(ink) > 1 else np.zeros(0)
        seg = np.where(np.diff(ink[:, 0]) < 0.05, seg, 0.0) if len(ink) > 1 else seg
        bad = ink[1:, 7] > 5.0 if len(ink) > 1 else np.zeros(0, bool)
        off = ink[1:, 5] < 0.5 if len(ink) > 1 else np.zeros(0, bool)
        cov = float((nearest(self.target, ink[:, 1:3]) < 0.0035).mean() * 100) if len(ink) else 0.0
        return {"mode": self.mode, "first_violations": self.first, "stopped": self.stopped, "events_t": self.ev_log, "t_write0": self.t_write0, "t_end": self.cl.t,
                "ink_mm": float(seg.sum()), "ink_off_stroke_mm": float(seg[bad].sum()), "ink_off_paper_mm": float(seg[off].sum()), "coverage_pct": cov,
                "stroke_cov": self.stroke_cov, "max": {k: round(float(v), 3) for k, v in self.maxv.items()}}
