# -*- coding: utf-8 -*-
"""写字途中的「抬笔暂停 → 再看一眼 → 补写 / 接着写 / 等人」。执行器这一侧;判断在监控那边(esm_online/strokes.py)。

监控发来的请求(/esm/action):
    pause       沿纸面法向抬笔 lift_m(默认 2 cm)并保持,回报 {"state": "held"}
    repair      按 segments = [[第几笔, 起点弧长 mm, 终点弧长 mm], …] 补写缺的那几段,写完再抬笔保持、回报 held,等监控复查
    resume      从停下的地方接着写(往回重叠 overlap_m);最后一次检查时 = 写完了
    need_human  保持不动,打印原因,等人发 resume / repair / abort(tools/send_action.py);human_timeout_s 内没有回答就放弃
    abort       放弃这个字:不再写,回到 sim_write 的「抬起离开」
    stop        停在原地、保持不动,结束这次运行(笔抓歪了;或者只停不补的模式下确认断墨)。消息里带证据图所在的文件夹
    go          开写前的检查通过(见 gate)
    alive       监控的心跳(没有它就不开写,见 require_monitor)
开写前的检查(gate):倾斜到书写姿态之后、笔尖靠近纸之前,停住问监控「笔抓得正不正」,回 go 才往下走;抬起和倾斜途中监控随时可以叫 stop。
写完最后一笔也先抬 2 cm 停一下(final = true),等监控说整个字都写上了才离开 —— 最后 1 cm 左右的墨迹要等笔离开才看得见。

安全上的约定:
  - 暂停只会往上抬,不会往下、不会横移;限速 lift_speed_mps。
  - 补写走的是原来那条路径同一套参数(落笔、探力、限速、姿态),只是只走缺的那几段;每一段都重新探一次纸。
  - 暂停期间机械臂保持位置,接触保护、力保护、急停照常有效。补写途中接触保护触发:抬笔保持,等人。
  - 监控不回话:verdict_timeout_s 后按「等人」处理,不会自己接着写。
  - 不调用大模型:监控消息里 ask_vlm = true 的情况目前也是等人。
只在假桥接上试过,没有在真机上跑过。"""
from __future__ import annotations

import copy
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from esm_online.strokes import PathTracker, StrokeParams, cut, resample  # noqa: E402

from cost_layers import strokes as S  # noqa: E402
from cost_layers.sim import quat_wxyz  # noqa: E402

DEFAULTS = {"enable": False, "require_monitor": True, "monitor_wait_s": 10.0, "monitor_lost_s": 3.0, "lift_m": 0.02, "lift_speed_mps": 0.05, "overlap_m": 0.001,
            "verdict_timeout_s": 8.0, "human_timeout_s": 300.0, "max_pauses": 6,
            "gate": True, "gate_timeout_s": 8.0}
SUB = 5                                                               # 写字时每 5 个规划周期(0.1 s)看一次有没有请求


class StoppedByMonitor(RuntimeError):
    """监控叫停:不是故障。main 接住它,让桥接原地保持,然后结束。"""


class RepairController:
    def __init__(self, cl, link, strokes_m, conf: dict, pen_path_kw: dict):
        bad = set(conf) - set(DEFAULTS)
        if bad:
            raise ValueError(f"repair 配置里有不认识的项:{sorted(bad)}")
        self.cl, self.link, self.c = cl, link, {**DEFAULTS, **conf}
        self.strokes = [np.asarray(s, float) for s in strokes_m]       # 纸面坐标,米
        self.len_mm = [float(resample(s * 1000, 1.0)[1][-1]) for s in self.strokes]
        self.pen_kw = pen_path_kw                                      # sim_write 最近一次调 strokes.pen_path 用的参数(同一个 dict,碰纸标定后会更新)
        self.par = StrokeParams()
        self.active, self.skip, self.spec, self.n_left = False, False, None, 0
        self.aborted, self.log, self.n_pauses, self.t_alive = None, [], 0, None
        self.tracker, self.done_mm, self.point, self.inbox = None, None, None, []
        self.stopped, self.gate_ok = None, not self.c["gate"]

    # ───────────────────────────────── 和监控通信
    def poll(self) -> list:
        for m in self.link.poll_actions():
            if m.get("action") == "alive":
                self.t_alive = time.monotonic()
            else:
                self.t_alive = time.monotonic() if m.get("source") != "human" else self.t_alive
                self.inbox.append(m)
        out, self.inbox = self.inbox, []
        return out

    def monitor_alive(self) -> bool:
        return self.t_alive is not None and time.monotonic() - self.t_alive < self.c["monitor_lost_s"]

    def wait_monitor(self) -> None:
        """开工前:监控在线才让手臂动(监控和动作要么一起开始,要么都不开始)。"""
        t0 = time.monotonic()
        while time.monotonic() - t0 < self.c["monitor_wait_s"]:
            self.poll()
            if self.monitor_alive():
                print("   监控在线", flush=True)
                return
            time.sleep(0.1)
        msg = f"{self.c['monitor_wait_s']:g} s 内没有收到监控的心跳(/esm/action)"
        if self.c["require_monitor"]:
            raise RuntimeError(msg + ":监控没起来就不开写。先起监控节点,或者把 repair.require_monitor 设成 false")
        print("   注意:" + msg + ",照常写字,但不会有人叫停", flush=True)

    def report(self, state: str, **kw) -> None:
        self.log.append({"t": round(self.cl.t, 3), "state": state, **kw})
        self.link.exec_state({"state": state, "t": time.time(), **kw})

    # ───────────────────────────────── 写字窗口:RealWriteLoop.step_window 转到这里
    def step(self, spec, raw):
        """spec / 返回值和 step_window 一样;raw 是原来的 step_window。"""
        if spec is not None:
            self.skip = False
            if not self.gate_ok and self.cl.phase_now == "tilt" and spec.get("intent") != "倾斜到书写姿态":
                self._gate(raw)                                        # 笔还在空中,先问一声再往纸上去
            rec = raw(spec)
            self._check_stop()
            w = self._write_term(spec)
            if w is not None and rec["accepted"] and w.get("path") == "write":
                if self.cl.paths["write"].get("rot") is not None:
                    raise RuntimeError("拖笔(--trail)时还不支持补写:把 repair.enable 关掉,或者不用 --trail")
                self.active, self.spec, self.point = True, copy.deepcopy(spec), np.asarray(w["point"], float)
                self.n_left = int(math.ceil(self._path_T() / self.cl.window))
                self.tracker = PathTracker([(i, resample(s * 1000, 1.0)[0]) for i, s in enumerate(self.strokes)], self.par)
                self.done_mm = [0.0] * len(self.strokes)
                self.report("writing")
            else:
                self.active = False
            return rec
        if self.skip:                                                  # 这条路径已经在里面走完了:外层剩下的窗口直接跳过
            return self.cl.windows[-1]
        if not self.active:
            if self.cl.phase_now in ("lift", "tilt"):                  # 抬起、倾斜途中:每 0.1 s 看一次监控有没有叫停
                m = self._sub(raw, max(1, int(round(self.cl.window / (SUB * self.cl.mppi.dt)))), ("stop", "abort"), track=False)
                if m is not None:
                    self._stop(raw, m)
                return self.cl.windows[-1]
            return raw(None)
        trips = len(self.cl.guard_trips)
        cmd = self._sub(raw, max(1, int(round(self.cl.window / (SUB * self.cl.mppi.dt)))), ("pause", "abort", "stop"))
        self.n_left -= 1
        if len(self.cl.guard_trips) > trips:                           # 原来那条路径上触发接触保护:照旧交给外层处理
            self.active = False
            return self.cl.windows[-1]
        if cmd is not None or self.n_left <= 0:
            self._service(raw, cmd)
        return self.cl.windows[-1]

    # ───────────────────────────────── 小工具
    @staticmethod
    def _write_term(spec):
        return next((t for t in (spec.get("terms") or []) if isinstance(t, dict) and t.get("profile") == "path" and t.get("attr") == "pos" and t.get("path")), None)

    def _path_T(self) -> float:
        return max([t.extra.get("path_T", 0.0) for t in self.cl.cost_new.terms], default=0.0)

    def nib_paper(self):
        """名义笔尖在(规划的)纸面坐标的位置,mm。只用关节角。"""
        p, R = self.cl.tcp()
        f = self.cl.frames_world["surface:paper"]
        return (np.asarray(f["R"]).T @ (np.asarray(p) + np.asarray(R) @ self.point - np.asarray(f["p"]))) * 1000.0

    def _track(self) -> None:
        nib = self.nib_paper()
        for i, a, b in self.tracker.update(nib[:2], nib[2] < self.par.near_mm, nib[2] > 2 * self.par.near_mm):
            self.done_mm[i] = max(self.done_mm[i], float(b) * self.len_mm[i] / (len(self.tracker.tracks[i][1]) - 1))

    def _sub(self, raw, n: int, kinds: tuple, track: bool = True):
        """走 n 小段(每段 0.1 s),每段看一次请求;收到 kinds 里的就返回它。"""
        for _ in range(n):
            raw(None, cycles_per_window=SUB)
            if track:
                self._track()
            for m in self.poll():
                if m.get("action") in kinds:
                    return m
        return None

    def _terms_hold(self, p, R) -> dict:
        return {"intent": "抬笔暂停", "done": False, "terms": [
            {"id": "reach", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x", "y", "z"], "mode": "target", "target": [float(x) for x in p],
             "sigma": 0.004, "weight": 3, "profile": "ramp_from_current", "t_ramp": 0.4},
            {"id": "speed_limit", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": float(self.c["lift_speed_mps"]), "sigma": 0.01, "penalty": "hard"},
            {"id": "ori", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target", "target": quat_wxyz(R).tolist(), "sigma": 0.03, "weight": 5}]}

    def _lift(self, raw) -> None:
        p, R = self.cl.tcp()
        n = np.asarray(self.cl.frames_world["surface:paper"]["R"])[:, 2]
        up = np.asarray(p) + n * float(self.c["lift_m"])
        rec = raw(self._terms_hold(up, np.asarray(R)), cycles_per_window=SUB)
        if not rec["accepted"]:
            raise RuntimeError(f"抬笔的规格没被采用:{rec['reason']}")
        for _ in range(30):                                            # 最多 3 s;到位并停稳就往下走
            raw(None, cycles_per_window=SUB)
            if np.linalg.norm(np.asarray(self.cl.tcp()[0]) - up) < 0.003 and np.linalg.norm(self.cl.log["v"][-1][:3]) < 0.01:
                break

    def _remaining(self) -> list:
        """还没写的:停下的那一笔从停处(往回重叠一点)到笔尾,加上后面各笔。"""
        out, i0 = [], self.tracker.i
        for i in range(i0, len(self.strokes)):
            s0 = max(0.0, self.done_mm[i] - 1000 * self.c["overlap_m"]) if i == i0 and self.tracker.j >= 0 else 0.0
            if self.len_mm[i] - s0 > 1000 * self.c["overlap_m"] + 1.0:
                out.append([i, round(s0, 2), round(self.len_mm[i], 2)])
        return out

    def _run(self, raw, segments: list, state: str) -> str:
        """写这几段。返回 done / pause / abort / trip。"""
        pieces = [cut(self.strokes[int(i)] * 1000, s0, s1) / 1000 for i, s0, s1 in segments]
        wp, spd, _ = S.pen_path(pieces, **self.pen_kw)
        main = self.cl.paths["write"]
        wp[:, 2] += float(main["waypoints"][:, 2].max() - self.pen_kw.get("hover", 0.010) - self.pen_kw.get("tip_radius", 0.0))   # 碰纸标定量到的纸面高度
        self.cl.paths["repair"] = {"waypoints": wp, "speed": spd, "frame": main["frame"], "accel": main["accel"]}
        spec = copy.deepcopy(self.spec)
        spec["intent"] = "补写" if state == "repairing" else "接着写"
        self._write_term(spec)["path"] = "repair"
        trips = len(self.cl.guard_trips)
        self.report(state, segments=[[int(i), float(a), float(b)] for i, a, b in segments])
        rec = raw(spec, cycles_per_window=SUB)
        if not rec["accepted"]:
            raise RuntimeError(f"{spec['intent']}的规格没被采用:{rec['reason']}")
        n = int(math.ceil(self._path_T() / (SUB * self.cl.mppi.dt))) + 5
        for _ in range(n):
            cmd = self._sub(raw, 1, ("abort",) if state == "repairing" else ("pause", "abort"), track=state != "repairing")
            if len(self.cl.guard_trips) > trips:
                return "trip"
            if cmd is not None:
                self._last = cmd
                return cmd["action"]
        return "done"

    def _wait(self, raw, kinds: tuple, timeout: float):
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            m = self._sub(raw, 1, kinds, track=False)
            if m is not None:
                return m
        return None

    # ───────────────────────────────── 停止 / 开写前的检查
    def _check_stop(self) -> None:
        for m in self.poll():
            if m.get("action") == "stop":
                self._stop(None, m)
            self.inbox.append(m)

    def _stop(self, raw, m: dict) -> None:
        """停在现在的位置:先发一份「保持现在的位姿」,等手臂停稳,再结束(结束时桥接原地保持)。"""
        if raw is not None:
            p, R = self.cl.tcp()
            raw(self._terms_hold(np.asarray(p), np.asarray(R)), cycles_per_window=SUB)
            for _ in range(10):
                raw(None, cycles_per_window=SUB)
                if np.linalg.norm(self.cl.log["v"][-1][:3]) < 0.005:
                    break
        self.stopped = {k: v for k, v in m.items() if k not in ("action", "id")}
        self.report("stopped", cause=m.get("cause"), text=m.get("text"), evidence=m.get("evidence"))
        what = f"笔抓歪了 {m.get('tilt_deg')}°(允许 {m.get('limit_deg')}°)" if m.get("cause") == "pen_tilted" else f"第 {m.get('stroke', 0) + 1} 笔缺 {m.get('missing', 0):.0%},原因 {m.get('cause')}"
        print(f"   [停止] t={self.cl.t:5.1f}s 阶段 {self.cl.phase_now}:{what}\n          证据:{m.get('evidence') or '(监控没有给)'}", flush=True)
        raise StoppedByMonitor(what)

    def _gate(self, raw) -> None:
        p, R = self.cl.tcp()
        raw(self._terms_hold(np.asarray(p), np.asarray(R)), cycles_per_window=SUB)
        self.report("gate")
        m = self._sub(raw, max(1, int(self.c["gate_timeout_s"] / (SUB * self.cl.mppi.dt))), ("go", "stop", "need_human", "abort"), track=False)
        if m is not None and m["action"] == "go":
            self.gate_ok = True
            print(f"   [开写前检查] 笔的方向正常(偏 {m.get('tilt_deg')}°,允许 {m.get('limit_deg')}°)", flush=True)
            return
        if m is not None and m["action"] == "stop":
            self._stop(raw, m)
        why = (m or {}).get("text") or "监控没有回答开写前的检查"
        self.report("waiting_human", text=why, cause=(m or {}).get("cause"))
        print(f"   [等人] {why}。没有落笔,机械臂保持不动。看过没问题:tools/send_action.py resume;不写了:abort(最多等 {self.c['human_timeout_s']:g} s)", flush=True)
        m = self._wait(raw, ("resume", "abort", "stop"), self.c["human_timeout_s"])
        if m is None or m["action"] != "resume":
            self._stop(raw, {"cause": (m or {}).get("cause") or "gate", "text": why, **(m or {})})
        self.gate_ok = True

    # ───────────────────────────────── 处理一次暂停,直到这个字写完、或者放弃
    def _service(self, raw, cmd) -> None:
        final, human = cmd is None, None
        if final and not self.monitor_alive():                         # 没有监控就没人复查:和原来一样直接结束
            self.active, self.skip = False, True
            self.report("finished", checked=False)
            return
        while True:
            if cmd is not None and cmd["action"] == "stop":
                self._stop(raw, cmd)
            if cmd is not None and cmd["action"] == "abort":
                self.aborted = cmd.get("text") or "收到 abort"
                break
            if cmd is not None:
                self.n_pauses += 1
                print(f"   [暂停] t={self.cl.t:5.1f}s 第 {cmd.get('stroke', 0) + 1} 笔缺 {cmd.get('missing', 0):.0%}({cmd.get('missing_mm', 0)} mm),原因 {cmd.get('cause')}:抬笔 {self.c['lift_m'] * 100:g} cm", flush=True)
            self._lift(raw)
            self.report("held", id=None if cmd is None else cmd.get("id"), final=final, **({"trip": True} if human == "trip" else {}))
            ans = None
            if human != "trip" and self.n_pauses <= self.c["max_pauses"]:
                ans = self._wait(raw, ("resume", "repair", "need_human", "abort", "stop"), self.c["verdict_timeout_s"])
                if ans is not None and ans["action"] == "stop":
                    self._stop(raw, ans)
            if ans is None or ans["action"] == "need_human":
                why = (ans or {}).get("text") or ("补写时触发了接触保护" if human == "trip" else "暂停次数太多" if self.n_pauses > self.c["max_pauses"] else "监控没有回话")
                self.report("waiting_human", text=why, ask_vlm=bool((ans or {}).get("ask_vlm")), cause=(ans or {}).get("cause"))
                print(f"   [等人] {why}。机械臂保持不动。处理好后运行 tools/send_action.py resume / repair / abort(最多等 {self.c['human_timeout_s']:g} s)", flush=True)
                segs = (ans or {}).get("segments") or []
                ans = self._wait(raw, ("resume", "repair", "abort"), self.c["human_timeout_s"])
                if ans is None:
                    ans = {"action": "abort", "text": f"等了 {self.c['human_timeout_s']:g} s 没有人回答"}
                elif ans["action"] == "repair" and not ans.get("segments"):
                    ans = {**ans, "segments": segs}
            human = None
            print(f"   [{ {'resume': '接着写' if not final else '检查通过', 'repair': '补写', 'abort': '放弃'}[ans['action']] }] "
                  + (f"{ans.get('segments')}" if ans["action"] == "repair" else ans.get("text") or ""), flush=True)
            if ans["action"] == "abort":
                cmd = ans
                continue
            if ans["action"] == "repair" and ans.get("segments"):
                r = self._run(raw, ans["segments"], "repairing")
                if r == "abort":
                    cmd = self._last
                    continue
                human = "trip" if r == "trip" else None
                cmd = None
                continue                                               # 抬笔、回报 held,等监控复查
            rest = [] if final else self._remaining()
            if not rest:
                if final:
                    self.report("finished", checked=True)
                    break
                final, cmd = True, None
                continue
            r = self._run(raw, rest, "writing")
            final, cmd = r == "done", self._last if r in ("pause", "abort") else None
            human = "trip" if r == "trip" else None
        if self.aborted:
            self.report("aborted", text=self.aborted)
        self.active, self.skip = False, True

    def summary(self) -> dict:
        return {"pauses": self.n_pauses, "aborted": self.aborted, "stopped": self.stopped, "log": self.log}
