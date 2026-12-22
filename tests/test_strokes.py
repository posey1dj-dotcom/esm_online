"""python -m pytest tests -q      (numpy only)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esm_online.strokes import PenGate, RepairSupervisor, StrokeMonitor, StrokeParams, cut, resample  # noqa: E402

CROSS = [[[-25, 0], [25, 0]], [[0, 25], [0, -25]]]           # 十, mm
V = 1.4                                                      # mm per frame (14 mm/s at 10 Hz)


class World:
    """A pen that writes the planned strokes; ink(i, s) says whether it leaves ink there; ink is seen once the nib is 7 mm away or lifted."""

    def __init__(self, strokes=CROSS, ink=lambda i, s: True, contact=True, shift=(0.0, 0.0), par=None):
        self.mon = StrokeMonitor(strokes, par or StrokeParams()); self.sup = RepairSupervisor(self.mon)
        self.strokes, self.ink, self.contact, self.shift = strokes, ink, contact, np.array(shift, float)
        self.t, self.dots, self.given, self.msgs, self.hidden = 0.0, np.zeros((0, 2)), np.zeros(0, bool), [], False

    def frame(self, xy, h, writes):
        self.t += 0.1; down = h < 1.0
        if down and writes:
            self.dots = np.vstack([self.dots, np.tile(np.asarray(xy) + self.shift, (5, 1))]); self.given = np.r_[self.given, np.zeros(5, bool)]
        vis = np.ones(len(self.dots), bool) if not down else np.linalg.norm(self.dots - xy, axis=1) > 7
        new = vis & ~self.given & (not (self.hidden and down)); self.given |= new
        see = np.ones(len(self.mon.P), bool) if not down else np.linalg.norm(self.mon.P - xy, axis=1) > 7
        self.mon.update(self.t, xy, h, down and self.contact, self.dots[new], see, float(np.linalg.norm(self.shift)))
        m = self.sup.step(self.t)
        if m:
            self.msgs.append(m)
        return m

    def write(self, segments, stop_on=("pause",)):
        for i, s0, s1 in segments:
            p = cut(self.strokes[i], s0, s1); P, S, _ = resample(p, V)
            for h in (10, 5, 2):
                self.frame(P[0], h, False)
            for xy, s in zip(P, S):
                m = self.frame(xy, 0.0, self.ink(i, s0 + s))
                if m and m["action"] in stop_on:
                    self.last = (xy, i, s0 + s); return m
            for h in (5, 10, 20):
                self.frame(P[-1], h, False)
        self.last = (P[-1], i, s1); return None

    def hold(self, final=False, n=40):
        self.sup.on_exec({"state": "held", "final": final}, self.t)
        for _ in range(n):
            m = self.frame(self.last[0], 20.0, False)
            if m:
                return m


ALL = [[0, 0, 50], [1, 0, 50]]


def test_normal_writing_is_never_paused_and_passes_the_last_check():
    w = World(); assert w.write(ALL) is None
    assert w.hold(final=True)["action"] == "resume"
    assert all(s["inked"] > 0.95 and s["passed"] == 1.0 for s in w.mon.stroke_state())


def test_dry_pen_is_paused_rewritten_and_resumed():
    w = World(ink=lambda i, s: not (i == 0 and s > 20)); m = w.write(ALL)
    assert m["stroke"] == 0 and m["cause"] == "no_ink" and m["missing"] >= 0.10
    assert w.last[2] - 20 < 7 + 0.5 * 14 + 8                          # stopped within the blind disc + ~1 s of writing
    r = w.hold(); assert r["action"] == "repair"
    (i, a, b), = r["segments"]; assert i == 0 and a <= 20.5 and b >= w.last[2] - 1.5
    w.ink = lambda i, s: True
    w.sup.on_exec({"state": "repairing", "segments": r["segments"]}, w.t); w.write(r["segments"]); assert w.hold()["action"] == "resume"
    w.sup.on_exec({"state": "writing"}, w.t); assert w.write([[0, b, 50], [1, 0, 50]]) is None
    assert w.hold(final=True)["action"] == "resume"


def test_second_failure_goes_to_a_person_not_to_a_third_try():
    w = World(ink=lambda i, s: s < 20); w.write(ALL); r = w.hold()
    w.sup.on_exec({"state": "repairing", "segments": r["segments"]}, w.t); w.write(r["segments"]); m = w.hold()
    assert m["action"] == "need_human" and m["cause"] == "no_ink" and m["ask_vlm"] is False


def test_nib_above_the_paper():
    w = World(ink=lambda i, s: False, contact=False); assert w.write(ALL)["cause"] == "no_contact"


def test_moved_paper_is_not_rewritten():
    w = World(shift=(0.0, 8.0)); w.write(ALL); m = w.hold()
    assert m["action"] == "need_human" and m["cause"] == "paper_moved" and m["ask_vlm"] is True


def test_false_alarm_is_cleared_by_the_second_look():
    w = World(); w.hidden = True; assert w.write(ALL)["action"] == "pause"
    w.hidden = False; assert w.hold()["action"] == "resume"


def test_short_gap_is_ignored():
    w = World(ink=lambda i, s: not 20 < s < 22); assert w.write(ALL) is None


def test_missing_end_of_the_last_stroke_is_found_by_the_last_check():
    w = World(ink=lambda i, s: not (i == 1 and s > 44)); assert w.write(ALL) is None
    m = w.hold(final=True); assert m["action"] == "repair" and m["segments"][0][0] == 1


def test_pause_is_repeated_when_the_executor_does_not_answer():
    w = World(ink=lambda i, s: False); w.write(ALL)
    for _ in range(25):
        w.frame(w.last[0], 0.0, False)
    assert w.msgs[-1]["action"] == "pause" and w.msgs[-1].get("repeated")


def test_moved_pen_goes_to_a_person_but_never_pauses_by_itself():
    w = World(shift=(8.0, 0.0)); upd = w.mon.update
    w.mon.update = lambda t, xy, h, c, m, v, s: upd(t, xy, h, c, m, v, 0.0, 8.0)
    w.write(ALL); m = w.hold(); assert m["action"] == "need_human" and m["cause"] == "pen_moved"
    w = World(); upd2 = w.mon.update; w.mon.update = lambda t, xy, h, c, m, v, s: upd2(t, xy, h, c, m, v, 0.0, 8.0)
    assert w.write(ALL) is None


def test_a_blind_camera_is_reported_and_never_passes_the_last_check():
    w = World(); upd = w.mon.update
    w.mon.update = lambda t, xy, h, c, m, v, s: upd(t, xy, h, c, np.zeros((0, 2)), np.zeros(len(v), bool), s)
    assert w.write(ALL) is None                                    # nothing seen, nothing claimed to be missing
    m = w.hold(final=True); assert m["action"] == "need_human" and m["cause"] == "not_visible" and m["unseen"] > 0.9


def test_pen_gate():
    g = PenGate(5.0); out = [g.step(0.1 * k, 9.5) for k in range(6)]; assert out[4][0] == "stop" and out[4][1]["cause"] == "pen_tilted" and out[5] is None      # at once, without being asked
    g = PenGate(5.0); assert all(g.step(0.1 * k, 1.0) is None for k in range(20)); g.ask(2.0); assert g.step(2.0, 1.0)[0] == "go"                                 # straight pen: only when asked
    g = PenGate(5.0); assert all(g.step(0.1 * k, d) is None for k, d in enumerate([9, 1, 9, 1, 9, 1, 9]))                                                         # single wild values do not stop
    g = PenGate(5.0); g.ask(0.0); assert g.step(1.0, None) is None and g.step(3.2, None)[0] == "need_human"                                                       # pen not visible


def test_stop_only_ends_after_the_second_look():
    w = World(ink=lambda i, s: False, par=StrokeParams(stop_only=True)); assert w.write(ALL)["action"] == "pause"
    m = w.hold(); assert m["action"] == "stop" and m["cause"] == "no_ink" and w.hold(n=5) is None
