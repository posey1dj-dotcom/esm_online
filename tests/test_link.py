"""Executor side link (executor/franka_cost_layers/esm_link.py): requests arrive through ROS (stubbed) and through the jsonl file. Needs mujoco + torch."""
import json, sys, time, types
from pathlib import Path

import pytest

pytest.importorskip("mujoco"); pytest.importorskip("torch")
EX = Path(__file__).resolve().parents[1] / "executor" / "franka_cost_layers"
sys.path.insert(0, str(EX))


def test_jsonl_requests(tmp_path):
    from esm_link import EsmLink
    ln = EsmLink("jsonl", jsonl=str(tmp_path / "m.jsonl")); f = open(tmp_path / "m.actions.jsonl", "a")
    assert ln.poll_actions() == []
    f.write('{"action": "pause", "id": 1}\n{"action": "res'); f.flush(); assert [m["action"] for m in ln.poll_actions()] == ["pause"]   # half a line waits
    f.write('ume"}\nnot json\n[1]\n{"no": 1}\n'); f.flush(); assert [m["action"] for m in ln.poll_actions()] == ["resume"]                 # rubbish is dropped
    ln.exec_state({"state": "held", "id": 1}); ln.close()
    d = json.loads((tmp_path / "m.jsonl").read_text().splitlines()[-1]); assert d["topic"] == "/esm/exec" and json.loads(d["data"])["state"] == "held"


def test_ros_requests_are_received_in_the_background(monkeypatch):
    subs, pending = {}, []

    class Msg:
        def __init__(self, data): self.data = data

    class Node:
        def create_publisher(self, *a): return types.SimpleNamespace(publish=lambda m: None)
        def create_subscription(self, typ, topic, cb, q): subs[topic] = cb
        def destroy_node(self): pass

    class Exec:
        def add_node(self, n): pass
        def spin_once(self, timeout_sec=0):
            time.sleep(0.005)
            while pending:
                subs["/esm/action"](Msg(pending.pop(0)))
    for name, k in (("rclpy", dict(ok=lambda: True, init=lambda: None, create_node=lambda n: Node())), ("rclpy.executors", dict(SingleThreadedExecutor=Exec)), ("std_msgs", {}), ("std_msgs.msg", dict(String=Msg))):
        m = types.ModuleType(name); m.__dict__.update(k); monkeypatch.setitem(sys.modules, name, m)
    from esm_link import EsmLink
    ln = EsmLink("ros2"); pending.append('{"action": "alive"}'); pending.append('{"action": "pause"}'); time.sleep(0.1)
    assert [m["action"] for m in ln.poll_actions()] == ["alive", "pause"] and ln.poll_actions() == []
    ln.close(); assert not ln._spin.is_alive()
