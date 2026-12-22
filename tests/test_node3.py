"""The three-camera node and the executor link against stub ROS modules: topics, message formats, heartbeat, request on / off.
No images are interpreted here (the session is replaced); tools/sim_three_cams.py tests that part."""
import json, sys, types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT)]


class Msg:
    def __init__(self, **k):
        self.__dict__.update(k)


class StubNode:
    def __init__(self, name):
        self.subs, self.pubs, self.timers = {}, {}, []

    def declare_parameter(self, k, v): pass
    def get_parameter(self, k): return Msg(value=StubNode.config)
    def create_subscription(self, typ, topic, cb, qos): self.subs[topic] = cb
    def create_publisher(self, typ, topic, qos):
        sent = self.pubs.setdefault(topic, []); return Msg(publish=lambda m: sent.append(json.loads(m.data) if isinstance(m.data, str) else m.data))
    def create_timer(self, dt, cb): self.timers.append(cb)
    def get_logger(self): return Msg(info=lambda s: None, warn=lambda s: None, error=lambda s: errors.append(s))
    def destroy_node(self): pass


errors = []


@pytest.fixture()
def ros(monkeypatch):
    def mod(name, **k):
        m = types.ModuleType(name); m.__dict__.update(k); monkeypatch.setitem(sys.modules, name, m); return m
    mod("rclpy", init=lambda: None, ok=lambda: True, shutdown=lambda: None, create_node=lambda n: StubNode(n)); mod("rclpy.node", Node=StubNode); mod("rclpy.qos", qos_profile_sensor_data=10)
    mod("sensor_msgs"); mod("sensor_msgs.msg", CameraInfo=Msg, CompressedImage=Msg, Image=Msg, JointState=Msg); mod("std_msgs"); mod("std_msgs.msg", String=Msg)
    mod("cv_bridge", CvBridge=lambda: Msg(imgmsg_to_cv2=lambda m, enc=None: m.a))
    for m in ("esm_online.ros2_node", "esm_online.ros2_node3"):
        monkeypatch.delitem(sys.modules, m, raising=False)
    errors.clear(); yield


def make(tmp_path, act):
    import yaml
    cfg = yaml.safe_load((ROOT / "config.three_cams.example.yaml").read_text(encoding="utf-8"))
    cfg["strokes"]["act"] = act; cfg["log_dir"] = str(tmp_path); cfg["save_images_every"] = 0; cfg["extrinsics"] = str(tmp_path / "ex.yaml")
    T = np.eye(4).tolist(); (tmp_path / "ex.yaml").write_text(yaml.safe_dump({"T_base_zedmini": T, "T_base_zed2i": T}))
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True)); StubNode.config = str(tmp_path / "c.yaml")
    from esm_online.ros2_node3 import EsmNode3
    return EsmNode3(), cfg


def feed(n, cfg, robot=True):
    for c in cfg["cameras"].values():
        n.subs[c["rgb"]](Msg(a=np.zeros((48, 64, 3), np.uint8))); n.subs[c["depth"]](Msg(a=np.ones((48, 64), np.float32))); n.subs[c["info"]](Msg(k=[60.0, 0, 32, 0, 60.0, 24, 0, 0, 1]))
    if robot:
        n.subs["/esm/robot_state"](Msg(data=json.dumps({"T_ee": np.eye(4).ravel(order="F").tolist(), "F_ext": [0] * 6, "width": 0.016})))


def test_heartbeat_only_when_requests_are_on_and_cameras_are_fresh(ros, tmp_path):
    n, cfg = make(tmp_path, True); alive = n.timers[1]
    alive(); assert n.pubs["/esm/action"] == []
    feed(n, cfg, robot=False); alive(); assert n.pubs["/esm/action"] == [{"action": "alive"}]
    n.latest["zed2i_depth"] = (n.latest["zed2i_depth"][0], -10.0); alive(); assert len(n.pubs["/esm/action"]) == 1       # one dead camera: no heartbeat
    n2, cfg2 = make(tmp_path, False); feed(n2, cfg2); n2.timers[1](); assert n2.pubs["/esm/action"] == []


@pytest.mark.parametrize("act", [True, False])
def test_episode_runs_and_requests_are_sent_only_when_on(ros, tmp_path, act):
    n, cfg = make(tmp_path, act); feed(n, cfg)
    n.subs["/esm/episode"](Msg(data=json.dumps({"cmd": "start", "name": "e1", "path_mm": [[[-20, 0], [20, 0]]], "surface_z": 0.0}))); assert not errors and n.sess
    n.subs["/esm/phase"](Msg(data="write")); n.subs["/esm/exec"](Msg(data=json.dumps({"state": "writing"})))
    n.subs["/esm/spec"](Msg(data=json.dumps({"phase": "write", "spec": {"terms": [{"id": "write", "attr": "pos", "profile": "path", "path": "write", "frame": "surface:paper", "point": [0, 0, 0]}]},
                                             "frames_world": {"surface:paper": {"p": [0, 0, 0], "R": np.eye(3).tolist()}}})))
    feed(n, cfg); n.timers[0]()                                         # fresh messages (old ones are skipped by design); a real frame through the real session (blank images)
    st = n.pubs["/esm/status"][-1]; assert st["phase"] == "write" and st["paper_ok"] is False and "ms_total" in st
    n.sess.sup.step = lambda t: {"id": 1, "action": "pause", "stroke": 0, "missing": 0.2, "cause": "no_ink"}
    n.sess.point = np.zeros(3); feed(n, cfg); n.timers[0](); assert (n.pubs["/esm/action"] == [{"id": 1, "action": "pause", "stroke": 0, "missing": 0.2, "cause": "no_ink"}]) == act
    n.subs["/esm/episode"](Msg(data=json.dumps({"cmd": "stop"}))); assert n.sess is None
    kinds = [json.loads(x)["type"] for x in (tmp_path / "e1.jsonl").read_text(encoding="utf-8").splitlines()]
    assert kinds[0] == "meta" and "spec" in kinds and "exec" in kinds and kinds.count("frame") == 2 and kinds[-1] == "strokes"


def test_missing_extrinsics_stop_the_episode(ros, tmp_path):
    n, cfg = make(tmp_path, True); feed(n, cfg); (tmp_path / "ex.yaml").write_text("{}")
    n.subs["/esm/episode"](Msg(data=json.dumps({"cmd": "start", "path_mm": [[[0, 0], [9, 0]]]}))); assert n.sess is None and "T_base_" in errors[-1]


def test_camera_roles_are_checked():
    from esm_online.three_cams import check_cameras
    ok = {"a": {"mount": "base", "roles": ["paper", "ink"]}, "b": {"mount": "base", "roles": ["pen"]}}
    assert check_cameras(ok)["ink"] == ["a"]
    for bad in ({"a": ok["a"]}, {**ok, "c": {"mount": "base", "roles": ["pen"]}}, {"a": {**ok["a"], "mount": "ee"}, "b": ok["b"]}, {"a": {"mount": "base", "roles": ["paper"]}, "b": ok["b"]}):
        with pytest.raises(ValueError):
            check_cameras(bad)


def test_evidence_is_published(ros, tmp_path):
    n, cfg = make(tmp_path, True); d = tmp_path / "ev"; d.mkdir(); (d / "evidence.json").write_text('{"cause": "no_ink"}'); (d / "alarm.jpg").write_bytes(b"jpg")
    n._evidence({"evidence": str(d)}); assert n.pubs["/esm/evidence"][-1]["cause"] == "no_ink" and n.pubs["/esm/evidence/image/compressed"][-1] == b"jpg"
