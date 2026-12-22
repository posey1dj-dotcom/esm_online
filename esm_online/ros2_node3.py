"""ROS2 node for the three-camera set-up (wrist D435 + ZED 2i + ZED Mini): per-stroke completion, pause / rewrite requests, ESM rules.

    python -m esm_online.ros2_node3 --ros-args -p config:=/path/to/config3.yaml          (template: config.three_cams.example.yaml)

Inputs   cameras: rgb + depth aligned to it + camera_info of every camera in the config; robot state; /esm/episode, /esm/phase, /esm/spec
         (as ros2_node.py); /esm/exec (what the executor is doing: writing / held / repairing / ...); /esm/action (only to see what a person sent)
Outputs  /esm/action   requests to the executor (strokes.py) and, twice a second while every camera and the robot state are fresh,
                       {"action": "alive"} -- the executor does not start writing without it
         /esm/alarm    ESM rule alarms, as before (information only, they do not stop the arm)
         /esm/evidence JSON (folder, cause, numbers) and /esm/evidence/image/compressed: the marked picture of every pause / stop
         /esm/status   per frame: detections, strokes, timing
         <log_dir>/<episode>.jsonl and optional image snapshots.
strokes.act: false = watch and log only, send no requests (use it for the first real runs and for the normal episodes used in calibration)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image, JointState
from std_msgs.msg import String

from .ros2_node import _field, _force_from, _msg_type, _pose_from, _T
from .three_cams import Session, check_cameras


class EsmNode3(Node):
    def __init__(self):
        super().__init__("esm_monitor3")
        self.declare_parameter("config", "")
        cfg = yaml.safe_load(Path(self.get_parameter("config").value).read_text(encoding="utf-8"))
        self.cfg, self.bridge, self.latest, self.sess, self.phase, self.t0 = cfg, CvBridge(), {}, None, None, None
        st = dict(cfg.get("strokes") or {}); self.act = bool(st.pop("act", False)); self.scfg = {**cfg, "strokes": st}
        self.roles = check_cameras(cfg["cameras"]); tp = cfg["topics"]
        self.used = sorted({n for ns in self.roles.values() for n in ns})                   # cameras a frame needs; the others are only recorded
        for n, c in cfg["cameras"].items():
            for kind, typ in (("rgb", Image), ("depth", Image), ("info", CameraInfo)):
                self.create_subscription(typ, c[kind], lambda m, k=f"{n}_{kind}": self._store(k, m), qos_profile_sensor_data)
        rs = cfg["robot_state"]
        self.create_subscription(_msg_type(rs["type"]), tp["robot_state"], lambda m: self._store("robot", m), qos_profile_sensor_data)
        self.grip_from_state = cfg.get("gripper", {}).get("source", "robot_state") == "robot_state"
        if not self.grip_from_state:
            self.create_subscription(JointState, tp["gripper"], lambda m: self._store("gripper", m), qos_profile_sensor_data)
        for name, cb in (("phase", self._on_phase), ("spec", self._on_spec), ("episode", self._on_episode), ("exec", self._on_exec), ("action", self._on_action)):
            self.create_subscription(String, tp.get(name, f"/esm/{name}"), cb, 10)
        self.pub = {k: self.create_publisher(String, tp.get(k, f"/esm/{k}"), 10) for k in ("action", "alarm", "status", "evidence")}
        self.pub_img = self.create_publisher(CompressedImage, tp.get("evidence_image", "/esm/evidence/image/compressed"), 10)
        self.create_timer(1.0 / float(cfg.get("rate_hz", 10.0)), self._tick)
        self.create_timer(0.5, self._alive)
        self.get_logger().info(f"ready ({'requests on' if self.act else 'watch only: no requests are sent'}); roles {self.roles}; waiting for /esm/episode start")

    def _store(self, k, m):
        self.latest[k] = (m, time.monotonic())

    def _send(self, topic, d):
        self.pub[topic].publish(String(data=json.dumps(d, ensure_ascii=False, default=float)))

    def _now(self):
        return time.monotonic() - self.t0

    def _stale(self, robot=True):
        now, lim = time.monotonic(), float(self.cfg.get("max_age_s", 0.2))
        need = [f"{n}_{k}" for n in self.used for k in ("rgb", "depth")] + (["robot"] if robot else []) + ([] if self.grip_from_state else ["gripper"])
        return [k for k in need if k not in self.latest or now - self.latest[k][1] > lim]

    def _alive(self):
        """Heartbeat only while the monitor can really see: every camera that has a role is fresh and calibrated. The robot state is
        relayed by the executor and starts with the episode, so it is not required before that."""
        if self.act and not self._stale(robot=self.sess is not None) and all(f"{n}_info" in self.latest for n in self.used):
            self._send("action", {"action": "alive"})

    # ---------------- messages
    def _on_phase(self, m):
        self.phase = m.data.strip()
        if self.sess:
            self.sess.on_phase(self.phase)

    def _on_spec(self, m):
        if self.sess:
            self.sess.on_spec(json.loads(m.data), self._now())

    def _on_exec(self, m):
        if self.sess:
            self.sess.on_exec(json.loads(m.data), self._now())

    def _on_action(self, m):
        d = json.loads(m.data)
        if self.sess and d.get("source") == "human":
            self.sess.on_human(d, self._now())

    def _on_episode(self, m):
        d = json.loads(m.data)
        if d.get("cmd") == "stop":
            self._close(); return
        if d.get("cmd") != "start":
            return
        self._close()
        miss = [n for n in self.used if f"{n}_info" not in self.latest]
        if miss:
            self.get_logger().error(f"no camera_info from {miss}; episode not started"); return
        ex = yaml.safe_load(Path(self.cfg["extrinsics"]).read_text(encoding="utf-8")); T = {}
        for n in self.used:
            key = f"T_{'base' if self.cfg['cameras'][n]['mount'] == 'base' else 'ee'}_{n}"
            if key not in ex:
                self.get_logger().error(f"{key} is missing in {self.cfg['extrinsics']}; episode not started"); return
            T[n] = _T(ex[key])
        K = {n: np.asarray(self.latest[f"{n}_info"][0].k, float).reshape(3, 3) for n in self.used}
        self.t0 = time.monotonic(); self.sess = Session(self.scfg, K, T, d); self.sess.on_phase(self.phase)
        self.get_logger().info(f"episode {self.sess.name} started")

    def _close(self):
        if self.sess:
            self.sess.close(); self.get_logger().info(f"episode {self.sess.name} closed: {self.sess.mon.stroke_state()}")
            self.sess = None

    # ---------------- one frame
    def _image(self, n):
        rgb = self.bridge.imgmsg_to_cv2(self.latest[f"{n}_rgb"][0], "rgb8")
        d = self.bridge.imgmsg_to_cv2(self.latest[f"{n}_depth"][0]).astype(np.float32) * float(self.cfg["cameras"][n].get("depth_scale", 1.0))
        d[~np.isfinite(d)] = 0.0
        if d.shape[:2] != rgb.shape[:2]:
            raise RuntimeError(f"{n}: depth {d.shape[:2]} is not aligned to colour {rgb.shape[:2]}")
        return rgb, d

    def _evidence(self, a):
        """The marked picture of a pause / stop goes out on a topic too (rqt_image_view), so that it is seen where the operator is."""
        d = Path(a["evidence"]); f = d / ("second_look.jpg" if (d / "second_look.jpg").exists() else "alarm.jpg")
        self._send("evidence", {"folder": str(d), "image": str(f), **json.loads((d / "evidence.json").read_text(encoding="utf-8"))})
        if f.exists():
            m = CompressedImage(); m.format = "jpeg"; m.data = f.read_bytes(); self.pub_img.publish(m)
        self.get_logger().warn(f"evidence: {d}")

    def _tick(self):
        if self.sess is None or self.sess.phase is None:
            return
        stale = self._stale()
        if stale:
            self._send("status", {"t": self._now(), "skipped": True, "stale": stale}); return
        rs = self.cfg["robot_state"]; rm = self.latest["robot"][0]
        R, p = _pose_from(_field(rm, rs["ee_pose_field"])); F = _force_from(_field(rm, rs["force_field"]))
        if self.grip_from_state:
            width = float(_field(rm, self.cfg.get("gripper", {}).get("width_field", "width")))
        else:
            g = self.latest["gripper"][0]; width = float(sum(x for n, x in zip(g.name, g.position) if any(s in n for s in self.cfg["gripper"]["finger_joint_substrings"])))
        imgs = {n: self._image(n) for n in self.used}
        out = self.sess.step(self._now(), imgs, R, p, F, width, self.cfg.get("tcp_in_ee_m", (0.0, 0.0, 0.0)))
        for e in out["alarms"]:
            self._send("alarm", e); self.get_logger().warn(f"ALARM {e['rule']} at t={e['t_raise']:.2f}s (r={e['r_raise']:.4g}, tau={e['tau']:.4g})")
        if out["action"]:
            a = out["action"]
            if self.act:
                self._send("action", a)
            if a.get("evidence"):
                self._evidence(a)
            self.get_logger().warn(f"{'REQUEST' if self.act else 'would request'} {a['action']} stroke {a.get('stroke', '-')} missing {a.get('missing', 0):.0%} cause {a.get('cause', '-')}")
        self._send("status", out["status"])
        se = int(self.cfg.get("save_images_every", 0))
        if se and self.sess.k % se == 0:
            d = Path(self.cfg["log_dir"]) / f"{self.sess.name}_img"; d.mkdir(parents=True, exist_ok=True)
            for n in self.cfg["cameras"]:
                if f"{n}_rgb" in self.latest:
                    im = self.bridge.imgmsg_to_cv2(self.latest[f"{n}_rgb"][0], "bgr8")
                    cv2.imwrite(str(d / f"{self.sess.k:05d}_{n}.jpg"), im)


def main():
    rclpy.init(); node = EsmNode3()
    try:
        rclpy.spin(node)
    finally:
        node._close(); node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
