"""ROS2 node: online writing monitor = perception (ZED + wrist D405 + robot state) + the ESM rules, at a fixed rate.

    ros2 run ... / python -m esm_online.ros2_node --ros-args -p config:=/path/to/config.yaml

Inputs (topic names and message fields in the config):
  - ZED left colour + registered depth + camera_info; D405 colour + depth aligned to colour + camera_info;
  - robot state: EE pose (O_T_EE) and external force (O_F_ext_hat_K) -- franka_ros2 FrankaRobotState by default; or, when the robot is
    driven by the libfranka joint bridge (FCI taken, franka_ros2 cannot run), the JSON state the executor relays on /esm/robot_state
    (std_msgs/String, see executor/franka_cost_layers/real_write.py): {"T_ee": 16 floats column-major, "F_ext": O_F_ext_hat_K, "width": m};
  - gripper joint states (finger positions), or the width inside the relayed robot state (gripper.source: robot_state);
  - /esm/phase   std_msgs/String  "approach" | "grasp" | "lift" | "tilt" | "write" | "retreat"  (from your executor)
  - /esm/spec    std_msgs/String  JSON motion spec as in the sim traces: {"phase", "spec": {...}, "frames_world": {...}}
  - /esm/episode std_msgs/String  JSON {"cmd": "start", "name": ..., "path_mm": [[[x, y], ...], ...], "surface_z": ...} / {"cmd": "stop"}
Outputs:
  - /esm/alarm   std_msgs/String  JSON {"t", "rule", "r_raise", "tau", "episode"} for every raised rule event
  - /esm/status  std_msgs/String  JSON per frame: detection flags, timing (for finding bottlenecks)
  - <log_dir>/<episode>.jsonl  frame log (robot side + perception) for calibration and offline replay; optional image snapshots.
"""
from __future__ import annotations

import importlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from cv_bridge import CvBridge

from .core import EpisodeLog, Frame, OnlineMonitor
from .percep import Perception


def _msg_type(path):
    pkg, _, name = path.split("/")
    return getattr(importlib.import_module(f"{pkg}.msg"), name)


def _field(msg, dotted):
    """Dotted field of a ROS message; a std_msgs/String carrying JSON (the executor's relayed robot state) is read as a dict."""
    if isinstance(getattr(msg, "data", None), str):
        msg = json.loads(msg.data)
    for k in dotted.split("."):
        msg = msg[k] if isinstance(msg, dict) else getattr(msg, k)
    return msg


def _pose_from(v):
    """geometry_msgs Pose/PoseStamped or a 16-float column-major matrix -> (R, p)."""
    if hasattr(v, "pose"):
        v = v.pose
    if hasattr(v, "position"):
        q = v.orientation
        w, x, y, z = q.w, q.x, q.y, q.z
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        return R, np.array([v.position.x, v.position.y, v.position.z])
    T = np.asarray(v, float).reshape(4, 4, order="F")
    return T[:3, :3], T[:3, 3]


def _force_from(v):
    if hasattr(v, "wrench"):
        v = v.wrench
    if hasattr(v, "force"):
        return np.array([v.force.x, v.force.y, v.force.z])
    return np.asarray(v, float)[:3]


def _quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [w, x, y, z]


def _T(d):
    T = np.asarray(d, float).reshape(4, 4)
    return T[:3, :3], T[:3, 3]


class EsmNode(Node):
    def __init__(self):
        super().__init__("esm_monitor")
        self.declare_parameter("config", "")
        cfg = yaml.safe_load(Path(self.get_parameter("config").value).read_text(encoding="utf-8"))
        self.cfg, self.bridge = cfg, CvBridge()
        tp = cfg["topics"]
        self.latest = {}
        for key in ("zed_rgb", "zed_depth", "d405_rgb", "d405_depth"):
            self.create_subscription(Image, tp[key], lambda m, k=key: self._store(k, m), qos_profile_sensor_data)
        for key in ("zed_info", "d405_info"):
            self.create_subscription(CameraInfo, tp[key], lambda m, k=key: self._store(k, m), qos_profile_sensor_data)
        rs = cfg["robot_state"]
        self.create_subscription(_msg_type(rs["type"]), tp["robot_state"], lambda m: self._store("robot", m), qos_profile_sensor_data)
        self.grip_from_state = cfg.get("gripper", {}).get("source", "joint_states") == "robot_state"
        if not self.grip_from_state:
            self.create_subscription(JointState, tp["gripper"], lambda m: self._store("gripper", m), qos_profile_sensor_data)
        self.create_subscription(String, tp.get("phase", "/esm/phase"), self._on_phase, 10)
        self.create_subscription(String, tp.get("spec", "/esm/spec"), self._on_spec, 10)
        self.create_subscription(String, tp.get("episode", "/esm/episode"), self._on_episode, 10)
        self.pub_alarm = self.create_publisher(String, tp.get("alarm", "/esm/alarm"), 10)
        self.pub_status = self.create_publisher(String, tp.get("status", "/esm/status"), 10)
        self.phase, self.active, self.t0 = None, False, None
        self.mon = self.per = self.log = None
        self.create_timer(1.0 / float(cfg.get("rate_hz", 10.0)), self._tick)
        self.get_logger().info("esm_monitor ready; waiting for /esm/episode start")

    # ---------------- callbacks
    def _store(self, k, m):
        self.latest[k] = (m, time.monotonic())

    def _on_phase(self, m):
        self.phase = m.data.strip()

    def _on_spec(self, m):
        if not self.active:
            return
        s = json.loads(m.data); s.setdefault("t", self._now()); s.setdefault("phase", self.phase)
        if self.mon is not None:                 # record-only runs (no frozen file, used to collect normal episodes) have no monitor
            self.mon.add_spec(s)
        self.log.write({"type": "spec", **s})

    def _on_episode(self, m):
        d = json.loads(m.data)
        if d.get("cmd") == "start":
            self._start(d)
        elif d.get("cmd") == "stop":
            self._stop()

    def _now(self):
        return time.monotonic() - self.t0

    # ---------------- episode
    def _start(self, d):
        cfg = self.cfg
        if not all(k in self.latest for k in ("zed_info", "d405_info")):
            self.get_logger().error("no camera_info yet; episode not started"); return
        K = {n: np.asarray(self.latest[f"{n}_info"][0].k, float).reshape(3, 3) for n in ("zed", "d405")}
        ex = yaml.safe_load(Path(cfg["extrinsics"]).read_text(encoding="utf-8"))
        T_wz = _T(ex["T_base_zed"])              # OpenCV optical frame of the ZED left camera in the robot base frame
        T_hd = _T(ex["T_ee_d405"])               # OpenCV optical frame of the D405 colour camera in the EE frame (O_T_EE)
        pc, sz = cfg["paper"], float(d.get("surface_z", cfg["paper"]["surface_z"]))
        tags = {int(i): np.asarray(c, float) for i, c in pc["tags_mm"].items()}
        pen = cfg["pen"]
        hsv = {k: (tuple(v[0]), tuple(v[1])) for k, v in pen["hsv"].items()}
        self.per = Perception(K, T_wz, T_hd, tags, (pc["half_x_mm"] / 1000, pc["half_y_mm"] / 1000), sz, zed_err=(0, 0), d405_err=(0, 0),
                              force_noise=(0.0, 0.0, 5.0), pen_radius=pen["radius_m"], hsv=hsv, nib_x=pen["nib_x_m"], band_x=pen["band_x_m"],
                              contact_sign=float(cfg["contact"]["sign"]), contact_enter=float(cfg["contact"]["enter_N"]), contact_exit=float(cfg["contact"]["exit_N"]))
        self.per.paper_method = pc.get("method", "plane")
        name = d.get("name") or time.strftime("ep_%Y%m%d_%H%M%S")
        path_m = [np.asarray(s, float) / 1000.0 for s in d["path_mm"]]
        mc = cfg["monitor"]
        self.mon = OnlineMonitor(mc["frozen"], sz, path_m, c=mc.get("c"), lag=mc.get("lag"), name=name, nib_x=pen["nib_x_m"]) if mc.get("frozen") else None
        self.log = EpisodeLog(Path(cfg["log_dir"]) / f"{name}.jsonl", {"surface_z": sz, "path_mm": d["path_mm"], "nib_x": pen["nib_x_m"], "config": cfg,
                                                                        "frozen": mc.get("frozen"), "start_wall": time.time()})
        self.name, self.t0, self.k, self.active = name, time.monotonic(), 0, True
        self.get_logger().info(f"episode {name} started ({'monitoring' if self.mon else 'recording only'})")

    def _stop(self):
        if not self.active:
            return
        self.active = False
        if self.mon is not None:
            self.log.write({"type": "summary", "events": self.mon.events, "first": self.mon.first, "step_ms_median": float(np.median(self.mon.step_ms or [0]))})
        self.log.close()
        self.get_logger().info(f"episode {self.name} stopped; log written")

    # ---------------- one frame
    def _tick(self):
        if not self.active:
            return
        need = ("zed_rgb", "zed_depth", "d405_rgb", "d405_depth", "robot") + (() if self.grip_from_state else ("gripper",))
        now = time.monotonic()
        stale = [k for k in need if k not in self.latest or now - self.latest[k][1] > float(self.cfg.get("max_age_s", 0.2))]
        if stale or self.phase is None:
            self.pub_status.publish(String(data=json.dumps({"t": self._now(), "skipped": True, "stale": stale, "phase": self.phase})))
            return
        t0 = time.perf_counter()
        cfg = self.cfg
        zed_rgb = self.bridge.imgmsg_to_cv2(self.latest["zed_rgb"][0], "rgb8")
        zed_dep = self.bridge.imgmsg_to_cv2(self.latest["zed_depth"][0]).astype(np.float32) * float(cfg["depth_scale"]["zed"])
        d_rgb = self.bridge.imgmsg_to_cv2(self.latest["d405_rgb"][0], "rgb8")
        d_dep = self.bridge.imgmsg_to_cv2(self.latest["d405_depth"][0]).astype(np.float32) * float(cfg["depth_scale"]["d405"])
        zed_dep[~np.isfinite(zed_dep)] = 0; d_dep[~np.isfinite(d_dep)] = 0
        rs = cfg["robot_state"]
        R_ee, p_ee = _pose_from(_field(self.latest["robot"][0], rs["ee_pose_field"]))
        F = _force_from(_field(self.latest["robot"][0], rs["force_field"]))
        if self.grip_from_state:
            width = float(_field(self.latest["robot"][0], cfg["gripper"].get("width_field", "width")))
        else:
            g = self.latest["gripper"][0]
            width = float(sum(p for n, p in zip(g.name, g.position) if any(s in n for s in cfg["gripper"]["finger_joint_substrings"])))
        tcp_off = np.asarray(cfg.get("tcp_in_ee_m", [0, 0, 0]), float)
        p_tcp = p_ee + R_ee @ tcp_off
        t1 = time.perf_counter()
        P = self.per
        paper, pinfo = P.paper_pose(zed_rgb)
        pen, binfo = P.pen_in_hand(d_rgb, d_dep)
        paper_used = paper or P.last_paper
        nib_xy = None
        if pen is not None and paper_used is not None:
            nib_w = R_ee @ (pen[0] + P.nib_x * pen[1][:, 0]) + p_ee
            x, y, yaw = paper_used
            nib_xy = (Perception.paper_R(yaw).T @ (nib_w - np.array([x, y, P.surface_z])))[:2]
        marks = np.zeros((0, 2))
        if paper_used is not None and self.phase in ("write", "retreat"):
            T_wd = (R_ee @ P.T_hd[0], R_ee @ P.T_hd[1] + p_ee)
            obs = [("zed", *P.ink_obs("zed", zed_rgb, zed_dep, P.T_wz, paper_used, nib_xy, float(cfg["ink"]["tol_zed_m"]))),
                   ("d405", *P.ink_obs("d405", d_rgb, d_dep, T_wd, paper_used, nib_xy, float(cfg["ink"]["tol_d405_m"])))]
            marks, _ = P.ink_step(obs, t=self._now())
        contact, fz = P.contact_step(float(F[2]), self.phase)
        t2 = time.perf_counter()
        fr = Frame(t=self._now(), phase=self.phase, tcp_p=p_tcp.tolist(), tcp_q=_quat(R_ee), hand_p=p_ee.tolist(), hand_R=R_ee.ravel().tolist(), width=width,
                   F=F.tolist(), paper=paper, pen=None if pen is None else [pen[0].tolist(), pen[1].ravel().tolist()], marks=np.round(marks, 5).tolist(),
                   contact=contact, diag={"n_tags": pinfo.get("n_tags", 0), "band_px": [binfo.get("px_green", 0), binfo.get("px_magenta", 0)], "fz": fz,
                                          "ms_read": (t1 - t0) * 1000, "ms_percep": (t2 - t1) * 1000})
        evs = self.mon.step(fr) if self.mon is not None else []
        fr.diag["ms_monitor"] = (time.perf_counter() - t2) * 1000
        self.log.write(fr.to_json())
        for e in evs:
            e = {**e, "episode": self.name}
            self.pub_alarm.publish(String(data=json.dumps(e, default=float)))
            self.get_logger().warn(f"ALARM {e['rule']} at t={e['t_raise']:.2f}s (r={e['r_raise']:.4g}, tau={e['tau']:.4g})")
        self.pub_status.publish(String(data=json.dumps({"t": fr.t, "phase": fr.phase, **fr.diag, "paper_ok": paper is not None, "pen_ok": pen is not None,
                                                        "n_marks": len(marks), "contact": contact}, default=float)))
        se = int(cfg.get("save_images_every", 0))
        if se and self.k % se == 0:
            d = Path(cfg["log_dir"]) / f"{self.name}_img"; d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{self.k:05d}_zed.jpg"), cv2.cvtColor(zed_rgb, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(d / f"{self.k:05d}_d405.jpg"), cv2.cvtColor(d_rgb, cv2.COLOR_RGB2BGR))
        self.k += 1


def main():
    rclpy.init()
    node = EsmNode()
    try:
        rclpy.spin(node)
    finally:
        node._stop(); node.destroy_node(); rclpy.shutdown()


if __name__ == "__main__":
    main()
