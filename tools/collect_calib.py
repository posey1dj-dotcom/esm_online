"""Collect samples for the camera extrinsic calibration (ROS2). Press Enter to take a sample, q + Enter to finish.
  D405 (eye-in-hand):  board fixed on the table; move the robot to 15-25 poses that view the board from different angles.
  ZED  (eye-to-hand):  board rigidly attached to the gripper / flange; move the robot to 15-25 poses inside the ZED view.
python tools/collect_calib.py --config config.yaml --camera d405|zed|zedmini|zed2i|d435 --square-mm 30 --marker-mm 22 --squares 7 5 --out samples_d405.npz
Each sample stores the EE pose (O_T_EE) and the board pose in the camera (ChArUco + PnP), with the PnP reprojection error."""
import argparse, sys, threading, time
from pathlib import Path

import cv2
import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from cv_bridge import CvBridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esm_online.ros2_node import _field, _msg_type, _pose_from  # noqa: E402
from make_board import board  # noqa: E402


class Collector(Node):
    def __init__(self, cfg, cam):
        super().__init__("esm_calib_collect")
        c = (cfg.get("cameras") or {}).get(cam)              # three-camera config: topics and mount are listed per camera
        tp = {**cfg["topics"], **({f"{cam}_rgb": c["rgb"], f"{cam}_info": c["info"]} if c else {})}
        self.mount = c["mount"] if c else ("ee" if cam == "d405" else "base"); self.cfg = cfg; self.bridge = CvBridge(); self.latest = {}
        self.create_subscription(Image, tp[f"{cam}_rgb"], lambda m: self.latest.__setitem__("img", m), qos_profile_sensor_data)
        self.create_subscription(CameraInfo, tp[f"{cam}_info"], lambda m: self.latest.__setitem__("info", m), qos_profile_sensor_data)
        self.create_subscription(_msg_type(cfg["robot_state"]["type"]), tp["robot_state"], lambda m: self.latest.__setitem__("robot", m), qos_profile_sensor_data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--camera", required=True, help="d405 | zed, or a camera name of a three-camera config (cameras: <name>)")
    ap.add_argument("--squares", type=int, nargs=2, default=[7, 5]); ap.add_argument("--square-mm", type=float, default=30)
    ap.add_argument("--marker-mm", type=float, default=22); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config, encoding="utf-8"))
    rclpy.init(); node = Collector(cfg, a.camera)
    threading.Thread(target=rclpy.spin, args=(node,), daemon=True).start()
    b = board(*a.squares, a.square_mm, a.marker_mm); det = cv2.aruco.CharucoDetector(b)
    S = {"R_ee": [], "t_ee": [], "R_cb": [], "t_cb": [], "err_px": []}
    while True:
        s = input(f"[{len(S['R_ee'])} samples] Enter = take sample, q = finish: ").strip()
        if s == "q":
            break
        if not all(k in node.latest for k in ("img", "info", "robot")):
            print("waiting for topics..."); continue
        img = node.bridge.imgmsg_to_cv2(node.latest["img"], "bgr8"); K = np.asarray(node.latest["info"].k, float).reshape(3, 3)
        dist = np.asarray(node.latest["info"].d, float) if len(node.latest["info"].d) else None
        cc, ci, _, _ = det.detectBoard(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if ci is None or len(ci) < 8:
            print("board not found (need >= 8 corners)"); continue
        obj, imgp = b.matchImagePoints(cc, ci)
        ok, rv, tv = cv2.solvePnP(obj, imgp, K, dist)
        proj, _ = cv2.projectPoints(obj, rv, tv, K, dist); err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - imgp.reshape(-1, 2)) ** 2, 1))))
        R_ee, t_ee = _pose_from(_field(node.latest["robot"], cfg["robot_state"]["ee_pose_field"]))
        S["R_ee"].append(R_ee); S["t_ee"].append(t_ee); S["R_cb"].append(cv2.Rodrigues(rv)[0]); S["t_cb"].append(tv.ravel()); S["err_px"].append(err)
        print(f"sample {len(S['R_ee'])}: {len(ci)} corners, reprojection {err:.2f} px, board at {np.linalg.norm(tv):.3f} m")
    np.savez(a.out, **{k: np.asarray(v) for k, v in S.items()}, camera=a.camera, mount=node.mount)
    print("saved", a.out); rclpy.shutdown()


if __name__ == "__main__":
    main()
