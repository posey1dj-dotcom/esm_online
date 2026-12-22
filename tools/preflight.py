"""上真机之前的自检:环境、两份配置、外参、相机话题、关节桥接。只读,不发任何动作指令。

    python tools/preflight.py monitor  --config config3.yaml [--exec-config executor/franka_cost_layers/real_write.yaml]    # 监控那台机器,相机已经开着
    python tools/preflight.py executor --exec-config executor/franka_cost_layers/real_write.yaml                            # 执行器那台机器

每行一项:[好] 通过;[注意] 能跑,但要确认一下;[不行] 不解决就别上真机。有「不行」时返回 1。
两份配置都给时,会核对笔尖距离、笔杆半径这些两边必须一致的数。--no-ros / --no-bridge 跳过需要硬件的检查。"""
import argparse
import importlib
import os
import socket
import struct
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
EXEC = ROOT / "executor/franka_cost_layers"
sys.path.insert(0, str(ROOT))
n_bad = 0


def say(kind, text):
    global n_bad
    n_bad += kind == "不行"
    print(f"[{kind}] {text}")


def module(name, why, need=True):
    try:
        m = importlib.import_module(name); say("好", f"{name} {getattr(m, '__version__', '')}".rstrip()); return m
    except Exception as e:
        say("不行" if need else "注意", f"{name} 导入失败({why}):{type(e).__name__}: {e}"); return None


def load(path, example):
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        say("不行", f"没有 {p}:先从 {example} 复制一份再改"); return None
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def check_monitor_config(c):
    from esm_online.three_cams import check_cameras
    from esm_online.strokes import StrokeParams
    try:
        roles = check_cameras(c["cameras"]); say("好", f"相机分工:{roles}")
    except ValueError as e:
        say("不行", f"相机分工:{e}"); return []
    used = sorted({n for ns in roles.values() for n in ns})
    ex = Path(c["extrinsics"]); T = yaml.safe_load(ex.read_text(encoding="utf-8")) if ex.exists() else {}
    for n in used:
        key = f"T_{'base' if c['cameras'][n]['mount'] == 'base' else 'ee'}_{n}"
        say("好" if key in T else "不行", f"外参 {key}" + ("" if key in T else f" 不在 {ex} 里:先做 tools/collect_calib.py + tools/solve_calib.py"))
    d = Path(c["log_dir"])
    try:
        d.mkdir(parents=True, exist_ok=True); (d / ".w").write_text("x"); (d / ".w").unlink(); say("好", f"日志目录 {d} 可写")
    except OSError as e:
        say("不行", f"日志目录 {d} 不能写:{e}")
    st = dict(c.get("strokes") or {}); act = bool(st.pop("act", False))
    try:
        p = StrokeParams.from_dict(st)
    except Exception as e:
        say("不行", f"strokes 里有不认识的项:{e}"); return used
    say("好", "strokes.act: " + ("true,会让机械臂停下" + (",确认断墨就停不补写" if p.stop_only else ",会补写") if act else "false,只看不管"))
    if act and not (p.ink_dx_mm or p.ink_dy_mm):
        say("注意", "ink_dx_mm / ink_dy_mm 都是 0:还没用 tools/calibrate_strokes.py 标定过,正常写也可能误停")
    if act and not (c.get("pen") or {}).get("tilt_ref_deg"):
        say("注意", "pen.tilt_ref_deg 是 0:没有用正常局标定过笔的角度")
    return used


def check_exec_config(c):
    if not isinstance(c, dict):
        return
    ex = yaml.safe_load((EXEC / "real_write.example.yaml").read_text(encoding="utf-8")); same = []
    for path in (("table_z",), ("paper", "center_xy"), ("paper", "surface_z"), ("pen", "start_xy"), ("pen", "nib_x")):
        a, b = c["scene"], ex["scene"]
        for k in path:
            a, b = (a or {}).get(k), b[k]
        if a is None:
            say("不行", f"real_write.yaml 缺 scene.{'.'.join(path)}")
        elif a == b:
            same.append("scene." + ".".join(path))
    if same:
        say("注意", "这几项还是示例里的数,确认是在现场量过的:" + "、".join(same))
    s = c["scene"]["paper"]["surface_z"] - c["scene"]["table_z"]
    say("好" if 0 <= s < 0.02 else "不行", f"纸面比桌面高 {s * 1000:.1f} mm")
    r = c.get("repair") or {}
    say("好" if r.get("enable") else "注意", "repair.enable: " + ("true" if r.get("enable") else "false,监控叫停时机械臂不会停"))
    if r.get("enable") and not (r.get("gate", True) and r.get("require_monitor", True)):
        say("注意", "repair.gate / require_monitor 有一个关着:监控没开也会落笔")
    v = float((c.get("safety") or {}).get("max_speed_mps", 0.10))
    say("好" if v <= 0.05 else "注意", f"限速 {v} m/s" + ("" if v <= 0.05 else ",第一次上真机建议 0.03–0.05"))


def check_pair(m, e):
    mp, ep = m["pen"], e["scene"]["pen"]
    for a, b, name in ((mp["nib_x_m"], ep["nib_x"], "笔尖距离 nib_x"), (mp["radius_m"], ep["radius"], "笔杆半径 radius")):
        say("好" if abs(a - b) < 5e-4 else "不行", f"{name}:监控 {a},执行器 {b}" + ("" if abs(a - b) < 5e-4 else ",两边要一致"))
    act, en = bool((m.get("strokes") or {}).get("act")), bool((e.get("repair") or {}).get("enable"))
    if en and not act:
        say("不行", "repair.enable 是 true 但 strokes.act 是 false:监控不发心跳,执行器会一直不开写")
    if act and not en:
        say("注意", "strokes.act 是 true 但 repair.enable 是 false:监控会叫停,机械臂不会听")


def check_topics(c, used, secs=4.0):
    try:
        import rclpy
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
        from cv_bridge import CvBridge
    except Exception as e:
        say("不行", f"ROS2 环境不全({type(e).__name__}: {e})。先 source /opt/ros/<版本>/setup.bash;cv_bridge 报 numpy 相关的错就装 numpy<2"); return
    rclpy.init(); node = rclpy.create_node("esm_preflight"); br = CvBridge(); got = {}
    for n, cam in c["cameras"].items():
        for k, typ in (("rgb", Image), ("depth", Image), ("info", CameraInfo)):
            node.create_subscription(typ, cam[k], lambda m, q=(n, k): got.setdefault(q, []).append(m), qos_profile_sensor_data)
    t0 = time.monotonic()
    while time.monotonic() - t0 < secs:
        rclpy.spin_once(node, timeout_sec=0.05)
    import numpy as np
    for n, cam in c["cameras"].items():
        bad = "不行" if n in used else "注意"
        hz = {k: len(got.get((n, k), [])) / secs for k in ("rgb", "depth", "info")}
        if not all(hz.values()):
            say(bad, f"{n}:{'、'.join(cam[k] for k, v in hz.items() if not v)} 没有收到(ros2 topic list 核对名字)"); continue
        rgb, dep, info = (got[(n, k)][-1] for k in ("rgb", "depth", "info")); ok = (rgb.width, rgb.height) == (dep.width, dep.height) == (info.width, info.height)
        say("好" if ok else bad, f"{n}:{rgb.width}×{rgb.height},彩色 {hz['rgb']:.0f} Hz,深度 {hz['depth']:.0f} Hz ({dep.encoding})" + ("" if ok else ";彩色、深度、内参的分辨率不一致,深度要对齐到彩色"))
        if min(hz["rgb"], hz["depth"]) < float(c.get("rate_hz", 10)):
            say("注意", f"{n}:帧率低于监控频率 {c.get('rate_hz', 10)} Hz")
        try:
            br.imgmsg_to_cv2(rgb, "bgr8"); z = np.asarray(br.imgmsg_to_cv2(dep, "passthrough"), float) * float(cam.get("depth_scale", 1.0)); z = z[np.isfinite(z) & (z > 0)]
            m = float(np.median(z)) if z.size else 0.0
            say("好" if 0.05 < m < 5.0 else bad, f"{n}:深度中位数 {m:.2f} m,有读数的像素 {z.size / (dep.width * dep.height):.0%}" + ("" if 0.05 < m < 5.0 else ",检查 depth_scale"))
        except Exception as e:
            say(bad, f"{n}:图像转换失败:{type(e).__name__}: {e}")
    node.destroy_node(); rclpy.shutdown()


def check_bridge(c, secs=3.0):
    b = c["bridge"]; host = b.get("host", "127.0.0.1"); s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); s.settimeout(0.2)
    try:
        s.bind((b.get("bind_host") or ("127.0.0.1" if host in ("127.0.0.1", "localhost") else "0.0.0.0"), int(b["state_port"])))
    except OSError as e:
        say("注意", f"状态端口 {b['state_port']} 被占着({e}):real_write.py 正在跑?"); return
    n, last, t0 = 0, None, time.monotonic()
    while time.monotonic() - t0 < secs:
        try:
            last = s.recvfrom(4096)[0]; n += 1
        except socket.timeout:
            pass
    s.close()
    if last is None or len(last) < 4:
        say("不行", f"{secs:.0f} s 内没有收到 franka_joint_bridge 的状态包(UDP {b['state_port']})"); return
    magic = struct.unpack("<I", last[:4])[0]; force = (c.get("force") or {}).get("enable", True)
    if magic == 0x53544133:
        q = struct.unpack("<II7d7d7dddII6d", last); say("好", f"桥接 {n / secs:.0f} 包/s,带外力;现在竖直外力 {q[-4]:.1f} N,夹爪开度 {q[23] * 1000:.0f} mm")
    elif magic == 0x53544132:
        say("不行" if force else "注意", "桥接是旧版,状态包里没有外力:监控判断不了笔碰没碰到纸,--probe 也不能用。要换新版桥接")
    else:
        say("不行", f"状态包开头是 {magic:#x},不认识")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("role", choices=["monitor", "executor"]); ap.add_argument("--config"); ap.add_argument("--exec-config")
    ap.add_argument("--no-ros", action="store_true"); ap.add_argument("--no-bridge", action="store_true"); a = ap.parse_args()
    module("numpy", "pip install -r requirements"); ec = load(a.exec_config, "executor/franka_cost_layers/real_write.example.yaml")
    if a.role == "monitor":
        cv = module("cv2", "opencv-contrib-python>=4.8,<4.12")
        if cv is not None:
            say("好" if hasattr(getattr(cv, "aruco", None), "ArucoDetector") else "不行", "cv2.aruco.ArucoDetector(没有就是装成了 apt 的旧版或不带 contrib 的版本)")
        mc = load(a.config, "config.three_cams.example.yaml")
        if mc is None:
            say("不行", "监控自检要给 --config")
        elif cv is not None:
            used = check_monitor_config(mc)
            if ec:
                check_pair(mc, ec)
            if not a.no_ros:
                check_topics(mc, used)
    else:
        t = module("torch", "见 requirements/executor.txt"); module("mujoco", "见 requirements/executor.txt")
        if t is not None:
            say("好" if t.cuda.is_available() else "注意", "有 CUDA 显卡" if t.cuda.is_available() else "没有 CUDA 显卡:规划可能跟不上 50 Hz,把 planner.K 减到 256,空跑一次看 run_real.json 里的 overruns")
        r = os.environ.get("BRAINARY_RCS_ASSETS")
        say("好" if r and Path(r).is_dir() else "不行", f"BRAINARY_RCS_ASSETS = {r}" + ("" if r and Path(r).is_dir() else f";先 export BRAINARY_RCS_ASSETS={ROOT / 'executor/rcs_assets'}"))
        if ec is None:
            say("不行", "执行器自检要给 --exec-config")
        else:
            check_exec_config(ec)
            if (ec.get("esm") or {}).get("backend") == "ros2":
                module("rclpy", "esm.backend 是 ros2,要先 source ROS2")
            if not a.no_bridge:
                check_bridge(ec)
    print(f"\n{'有 ' + str(n_bad) + ' 项不行,先解决' if n_bad else '没有「不行」的项'}"); return 1 if n_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
