# -*- coding: utf-8 -*-
"""执行器 → 在线监控(esm_online/ros2_node.py)的连接。real_write.py 用它发四样东西:

    /esm/episode      std_msgs/String  {"cmd": "start", "name", "path_mm", "surface_z"} / {"cmd": "stop"}
    /esm/phase        std_msgs/String  approach | grasp | lift | tilt | write | retreat
    /esm/spec         std_msgs/String  {"phase", "spec", "frames_world"}(和仿真轨迹里的格式一样)
    /esm/robot_state  std_msgs/String  {"t", "T_ee", "F_ext", "width", ...}(state_hz,默认 50 Hz)

为什么要转发机器人状态:手臂由 libfranka 关节位置桥接控制时,FCI 已被占用,franka_ros2 连不上机器人;桥接本来就每 10 ms
把关节角、夹爪开度和 O_F_ext_hat_K 发给 RealLoop,这里按同一份数据算出 TCP 位姿转发出去。
    T_ee   :规划器用的 TCP(法兰 + 0.1034 m,绕 z 转 -45°),4×4 按列展开的 16 个数(和 franka_ros2 的 O_T_EE 同一种排法)
    F_ext  :O_F_ext_hat_K 原样(作用在机器人上的外力 / 力矩,基座系);旧版桥接没有这一项时是 6 个 0,F_ext_valid = false
    F_tared:RealLoop 去皮、低通之后的力(机器人对环境的力),只供记录
监控节点那边的配置见 config.example.yaml 里 robot_state 的说明。

后端:ros2(默认)/ jsonl(不装 ROS 时空跑、测试用:每条消息一行写进文件)/ none。
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

from cost_layers.robot import mj_tcp


def _jsonable(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


class EsmLink:
    def __init__(self, backend: str = "ros2", ns: str = "/esm", jsonl: str | None = None, state_hz: float = 50.0):
        self.backend, self.ns, self.state_hz = backend, ns.rstrip("/"), float(state_hz)
        self._cl, self._running, self._thread, self._lock = None, False, None, threading.Lock()
        self.n_sent = {"episode": 0, "phase": 0, "spec": 0, "robot_state": 0}
        if backend == "ros2":
            import rclpy
            from std_msgs.msg import String
            if not rclpy.ok():
                rclpy.init()
            self._String = String
            self._node = rclpy.create_node("esm_executor_link")
            self._pubs = {k: self._node.create_publisher(String, f"{self.ns}/{k}", 10) for k in self.n_sent}
        elif backend == "jsonl":
            if not jsonl:
                raise ValueError("jsonl 后端要给文件路径")
            Path(jsonl).parent.mkdir(parents=True, exist_ok=True)
            self._f = open(jsonl, "w", encoding="utf-8")
        elif backend != "none":
            raise ValueError(f"未知后端 {backend}")

    # ───────────────────────────────── 发送
    def _send(self, topic: str, payload) -> None:
        data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=_jsonable)
        with self._lock:
            self.n_sent[topic] += 1
            if self.backend == "ros2":
                self._pubs[topic].publish(self._String(data=data))
            elif self.backend == "jsonl":
                self._f.write(json.dumps({"t_wall": time.time(), "topic": f"{self.ns}/{topic}", "data": data}, ensure_ascii=False) + "\n")
                self._f.flush()

    def start(self, name: str, path_mm, surface_z: float) -> None:
        self._send("episode", {"cmd": "start", "name": name, "path_mm": path_mm, "surface_z": float(surface_z)})

    def stop(self) -> None:
        self._send("episode", {"cmd": "stop"})

    def phase(self, name: str) -> None:
        self._send("phase", name)

    def spec(self, phase: str, spec: dict, frames_world: dict) -> None:
        self._send("spec", {"phase": phase, "spec": spec, "frames_world": frames_world})

    # ───────────────────────────────── 机器人状态转发
    def relay_state(self, cl) -> None:
        """开一个线程,按 state_hz 把 RealLoop 收到的最新状态包转发出去(cl 停掉 / close() 时结束)。"""
        if self.backend == "none" or self._thread is not None:
            return
        self._cl, self._running = cl, True
        self._thread = threading.Thread(target=self._relay_loop, daemon=True)
        self._thread.start()

    def _relay_loop(self) -> None:
        cl = self._cl
        m, d = cl.m, mujoco.MjData(cl.m)
        period, nxt, last_seq = 1.0 / self.state_hz, time.perf_counter(), None
        while self._running and cl._running:
            with cl._lock:
                st, stamp = cl._state, cl._state_time
            if st is not None and stamp != last_seq:
                last_seq = stamp
                d.qpos[:7] = st["q"]
                mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
                p, R, _ = mj_tcp(m, d, cl.kin.site)
                T = np.eye(4); T[:3, :3], T[:3, 3] = R, p
                width = float(cl._ext_state["width"]) if cl.ext is not None else float(st["grip_w"])
                w = st.get("wrench")
                self._send("robot_state", {"t": time.time(), "t_loop": time.perf_counter() - cl.t0, "q": st["q"], "T_ee": T.ravel(order="F"),
                                           "F_ext": np.zeros(6) if w is None else w, "F_ext_valid": w is not None,
                                           "F_tared": getattr(cl, "F_filt", np.zeros(3)), "width": width,
                                           "contact": bool(getattr(cl.exe, "in_contact", False)), "press_d": float(getattr(cl, "_press_d", 0.0)),
                                           "fault": cl.fault})
            nxt += period
            time.sleep(max(0.0, nxt - time.perf_counter()))
            if time.perf_counter() - nxt > 1.0:                        # 落后太多就不追了
                nxt = time.perf_counter()

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self.backend == "ros2":
            try:
                self._node.destroy_node()
            except Exception:
                pass
        elif self.backend == "jsonl":
            self._f.close()
