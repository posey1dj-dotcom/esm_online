# -*- coding: utf-8 -*-
"""执行器 → 在线监控(esm_online/ros2_node.py)的连接。real_write.py 用它发五样东西:

    /esm/episode      std_msgs/String  {"cmd": "start", "name", "path_mm", "surface_z"} / {"cmd": "stop"}
    /esm/phase        std_msgs/String  approach | grasp | lift | tilt | write | retreat
    /esm/spec         std_msgs/String  {"phase", "spec", "frames_world"}(和仿真轨迹里的格式一样)
    /esm/robot_state  std_msgs/String  {"t", "T_ee", "F_ext", "width", ...}(state_hz,默认 50 Hz)
    /esm/exec         std_msgs/String  {"state": "writing" | "held" | "repairing" | ...}(暂停 / 补写的进展,见 stroke_repair.py)
并接收一样:
    /esm/action       std_msgs/String  监控(或人)的请求:pause / resume / repair / need_human / abort / alive(见 esm_online/strokes.py)
    jsonl 后端从 <jsonl 文件名去掉后缀>.actions.jsonl 读,每行一条 JSON(测试用)。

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
        self.n_sent = {"episode": 0, "phase": 0, "spec": 0, "robot_state": 0, "exec": 0}
        self._actions, self._act_f, self._act_path = [], None, None
        if backend == "ros2":
            import rclpy
            from std_msgs.msg import String
            if not rclpy.ok():
                rclpy.init()
            self._String = String
            self._node = rclpy.create_node("esm_executor_link")
            self._pubs = {k: self._node.create_publisher(String, f"{self.ns}/{k}", 10) for k in self.n_sent}
            self._node.create_subscription(String, f"{self.ns}/action", lambda m: self._on_action(m.data), 10)
            from rclpy.executors import SingleThreadedExecutor
            self._exec = SingleThreadedExecutor(); self._exec.add_node(self._node)
            self._spin = threading.Thread(target=self._spin_loop, daemon=True); self._spinning = True; self._spin.start()
        elif backend == "jsonl":
            if not jsonl:
                raise ValueError("jsonl 后端要给文件路径")
            Path(jsonl).parent.mkdir(parents=True, exist_ok=True)
            self._f = open(jsonl, "w", encoding="utf-8")
            self._act_path = Path(jsonl).with_suffix(".actions.jsonl")
            self._act_path.write_text("", encoding="utf-8")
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

    def exec_state(self, payload: dict) -> None:
        self._send("exec", payload)

    # ───────────────────────────────── 接收监控 / 人的请求
    def _spin_loop(self) -> None:
        while self._spinning:
            try:
                self._exec.spin_once(timeout_sec=0.05)
            except Exception as e:                                     # noqa: BLE001  关机时 rclpy 会抛;别的错只打印,不影响控制线程
                if self._spinning:
                    print(f"[esm-link] 接收线程:{type(e).__name__}: {e}", flush=True)
                return

    def _on_action(self, data: str) -> None:
        try:
            m = json.loads(data)
            if not isinstance(m, dict) or "action" not in m:
                raise ValueError("缺 action")
        except ValueError as e:
            print(f"[esm-link] 忽略看不懂的请求:{e}", flush=True)
            return
        with self._lock:
            self._actions.append(m)

    def poll_actions(self) -> list:
        """上次以来收到的请求(按到达顺序)。"""
        if self.backend == "jsonl":
            if self._act_f is None:
                self._act_f = open(self._act_path, encoding="utf-8")
            while True:
                pos = self._act_f.tell(); line = self._act_f.readline()
                if not line.endswith("\n"):                            # 还没写完的一行:下次再读
                    self._act_f.seek(pos)
                    break
                self._on_action(line)
        with self._lock:
            out, self._actions = self._actions, []
        return out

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
            self._spinning = False; self._spin.join(timeout=1.0)
            try:
                self._node.destroy_node()
            except Exception:
                pass
        elif self.backend == "jsonl":
            self._f.close()
            if self._act_f is not None:
                self._act_f.close()
