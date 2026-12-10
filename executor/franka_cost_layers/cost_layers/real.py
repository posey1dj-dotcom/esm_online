# -*- coding: utf-8 -*-
"""真机闭环:规划器(第 1、2 层)实时跑,关节参考发给已有的关节位置桥接程序,由它驱动 FR3。

    规格(手写 / LLM)→ MPPI(50 Hz,和仿真同一套代码)→ q_ref(250 Hz,UDP)→ franka_joint_bridge(C++,libfranka 1 kHz 关节位置)→ FR3
                                                        实测 q / dq / 夹爪开度(100 Hz,UDP)←

桥接程序是 projects/franka_real_teleop/cpp_bridge/franka_joint_bridge(GELLO 遥操作用的那个,已在真机上用过),
它自带:对齐门(目标离当前姿态 0.15 rad 以内才跟)、看门狗(100 ms 没有新包就原地冻结)、关节限速、limitRate、
碰撞阈值 20 N / 20 Nm(Franka 自己的反射)。这里不改它,只按它的协议收发。

和仿真版(sim.ClosedLoop)的差别:
    · 没有力矩执行器、没有力轴:带 tcp_force 项的规格会被拒绝(真机这一版量不到接触力)。
    · self.d 只是真机状态的运动学镜像:每个规划周期把实测 q / dq 写进去,算 TCP 位姿和雅可比。
    · 时间是墙上时钟:规划算得慢,机械臂不会等。超时的周期记在 self.overruns 里。
"""
from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import mujoco
import numpy as np

from .robot import mj_tcp
from .sim import ClosedLoop, SpecRejected, moment_monitor

CMD_FMT, CMD_MAGIC, FLAG_ACTIVE = "<II7ddI", 0x4652414E, 0x1          # 发给桥接:magic, seq, q[7], 夹爪(0 合 / 1 开 / <0 不管), flags
STATE_FMT, STATE_MAGIC = "<II7d7d7dddII", 0x53544132                   # 桥接发回:magic, seq, q, dq, command_q, 夹爪开度, 夹爪指令开度, command_seq, flags
STATE3_FMT, STATE3_MAGIC = "<II7d7d7dddII6d", 0x53544133               # 新桥接:上面那些 + O_F_ext_hat_K(作用在机器人上的外力 / 力矩,基座系)
FLAG_ENGAGED, FLAG_HAND_READY = 1 << 2, 1 << 3


class RealLoop(ClosedLoop):
    def __init__(self, cmd_port: int = 5005, state_port: int = 5006, host: str = "127.0.0.1", send_hz: float = 250.0,
                 state_timeout: float = 0.15, dq_cap: float = 1.0, external_gripper: dict | None = None, bind_host: str | None = None, **kw):
        # host:桥接所在机器(命令包发到 host:cmd_port)。跨机时桥接在边缘卡上(2026-10-20),状态包要它用 --state-host 发到本机,
        # 本机的接收口得绑 0.0.0.0(bind_host 不给时按 host 是不是 localhost 自动定)。
        kw.setdefault("scene", {"table": False, "cubes": {}})          # 运动学镜像:机械臂 + 夹爪,不要桌面和方块
        super().__init__(**kw)
        self.log_dt, self.send_dt, self.state_timeout, self.dq_cap = 1.0 / send_hz, 1.0 / send_hz, state_timeout, dq_cap
        self.active, self.grip_frac, self.fault, self.overruns, self.rejected_plans = False, -1.0, None, [], 0
        # external_gripper:{"ip", "bin_dir", "grasp_width", "epsilon", "speed"}。给了就不用桥接里的夹爪线程(这台机器上它一动作
        # 手臂的 1 kHz 通信就断,Franka 报 communication_constraints_violation),改成另起进程跑独立的 fr3_gripper_open /
        # fr3_gripper_grasp(旧抓取流程一直在用的那两个程序)。
        self.ext = external_gripper
        self._ext_state = {"width": 0.08, "grasped": False, "busy": False, "last": None, "target": 0.08}
        self._lock, self._state, self._state_time, self._running, self._paused = threading.Lock(), None, 0.0, True, False
        self._logd = mujoco.MjData(self.m)
        # ── 第 3 层(力):真机走的是关节位置接口,力控做成「导纳」:按力的偏差一点点挪位置指令。
        #    力的读数是 Franka 自己估计的末端外力 O_F_ext_hat_K(由关节力矩传感器算出来,有随位形变化的零偏,所以要去皮)。
        #    force_on=False(默认)时这一整套都不起作用,和以前一样。用 enable_force() 打开。
        self.force_on, self.force_sign, self.k_adm, self.f_abort = False, -1.0, 2.0e-4, 15.0
        self.f_safe = 12.0                                             # 不是力轴时的接触保护阈值(仿真里是 15 N;Franka 自己的反射在 20 N)
        self.guard_dir = None                                          # 接触保护触发后挡板挡的方向;None = 按力的方向。触碰标定时正负号还没量,由脚本直接给
        self.guard_axis = None                                         # 接触保护只看这个方向上的分量(基座系单位向量,机器人压向环境的方向);None = 看力的模。
                                                                       # 10-07 碰纸阈值降到 1 N 后,慢速下探时水平方向 1–1.5 N 的摩擦读数连续误触发 4 次把任务停了:碰纸只认竖直向下的力
        self.jacobian_guard_min, self.jacobian_guard_trip = None, None
        self.free_z = None                                             # 上层给的高度(基座系 z)。给了之后:TCP 高于它、或者正在往上走,就算「碰不到东西」(见 _guard_step)
        self.free_space = False                                        # 上层说「这个高度碰不到东西」时置 True:零偏快速跟随(见 _force_update)
        self._f_bias, self._f_raw, self._f_hist, self._f_time = np.zeros(3), np.zeros(3), [], 0.0
        # ── 2026-10-11 第 3 层(感知):
        #    _w_hist:6 维原始读数(力 + 力矩)的历史,给悬空模板录制和力矩去皮用;_m_bias / M_filt:力矩通道(以前整个丢掉),机器人对环境的力矩,基座系;
        #    template:悬空模板 —— 同一条路径、同样速度和姿态在纸面上方先走一遍录下的 F(τ)、M(τ)(τ = 从路径到达第一个路点起算的时间)。
        #      关节摩擦、重力模型误差只和位形、速度有关,两遍几乎一样;落笔那遍逐点扣掉它,剩下的才是真实接触力。模板生效时自适应零偏全部停掉。
        #    _rec:正在录制时为 [(cl 时间, raw6), ...];monitor:抓点力矩监控的最新结果(见 sim.moment_monitor)。
        self._w_hist, self._m_bias, self.M_filt, self._m_raw = [], np.zeros(3), np.zeros(3), np.zeros(3)
        self.template, self._rec, self.template_active, self.monitor = None, None, False, None
        self.log["M"], self.log["tpl"] = [], []
        self._adm = {"c": None, "d": 0.0, "n": np.array([0.0, 0.0, -1.0])}   # 导纳状态:c 沿力轴的指令位置(绝对),d = c - 参考在力轴上的位置
        self._txd, self._txd2, self._relax_until, self._relax_reason = mujoco.MjData(self.m), mujoco.MjData(self.m), 0.0, None
        self.log["adm"] = []
        # ── 程序级的「笔压闭环」(2026-10-07 晚,写字用;见 press_on):规划器照常沿路径走,发送线程在路径之外再沿法向 n 加一个偏移 d,
        #    被控点(笔尖)的参考低于 z_on(纸面上方 1 mm)时按 k × (目标笔压 - 实测) 调 d;抬笔时 d 保持不变;d 限在 ±range 内(读数出错时最多偏这么多)。
        #    bias_hold:落笔期间零偏完全冻住 —— 否则 3 s 时间常数的零偏跟随会把持续的接触力当成漂移吃掉。
        #    press_air(2026-10-08):笔压闭环开着、笔尖参考抬到纸面上方 5 mm 以上时为 True —— 这时肯定没碰纸,零偏快速跟随(等于每一笔落笔前重新去皮)。
        #    mode="hold"(2026-10-08 晚,「落点定压、行笔保持」):真机日志里拖笔时竖直读数不可信(水平 5–9 N 时竖直读数是 0 甚至反号),
        #    一直按它调会把深度一路加到上限。改成只在每一笔落笔后的头 settle 秒里调(这段时间路径在原地停着),之后这一笔里 d 不再变。
        #    soft_axis(同一天):桥接起在软模式(--cart-stiff,竖直方向放软)时由上层设成 [0,0,-1],规划器不再把这根轴上的位置差当跟踪误差去补(见 sim.py step_window)。
        self.press, self.bias_hold, self.press_air, self._txd3, self.soft_axis = None, False, False, mujoco.MjData(self.m), None
        self.blind_ok_z, self.blind_s, self._blind_t = None, 0.0, None      # 2026-10-13:TCP 高于 blind_ok_z(基座系 z)时外力读数不变不算故障(只累计失明时长 blind_s);None = 一律算故障
        self.body_guard, self.body_floor, self._body_prev, self.guard_retreat = None, None, None, 0.0   # 2026-10-13:手臂本体离桌保护(BodyClearance)/ 接触保护触发后沿受力反方向退开的距离(m)
        self._w_prev, self._w_last_change, self.wrench_stale_s, self.wrench_froze_t = None, None, 0.5, None     # 外力读数冻结检测(见 _force_update / _guard_step)
        self.hand_guard = None                                         # 2026-11-13 人手介入停机(enable_hand_guard;环境变量 BRAINARY_HAND_GUARD=1 自动打开)
        self.hand_guard_tool_points = []                               # 手里工具(笔)上的点,TCP 坐标系;发布到 robot_state.json 一起算「手离手臂多远」
        self.log["press_d"] = []
        self._rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._bridge_host = host
        self._rx.bind((bind_host or ("127.0.0.1" if host in ("127.0.0.1", "localhost") else "0.0.0.0"), state_port)); self._rx.settimeout(0.2)
        self._tx, self._cmd_addr = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, cmd_port)
        threading.Thread(target=self._rx_loop, daemon=True).start()
        t_wait = time.perf_counter()
        while self._state is None:                                     # 等桥接的第一个状态包
            if time.perf_counter() - t_wait > 5.0:
                self._running = False
                raise RuntimeError(f"5 s 内没有收到桥接的状态包(UDP {host}:{state_port})。桥接程序起来了吗?")
            time.sleep(0.01)
        self.t0, self.t = time.perf_counter(), 0.0
        self._sync()
        q = self.d.qpos[:7].copy()                                     # 参考从实测位置起步;发送线程起来之前必须先设好
        self._raw_set_plan = self.exe.set_plan
        self.exe.set_plan = self._checked_set_plan
        self._raw_set_plan(0.0, np.tile(q, (26, 1)), np.zeros((26, 7)))
        self._last_sent = q.copy()
        threading.Thread(target=self._tx_loop, daemon=True).start()
        from .live import attach                                       # 给界面的实时数据:规格、机械臂形状、路径(每个窗口写一次,出错不影响控制)
        self.live = attach(self, "real" if cmd_port == 5005 else "fake")
        if os.environ.get("BRAINARY_HAND_GUARD", "").strip() not in ("", "0", "off"):
            self.enable_hand_guard(port=int(os.environ.get("BRAINARY_HAND_GUARD_PORT", "47230")),
                                   require=[s for s in os.environ.get("BRAINARY_HAND_GUARD_REQUIRE", "").split(",") if s.strip()],
                                   heartbeat_s=float(os.environ.get("BRAINARY_HAND_GUARD_HEARTBEAT", "1.5")))

    # ───────────────────────────────────────── 人手介入停机(2026-11-13)
    #   监控程序 realexp/hand_guard.py(腕部 D435 / 固定 ZED 各一个进程)每处理一帧就往 127.0.0.1:<port> 发一条 UDP JSON:
    #       {"src": "d435"|"zed", "t": 墙钟, "hand": 看到手没有, "stop": 要不要停, "reason": "...", "dist_m": 手离工具/手臂多远}
    #   stop=true → self.fault = "人手介入…":发送线程立刻冻结参考、清掉 ACTIVE 位,桥接自己减速原地 HOLD;下一个窗口 _sync 抛出
    #   「真机闭环中止」,上层流程照常走中止路径(不做任何恢复动作)。
    #   require 里的监控超过 heartbeat_s 没消息(进程挂了 / 相机断了)也按故障停(fail-closed)。合爪前最近 grip_clear_s 秒里看到过手就不合。
    #   同一个线程每 50 ms 把实测关节角算出的各连杆位置写到 /dev/shm/brainary_live/robot_state.json,给 ZED 监控算「手离手臂多远」。
    HAND_BODIES = ("fr3_link2", "fr3_link3", "fr3_link4", "fr3_link5", "fr3_link6", "fr3_link7", "hand_hand", "hand_left_finger", "hand_right_finger")

    def enable_hand_guard(self, port: int = 47230, require=(), heartbeat_s: float = 1.5, grip_clear_s: float = 1.0) -> None:
        if self.hand_guard is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", int(port))); sock.settimeout(0.05)
        now = time.time()
        self.hand_guard = {"port": int(port), "sock": sock, "require": [s.strip() for s in require], "heartbeat_s": float(heartbeat_s),
                           "grip_clear_s": float(grip_clear_s), "t_enable": now, "last": {}, "hand_t": -1e9, "hand_src": None, "trips": []}
        threading.Thread(target=self._hand_guard_loop, daemon=True).start()
        print(f"[hand-guard] 已打开:UDP 127.0.0.1:{port},必须在线的监控 {self.hand_guard['require'] or '无'},心跳超时 {heartbeat_s:.1f} s", flush=True)

    def _hand_guard_loop(self) -> None:
        hg, d = self.hand_guard, mujoco.MjData(self.m)
        bids = [(n, mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n)) for n in self.HAND_BODIES]
        bids = [(n, i) for n, i in bids if i >= 0]
        live = Path("/dev/shm/brainary_live"); live.mkdir(parents=True, exist_ok=True)
        last_pub = 0.0
        while self._running:
            msg = None
            try:
                data, _ = hg["sock"].recvfrom(65536)
                msg = json.loads(data.decode("utf-8"))
            except (socket.timeout, BlockingIOError):
                pass
            except (OSError, ValueError):
                if not self._running:
                    break
            now = time.time()
            if isinstance(msg, dict):
                src = str(msg.get("src", "?"))
                hg["last"][src] = now
                if msg.get("hand"):
                    hg["hand_t"], hg["hand_src"] = now, src
                if msg.get("stop"):
                    trip = {"wall": now, "t": time.perf_counter() - self.t0, "src": src, "reason": msg.get("reason"), "dist_m": msg.get("dist_m"),
                            "active": bool(self.active)}
                    hg["trips"].append(trip)
                    if self.fault is None:
                        self.fault = f"人手介入({src}):{msg.get('reason') or '看到手靠近'},已原地停住"
                        print(f"[hand-guard] 停:{self.fault}", flush=True)
            if self.active and self.fault is None:
                for src in hg["require"]:
                    age = now - hg["last"].get(src, hg["t_enable"])
                    if age > hg["heartbeat_s"]:
                        self.fault = f"人手监控 {src} 掉线:{age:.1f} s 没有消息(监控挂了或相机断了),按安全规则停下"
                        print(f"[hand-guard] 停:{self.fault}", flush=True)
                        break
            if now - last_pub >= 0.05:
                last_pub = now
                with self._lock:
                    st = self._state
                try:
                    d.qpos[:7] = st["q"]
                    mujoco.mj_kinematics(self.m, d)
                    pts = {n: d.xpos[i].tolist() for n, i in bids}
                    p_s, R_s = mj_tcp(self.m, d, self.kin.site)[:2]          # TCP(法兰 + 10.34 cm、带 yaw),和写字流程的 point 同一个参考
                    for k, tp in enumerate(self.hand_guard_tool_points):
                        pts[f"tool_{k}"] = (p_s + R_s @ np.asarray(tp, float)).tolist()
                    rec = {"t": now, "q": [float(x) for x in st["q"]], "tcp": p_s.tolist(),
                           "points": pts, "active": bool(self.active), "fault": self.fault}
                    tmp = live / "robot_state.json.tmp"
                    tmp.write_text(json.dumps(rec, ensure_ascii=False)); os.replace(tmp, live / "robot_state.json")
                except Exception:                                      # 发布只是给监控用的,出错不影响控制
                    pass
        try:
            hg["sock"].close()
        except OSError:
            pass

    def hand_guard_check_grip(self) -> None:
        """合爪之前调用:最近 grip_clear_s 秒看到过手、或必须在线的监控掉线了,就抛异常不合爪(夹爪程序运行时桥接是停的,fault 管不到它)。"""
        hg = self.hand_guard
        if hg is None:
            return
        now = time.time()
        if now - hg["hand_t"] < hg["grip_clear_s"]:
            raise RuntimeError(f"人手介入:{now - hg['hand_t']:.1f} s 前 {hg['hand_src']} 还看到手,不合爪")
        for src in hg["require"]:
            age = now - hg["last"].get(src, hg["t_enable"])
            if age > hg["heartbeat_s"]:
                raise RuntimeError(f"人手监控 {src} 掉线({age:.1f} s 没有消息),不合爪")

    # ───────────────────────────────────────── 收发线程
    def _rx_loop(self) -> None:
        size, size3 = struct.calcsize(STATE_FMT), struct.calcsize(STATE3_FMT)
        # 跨机时接收口绑在 0.0.0.0:只认桥接那台机器发来的包。2026-10-20 空跑时有一路来历不明的固定关节流混进来,
        # 实测关节角在两个相差 0.9 rad 的状态之间来回跳,规划器跟着被拉过去,触发「关节参考跳变」中止。
        peer = None
        if self._bridge_host not in ("127.0.0.1", "localhost"):
            peer = {socket.gethostbyname(self._bridge_host)}
            r = subprocess.run(["ip", "route", "get", next(iter(peer))], capture_output=True, text=True)
            if " via " in r.stdout:                                     # 边缘卡朝本机那一侧的地址(包从这块网卡发出来),比如 172.16.0.1 经 10.42.0.1
                peer.add(r.stdout.split(" via ")[1].split()[0])
        self.foreign_packets = 0
        while self._running:
            try:
                data, addr = self._rx.recvfrom(1024)
            except socket.timeout:
                continue
            except OSError:
                return
            now_rx = time.perf_counter()
            # 还要锁定发送方的 (IP, 端口):同一台机器上另一个进程发来的也不要。锁定的发送方停发 0.5 s 以上(桥接重启,夹爪交接时会这样)才换
            locked = getattr(self, "_rx_src", None)
            if locked is not None and addr != locked and now_rx - self._rx_src_t < 0.5:
                bad = True
            else:
                bad = peer is not None and addr[0] not in peer
            if bad:
                self.foreign_packets += 1
                if self.foreign_packets in (1, 100, 1000):
                    print(f"[RealLoop] 丢掉 {addr[0]}:{addr[1]} 发来的状态包(只认桥接 {locked or peer}),已丢 {self.foreign_packets} 个", flush=True)
                continue
            self._rx_src, self._rx_src_t = addr, now_rx
            if len(data) == size3:
                u = struct.unpack(STATE3_FMT, data)
                if u[0] != STATE3_MAGIC:
                    continue
            elif len(data) == size:
                u = struct.unpack(STATE_FMT, data)
                if u[0] != STATE_MAGIC:
                    continue
            else:
                continue
            st = {"q": np.array(u[2:9]), "dq": np.array(u[9:16]), "cmd_q": np.array(u[16:23]), "grip_w": u[23], "grip_cmd_w": u[24], "flags": u[26],
                  "wrench": np.array(u[27:33]) if len(u) >= 33 else None}
            now = time.perf_counter()
            with self._lock:
                if st["wrench"] is not None:
                    self._force_update(st["wrench"], now)
                self._state, self._state_time = st, now

    def _force_update(self, wrench: np.ndarray, now: float) -> None:
        """每收到一个状态包:外力估计 → 机器人对环境的力(去皮、20 ms 低通)。没有 enable_force() 时只存原始值。"""
        raw = self.force_sign * wrench[:3]                              # 机器人对环境的力 = -(环境对机器人的力)
        raw_m = self.force_sign * wrench[3:6]                           # 同样换成机器人对环境的力矩(关于 K 系原点 ≈ TCP ≈ 抓点)
        dt = min(0.05, now - self._f_time) if self._f_time else 0.004
        self._f_raw, self._m_raw, self._f_time = raw, raw_m, now
        self._f_hist.append((now, raw))
        if len(self._f_hist) > 600:
            del self._f_hist[:200]
        raw6 = np.concatenate([raw, raw_m])
        # 外力读数冻结检测(2026-10-12 22:06 真机):O_F_ext_hat_K 在 t≈75 s 起 15 s 内一个数都没变,去皮后读数恒为 0,碰纸下探 9 mm 无任何力、接触保护也瞎了。
        #   这里只记「最后一次变化的时刻」,_guard_step 里手臂在动、读数却 > 0.5 s 没变就报故障停下
        if self._w_prev is None or float(np.abs(raw6 - self._w_prev).max()) > 1e-9:
            self._w_last_change = now
        self._w_prev = raw6
        self._w_hist.append((now, raw6))
        if len(self._w_hist) > 600:
            del self._w_hist[:200]
        if self._rec is not None:
            self._rec.append((now - self.t0, raw6))
        if not self.force_on:
            return
        tpl = self.template
        self.template_active = False
        if tpl is not None and tpl.get("t_ref") is not None:
            tau = (now - self.t0) - tpl["t_ref"]
            if -0.05 <= tau <= tpl["tau"][-1] + 0.05:
                k = int(np.clip(np.searchsorted(tpl["tau"], tau), 1, len(tpl["tau"]) - 1))
                u = float(np.clip((tau - tpl["tau"][k - 1]) / max(tpl["tau"][k] - tpl["tau"][k - 1], 1e-9), 0.0, 1.0))
                w_t = tpl["W"][k - 1] + u * (tpl["W"][k] - tpl["W"][k - 1])     # 模板里的读数(已含静止零偏)
                self.template_active = True
                dev = raw - w_t[:3]
                self.F_filt = self.F_filt + min(1.0, dt / 0.02) * (dev - self.F_filt)
                self.M_filt = self.M_filt + min(1.0, dt / 0.02) * ((raw_m - w_t[3:]) - self.M_filt)
                self.exe.F_meas = self.F_filt
                return
        self.M_filt = self.M_filt + min(1.0, dt / 0.02) * ((raw_m - self._m_bias) - self.M_filt)
        dev = raw - self._f_bias
        # 零偏随位形慢慢变:不在做力控、没有顶着东西、偏差又不大(< 3 N)时,用 3 s 的时间常数跟着走。真正的接触力上升得快得多,不会被吃掉。
        if self.bias_hold:                                                 # 笔压闭环落笔期间:零偏冻住(见 _press_step)
            pass
        elif (self.free_space or self.press_air) and self.exe.force is None and self._barrier is None:
            # 上层保证这个高度碰不到东西(离预计接触高度几厘米以上):零偏用 0.3 s 的时间常数跟着走,不设 3 N 的门。
            # 手臂从半米高处降下来,位形变了很多,零偏能变好几牛;只靠下面那条 3 s 的,降到桌面附近时读数里还带着这段漂移。
            self._f_bias = self._f_bias + min(1.0, dt / 0.3) * dev
            dev = raw - self._f_bias
        elif self.exe.force is None and self._barrier is None and float(np.linalg.norm(dev)) < 3.0:
            self._f_bias = self._f_bias + min(1.0, dt / 3.0) * dev
            dev = raw - self._f_bias
        self.F_filt = self.F_filt + min(1.0, dt / 0.02) * (dev - self.F_filt)
        self.exe.F_meas = self.F_filt

    def enable_force(self, sign: float = -1.0, k_env: float | None = None, f_safe: float = 12.0, f_abort: float = 15.0) -> None:
        """打开第 3 层。sign:O_F_ext_hat_K 乘上它 = 机器人对环境的力(触碰标定量出来的,正常是 -1)。
        k_env:标定量到的接触刚度 N/m(指令位置每往里 1 m 力涨多少);导纳增益按它取,保证「增益 × 刚度 × 延迟」留有余量。"""
        if self._state is None or self._state.get("wrench") is None:
            raise RuntimeError("桥接的状态包里没有外力估计(要用 franka_joint_bridge_rt 的新版本)")
        k = 1.5e4 if k_env is None else float(np.clip(k_env, 2.0e3, 6.0e4))
        self.k_adm = float(np.clip(0.3 / (k * 0.10), 5.0e-5, 1.0e-3))  # m/s 每 N;0.10 s 是桥接 + 机器人的跟随延迟
        self.force_sign, self.f_safe, self.f_abort = float(sign), float(f_safe), float(f_abort)
        self.tare(0.4)
        self.F_filt = np.zeros(3)
        self.force_on = True

    def tare(self, seconds: float = 0.4) -> np.ndarray:
        """去皮:取最近 seconds 秒外力读数的平均当零偏。调用时手臂要静止、没有碰着东西。"""
        time.sleep(seconds + 0.05)
        now = time.perf_counter()
        xs = [r for (t_, r) in self._f_hist if now - t_ <= seconds]
        if len(xs) < 5:
            raise RuntimeError("去皮时没有收到足够的外力读数")
        self._f_bias = np.mean(xs, axis=0)
        ws = [r for (t_, r) in self._w_hist if now - t_ <= seconds]
        if len(ws) >= 5:
            self._m_bias = np.mean(ws, axis=0)[3:]
        self.F_filt, self.M_filt = np.zeros(3), np.zeros(3)
        return self._f_bias.copy()

    # ───────────────────────────────────────── 悬空模板(2026-10-11,第 3 层)
    def record_start(self) -> None:
        """开始录 6 维原始读数(cl 时间戳)。"""
        self._rec = []

    def record_stop(self) -> tuple:
        """结束录制,返回 (t (n,), W (n,6))。"""
        rec, self._rec = self._rec or [], None
        if not rec:
            return np.zeros(0), np.zeros((0, 6))
        t = np.array([r[0] for r in rec]); W = np.array([r[1] for r in rec])
        return t, W

    def set_template(self, t_rec: np.ndarray, W: np.ndarray, t_ref_rec: float, smooth_s: float = 0.08) -> dict:
        """用悬空那一遍的录制做模板。t_ref_rec:录制里路径到达第一个路点的 cl 时间;模板按 τ = t − t_ref_rec 存,并做 smooth_s 的滑动平均(抑制噪声,保留位形相关的慢变化)。
        之后调用 template_arm(t_ref) 告诉它落笔那一遍的 t_ref,模板才开始生效。返回模板的统计。"""
        sel = t_rec >= t_ref_rec - 0.05
        tau, Wt = t_rec[sel] - t_ref_rec, W[sel]
        if len(tau) < 10:
            raise RuntimeError("悬空模板录制的样本太少")
        n_s = max(1, int(round(smooth_s / max(float(np.median(np.diff(tau))), 1e-3))))
        if n_s > 1:
            ker = np.ones(n_s) / n_s
            Wt = np.stack([np.convolve(np.pad(Wt[:, k], (n_s // 2, n_s - 1 - n_s // 2), mode="edge"), ker, mode="valid") for k in range(6)], 1)
        self.template = {"tau": tau, "W": Wt, "t_ref": None}
        return {"samples": int(len(tau)), "T": float(tau[-1]), "F_mean": Wt[:, :3].mean(0).tolist(), "F_ptp": np.ptp(Wt[:, :3], axis=0).tolist(),
                "M_ptp": np.ptp(Wt[:, 3:], axis=0).tolist()}

    def template_arm(self, t_ref: float | None) -> None:
        """模板从 cl 时间 t_ref(落笔那一遍路径到达第一个路点的时刻)起生效;None = 停用。"""
        if self.template is not None:
            self.template["t_ref"] = t_ref
        self.template_active = False

    def template_clear(self) -> None:
        self.template, self.template_active = None, False

    def force_noise(self, seconds: float = 0.4) -> float:
        now = time.perf_counter()
        xs = np.array([r for (t_, r) in self._f_hist if now - t_ <= seconds])
        return float(np.linalg.norm(xs.std(axis=0))) if len(xs) > 5 else float("nan")

    def _tx_loop(self) -> None:
        seq, nxt = 0, time.perf_counter()
        lo, hi = self.lim.q_min + 0.02, self.lim.q_max - 0.02
        while self._running:
            now = time.perf_counter()
            t = now - self.t0
            with self._lock:
                st = self._state
            q_ref, _ = self.exe.reference(t)
            ok = bool(np.all(np.isfinite(q_ref)))
            if ok and self.force_on:
                q_ref = self._force_step(t, q_ref, st, self.send_dt)
                ok = bool(np.all(np.isfinite(q_ref)))
            if ok and (self.press is not None or self._press_d != 0.0):
                q_ref = self._press_step(q_ref, self.send_dt)
                ok = bool(np.all(np.isfinite(q_ref)))
            if ok and now < self._relax_until:                             # 力太大:先把指令拉回实测位置(压力随之松掉),然后才报故障
                q_ref = st["q"].copy()
            elif self._relax_reason is not None:
                self.fault, self._relax_reason = self.fault or self._relax_reason, None
            # 4 ms 内目标跳了 0.03 rad 以上:不发,原地保持,记故障。例外:新目标就在实测位置附近(规划器把参考重置到实测时会这样),
            # 往机器人实际所在的地方靠总是安全的,桥接自己还会限速。
            if ok and float(np.abs(q_ref - self._last_sent).max()) > 0.03 and float(np.abs(q_ref - st["q"]).max()) > 0.05:
                ok, self.fault = False, self.fault or "关节参考跳变"
            if ok and self.fault is None:
                self._last_sent = np.clip(q_ref, lo, hi)
            seq += 1
            active = self.active and self.fault is None
            try:
                self._tx.sendto(struct.pack(CMD_FMT, CMD_MAGIC, seq & 0xFFFFFFFF, *self._last_sent, float(self.grip_frac), FLAG_ACTIVE if active else 0), self._cmd_addr)
            except OSError:
                pass
            nxt += self.send_dt
            time.sleep(max(0.0, nxt - time.perf_counter()))

    def _force_step(self, t: float, q_ref: np.ndarray, st: dict, dt: float) -> np.ndarray:
        """力轴的执行(对应仿真里 Executor.torque 的力轴部分),250 Hz。
        接触判定、前馈门控、积分和仿真一样;差别在最后一步:仿真是直接出力矩(沿力轴 200 N/m 的软弹簧 + 前馈力),
        这里是导纳 —— 指令位置沿力轴以 k_adm ×(想要的力 - 实测的力)的速度挪,稳态时实测力 = 想要的力,效果相当于同一根软弹簧。"""
        exe, adm, m = self.exe, self._adm, self.m
        fa = exe.force
        Fn = 0.0
        if fa is not None:
            n = fa["n"]
            adm["n"] = n
            Fn = float(n @ self.F_filt)
            want = (Fn < exe.contact_off) if exe.in_contact else (Fn > exe.contact_on)
            exe._timer = exe._timer + dt if want else 0.0
            if exe._timer >= (exe.off_time if exe.in_contact else 0.02):
                exe.in_contact, exe._timer = not exe.in_contact, 0.0
            exe.g_c = min(1.0, exe.g_c + dt / 0.05) if exe.in_contact else max(0.0, exe.g_c - dt / 0.1)
            if exe.in_contact and fa["F_des"] is not None:
                exe.W_I = float(np.clip(exe.W_I + exe.k_int * (fa["F_des"] - Fn) * dt, -exe.int_limit, exe.int_limit))
            elif not exe.in_contact:
                exe.W_I *= max(0.0, 1.0 - dt / 0.1)
            exe.f_axis = exe.g_c * exe.ff(t) + exe.W_I
            if Fn > self.f_abort and self._relax_reason is None and self.fault is None:
                self._relax_until = time.perf_counter() + 0.4
                self._relax_reason = f"力轴上的压力 {Fn:.1f} N 超过了 {self.f_abort:.0f} N,已松开并停下"
        else:
            exe.f_axis = 0.0
        contact = fa is not None and exe.in_contact
        if not contact and adm["c"] is None:
            adm["d"] = 0.0
            return q_ref                                                   # 自由运动:和以前完全一样,不做任何改动
        self._txd.qpos[:7] = q_ref
        mujoco.mj_kinematics(m, self._txd); mujoco.mj_comPos(m, self._txd)
        p_ref, _, J = mj_tcp(m, self._txd, self.kin.site)
        n = adm["n"]
        ref_n = float(n @ p_ref)
        # c 是沿力轴【实际发出去的】指令位置(绝对量)。参考会跳(碰上 / 脱开 / 撤掉力轴时规划器把参考重置到实测位置),
        # 但 c 不跳:偏移 d = c - 参考 每一拍重新算,所以发出去的指令是连续的。
        if contact:
            self._txd2.qpos[:7] = st["q"]
            mujoco.mj_kinematics(m, self._txd2); mujoco.mj_comPos(m, self._txd2)
            p_meas = mj_tcp(m, self._txd2, self.kin.site)[0]
            if adm["c"] is None:
                adm["c"] = ref_n
            f_cmd = exe.k_force * float(n @ (p_ref - p_meas)) + exe.f_axis
            adm["c"] += float(np.clip(self.k_adm * (f_cmd - Fn), -0.005, 0.005)) * dt
            adm["c"] = ref_n + float(np.clip(adm["c"] - ref_n, -0.03, 0.03))
        else:                                                              # 不在接触:指令位置以 1 cm/s 回到参考上
            adm["c"] += float(np.clip(ref_n - adm["c"], -0.01 * dt, 0.01 * dt))
            if abs(adm["c"] - ref_n) < 1e-6:
                adm["c"], adm["d"] = None, 0.0
                return q_ref
        d = adm["c"] - ref_n
        adm["d"] = d
        J6 = J[:, :7]
        dq = J6.T @ np.linalg.solve(J6 @ J6.T + 1e-6 * np.eye(6), np.concatenate([n * d, np.zeros(3)]))
        return q_ref + dq

    # ───────────────────────────────────────── 笔压闭环(程序级,不经过规划器和大模型)
    _press_d = 0.0

    def press_on(self, n, point, z_on: float, F_des: float, k_env: float | None = None, d_min: float = -0.0015, d_max: float = 0.0015,
                 rate: float = 0.003, mode: str = "track", settle: float = 0.8, z_off: float | None = None, k_cap: float = 1.5e-3,
                 hold_z: bool = False, hold_lim: float = 0.001, slow_gain: float | None = None, collapse_frac: float = 0.35, collapse_s: float = 0.4,
                 F_touch: float = 0.8, probe_lim: float = 0.012, track_gain: float = 0.0,
                 arm_s: float = 0.0, confirm_s: float = 0.0, z_floor: float | None = None, feather: bool = False, feather_lift: float = 0.0) -> None:
        """打开笔压闭环。n:压向纸面的方向(基座系单位向量,纸平放就是 [0,0,-1]);point:被控点(笔尖)在工具坐标下的位置;
        z_on:被控点的【参考】外法向高度 h=-n·p 低于它就算「落笔」(朝下写字时 h 就是基座 z)(只在落笔时调 d);F_des:目标笔压(N,沿 n);k_env:碰纸量到的刚度(N/m),
        增益按它取(留「增益 × 刚度 × 0.1 s 延迟」≈ 0.3 的余量;量不出时按 4 N/mm 的硬接触算 —— 70 N 夹紧后真机就是这个量级);
        d 限制在 [d_min, d_max](米,正 = 更深),每秒最多变 rate。抬笔时 d 以 5 mm/s 退回 0(2026-10-08 改;原来保持不变),press_off() 之后同样退回 0。
        mode:"track" = 落笔期间一直调(原来的做法);"hold" = 每一笔只在落笔后的头 settle 秒里调,之后这一笔里 d 冻住。
        z_off:落笔之后参考要抬到它以上才算抬笔(默认 = z_on,和原来一样;hold 模式下给高一点,免得参考的小起伏被当成抬笔又落笔)。
        k_cap:增益的上限(m/s 每 N);软模式下接触刚度只有几百 N/m,上层会放宽它。
        hold_z(只在 mode="hold" 时有用;纸面水平、路径在一笔之内高度不变时才能开):深度定下来之后,这一笔里把【指令的笔尖高度】锁在定下来那一刻的值 ——
        规划器的参考高度飘多少,d 就反向补多少(只用关节角,不看力读数),最多补 ±hold_lim。
        2026-10-08 20:34 真机:往机械臂方向写的笔画里参考的笔尖高度从字顶到字底抬了 0.75 mm(路径要求不变),比 0.4 mm 的压入深度还大,字的下半截离纸。
        2026-10-11(第 3 层慢回路):
        slow_gain(米 / 牛,每一笔):一笔写完,按这一笔落笔期间的平均读数和目标之差,把【下一笔】的基准深度 d_base 挪 slow_gain × 误差(单笔最多 0.3 mm,总量在 [d_min, d_max] 内);
            抬笔时 d 退到 d_base 而不是 0。默认 = 0.3 / k_env(每笔纠正约 30% 的误差)。None 关掉就是原来的行为。
        collapse_frac / collapse_s(刚度坍塌检测):hold 模式下深度定下来之后,读数掉到定下来那一刻的 collapse_frac 以下并持续 collapse_s 秒 = 深度没变、力却没了,
            多半是笔在指间转开、笔尖抬离;记一次 collapse,并重新进入「定压」阶段(再调 settle 秒)。
        mode="probe"(2026-10-12 晚,「每笔落笔探到力再走」):路径把每一笔的落笔段参考压到纸面以下几毫米、慢落;参考一进 z_on 以下就开始盯读数(零偏冻住),
            读数过 F_touch 的那一刻记下【指令笔尖高度】为接触高度 z_contact,之后这一笔里指令笔尖 = z_contact − d_press,d_press 在头 settle 秒里按读数调(−d_max…d_max,
            允许退让:硬接触下读数过 F_touch 那一刻往往已经带着预压),然后冻住(track_gain > 0:行笔中继续按 track_gain × k 的增益微调 —— 仿真硬接触下 1.0 才能把笔压稳在 ±0.5 N,2026-10-13);
            参考继续往下走、或者沿笔画走时高度起伏,都被 d 抵消(最多 ±probe_lim)。抬笔(参考高过 z_off)复位,下一笔重新探。没探到力的笔记一次 miss(参考走到底也没读数:笔尖悬空)。
            真机硬接触(5 N/mm)下靠碰纸一次算出的高度写字没有余量(10-12 真机:1 mm 误差 = 悬空或 5 N),这个模式不依赖那个高度。
            2026-10-13 真机 16:11(「水」最后一笔没写上:笔尖还在纸面上方 3.5 mm,横移 + 下降带出的假读数就过了 F_touch,接触高度锁高了,压深顶到上限也够不到纸;
            「山」三笔都在刚进 z_on 那一刻触发)加三道:
            arm_s:参考进 z_on 之后的头 arm_s 秒不判接触,零偏继续快速跟随(= 在慢落的速度下重新去皮,把运动带出的读数清掉);
            confirm_s:读数要连续 confirm_s 秒都 ≥ F_touch 才算接触(接触高度仍记第一次过门槛那一刻的);
            误判兜底:压深顶在 +d_max 而读数 < F_touch 持续 0.15 s = 刚才那次接触是假的 → 撤销,以 3 mm/s 继续往参考(纸面以下)慢落重新探;
                     读数在 F_touch 和 F_des − 0.5 之间持续 0.3 s = 碰到了但锁高了 → 把接触高度改成现在的指令高度再压(每笔一次)。
            z_floor:指令笔尖外法向高度 h=-n·p 的下限(朝下时为基座 z;笔杆 / 笔头不蹭纸的余量),上面两条怎么往下找都不越过它。
            feather(2026-10-13 晚,「轻写」):目标笔压比接触门槛还低(用户要 0.5 N 那种「字清楚但很轻」)时用。力读数悬空就有 ±1 N 的漂移,闭环调不出 0.5 N;
                改成按位置:每笔照常探到纸(读数过 F_touch 记接触高度),然后把指令笔尖放在「接触高度 + (F_des − 过门槛那一刻的读数) / 刚度」处(负 = 比接触点略浅),
                这一笔里不再按读数调。相当于 16:11 真机那次无意中做出的效果(笔尖贴着纸面划)。"""
        if not self.force_on:
            raise RuntimeError("笔压闭环要先 enable_force()")
        k = 4.0e3 if k_env is None or not np.isfinite(k_env) else float(np.clip(k_env, 5.0e2, 6.0e4))
        sg = (0.3 / k) if slow_gain is None else float(slow_gain)
        n = np.asarray(n, dtype=float); n = n / np.linalg.norm(n)
        self.press = {"n": n, "point": np.asarray(point, dtype=float), "z_on": float(z_on), "F_des": float(F_des),
                      "k": float(np.clip(0.3 / (k * 0.10), 5.0e-5, k_cap)), "d_min": float(d_min), "d_max": float(d_max), "rate": float(rate),
                      "mode": mode, "settle": float(settle), "hold_z": bool(hold_z), "hold_lim": float(hold_lim), "z_latch": None, "d_latch": 0.0, "z_off": float(z_on if z_off is None else max(z_off, z_on)), "t_down": 0.0, "strokes": [],
                      "active": False, "t_active": 0.0, "F_sum": 0.0, "n_sum": 0, "n_lo": 0, "n_hi": 0,
                      "slow_gain": sg, "d_base": 0.0, "stroke_F": [], "F_settle": None, "t_low": 0.0, "collapse_frac": float(collapse_frac), "collapse_s": float(collapse_s), "collapses": [],
                      "F_touch": float(F_touch), "probe_lim": float(probe_lim), "track_gain": float(track_gain), "arm_s": float(arm_s), "confirm_s": float(confirm_s),
                      "z_floor": (None if z_floor is None else float(z_floor)), "n_false": 0, "n_reanchor": 0, "feather": bool(feather), "feather_lift": float(feather_lift), "k_env": float(k), "contact": False, "z_contact": None, "d_press": 0.0, "n_contact": 0, "n_miss": 0}

    def _press_shift(self) -> np.ndarray:
        n_ = self.press["n"] if self.press is not None else np.array([0.0, 0.0, -1.0])
        return n_ * self._press_d

    def press_off(self) -> dict | None:
        """关闭笔压闭环,返回统计(最终偏移、落笔总时长、落笔期间的平均读数、顶在上下限的时间占比)。偏移本身由发送线程慢慢退回 0。"""
        pr, self.press, self.bias_hold, self.press_air = self.press, None, False, False
        if pr is None:
            return None
        n_ = max(1, pr["n_sum"])
        return {"d_final_mm": self._press_d * 1000, "d_min_mm": pr["d_min"] * 1000, "d_max_mm": pr["d_max"] * 1000, "active_s": pr["t_active"],
                "d_peak_mm": pr.get("d_peak", 0.0) * 1000, "F_mean_n": (pr["F_sum"] / pr["n_sum"]) if pr["n_sum"] else None, "F_des_n": pr["F_des"], "at_min_frac": pr["n_lo"] / n_, "at_max_frac": pr["n_hi"] / n_,
                "mode": pr["mode"], "strokes": pr["strokes"], "d_base_mm": pr["d_base"] * 1000, "collapses": pr["collapses"], "slow_gain_mm_per_n": pr["slow_gain"] * 1000,
                "n_contact": pr.get("n_contact", 0), "n_miss": pr.get("n_miss", 0), "n_false": pr.get("n_false", 0), "n_reanchor": pr.get("n_reanchor", 0)}

    def _press_step(self, q_ref: np.ndarray, dt: float) -> np.ndarray:
        """发送线程里每拍一次(250 Hz):按笔压误差调偏移 d,再把 d 沿 n 折成关节量加到参考上。"""
        pr, d = self.press, self._press_d
        m, td = self.m, self._txd3
        td.qpos[:7] = q_ref
        mujoco.mj_kinematics(m, td); mujoco.mj_comPos(m, td)
        p_ref, R_ref, J = mj_tcp(m, td, self.kin.site)
        if pr is None or self._barrier is not None or self.fault is not None:   # 关了 / 触发了接触保护 / 故障:退回 0
            d += float(np.clip(-d, -0.005 * dt, 0.005 * dt))
            self.bias_hold, self.press_air = False, False
            if pr is not None:
                pr["active"] = False
        else:
            n = pr["n"]
            z_ref = float(-n @ (p_ref + R_ref @ pr["point"]))  # outward-normal height; identical to base z for downward writing
            active = z_ref <= (pr["z_off"] if pr["active"] else pr["z_on"])
            if pr["mode"] == "probe" and pr.get("lifting"):                  # 抬笔判定已触发:笔尖真的离纸(力 < F_touch/2 持续 50 ms)才解除(见 sim.py 同处)
                pr["t_free"] = pr.get("t_free", 0.0) + dt if float(n @ self.F_filt) < 0.5 * pr["F_touch"] else 0.0
                if pr["t_free"] >= 0.05:
                    pr["lifting"], pr["t_free"] = False, 0.0
                else:
                    active = False
            elif active and pr["mode"] == "probe" and pr["active"] and pr["contact"] and pr["z_contact"] is not None and z_ref > pr["z_contact"] + pr.get("lift_mm", 0.008):
                active, pr["lifting"] = False, True                                               # 参考抬离接触高度 2 mm 以上 = 抬笔(见 sim.py 同处)
            if active and pr["mode"] == "probe":
                Fn = float(n @ self.F_filt)
                arming = False
                if not pr["active"]:                                         # 新的一笔:从头探
                    pr["t_down"], pr["stroke_F"], pr["contact"], pr["z_contact"], pr["d_press"] = 0.0, [], False, None, 0.0
                    pr["t_arm"], pr["t_over"], pr["z_first"], pr["F_first"], pr["reprobing"], pr["reanchored"], pr["t_sat"] = 0.0, 0.0, None, 0.0, False, False, 0.0
                if not pr["contact"]:
                    rate_ = 0.003 if pr["reprobing"] else 0.005              # 探的时候跟着参考走(偏移退回 0);误判后重新探按慢落的速度下去
                    d += float(np.clip(-d, -rate_ * dt, rate_ * dt))
                    pr["t_arm"] += dt
                    if pr["t_arm"] < pr["arm_s"] and not pr["reprobing"]:
                        arming = True                                        # 刚进 z_on:先不判接触,零偏继续快速跟随(去皮)
                    elif Fn >= pr["F_touch"]:
                        if pr["t_over"] <= 0.0:
                            pr["z_first"], pr["F_first"] = z_ref - d, Fn     # 接触高度 = 第一次过门槛那一刻的指令笔尖高度(z_ref − d)
                        pr["t_over"] += dt
                        if pr["t_over"] >= pr["confirm_s"]:
                            pr["contact"], pr["z_contact"], pr["t_down"], pr["t_sat"] = True, pr["z_first"], 0.0, 0.0
                            pr["d_press"] = float(np.clip(pr["z_first"] - (z_ref - d), -pr["d_max"], pr["d_max"]))   # 复核期间参考又往下走了一点:接着现在的高度压,不往回弹
                            if pr["feather"]:                                # 轻写:压深按位置定一次(相对接触高度),之后不按读数调
                                # feather_lift(米):在上面那个位置的基础上再抬高这么多。19:53 真机「张」只比接触点浅 0.09 mm,字迹仍然很实(马克笔头一碰就出墨),要更淡得让笔头只是轻轻蹭着
                                pr["d_press"] = float(np.clip((pr["F_des"] - pr["F_first"]) / pr["k_env"] - pr["feather_lift"], -0.0015, 0.0006))
                            pr["n_contact"] += 1
                            pr["strokes"].append({"t": time.perf_counter() - self.t0, "z_contact": pr["z_contact"], "F_touch_n": pr["F_first"], "d_mm": 0.0, "F_n": Fn, "z_fix_min_mm": 0.0, "z_fix_max_mm": 0.0})
                    else:
                        pr["t_over"] = 0.0
                else:
                    pr["t_down"] += dt
                    pr["stroke_F"].append(Fn)
                    g = pr["k"] if pr["t_down"] < pr["settle"] else pr["k"] * pr["track_gain"]   # 定压:接触后头 settle 秒按读数把压深调到目标力;之后按 track_gain 微调(0 = 冻住)
                    if pr["feather"]:
                        g = 0.0
                        pr["strokes"][-1].update({"d_mm": pr["d_press"] * 1000, "F_n": Fn, "feather": True})
                    if g > 0.0:
                        pr["d_press"] = float(np.clip(pr["d_press"] + float(np.clip(g * (pr["F_des"] - Fn), -pr["rate"], pr["rate"])) * dt, -pr["d_max"], pr["d_max"]))
                        pr["strokes"][-1].update({"d_mm": pr["d_press"] * 1000, "F_n": Fn})
                    want = float(np.clip((z_ref - pr["z_contact"]) + pr["d_press"], -pr["probe_lim"], pr["probe_lim"]))   # 指令笔尖 = z_contact − d_press,参考怎么走都抵消
                    d += float(np.clip(want - d, -0.02 * dt, 0.02 * dt))
                    pr["t_active"] += dt; pr["F_sum"] += Fn; pr["n_sum"] += 1
                    pr["n_hi"] += int(abs(pr["d_press"]) >= pr["d_max"] - 1e-6)
                    pr["d_peak"] = max(pr.get("d_peak", 0.0), pr["d_press"])
                    # 误判兜底:压深顶到上限、指令也已经走到位,读数还是不够
                    at_cap = (not pr["feather"]) and pr["d_press"] >= pr["d_max"] - 1e-6 and abs(want - d) < 2e-4
                    pr["t_sat"] = pr["t_sat"] + dt if (at_cap and Fn < pr["F_des"] - 0.5) else 0.0
                    if at_cap and Fn < pr["F_touch"] and pr["t_sat"] >= 0.15:
                        pr["strokes"][-1].update({"false_contact": True})   # 刚才那次「接触」是假的(笔尖还悬着):撤销,继续往下探
                        pr["contact"], pr["z_contact"], pr["d_press"], pr["reprobing"], pr["t_over"], pr["t_sat"] = False, None, 0.0, True, 0.0, 0.0
                        pr["n_contact"] -= 1; pr["n_false"] += 1
                    elif at_cap and pr["t_sat"] >= 0.3 and not pr["reanchored"]:
                        pr["z_contact"], pr["d_press"], pr["reanchored"], pr["t_sat"] = pr["z_contact"] - pr["d_press"], 0.0, True, 0.0   # 碰到了但锁高了:接触高度改成现在的指令高度,再往下压
                        pr["t_down"] = 0.0
                        pr["n_reanchor"] += 1
                        pr["strokes"][-1].update({"reanchor_mm": pr["d_max"] * 1000, "z_contact": pr["z_contact"]})
                if pr["z_floor"] is not None:
                    d = min(d, max(0.0, z_ref - pr["z_floor"]))              # 指令笔尖高度(z_ref − d)不低于 z_floor
            elif active:
                Fn = float(n @ self.F_filt)
                if not pr["active"]:
                    pr["t_down"], pr["z_latch"], pr["stroke_F"], pr["F_settle"], pr["t_low"] = 0.0, None, [], None, 0.0   # 新的一笔
                seeking = pr["mode"] != "hold" or pr["t_down"] < pr["settle"]
                pr["t_down"] += dt
                pr["stroke_F"].append(Fn)
                if pr["mode"] == "hold" and not seeking and pr["F_settle"] is not None and pr["F_settle"] > 0.8:
                    # 刚度坍塌检测:深度没变、读数却掉到定压时的一小部分 → 笔尖多半抬离了纸(笔在指间转开)。记一次,重新定压
                    pr["t_low"] = pr["t_low"] + dt if Fn < pr["collapse_frac"] * pr["F_settle"] else 0.0
                    if pr["t_low"] >= pr["collapse_s"]:
                        pr["collapses"].append({"t": time.perf_counter() - self.t0, "F_settle": pr["F_settle"], "F_now": Fn, "d_mm": d * 1000})
                        pr["t_down"], pr["z_latch"], pr["F_settle"], pr["t_low"] = 0.0, None, None, 0.0
                        seeking = True
                if seeking:
                    d += float(np.clip(pr["k"] * (pr["F_des"] - Fn), -pr["rate"], pr["rate"])) * dt
                    d = float(np.clip(d, pr["d_min"], pr["d_max"]))
                    if pr["mode"] == "hold" and pr["t_down"] >= pr["settle"]:   # 这一笔的深度定下来了:记一条(定下来时的偏移和读数)
                        pr["strokes"].append({"t": time.perf_counter() - self.t0, "d_mm": d * 1000, "F_n": Fn, "z_fix_min_mm": 0.0, "z_fix_max_mm": 0.0})
                        pr["z_latch"], pr["d_latch"], pr["F_settle"] = z_ref - d, d, Fn   # 指令的笔尖高度 = 参考 - d(d 正 = 更深)
                elif pr["hold_z"] and pr["z_latch"] is not None:
                    # 行笔:指令的笔尖高度锁在 z_latch。参考飘高了 d 就加深,飘低了就减浅;每秒最多变 rate,离定下来时的 d 最多 hold_lim
                    want = float(np.clip(z_ref - pr["z_latch"], pr["d_latch"] - pr["hold_lim"], pr["d_latch"] + pr["hold_lim"]))
                    d += float(np.clip(want - d, -pr["rate"] * dt, pr["rate"] * dt))
                    rec = pr["strokes"][-1]
                    rec["z_fix_min_mm"] = min(rec["z_fix_min_mm"], (d - pr["d_latch"]) * 1000)
                    rec["z_fix_max_mm"] = max(rec["z_fix_max_mm"], (d - pr["d_latch"]) * 1000)
                pr["t_active"] += dt; pr["F_sum"] += Fn; pr["n_sum"] += 1
                pr["n_lo"] += int(d <= pr["d_min"] + 1e-6); pr["n_hi"] += int(d >= pr["d_max"] - 1e-6)
                pr["d_peak"] = max(pr.get("d_peak", 0.0), d)
            else:
                # 抬笔:偏移以 5 mm/s 退回基准深度 d_base(原来是 0),每一笔都从基准深度重新调(2026-10-08 14:37 真机:第一笔里积累的 +2.6 mm 原样带到第二笔落点,
                # 落笔 3.8 mm 深、13 N,触发保护。原来的设计是抬笔时保持不变)
                if pr["active"] and pr["mode"] == "probe" and not pr["contact"]:
                    pr["n_miss"] += 1                                      # 探到底也没读数:这一笔笔尖悬空(笔尖估计偏高 / 读数失灵)
                    pr["strokes"].append({"t": time.perf_counter() - self.t0, "z_contact": None, "F_touch_n": None, "d_mm": 0.0, "F_n": 0.0, "miss": True, "z_fix_min_mm": 0.0, "z_fix_max_mm": 0.0})
                if pr["active"] and pr["mode"] != "probe" and len(pr["stroke_F"]) >= 25:          # 这一笔刚结束:慢回路 —— 按这一笔的平均读数挪下一笔的基准深度
                    err = pr["F_des"] - float(np.mean(pr["stroke_F"]))
                    step_ = float(np.clip(pr["slow_gain"] * err, -0.0003, 0.0003))
                    pr["d_base"] = float(np.clip(pr["d_base"] + step_, pr["d_min"], pr["d_max"]))
                    if pr["strokes"]:
                        pr["strokes"][-1].update({"F_mean_n": float(np.mean(pr["stroke_F"])), "d_base_next_mm": pr["d_base"] * 1000})
                    pr["stroke_F"] = []
                d += float(np.clip(pr["d_base"] - d, -0.005 * dt, 0.005 * dt))
            pr["active"], self.bias_hold = active, active
            self.press_air = (not active) and z_ref > pr["z_on"] + (0.0005 if pr["mode"] == "probe" else 0.004)   # probe:z_on 本身就是慢落段顶,再往上就是空中
            if active and pr["mode"] == "probe" and not pr["contact"] and not pr.get("reprobing") and pr.get("t_arm", 0.0) < pr.get("arm_s", 0.0):
                self.bias_hold, self.press_air = False, True                # 刚进 z_on 的头 arm_s 秒:不冻零偏,继续快速跟随(去皮)
        self._press_d = d
        if abs(d) < 1e-7:
            self._press_d = 0.0
            return q_ref
        n_ = pr["n"] if pr is not None else np.array([0.0, 0.0, -1.0])
        J6 = J[:, :7]
        dq = J6.T @ np.linalg.solve(J6 @ J6.T + 1e-6 * np.eye(6), np.concatenate([n_ * d, np.zeros(3)]))
        return q_ref + dq

    def _checked_set_plan(self, stamp, Q, DQ, FF=None, force=None, reset=False) -> None:
        """计划送给执行(发送线程)之前的最后一道检查:有限、在限位内、速度不超过上限。不合格就不换,继续用旧计划。"""
        bad = (not (np.all(np.isfinite(Q)) and np.all(np.isfinite(DQ))) or np.any(Q < self.lim.q_min) or np.any(Q > self.lim.q_max)
               or float(np.abs(DQ).max()) > self.dq_cap)
        if bad:
            self.rejected_plans += 1
            return
        self._raw_set_plan(stamp, Q, DQ, FF, force, reset=reset)

    # ───────────────────────────────────────── 覆盖仿真版和被控对象打交道的三个方法
    def _sync(self) -> None:
        with self._lock:
            st, age = self._state, time.perf_counter() - self._state_time
        if age > self.state_timeout and not self._paused:
            self.fault = self.fault or f"状态包中断了 {age * 1000:.0f} ms"
        if self.fault is not None:
            raise RuntimeError(f"真机闭环中止:{self.fault}")
        self.d.qpos[:7], self.d.qvel[:7] = st["q"], st["dq"]
        self.d.qpos[7:9] = max(0.0, self._ext_state["width"] if self.ext is not None else st["grip_w"]) / 2.0
        mujoco.mj_forward(self.m, self.d)
        self.t = time.perf_counter() - self.t0
        self._cycle_start = time.perf_counter()

    def _apply_gripper(self, g: dict) -> None:
        if g["width"] < 0.04 and self.hand_guard is not None:          # 2026-11-13:合爪前看手(这条路是后台线程合爪,异常会被吞,改成直接记故障)
            try:
                self.hand_guard_check_grip()
            except RuntimeError as e:
                self.fault = self.fault or str(e)
                return
        if self.ext is None:
            self.grip_frac = 1.0 if g["width"] >= 0.04 else 0.0        # 桥接的夹爪是二值的:张开 / 用启动时给定的力夹住
            return
        if self._ext_state["busy"]:
            return
        self._ext_state.update({"busy": True, "target": 0.08 if g["width"] >= 0.04 else 0.0})
        threading.Thread(target=self._ext_gripper, args=(g["width"] >= 0.04, float(g["force"])), daemon=True).start()

    def _tool(self, name: str, args: list, report: bool = False, timeout: float = 30.0) -> tuple:
        """跑一个夹爪 / 只读程序,返回 (returncode, 输出尾巴, report 字典)。ext 里有 "ssh"(如 ["ssh", "user@172.16.0.1"])时
        在边缘卡上跑(2026-10-20 跨机:FR3 的 FCI 连在边缘卡上),报告写在那边的 /dev/shm 再 cat 回来。"""
        e = self.ext
        if e.get("ssh"):
            rp = f"/dev/shm/brainary_grip_{os.getpid()}_{name}.json"
            line = " ".join([f"{e['bin_dir']}/{name}", *[str(a) for a in args], *(["--report", rp] if report else [])])
            r = subprocess.run(list(e["ssh"]) + [f"rm -f {rp}; {line}; echo __RC=$?; [ -f {rp} ] && cat {rp}"], capture_output=True, text=True, timeout=timeout + 10)
            txt = r.stdout or ""
            rc = int(txt.split("__RC=")[1].split()[0]) if "__RC=" in txt else (r.returncode or 255)
            tail = txt.split("__RC=")[1].split("\n", 1)[1] if "__RC=" in txt and "\n" in txt.split("__RC=")[1] else ""
            try:
                rd = json.loads(tail) if report and tail.strip() else {}
            except json.JSONDecodeError:
                rd = {}
            return rc, ((r.stderr or "") + txt.split("__RC=")[0][-200:])[-400:], rd
        env = dict(os.environ, LD_LIBRARY_PATH="/opt/openrobots/lib:" + os.environ.get("LD_LIBRARY_PATH", ""))
        with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
            rp = Path(td) / "report.json"
            r = subprocess.run([str(Path(e["bin_dir"]) / name), *[str(a) for a in args], *(["--report", str(rp)] if report else [])],
                               capture_output=True, text=True, timeout=timeout, env=env)
            rd = json.loads(rp.read_text()) if report and rp.exists() else {}
        return r.returncode, ((r.stderr or "") + (r.stdout or "")[-200:])[-400:], rd

    def _ext_gripper(self, open_: bool, force: float) -> None:
        """另起进程开 / 合夹爪(阻塞 1–3 秒),完成后用只读程序读回真实开度。
        fr3_gripper_grasp 的参数范围:宽度 [0.005, 0.078] m、速度 (0, 0.04] m/s、力 [20, 40] N、容差 (0, 0.010] m,且要求夹爪当前张开 ≥ 75 mm;
        超出范围它直接返回 1、夹爪不动 —— 所以这里先夹到范围内,并且成败只看读回来的开度和报告,不看默认值。"""
        e = self.ext
        out = {"cmd": "open" if open_ else "grasp"}

        def grasp(width):
            # 夹持力上限默认 40 N(fr3_gripper_grasp 自己的范围);上层给了 grasp_bin / force_max 时用放宽了上限的那份程序(写字流程,2026-10-07)
            return self._tool(e.get("grasp_bin", "fr3_gripper_grasp"), [
                "--ip", e["ip"], "--width_m", min(0.078, max(0.005, width)), "--speed_m_s", min(0.04, e.get("speed", 0.04)),
                "--force_n", max(20.0, min(float(e.get("force_max", 40.0)), force)), "--epsilon_m", min(0.010, e.get("epsilon", 0.010)), "--execute"], report=True)

        def read_back():
            _, _, st = self._tool("fr3_readonly_gripper_state", ["--ip", e["ip"]], report=True, timeout=10)
            if st.get("valid"):
                out.update({"width": float(st["width_m"]), "grasped": bool(st.get("is_grasped", False))})
            return st

        try:
            if open_:
                rc, tail, _ = self._tool("fr3_gripper_open", ["--ip", e["ip"], "--speed_m_s", min(0.2, e.get("speed", 0.04)), "--execute"])
            else:
                rc, tail, out["report"] = grasp(e.get("grasp_width", 0.019))
            out["returncode"], out["stderr"] = rc, tail
            st = read_back()
            # 10-30:Franka 只在合到「预期宽度 ± 容差」里才算夹住;预期宽度是感知量的,量错了(侧面看铁盒量成 86 mm,实际 59 mm)
            # 东西明明夹住了也报没夹住。手指停在合拢(~1 mm)和张开(80 mm)之间 = 被东西挡住了:张开,按读回的宽度再夹一次
            # (fr3_gripper_grasp 要求从张开 ≥ 75 mm 开始),夹爪自己就会报夹住、按夹持力保持。物体这时还放在桌面上,张开不会掉。
            if not open_ and st.get("valid") and not out["grasped"] and 0.008 < out["width"] < 0.075:
                first = {"width": out["width"], "returncode": rc, "expected_width": e.get("grasp_width")}
                self._tool("fr3_gripper_open", ["--ip", e["ip"], "--speed_m_s", min(0.2, e.get("speed", 0.04)), "--execute"])
                rc, tail, out["report"] = grasp(first["width"])
                out["returncode"], out["stderr"] = rc, tail
                read_back()
                out["regrasp"] = {"first": first, "grasp_width": round(first["width"], 4)}
        except Exception as ex:                                        # 夹爪程序出错不影响手臂:手臂继续保持
            out.update({"error": f"{type(ex).__name__}: {ex}"})
        self._ext_state.update({"busy": False, "last": out, **({"width": out["width"], "grasped": out["grasped"]} if "width" in out else {})})

    def _advance(self, steps: int, dt: float, wi: int) -> None:
        """等到这个 20 ms 周期结束(关节参考由发送线程一直在发),期间每 4 ms 记一条。规划超时就立刻返回并记下来。"""
        deadline = self._cycle_start + self.mppi.dt
        late = time.perf_counter() - deadline
        if late > 0:
            self.overruns.append({"t": self.t, "late_ms": late * 1e3})
        while True:
            self._log_sample(wi)
            if self.force_on:
                self._guard_step(wi)
            if self.body_guard is not None:
                self._body_step(wi)
            now = time.perf_counter()
            if now >= deadline:
                break
            time.sleep(min(self.log_dt, deadline - now))

    def _guard_step(self, wi: int) -> None:
        """接触保护(和仿真里 _advance 的那一段相同):不是力轴、实测接触力却超过阈值 → 立刻改为保持实测位置,并在那个方向上立一块挡板。"""
        with self._lock:
            st = self._state
        f_mag = float(np.linalg.norm(self.F_filt)) if self.guard_axis is None else max(0.0, float(self.F_filt @ self.guard_axis))
        limit = self.cost_new.guard if (self.cost_new is not None and self.cost_new.guard is not None) else self.f_safe
        ld = self._logd
        ld.qpos[:7] = st["q"]
        mujoco.mj_kinematics(self.m, ld); mujoco.mj_comPos(self.m, ld)
        p_now, _, J_now = mj_tcp(self.m, ld, self.kin.site)
        # Opt-in kinematic guard: stop before the Franka wrench estimate loses validity.
        # Runs on the fast measured-state loop, independently of the 0.5 s task windows.
        if self.jacobian_guard_min is not None:
            margin = float(np.linalg.svd(J_now[:, :7], compute_uv=False)[-1]) if np.isfinite(J_now).all() else float('nan')
            if not np.isfinite(margin) or margin < self.jacobian_guard_min:
                t = time.perf_counter() - self.t0
                self._raw_set_plan(t, np.tile(st['q'], (26, 1)), np.zeros((26, 7)), reset=True)
                self._pending.clear()
                self.jacobian_guard_trip = {'t': t, 'minimum_sv': margin, 'limit': self.jacobian_guard_min,
                                            'q': st['q'].tolist(), 'p': p_now.tolist()}
                self.fault = f'接近外力估计不可靠的位形:Jacobian 最小奇异值 {margin:.4f} < {self.jacobian_guard_min:.4f}，已停止并保持夹持'
                return
        if self.free_z is not None:
            # 2026-10-03 真机:压完往上抬的头几厘米里,力读数因为关节摩擦换向有 6–8 N 的假读数(手臂明明在空中),离 12 N 的保护阈值太近,
            # 而且这种假读数的方向正好是运动方向,误触发后挡板会把「继续往上」挡死。往上走(> 5 mm/s)时压不到桌面上的东西,和高处一样让零偏快速跟随。
            self.free_space = bool(p_now[2] > self.free_z or float((J_now[:3] @ st["dq"])[2]) > 0.005)
        stale_ = (self.force_on and self.wrench_stale_s is not None and self._w_last_change is not None and self.fault is None and float(np.linalg.norm(st["dq"])) > 0.02
                  and (time.perf_counter() - self._w_last_change) > self.wrench_stale_s)
        # 2026-10-13:今天 8 轮带诊断的记录里,O_F_ext_hat_K 会在运动中整包变成 0、过 0.3–3 s 自己恢复(关节外力矩估计照常更新;多发生在第 6 关节 > 2.8 rad 的位形)。
        #   这时接触保护看不见,但机器人自己的碰撞反射(按关节力矩)还在,本体 / 笔 / 相机的高度下界也还在。离桌面够高的自由空间运动(换位形、搬运)不为它中止;
        #   碰纸、写字和贴近桌面时仍然立刻停(那里只能靠读数)。
        if stale_ and self.blind_ok_z is not None and float(p_now[2]) > self.blind_ok_z:
            now_ = time.perf_counter()
            self.blind_s += 0.0 if self._blind_t is None else min(0.1, now_ - self._blind_t)
            self._blind_t = now_
            stale_ = False
        elif not stale_:
            self._blind_t = None
        if stale_:
            t = time.perf_counter() - self.t0
            self._raw_set_plan(t, np.tile(st["q"], (26, 1)), np.zeros((26, 7)), reset=True)   # 原地停住
            self._pending.clear()
            self.wrench_froze_t = self._w_last_change - self.t0            # 冻结起点(cl 时间),写进 run.json 方便事后对
            self.wrench_froze_hist = [(tw - self.t0, w6.copy()) for tw, w6 in list(self._w_hist)]   # 2026-10-13:冻结前后几秒的原始 6 维外力(机器人对环境),事后看是整包不变还是只有某几维
            self.fault = f"外力读数冻结:手臂在动,O_F_ext_hat_K 从 t={self.wrench_froze_t:.1f} s 起 {time.perf_counter() - self._w_last_change:.1f} s 没变(接触保护失明),停下"
            return
        if self.exe.force is None and self.force_cfg is None and self._barrier is None and f_mag > limit:
            t = time.perf_counter() - self.t0
            d_block = self.F_filt / f_mag if self.guard_dir is None else np.asarray(self.guard_dir, dtype=float)
            Q_stop, DQ_stop = np.tile(st["q"], (26, 1)), np.zeros((26, 7))
            if self.guard_retreat > 0.0 and self.guard_dir is None:
                # 2026-10-13 真机 14:50:夹爪本体压到桌面,13 N 触发后原地停住 = 继续压着,读数涨到 23 N、机器人碰撞反射。意外接触(不是碰纸标定)时
                #   整个末端沿受力的反方向平移退开 guard_retreat(不转),0.4 s 内平滑走完再停住
                J6 = J_now[:, :7]
                dq_r = J6.T @ np.linalg.solve(J6 @ J6.T + 1e-4 * np.eye(6), np.concatenate([-d_block * self.guard_retreat, np.zeros(3)]))
                q_r = np.clip(st["q"] + dq_r, self.lim.q_min + 0.02, self.lim.q_max - 0.02)
                if np.all(np.isfinite(q_r)) and float(np.abs(q_r - st["q"]).max()) < 0.15:
                    n_r = max(2, min(25, int(round(0.4 / self.exe.dt_plan))))
                    u = np.clip(np.arange(26) / n_r, 0.0, 1.0)
                    Q_stop = st["q"] + (3 * u ** 2 - 2 * u ** 3)[:, None] * (q_r - st["q"])
                    DQ_stop = ((6 * u - 6 * u ** 2) / (n_r * self.exe.dt_plan))[:, None] * (q_r - st["q"])
            self._raw_set_plan(t, Q_stop, DQ_stop, reset=True)
            self._pending.clear()
            self._barrier, self._reset_next = (p_now.copy(), d_block), True
            self.guard_trips.append({"t": t, "force": f_mag, "limit": limit, "window": wi, "p": p_now.tolist(), "F": self.F_filt.tolist()})
        if self._barrier is not None and float((p_now - self._barrier[0]) @ self._barrier[1]) < -0.005:
            self._barrier = None

    def _body_step(self, wi: int) -> None:
        """手臂本体(腕部连杆、夹爪本体)离桌保护:最低点低于 body_floor 而且还在往下走 → 原地停住,记一次 guard_trips(带 "body")。
        不靠力读数:本体压到桌面时再停就晚了(2026-10-13 真机 14:50)。"""
        with self._lock:
            st = self._state
        if self.fault is not None or self.body_floor is None:
            return
        z, name = self.body_guard(st["q"])
        prev, self._body_prev = self._body_prev, z
        if z < self.body_floor and prev is not None and z < prev - 2e-5 and self._barrier is None:
            t = time.perf_counter() - self.t0
            ld = self._logd
            ld.qpos[:7] = st["q"]
            mujoco.mj_kinematics(self.m, ld); mujoco.mj_comPos(self.m, ld)
            p_now = mj_tcp(self.m, ld, self.kin.site)[0]
            self._raw_set_plan(t, np.tile(st["q"], (26, 1)), np.zeros((26, 7)), reset=True)
            self._pending.clear()
            self._barrier, self._reset_next = (p_now.copy(), np.array([0.0, 0.0, -1.0])), True
            self.guard_trips.append({"t": t, "force": float(np.linalg.norm(self.F_filt)), "limit": 0.0, "window": wi, "p": p_now.tolist(), "F": self.F_filt.tolist(),
                                     "body": name, "body_z": float(z), "body_floor": float(self.body_floor)})

    def _log_sample(self, wi: int) -> None:
        with self._lock:
            st = self._state
        t = time.perf_counter() - self.t0
        m, ld = self.m, self._logd
        ld.qpos[:7] = st["q"]
        mujoco.mj_kinematics(m, ld); mujoco.mj_comPos(m, ld)
        p, R, J = mj_tcp(m, ld, self.kin.site)
        q_ref, dq_ref = self.exe.reference(t)
        self.exe.ref.qpos[:7] = q_ref
        mujoco.mj_kinematics(m, self.exe.ref); mujoco.mj_comPos(m, self.exe.ref)
        p_ref = mj_tcp(m, self.exe.ref, self.kin.site)[0]
        L = self.log
        L["t"].append(t); L["q"].append(st["q"].copy()); L["dq"].append(st["dq"].copy())
        L["p"].append(p); L["R"].append(R); L["v"].append(J @ st["dq"]); L["tau"].append(np.zeros(7))
        L["q_ref"].append(q_ref); L["dq_ref"].append(dq_ref); L["p_ref"].append(p_ref); L["window"].append(wi)
        L["raw_rate"].append(0.0); L["qpos"].append(np.concatenate([st["q"], [st["grip_w"] / 2] * 2])); L["F"].append(self.F_filt.copy())
        L["f_axis"].append(getattr(self.exe, "f_axis", 0.0)); L["contact"].append(bool(self.exe.in_contact)); L["watch"].append(np.zeros(0))
        L["grip"].append((st["grip_w"], 0.0)); L["adm"].append(self._adm["d"]); L["press_d"].append(self._press_d)
        L["M"].append(self.M_filt.copy()); L["tpl"].append(bool(self.template_active))
        if self.grasp_point is not None:                                   # 抓点力矩监控(sim.moment_monitor):预测 r × F 对实测力矩
            self.monitor = moment_monitor(self.F_filt, self.M_filt, R, self.grasp_point)

    def _install(self, comp, frames: dict, code_fn=None) -> None:
        # 2026-10-29:sim.ClosedLoop._start_window 从 10-27 起带 code_fn 调用(LLM→Code 行),这里没跟着改,真机每份规格都报"求值失败"被拒
        if (comp.force_axis is not None or any(t.level == "tcp_force" and t.attr != "grasp_lever" for t in comp.terms)) and not self.force_on:
            raise SpecRejected("这次运行没有打开第 3 层(力):规格里不能有 tcp_force 项(grasp_lever 除外,它是纯几何量)")
        super()._install(comp, frames, code_fn=code_fn)

    def tcp_state(self) -> dict:
        with self._lock:
            st = self._state
        if self.ext is not None:
            x = self._ext_state
            return {"force": self.F_filt.copy(), "moment": self.M_filt.copy(), "contact": bool(self.exe.in_contact or np.linalg.norm(self.F_filt) > 3.0),
                    "engaged": bool(st["flags"] & FLAG_ENGAGED), "hand_ready": True, "gripper_busy": x["busy"],
                    "gripper_last": x["last"], "gripper": {"width": float(x["width"]), "force": float("nan"), "target_width": x["target"], "grasped": x["grasped"]}}
        cmd = 0.08 if self.grip_frac > 0.5 else (0.0 if self.grip_frac >= 0.0 else st["grip_w"])
        return {"force": self.F_filt.copy(), "contact": bool(self.exe.in_contact or np.linalg.norm(self.F_filt) > 3.0),
                "engaged": bool(st["flags"] & FLAG_ENGAGED), "hand_ready": bool(st["flags"] & FLAG_HAND_READY), "gripper_busy": False,
                "gripper_last": None, "gripper": {"width": float(st["grip_w"]), "force": float("nan"), "target_width": cmd}}

    # ───────────────────────────────────────── 启停
    def pause(self) -> None:
        """让桥接原地冻结,并停止检查状态包(接下来桥接进程会被关掉再重启,比如为了动夹爪)。"""
        self.active, self._paused = False, True
        time.sleep(0.25)

    def recalibrate_force_after_restart(self, seconds: float = 0.6) -> dict:
        """只在 HOLD 中用重启后静止、新鲜且稳定的样本重置零点；不放宽力/冻结保护。"""
        if self.active or not self._paused or not self.force_on:
            raise RuntimeError("重启力校准要求已启用力保护且保持暂停")
        if not np.isfinite(seconds) or not .3 <= seconds <= 2.:
            raise ValueError("重启力校准采样时长须在 0.3–2 秒")
        started = time.perf_counter()
        report = {"ok": False, "start_t": started - self.t0, "old_force_bias": self._f_bias.tolist(),
                  "old_moment_bias": self._m_bias.tolist()}
        self.last_restart_force_calibration = report
        try:
            with self._lock:
                q0 = self._state["q"].copy()
            while True:
                now = time.perf_counter()
                with self._lock:
                    state, received = self._state, self._state_time
                    q, dq = state["q"].copy(), state["dq"].copy()
                    wrench = None if state.get("wrench") is None else state["wrench"].copy()
                if now - received > .05:
                    raise RuntimeError("重启力校准期间状态包过期")
                if wrench is None or not np.isfinite(np.r_[q, dq, wrench]).all():
                    raise RuntimeError("重启力校准期间反馈缺失或非有限值")
                if np.max(np.abs(q - q0)) > .002 or np.linalg.norm(dq) > .02:
                    raise RuntimeError("重启力校准期间机械臂未静止")
                if np.linalg.norm(wrench[:3]) > .8 * self.f_safe:
                    raise RuntimeError("重启力校准原始外力偏大，拒绝将可能的接触力归零")
                if now - started >= seconds:
                    break
                time.sleep(.01)
            # Same lock as packet processing: bias assignment and filter reset are atomic
            # with respect to _force_update. Never mix pre-restart samples into this baseline.
            with self._lock:
                if self._w_last_change is None or time.perf_counter() - self._w_last_change > .15:
                    raise RuntimeError("重启后的外力读数停止更新，拒绝归零")
                samples = [(t, w.copy()) for t, w in self._w_hist if t >= started]
                if len(samples) < 20 or samples[-1][0] - samples[0][0] < seconds * .8:
                    raise RuntimeError("重启后的力校准样本不足")
                W = np.array([w for _, w in samples])
                if not np.isfinite(W).all() or np.max(np.ptp(W, axis=0)) <= 1e-9:
                    raise RuntimeError("重启后的外力读数冻结或无效，拒绝归零")
                peak = float(np.linalg.norm(W[:, :3], axis=1).max())
                noise = float(np.linalg.norm(W[:, :3].std(axis=0)))
                moment_noise = float(np.linalg.norm(W[:, 3:].std(axis=0)))
                if peak > .8 * self.f_safe or noise > 1.5 or moment_noise > .2:
                    raise RuntimeError("重启后的力校准不稳定或外力偏大")
                baseline = np.median(W, axis=0)
                self._f_bias, self._m_bias = baseline[:3].copy(), baseline[3:].copy()
                self.F_filt, self.M_filt = np.zeros(3), np.zeros(3)
                self.exe.F_meas = self.F_filt.copy()
                report.update(ok=True, samples=len(W), span_s=samples[-1][0] - samples[0][0],
                              raw_force_max_n=peak, noise_n=noise, moment_noise_nm=moment_noise,
                              new_force_bias=self._f_bias.tolist(), new_moment_bias=self._m_bias.tolist())
            return report
        except Exception as exc:
            report["error"] = str(exc)
            raise

    def resume(self, wait_s: float = 8.0, *, recalibrate_force: bool = False) -> None:
        """桥接重新起来之后调用:等到新的状态包,把参考重置到实测位置,规划器清零,然后恢复跟随。"""
        self.active, self._paused = False, True
        self.last_restart_force_calibration = None
        if self.fault is not None:
            raise RuntimeError(f"故障尚未解除，拒绝恢复:{self.fault}")
        expected_q = self.d.qpos[:7].copy()
        t_wait = time.perf_counter()
        stable_since = None
        while True:
            now = time.perf_counter()
            with self._lock:
                q = self._state["q"].copy()
                dq = self._state["dq"].copy()
                stamp = self._state_time
            valid = (stamp > t_wait and now-stamp < .05 and
                     np.isfinite(np.r_[q,dq]).all() and
                     np.all(q >= self.lim.q_min) and np.all(q <= self.lim.q_max) and
                     np.max(np.abs(q-expected_q)) < .05 and np.max(np.abs(dq)) < .05)
            stable_since = (now if stable_since is None else stable_since) if valid else None
            if stable_since is not None and now-stable_since >= .2:
                break
            if now-t_wait > wait_s:
                raise RuntimeError("桥接重启反馈无效、关节跳变或未停稳，拒绝恢复")
            time.sleep(.01)
        self._pending.clear()
        self.mppi.reset()
        self.offset, self.offset_R, self._offset_rv = None, None, np.zeros(3)
        self._last_sent = q.copy()
        self._adm.update({"c": None, "d": 0.0})
        self.exe.in_contact, self.exe.g_c, self.exe.W_I, self.exe._timer = False, 0.0, 0.0, 0.0
        self._raw_set_plan(time.perf_counter() - self.t0, np.tile(q, (26, 1)), np.zeros((26, 7)))
        if recalibrate_force:
            self.recalibrate_force_after_restart()
        self.fault, self._paused, self.active = None, False, True

    def gripper_blocking(self, open_: bool, force: float = 40.0) -> dict:
        """直接(阻塞)跑一次独立的夹爪程序,返回 {"width", "grasped", …}。调用时桥接必须已经退出。"""
        if not open_:
            self.hand_guard_check_grip()
        self._ext_gripper(open_, force)
        return dict(self._ext_state["last"] or {})

    def gripper_read(self) -> dict:
        """只读地读一次夹爪开度(另起进程;调用时桥接必须已经退出)。"""
        _, _, st = self._tool("fr3_readonly_gripper_state", ["--ip", self.ext["ip"]], report=True, timeout=10)
        if st.get("valid"):
            self._ext_state.update({"width": float(st["width_m"]), "grasped": bool(st.get("is_grasped", False))})
        return st

    def engage(self) -> None:
        """开始让桥接跟随参考。此刻参考 = 实测位置,机械臂不会动;之后才随规划器的计划走。"""
        self.active = True

    def stop(self) -> None:
        """让桥接原地冻结(发 0.3 s 的 HOLD 包),然后停掉收发线程。"""
        self.active = False
        time.sleep(0.3)
        self._running = False
        time.sleep(0.05)
        for s in (self._rx, self._tx):
            try:
                s.close()
            except OSError:
                pass
