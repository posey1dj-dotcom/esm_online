#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""假的关节位置桥接:协议和 franka_joint_bridge 一样,但不连机器人。用来在上真机之前空跑整条实时链路。

    .venv/bin/python tools/fake_joint_bridge.py --q "q1,...,q7" [--port 5015] [--state-port 5016] [--object-width 0.016]

内部 1 kHz:目标低通(15 Hz)→ 按 track_tau 跟踪 → 限速 vmax、限加速度;对齐门 0.15 rad;100 ms 没有新包就冻结。
夹爪:收到 < 0.5 就以 0.1 m/s 合上(--object-width > 0 时停在这个宽度,模拟夹到东西),> 0.6 张开到 0.08。
接触(给第 3 层力控空跑用):--contact-z 给了就在这个高度放一块假想的水平桌面,TCP(实际是被指令带到的位置)低于它多少就按
--contact-k(N/m)算出多大的力,作为 O_F_ext_hat_K(作用在机器人上的外力,所以是 +z)放进状态包;另加 --force-bias、--force-noise。
真机上手臂会被桌面挡住、位置不再往下走;这里位置照走不误,差的只是 力/刚度 那零点几毫米。
"""
import argparse
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

CMD_FMT, CMD_MAGIC = "<II7ddI", 0x4652414E
STATE_FMT, STATE_MAGIC = "<II7d7d7dddII6d", 0x53544133

ap = argparse.ArgumentParser()
ap.add_argument("--q", required=True)
ap.add_argument("--port", type=int, default=5015)
ap.add_argument("--state-port", type=int, default=5016)
ap.add_argument("--vmax", type=float, default=0.5)
ap.add_argument("--accel", type=float, default=4.0)
ap.add_argument("--track-tau", type=float, default=0.035)
ap.add_argument("--cutoff", type=float, default=15.0)
ap.add_argument("--object-width", type=float, default=0.0)
ap.add_argument("--duration", type=float, default=300.0)
ap.add_argument("--state-hz", type=int, default=100)
ap.add_argument("--bind", default="127.0.0.1", help="命令口绑的地址;跨机(假桥接跑在边缘卡上)写 0.0.0.0")
ap.add_argument("--state-host", default="127.0.0.1", help="状态包发到哪台机器(跨机写工作站的 IP)")
ap.add_argument("--contact-z", type=float, default=None)
ap.add_argument("--contact-k", type=float, default=10000.0)
ap.add_argument("--force-bias", default="0,0,0")
ap.add_argument("--force-noise", type=float, default=0.0)
ap.add_argument("--contact-drift", type=float, default=0.0, help="假想桌面每秒往下沉多少(米/秒):空跑里给笔压闭环制造一个要补的高度变化")
ap.add_argument("--cart-stiff", default=None, help="真桥接的软模式(kx,ky,kz,krx,kry,krz)。这里只模拟它对接触力的影响:竖直刚度 kz 和 --contact-k 串联(位置照走不误)")
ap.add_argument("--k-axis", default=None, help="真桥接的软轴方向(工具坐标,2026-10-11)。假桥接只接受这个参数,串联刚度仍按竖直算(软轴离竖直 30° 时差 cos 30°,够用)")
ap.add_argument("--contact-dir", type=float, default=1.0, help="+1:假想面在下(桌面,点低于 contact-z 受 +z 力);-1:假想面在上(纸板下表面,点高于 contact-z 受 -z 力,实验 1 笔尖朝上探纸)")
ap.add_argument("--contact-point", default="0,0,0", help="接触点在工具系下的偏移(米),比如实验 1 笔尖 0.105,0,0")
ap.add_argument("--torque-noise", type=float, default=0.0, help="力矩通道(后三维)的噪声(Nm);真机约 0.3–0.5")
a = ap.parse_args()
if a.cart_stiff:
    _kz = float(a.cart_stiff.split(",")[2])
    a.contact_k = 1.0 / (1.0 / a.contact_k + 1.0 / _kz)
    print(f"[fake-bridge] 软模式:竖直刚度 {_kz:g} N/m,和假想纸面串联后 {a.contact_k:.0f} N/m", flush=True)
fk = None
if a.contact_z is not None:
    import mujoco
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from cost_layers.robot import Kinematics, load_scene, mj_tcp
    _m, _d, _ = load_scene(cubes={}, table=False)
    _site = Kinematics(_m).site

    def fk(q_):
        _d.qpos[:7] = q_
        mujoco.mj_kinematics(_m, _d); mujoco.mj_comPos(_m, _d)
        p_, R_ = mj_tcp(_m, _d, _site)[:2]
        return p_ + R_ @ _cpt
_cpt = np.array([float(x) for x in a.contact_point.split(",")])
bias, rng, wrench, f_contact = np.array([float(x) for x in a.force_bias.split(",")]), np.random.default_rng(0), np.zeros(6), 0.0
every = max(1, int(round(1000 / a.state_hz)))

rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
rx.bind((a.bind, a.port)); rx.setblocking(False)
tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
q = np.array([float(x) for x in a.q.split(",")]); dq = np.zeros(7); filt = q.copy(); target = q.copy()
grip_w, grip_cmd, frac = 0.08, 0.08, -1.0
engaged, active, last_pkt, seq, cmd_seq = False, False, 0.0, 0, 0
dt, alpha = 0.001, 1.0 - np.exp(-2 * np.pi * a.cutoff * 0.001)
t0 = nxt = time.perf_counter(); k = 0
print(f"[fake-bridge] 监听 {a.port},状态发往 {a.state_port};起始 q = {np.round(q, 3).tolist()}", flush=True)
while time.perf_counter() - t0 < a.duration:
    while True:
        try:
            data, _ = rx.recvfrom(256)
        except BlockingIOError:
            break
        if len(data) == struct.calcsize(CMD_FMT):
            u = struct.unpack(CMD_FMT, data)
            if u[0] == CMD_MAGIC:
                target, frac, active, cmd_seq, last_pkt = np.array(u[2:9]), u[9], bool(u[10] & 1), u[1], time.perf_counter()
    fresh = time.perf_counter() - last_pkt < 0.1
    if not engaged and active and fresh and np.abs(target - q).max() < 0.15:
        engaged = True
        print("[fake-bridge] 对齐,开始跟随", flush=True)
    if engaged and active and fresh:
        filt += alpha * (target - filt)
        v_des = np.clip((filt - q) / a.track_tau, -a.vmax, a.vmax)
    else:
        filt, v_des = q.copy(), np.zeros(7)
    dq += np.clip(v_des - dq, -a.accel * dt, a.accel * dt)
    q = q + dq * dt
    if frac >= 0.0:
        grip_cmd = 0.0 if frac < 0.5 else (0.08 if frac > 0.6 else grip_cmd)
        stop_at = a.object_width if grip_cmd == 0.0 else 0.08
        grip_w += float(np.clip(stop_at - grip_w, -0.1 * dt, 0.1 * dt))
    k += 1
    if k % every == 0:
        seq += 1
        flags = (1 if active else 0) | (2 if fresh else 0) | (4 if engaged else 0) | 8
        if fk is not None:
            f_contact = a.contact_k * max(0.0, a.contact_dir * (a.contact_z - a.contact_drift * k * dt - float(fk(q)[2])))
            wrench[:3] = bias + [0.0, 0.0, a.contact_dir * f_contact] + rng.normal(0.0, a.force_noise, 3)
            if a.torque_noise > 0.0:
                wrench[3:] = rng.normal(0.0, a.torque_noise, 3)
        tx.sendto(struct.pack(STATE_FMT, STATE_MAGIC, seq, *q, *dq, *filt, grip_w, grip_cmd, cmd_seq & 0xFFFFFFFF, flags, *wrench), (a.state_host, a.state_port))
    nxt += dt
    time.sleep(max(0.0, nxt - time.perf_counter()))
