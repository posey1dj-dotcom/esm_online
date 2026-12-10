#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RoboTwin 2.0 的 move_stapler_pad(把订书机放到彩色垫子上并摆正)和 place_mouse_pad(把鼠标放到垫子上并摆正),在本项目的 MuJoCo 场景里重建,单臂 FR3 版。

为什么建这两个:RoboTwin 2.0 官方榜(2026-10-02 的数据,demo_clean)上,这两个任务是各 VLA 成功率最低的几个之一 ——
    move_stapler_pad:RDT 2%、π0 0%、π0.5 20%、X-VLA 42%;place_mouse_pad:RDT 1%、π0 7%、π0.5 34%、X-VLA 53%。
难在判定很严:位置 1.2–2 cm 以内,而且要摆正(订书机的转角 2.3° 以内)。

重建的是什么:
    · 布局:照 RoboTwin/envs/<任务>.py 的 load_actors(物体 x ∈ ±0.25、y ∈ [-0.2, 0]、|x| ≥ 0.05、转角随机;垫子在同一侧、离物体 ≥ 10 cm、不转)。
    · 判定:照同一个文件的 check_success,连四元数的那几条算式一起照搬(把 MuJoCo 里的姿态换回 RoboTwin 的模型坐标系再算)。
和原版不一样的地方:单臂 FR3;MuJoCo;物体用长方体代替(长 × 宽 × 高取原模型碰撞网格的包围盒,订书机 7 个型号、鼠标 2 个型号);
    鼠标的 2 号型号宽 7.7 cm,Franka Hand 最大开度 8 cm 夹不了,不取;订书机质量按原碰撞体的体积取 55 g,鼠标照原任务 50 g。
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from cost_layers.robot import TABLE_Z
from cost_layers.sim import rot_log
from run_llm import SPEED, chk, reach_term
from run_robotwin import COMMON, ENDING, TABLE, TRANSIT_Z, ever, live_frames, rt2base

# 原模型碰撞网格的包围盒(长, 宽, 高),米。048_stapler 的 base0–6(缩放 0.05)、047_mouse 的 base0–1(缩放 0.5)
STAPLERS = [(0.096, 0.023, 0.047), (0.096, 0.029, 0.041), (0.096, 0.023, 0.041), (0.096, 0.017, 0.045), (0.096, 0.033, 0.049), (0.096, 0.020, 0.034), (0.097, 0.037, 0.036)]
MICE = [(0.087, 0.044, 0.026), (0.078, 0.044, 0.031)]
PAD_COLORS = {"红色": (1, 0, 0), "绿色": (0, 1, 0), "蓝色": (0, 0, 1), "黄色": (1, 1, 0), "青色": (0, 1, 1), "品红色": (1, 0, 1), "黑色": (0, 0, 0), "灰色": (0.5, 0.5, 0.5)}
PAD_Z = TABLE_Z + 0.001                                               # 垫子的上表面(垫子厚 1 mm)
NO_CUBES = COMMON.replace("每个方块有自己的坐标系 object:名字(原点在方块中心;方块平放在桌面上,绕竖直轴有随机转角,它的 x、y 轴沿方块的边)。", "")
Q_RT = np.array([math.cos(-math.pi / 4), 0.0, 0.0, math.sin(-math.pi / 4)])   # 基座系 → RoboTwin 世界系:绕 z 转 -90°
Q_MODEL = np.array([0.5, 0.5, 0.5, 0.5])                              # 原任务给这两个模型的基准姿态:模型的 z(长边)→ 世界 x,模型的 y → 世界 z(朝上)


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """四元数相乘(w, x, y, z),可以带前导维。"""
    aw, ax, ay, az = np.moveaxis(np.asarray(a, float), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def rt_quat(q_body: np.ndarray) -> np.ndarray:
    """长方体(x 沿长边、z 朝上)在基座系下的四元数 → 原模型在 RoboTwin 世界系下的四元数(check_success 里 get_pose().q 的那个量)。"""
    return qmul(qmul(Q_RT, q_body), Q_MODEL)


def wrap_half(a):
    """把角度折到 (-90°, 90°]:长方体转 180° 是同一个样子。"""
    return (np.asarray(a, float) + math.pi / 2) % math.pi - math.pi / 2


def tool_down(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


def sample_layout(rng, retry_rot: float, n_models: int, pad_half_rt):
    """物体的 (x_rt, y_rt, 转角)、型号、垫子中心 (x_rt, y_rt)、垫子颜色。取法照 load_actors:第一次转角在 ±3.14 里取,|x| < 0.05 重取时转角范围是 retry_rot。"""
    x, y, th = rng.uniform(-0.25, 0.25), rng.uniform(-0.2, 0.0), rng.uniform(-3.14, 3.14)
    while abs(x) < 0.05:
        x, y, th = rng.uniform(-0.25, 0.25), rng.uniform(-0.2, 0.0), rng.uniform(-retry_rot, retry_rot)
    model = int(rng.choice(n_models))
    xlim = [0.05, 0.25] if x > 0 else [-0.25, -0.05]
    while True:
        tx, ty = rng.uniform(*xlim), rng.uniform(-0.2, 0.0)
        if math.hypot(tx - x, ty - y) >= 0.1:
            break
    color = list(PAD_COLORS)[int(rng.choice(len(PAD_COLORS)))]
    return (float(x), float(y), float(th)), model, (float(tx), float(ty)), color


def pad_builder(center_rt, half_rt, color):
    """垫子:1 mm 厚的薄片,固定在桌面上。half_rt 是 RoboTwin 的 (x, y) 方向半边长,换到基座系要对调。"""
    def build(spec):
        p = rt2base(center_rt[0], center_rt[1], 0.0005)
        spec.worldbody.add_geom(name="pad", type=mujoco.mjtGeom.mjGEOM_BOX, size=[float(half_rt[1]), float(half_rt[0]), 0.0005], pos=[float(v) for v in p],
                                rgba=[*PAD_COLORS[color], 1.0], friction=[0.5, 0.005, 0.0001], priority=1)
    return build


def box_frames(name: str, pad_center: np.ndarray, yaw_target: float):
    """给 run_robotwin_tools.py 的抓取 / 摆放姿态。grasp:两指夹窄的那一对侧面(两个等价朝向里离现在近的);grasp2:再转 180° 的那个;
    place:把夹着的物体转到判定要的朝向时工具该有的姿态(按物体此刻在手里的实际转角算,夹歪了也补得回来)。"""
    def frames(cl, s, obj):
        R_o, p_o = obj[f"object:{name}"]
        yaw_o, yaw_t = math.atan2(R_o[1, 0], R_o[0, 0]), math.atan2(s["R"][1, 0], s["R"][0, 0])
        k = round((yaw_t - yaw_o) / math.pi)
        g = s["gripper"]
        held = g["width"] > 0.004 and g["force"] > 5.0 and g["target_width"] < 0.01 and np.linalg.norm(p_o - s["p"]) < 0.04
        d = float(wrap_half(yaw_target - yaw_o))
        c, sn = math.cos(d), math.sin(d)
        Rz = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        place = Rz @ s["R"] if held else tool_down(yaw_o + k * math.pi + d)
        return {f"grasp:{name}": (tool_down(yaw_o + k * math.pi), p_o.copy()), f"grasp2:{name}": (tool_down(yaw_o + (k + 1) * math.pi), p_o.copy()),
                f"place:{name}": (place, pad_center.copy())}
    return frames


def box_oracle(name: str, target_center: np.ndarray, yaw_target: float, final_z: float = TABLE_Z + 0.25, transit_z: float = TRANSIT_Z):
    """手写对照(只用来验证场景做得通):到物体上方 → 下降 → 夹窄边 → 抬起 → 移到垫子上方并转到判定要的朝向 → 下放 → 松开 → 抬起。
    转角和落点都按物体此刻的实测位姿闭环修(夹着的时候物体会在指间滑一点)。"""
    def oracle(s, memo):
        ph = memo.setdefault("phase", 0)
        ez = s["R0"].T @ np.array([0.0, 0.0, 1.0])
        yaw0 = math.atan2(s["R0"][1, 0], s["R0"][0, 0])               # 起始姿态下工具 x 轴在水平面里的朝向
        ori = lambda yaw: {"id": "ori", "level": "tcp_motion", "attr": "ori", "frame": "start_tool", "axes": ["rx", "ry", "rz"], "mode": "target",
                           "target": (yaw * ez).tolist(), "sigma": 0.02, "weight": 5}
        yaw_now = float(rot_log(s["R0"].T @ s["R"]) @ ez)             # 工具相对起始姿态绕竖直轴转了多少
        reach = lambda p, v, yaw, **kw: {"terms": [reach_term(p, sigma=0.004, weight=3, t_ramp=0.4), SPEED(v), ori(yaw)], "done": False, **kw}
        near = lambda p, yaw, tol=0.005, ytol=0.03: np.linalg.norm(s["p"] - p) < tol and np.linalg.norm(s["v"][:3]) < 0.01 and abs(yaw_now - yaw) < ytol
        R_o, p_o = s["frames"][f"object:{name}"]
        yaw_o = math.atan2(R_o[1, 0], R_o[0, 0])
        if ph == 0:
            memo["c0"], memo["yaw"] = p_o.copy(), float(wrap_half(yaw_o - yaw0))
            memo["phase"] = ph = 1
        c0, yaw = memo["c0"], memo["yaw"]
        up0 = np.array([c0[0], c0[1], transit_z])
        if ph == 1:
            if near(up0, yaw, 0.008):
                memo["phase"] = ph = 2
            else:
                return {**reach(up0, 0.25, yaw, gripper={"width": 0.08}), "intent": f"张爪,到 {name} 上方,两指对着窄边"}
        if ph == 2:
            if near(c0, yaw, 0.004):
                memo["phase"] = ph = 3
            else:
                return {**reach(c0, 0.10, yaw), "intent": f"下到 {name} 中心"}
        if ph == 3:
            if s["gripper"]["force"] > 15.0 and s["gripper"]["target_width"] < 0.01:
                memo["phase"] = ph = 4
            else:
                return {**reach(c0, 0.05, yaw, gripper={"width": 0.0, "force": 20.0}), "intent": f"合爪夹 {name}"}
        if ph == 4:
            if near(up0, yaw, 0.008):
                memo["phase"] = ph = 5
            else:
                return {**reach(up0, 0.15, yaw), "intent": f"抬起 {name}"}
        err = float(wrap_half(yaw_target - yaw_o))                    # 物体的长边离判定要的朝向还差多少
        yaw_cmd = yaw_now + err
        off = s["p"] - p_o                                            # TCP 相对物体中心的偏移(夹的时候差的那一点)
        up1 = np.array([target_center[0], target_center[1], transit_z]) + [off[0], off[1], 0.0]
        down = target_center + off + [0.0, 0.0, 0.003]                # 离垫子 3 mm 松开
        aligned = lambda p, tol: np.linalg.norm(s["p"] - p) < tol and np.linalg.norm(s["v"][:3]) < 0.01 and abs(err) < 0.006 and np.linalg.norm(s["v"][3:]) < 0.02
        if ph == 5:
            if aligned(up1, 0.006):
                memo["phase"] = ph = 6
            else:
                return {**reach(up1, 0.25, yaw_cmd), "intent": f"把 {name} 移到垫子上方,转到要的朝向"}
        if ph == 6:
            if aligned(down, 0.004):
                memo["down"], memo["yaw_rel"] = down.copy(), yaw_now
                memo["phase"] = ph = 7
            else:
                return {**reach(down, 0.08, yaw_cmd), "intent": f"下放 {name}"}
        down, yaw_rel = memo["down"], memo["yaw_rel"]
        top = np.array([down[0], down[1], final_z])
        if ph == 7:
            if s["gripper"]["width"] > 0.07 and s["gripper"]["target_width"] > 0.07:
                memo["phase"] = ph = 8
            else:
                return {**reach(down, 0.05, yaw_rel, gripper={"width": 0.08}), "intent": f"松开 {name}"}
        return {**reach(top, 0.20, yaw_rel), "intent": "已松开,抬起", "done": bool(near(top, yaw_rel, 0.008))}
    return oracle


def box_task(seed: int, name: str, zh: str, models, retry_rot: float, pad_half_rt, mass: float, rgba, check_of, yaw_target: float, text_of) -> dict:
    rng = np.random.RandomState(seed)
    (x, y, th), model, pad_rt, color = sample_layout(rng, retry_rot, len(models), pad_half_rt)
    L, W, H = models[model]
    pad_c = rt2base(pad_rt[0], pad_rt[1], 0.001)                      # 垫子中心,在垫子的上表面
    # RoboTwin 里物体的姿态是 Rz(转角)·基准姿态,长边在世界 x 转过「转角」的方向上;RoboTwin 的 x 是基座 -y,所以长方体在基座系里的转角要再加 90°
    box = {"pos": rt2base(x, y, H / 2).tolist(), "half": H / 2, "size": [L / 2, W / 2, H / 2], "yaw": float(th + math.pi / 2), "mass": mass, "rgba": rgba}
    live0 = live_frames([name])
    eye = np.eye(3)

    def live(cl):
        return {**live0(cl), "object:pad": (eye, pad_c.copy())}

    def facts(cl, s, frames):
        R_o, p_o = frames[f"object:{name}"]
        err = float(np.rad2deg(wrap_half(yaw_target - math.atan2(R_o[1, 0], R_o[0, 0]))))
        d = (p_o - pad_c) * 100
        return [f"object:{name} 的中心现在离垫子中心:基座 x 方向 {d[0]:+.1f} cm、基座 y 方向 {d[1]:+.1f} cm;它的长边离判定要的朝向还差 {err:+.1f}°(绕竖直轴;按 place:{name} 的姿态去放,这个差会被补掉)。"]

    side = "右" if x > 0 else "左"
    return {"text": text_of(L, W, H, side, color), "max_windows": 200, "check": check_of(pad_c, H), "oracle": box_oracle(name, pad_c + [0.0, 0.0, H / 2], yaw_target),
            "scene": {"cubes": {name: box}, "customize": pad_builder(pad_rt, pad_half_rt, color)},
            "frames": {"surface:table": TABLE}, "live_frames": live,
            "meta": {"object_rt": [x, y, th], "model_id": model, "size_lwh": [L, W, H], "pad_rt": list(pad_rt), "pad_color": color},
            "tool_frames": box_frames(name, pad_c, yaw_target), "facts": facts,
            "geom_labels": lambda n: "垫子" if n == "pad" else None,
            "tools_doc": (f"- 这个任务里要夹的不是方块,是一个长方体(长 {L * 100:.1f} cm、宽 {W * 100:.1f} cm):夹爪最大张开 8 cm,只能夹【窄的那一对侧面】。"
                          f"grasp:{name} 就是这个姿态(工具竖直朝下、两指夹窄边;两个等价朝向里离现在的工具姿态近的那个);"
                          f"grasp2:{name} 是绕竖直轴再转 180° 的那个等价姿态(不是转 90°)。\n"
                          f"- 摆放姿态 place:{name}(只用来写姿态):把{zh}转到判定要求的朝向时工具该有的姿态。它是按{zh}此刻的实测转角算的,"
                          f"夹着的时候它在指间滑了一点也会算进去;夹着{zh}移到垫子上方时把姿态目标写成和它重合(frame 写 place:{name},target 写 [0, 0, 0])。\n"
                          f"- object:pad 只是一个位置(垫子中心,在垫子的上表面),不能夹。{zh}放到垫子上时,它的中心在垫子上表面上方 {H * 50:.1f} cm。\n")}


def task_move_stapler_pad(seed: int) -> dict:
    """envs/move_stapler_pad.py:订书机放到 11 × 6 cm 的垫子上,长边和垫子的长边(RoboTwin 的 x,基座 y)平行。"""
    def check_of(pad_c, H):
        def check(log, c):
            pos, q = log["qpos"][:, 9:12], rt_quat(log["qpos"][:, 12:16])
            bottom = pos - [0.0, 0.0, H / 2]                           # 原模型的原点在底面中心
            d = np.abs(bottom - (pad_c - [0.0, 0.0, 0.0005]))          # 原任务比的是垫子(薄片)的中心
            at, flat = np.all(d[:, :2] < 0.02, axis=1), d[:, 2] < 0.01
            qa = np.abs(q)
            spread = qa.max(1) - qa.min(1)
            straight, opened = spread < 0.02, log["grip"][:, 0] > 0.07
            yaw = np.rad2deg(wrap_half(math.pi / 2 - np.arctan2(2 * (log["qpos"][-1, 12] * log["qpos"][-1, 15] + log["qpos"][-1, 13] * log["qpos"][-1, 14]),
                                                                   1 - 2 * (log["qpos"][-1, 14] ** 2 + log["qpos"][-1, 15] ** 2))))
            return [chk("订书机中心在垫子中心的水平 2 cm 以内(基座 x、y 各自)", f"偏差 x {d[-1, 0] * 100:.1f} cm、y {d[-1, 1] * 100:.1f} cm", at[-1]),
                    chk("订书机平放在垫子上(底面离垫子 1 cm 以内)", f"{d[-1, 2] * 100:.1f} cm", flat[-1]),
                    chk("订书机摆正(原版算式:四元数四个分量的绝对值最大减最小 < 0.02,相当于转角 2.3° 以内)", f"{spread[-1]:.3f}(长边离垫子长边 {yaw:+.1f}°)", straight[-1]),
                    chk("夹爪最后是张开的(开度 > 7 cm)", f"{log['grip'][-1, 0] * 100:.1f} cm", opened[-1]),
                    chk("(仅记录,不计入成败)原版判定在过程中", ever(at & flat & straight & opened), True)]
        return check

    def text_of(L, W, H, side, color):
        return (NO_CUBES + f"\n【任务】桌面{side}侧有一个订书机 object:stapler(这里用一个长方体代替:长 {L * 100:.1f} cm、宽 {W * 100:.1f} cm、高 {H * 100:.1f} cm,平放在桌面上,"
                f"绕竖直轴有随机转角;坐标系原点在它的中心,x 轴沿长边、y 轴沿宽边、z 轴朝上)。同一侧的桌面上有一块{color}的垫子 object:pad(11 × 6 cm 的薄片,固定在桌面上,"
                f"长边沿基座 y 方向;坐标系原点在垫子中心、垫子的上表面,轴和基座平行)。把订书机拿起来放到垫子上,并且摆正:订书机的长边和垫子的长边平行。\n"
                f"判定:订书机中心离垫子中心的水平偏差在 2 cm 以内(基座 x、y 各自);订书机的长边和垫子的长边(基座 y 方向)的夹角在 2.3° 以内(头朝哪一边都行);"
                f"订书机平放在垫子上(没有被夹着悬在上面);夹爪是张开的。" + ENDING)

    return box_task(seed, "stapler", "订书机", STAPLERS, 3.14, (0.055, 0.03), 0.055, [0.2, 0.25, 0.75, 1.0], check_of, math.pi / 2, text_of)


def task_place_mouse_pad(seed: int) -> dict:
    """envs/place_mouse_pad.py:鼠标放到 7 × 13 cm 的垫子上,长边沿垫子的长边(RoboTwin 的 y,基座 x)。"""
    def check_of(pad_c, H):
        def check(log, c):
            pos, q = log["qpos"][:, 9:12], rt_quat(log["qpos"][:, 12:16])
            d = np.abs(pos[:, :2] - pad_c[:2])
            at = (d[:, 1] < 0.015) & (d[:, 0] < 0.012)                 # 原版:RoboTwin 的 x(基座 y)1.5 cm、y(基座 x)1.2 cm
            qa = np.abs(q)
            a, b = qa[:, 2] * qa[:, 3], qa[:, 0] * qa[:, 1]
            straight, opened = (np.abs(a - 0.49) < 0.015) | (np.abs(b - 0.49) < 0.015), log["grip"][:, 0] > 0.07
            yaw = np.rad2deg(wrap_half(-np.arctan2(2 * (log["qpos"][-1, 12] * log["qpos"][-1, 15] + log["qpos"][-1, 13] * log["qpos"][-1, 14]),
                                                    1 - 2 * (log["qpos"][-1, 14] ** 2 + log["qpos"][-1, 15] ** 2))))
            return [chk("鼠标中心离垫子中心:基座 y 方向 1.5 cm、基座 x 方向 1.2 cm 以内", f"偏差 x {d[-1, 0] * 100:.1f} cm、y {d[-1, 1] * 100:.1f} cm", at[-1]),
                    chk("鼠标摆正(原版算式:四元数两个分量的乘积离 0.49 不到 0.015,相当于长边离基座 x 方向 25° 以内)", f"{max(a[-1], b[-1]):.3f}(长边离基座 x 方向 {yaw:+.1f}°)", straight[-1]),
                    chk("夹爪最后是张开的(开度 > 7 cm)", f"{log['grip'][-1, 0] * 100:.1f} cm", opened[-1]),
                    chk("(仅记录,不计入成败)原版判定在过程中", ever(at & straight & opened), True)]
        return check

    def text_of(L, W, H, side, color):
        return (NO_CUBES + f"\n【任务】桌面{side}侧有一个鼠标 object:mouse(这里用一个长方体代替:长 {L * 100:.1f} cm、宽 {W * 100:.1f} cm、高 {H * 100:.1f} cm,平放在桌面上,"
                f"绕竖直轴有随机转角;坐标系原点在它的中心,x 轴沿长边、y 轴沿宽边、z 轴朝上)。同一侧的桌面上有一块{color}的垫子 object:pad(7 × 13 cm 的薄片,固定在桌面上,"
                f"长边沿基座 x 方向;坐标系原点在垫子中心、垫子的上表面,轴和基座平行)。把鼠标拿起来放到垫子上,并且摆正:鼠标的长边沿垫子的长边。\n"
                f"判定:鼠标中心离垫子中心的偏差在基座 y 方向 1.5 cm 以内、基座 x 方向 1.2 cm 以内;鼠标的长边和基座 x 方向的夹角在 25° 以内(头朝哪一边都行);夹爪是张开的。" + ENDING)

    return box_task(seed, "mouse", "鼠标", MICE, math.pi / 4, (0.035, 0.065), 0.05, [0.25, 0.25, 0.28, 1.0], check_of, 0.0, text_of)
