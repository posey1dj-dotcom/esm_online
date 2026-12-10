#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""原版 RoboTwin 2.0 场景(SAPIEN)的服务端:把原版环境当成一台「外部机器人」,按关节位置 / 速度指令一步步走,状态和原版 check_success 的结果回给客户端。

要用 RoboTwin 的 Python 环境跑(本项目的 .venv 里没有 sapien / curobo),由 cost_layers/robotwin_orig.py 里的 RoboTwinLoop 起子进程:
    ROBOTWIN_PATH=~/RoboTwin WARP_CACHE_PATH=~/RoboTwin/.warp_cache ~/miniconda3/envs/lawam_robotwin/bin/python robotwin_server.py --socket /tmp/xx.sock

和原版评测(script/eval_policy.py)一样的地方:任务类、task_config/demo_clean.yml、setup_demo(seed=…, is_test=True)、每个物理步之后调原版的 check_success。
不一样的地方:机器人用原版自带的 franka-panda 构型(两台 Panda 左右各一台,间距 --arm-dis),只动其中一台;
    关节指令直接逐物理步(1/250 s)给,不经过原版 take_action 里的 TOPP 插值;不渲染、不取相机图像。
消息是 dict,数值都转成 Python 列表(两边的 numpy 大版本不一样,不能直接 pickle ndarray)。
"""
import argparse
import importlib
import os
import sys
import traceback
from multiprocessing.connection import Listener

ROOT = os.path.expanduser(os.environ.get("ROBOTWIN_PATH", "~/RoboTwin"))
os.chdir(ROOT)
sys.path[:0] = [ROOT, os.path.join(ROOT, "policy"), os.path.join(ROOT, "description/utils")]

import numpy as np  # noqa: E402
import sapien  # noqa: E402
import yaml  # noqa: E402

from envs import CONFIGS_PATH  # noqa: E402
from envs.utils.create_actor import UnStableError  # noqa: E402
from envs.utils.action import ArmTag  # noqa: E402

L = lambda a: np.asarray(a, dtype=float).tolist()


def _prefix_scan_hold(env) -> None:
    """envs/scan_object.py play_once 的前两步:两只手各自抓起扫码枪 / 盒子,再各自抬高 13 cm、往外 5 cm。"""
    sc = ArmTag("left" if env.scanner.get_pose().p[0] < 0 else "right")
    ob = sc.opposite
    env.move(env.grasp_actor(env.scanner, arm_tag=sc, pre_grasp_dis=0.08), env.grasp_actor(env.object, arm_tag=ob, pre_grasp_dis=0.08))
    env.move(env.move_by_displacement(arm_tag=sc, x=0.05 if sc == "right" else -0.05, z=0.13),
             env.move_by_displacement(arm_tag=ob, x=0.05 if ob == "right" else -0.05, z=0.13))


PREFIXES = {"scan_hold": _prefix_scan_hold}


def build_args(task: str, arm_dis: float) -> dict:
    """照 script/eval_policy.py 的 main() 拼 setup_demo 的参数;只把构型换成两台 franka-panda,关掉渲染和录像。"""
    cfg_file = "./task_config/demo_clean.yml" if os.path.isfile("./task_config/demo_clean.yml") else os.path.join(CONFIGS_PATH, "demo_clean.yml")   # 新版 RoboTwin 挪到了 env_cfg/task_config/
    with open(cfg_file, "r", encoding="utf-8") as f:
        args = yaml.load(f.read(), Loader=yaml.FullLoader)
    args.update({"task_name": task, "task_config": "demo_clean", "ckpt_setting": "cost_layers", "policy_name": "cost_layers"})
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), "r", encoding="utf-8") as f:
        types = yaml.load(f.read(), Loader=yaml.FullLoader)
    with open(CONFIGS_PATH + "_camera_config.yml", "r", encoding="utf-8") as f:
        cams = yaml.load(f.read(), Loader=yaml.FullLoader)
    args["head_camera_h"], args["head_camera_w"] = cams[args["camera"]["head_camera_type"]]["h"], cams[args["camera"]["head_camera_type"]]["w"]
    robot_file = types["franka-panda"]["file_path"]
    args["embodiment"] = ["franka-panda", "franka-panda", arm_dis]
    args["left_robot_file"] = args["right_robot_file"] = robot_file
    args["embodiment_dis"], args["dual_arm_embodied"] = arm_dis, False
    with open(os.path.join(robot_file, "config.yml"), "r", encoding="utf-8") as f:
        cfg = yaml.load(f.read(), Loader=yaml.FullLoader)
    args["left_embodiment_config"], args["right_embodiment_config"] = cfg, cfg
    args.update({"render_freq": 0, "eval_video_log": False, "eval_mode": True, "collect_data": False})
    return args


def pose_list(pose) -> list:
    return L(pose.p) + L(pose.q)                                       # [x, y, z, qw, qx, qy, qz]


def local_bounds(entity):
    """这个实体所有碰撞形状在它自己坐标系下的包围盒 [[min], [max]];没有碰撞形状返回 None。"""
    pts = []
    for comp in entity.get_components():
        if not hasattr(comp, "get_collision_shapes"):
            continue
        for sh in comp.get_collision_shapes():
            T = sh.get_local_pose().to_transformation_matrix()
            if hasattr(sh, "half_size"):
                h = np.asarray(sh.half_size, dtype=float)
                v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
            elif hasattr(sh, "vertices"):
                v = np.asarray(sh.vertices, dtype=float) * np.asarray(getattr(sh, "scale", [1, 1, 1]), dtype=float)
            elif hasattr(sh, "radius"):
                r, hl = float(sh.radius), float(getattr(sh, "half_length", getattr(sh, "half_height", 0.0)))
                v = np.array([[sx * (hl + r), sy * r, sz * r] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            else:
                continue
            pts.append(v @ T[:3, :3].T + T[:3, 3])
    if not pts:
        return None
    P = np.vstack(pts)
    return [L(P.min(0)), L(P.max(0))]


class Session:
    def __init__(self, arm_dis: float):
        self.arm_dis, self.envs, self.env, self.arm = arm_dis, {}, None, None

    # ───────────────────────────────────────── 建场景
    def setup(self, task: str, seed: int, expert_check: bool = False, prefix: str | None = None) -> dict:
        if self.env is not None:
            try:
                self.env.close_env()
            except Exception:                                          # noqa: BLE001  上一局已经关过
                pass
            self.env = None
        if task not in self.envs:
            self.envs[task] = getattr(importlib.import_module(f"envs.{task}"), task)()
        env, args = self.envs[task], build_args(task, self.arm_dis)
        expert = None
        if expert_check:                                               # 和原版评测一样:先让原版的脚本演示跑一遍,跑不通的种子不用
            try:
                env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
                env.play_once()
                expert = bool(env.plan_success and env.check_success())
            except UnStableError as e:
                expert = False
                why = f"物体不稳定:{e}"
            except Exception as e:                                     # noqa: BLE001
                expert = False
                why = f"{type(e).__name__}: {e}"
            try:
                env.close_env()
            except Exception:                                          # noqa: BLE001
                pass
            if not expert:
                return {"valid": False, "why": locals().get("why", "原版脚本演示没成功")}
        try:
            env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
        except UnStableError as e:
            return {"valid": False, "why": f"物体不稳定:{e}"}
        self.env, self.arm, self.ever, self.grip = env, None, False, {"left": 1.0, "right": 1.0}
        self.rec = None
        if prefix:                                                     # 开局先让原版脚本做前几步(2026-10-21:scan_object 先两手各自抓起、抬高,只比较「扫」这一步)
            try:
                PREFIXES[prefix](env)
            except Exception as e:                                     # noqa: BLE001
                return {"valid": False, "why": f"开局前缀 {prefix} 失败:{type(e).__name__}: {e}"}
            if not getattr(env, "plan_success", True):
                return {"valid": False, "why": f"开局前缀 {prefix}:原版脚本规划失败"}
            self.grip = {"left": float(env.robot.get_left_gripper_val()), "right": float(env.robot.get_right_gripper_val())}
        self.dt = float(env.scene.get_timestep())
        r = env.robot
        self.arms = {}
        for tag, ent, joints, grip in (("left", r.left_entity, r.left_arm_joints, r.left_gripper), ("right", r.right_entity, r.right_arm_joints, r.right_gripper)):
            act = ent.get_active_joints()
            self.arms[tag] = {"entity": ent, "idx": [act.index(j) for j in joints], "fidx": [act.index(g[0]) for g in grip],
                              "ids": {l.entity.per_scene_id for l in ent.get_links()},
                              "hand": ent.find_link_by_name("panda_hand"), "fingers": [g[0].child_link for g in grip], "joints": joints}
        self.actors = {}                                               # 任务类上挂着的物体(self.stapler、self.pad …)
        for k, v in vars(env).items():
            if hasattr(v, "get_pose") and hasattr(v, "actor") and hasattr(v.actor, "get_components") and not k.startswith("_"):
                self.actors[k] = v                                     # 铰接物体(actor 是 PhysxArticulation)这里先不收
        self.artics = {k: v for k, v in vars(env).items() if not k.startswith("_") and hasattr(v, "get_qpos") and hasattr(v, "get_qlimits") and hasattr(v, "link_dict")}
        self.static = {k: not any(type(c).__name__ == "PhysxRigidDynamicComponent" for c in a.actor.get_components()) for k, a in self.actors.items()}
        self.static_fps = {}
        for k, a in self.actors.items():                               # 不会动的物体(架子、墙):功能点只取一次
            n_fp = len((getattr(a, "config", None) or {}).get("functional_matrix", []))
            if n_fp and self.static[k]:
                try:
                    self.static_fps[k] = [L(a.get_functional_point(i)) for i in range(n_fp)]
                except Exception:                                      # noqa: BLE001
                    self.static_fps[k] = []
        self.names = {a.actor.per_scene_id if hasattr(a.actor, "per_scene_id") else None: k for k, a in self.actors.items()}
        info = {"valid": True, "expert": expert, "dt": self.dt, "table_z": 0.74 + float(getattr(env, "table_z_bias", 0.0)), "step_lim": env.step_lim,
                "arms": {}, "actors": {}, "task_attrs": {}}
        for tag, a in self.arms.items():
            lim = np.array([j.get_limits()[0] for j in a["joints"]], dtype=float)
            info["arms"][tag] = {"base": pose_list(a["entity"].get_root_pose()), "q_min": L(lim[:, 0]), "q_max": L(lim[:, 1]),
                                 "stiffness": float(r.left_joint_stiffness), "damping": float(r.left_joint_damping)}
        for k, a in self.actors.items():
            cfg = getattr(a, "config", None) or {}
            ent = a.actor
            info["actors"][k] = {"name": ent.get_name(), "bounds": local_bounds(ent), "scale": L(cfg["scale"]) if cfg.get("scale") is not None else None,
                                 "functional": [L(m) for m in cfg.get("functional_matrix", [])], "contact": [L(m) for m in cfg.get("contact_points_pose", [])],
                                 "target": [L(m) for m in cfg.get("target_pose", [])],
                                 "static": not any(type(c).__name__ == "PhysxRigidDynamicComponent" for c in ent.get_components())}
        for k, v in vars(env).items():                                 # 任务类上的简单属性(型号、颜色名之类),给客户端写任务说明用
            if not k.startswith("_") and isinstance(v, (int, float, str, bool, np.integer, np.floating)):
                info["task_attrs"][k] = v.item() if isinstance(v, (np.integer, np.floating)) else v
        info["artics"] = {}                                            # 铰接物体(微波炉、开关):关节范围、连杆名、标注了几个抓取点
        for k, a in self.artics.items():
            for nm, link in a.link_dict.items():
                self.names[link.entity.per_scene_id] = f"{k}:{nm}"
            info["artics"][k] = {"qlimits": L(a.get_qlimits()), "links": list(a.link_dict), "n_contact": len(a.config.get("contact_points", [])),
                                 "contact_base": [c.get("base") for c in a.config.get("contact_points", [])], "scale": float(np.ravel(a.config.get("scale", 1.0))[0])}
        # 原版「抓取位姿 → 夹爪本体(panda_hand)位姿」的换算自检:拿此刻的实际位姿走一遍,差应该是 0
        chk_ = {}
        for tag in ("left", "right"):
            now = r.get_left_ee_pose() if tag == "left" else r.get_right_ee_pose()
            end = r._trans_from_gripper_to_endlink(now, tag)
            hand = self.arms[tag]["hand"].get_entity_pose()
            chk_[tag] = [float(np.linalg.norm(end.p - hand.p)), float(min(np.linalg.norm(end.q - hand.q), np.linalg.norm(end.q + hand.q)))]
        info["grasp_convention_error"] = chk_
        info["task_poses"] = {}                                        # 任务类上挂着的位姿(目标点之类):sapien.Pose、带 get_pose 的东西、7 个数的列表
        for k, v in vars(env).items():
            if k.startswith("_") or k in self.actors:
                continue
            try:
                if isinstance(v, sapien.Pose):
                    info["task_poses"][k] = pose_list(v)
                elif isinstance(v, (list, tuple, np.ndarray)) and len(v) == 7 and all(isinstance(x, (int, float, np.integer, np.floating)) for x in v):
                    info["task_poses"][k] = L(v)
                elif hasattr(v, "get_pose") and not hasattr(v, "get_links") and k not in ("robot", "scene", "cameras"):
                    info["task_poses"][k] = pose_list(v.get_pose())
            except Exception:                                          # noqa: BLE001
                pass
        info["state"] = self.state()
        return info

    def attach(self, arm: str) -> dict:
        self.arm = arm
        return self.state()

    # ───────────────────────────────────────── 状态
    def state(self, contacts: dict | None = None, F=None) -> dict:
        env, out = self.env, {"arms": {}, "actors": {}}
        for tag, a in self.arms.items():
            q, dq = a["entity"].get_qpos(), a["entity"].get_qvel()
            out["arms"][tag] = {"q": L(q[a["idx"]]), "dq": L(dq[a["idx"]]), "fingers": L(q[a["fidx"]]), "grip_val": float(self.grip[tag]),
                                "hand": pose_list(a["hand"].get_entity_pose()), "finger_links": [pose_list(f.get_entity_pose()) for f in a["fingers"]]}
        out["fps"] = {}                                                # 各物体的功能点(原版标注的,世界系 [x, y, z, qw, qx, qy, qz]);check_success 有的任务量的是它
        for k, a in self.actors.items():
            out["actors"][k] = pose_list(a.actor.get_pose())
            n_fp = len((getattr(a, "config", None) or {}).get("functional_matrix", []))
            if n_fp and not self.static.get(k):
                out["fps"][k] = [L(a.get_functional_point(i)) for i in range(n_fp)]
            elif n_fp:
                out["fps"][k] = self.static_fps[k]
        out["artics"] = {k: {"qpos": L(a.get_qpos()), "cp_hand": self.cp_hand_poses(a), "links": {nm: pose_list(l.get_entity_pose()) for nm, l in a.link_dict.items()},
                             "cp_hand_by_arm": {tag: self.cp_hand_poses(a, tag) for tag in self.arms}}      # 双臂任务:两只手各自的抓取位姿换算(2026-10-08)
                         for k, a in self.artics.items()}
        try:
            ok = bool(env.check_success())
        except Exception as e:                                         # noqa: BLE001
            ok = False
            out["check_error"] = f"{type(e).__name__}: {e}"
        self.ever = self.ever or ok
        out.update({"success": ok, "ever": self.ever, "contacts": contacts or {}, "F": L(F) if F is not None else [0.0, 0.0, 0.0]})
        return out

    def cp_hand_poses(self, a, arm: str | None = None) -> list:
        """铰接物体上每个标注的抓取点 → 夹爪本体(panda_hand)该到的位姿(世界系)。算法照原版的 get_grasp_pose(pre_dis = 0)+ _trans_from_gripper_to_endlink;
        每个点给一组:[标注的原始朝向, 再绕抓取点朝机器人一侧倾 0.1–0.8 rad 的几个(原版 choose_best_pose 就是在这几个里挑规划得通的)]。"""
        from envs.utils import transforms
        import envs._GLOBAL_CONFIGS as CONFIGS
        import transforms3d as t3d
        r, arm, out = self.env.robot, (arm or self.arm or "left"), []
        lim = r.left_rotate_lim if arm == "left" else r.right_rotate_lim
        for i in range(len(a.config.get("contact_points", []))):
            C = a.get_contact_point(i, "matrix")
            G = C @ np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]], dtype=float)
            base = list(G[:3, 3] + G[:3, :3] @ np.array([-0.12, 0, 0])) + list(t3d.quaternions.mat2quat(G[:3, :3]))
            center = a.get_contact_point(i, "list")
            variants = [base]
            step = (lim[1] - lim[0]) / CONFIGS.ROTATE_NUM
            for j in range(CONFIGS.ROTATE_NUM):
                try:
                    variants.append(transforms.rotate_along_axis(base, center, [0, 1, 0], step * j + lim[0], axis_type="target", towards=[0, -1, 0]))
                except Exception:                                      # noqa: BLE001
                    pass
            out.append({"center": L(center), "hand": [pose_list(r._trans_from_gripper_to_endlink(v, arm)) for v in variants]})
        return out

    def render_replay(self, Q, FING, dt_log: float, fps: int, out_dir: str, cam_pos, cam_look, width: int = 960, height: int = 540) -> dict:
        """回放一局(渲染用):机械臂按记录的关节角逐步「摆」过去(set_qpos,精确重放),场景里别的东西(门、物体)照常走物理。
        每 1/fps 秒从一个固定相机拍一张,存成 PNG;返回每帧的仿真时刻和铰接物体的关节角。"""
        import sapien
        from PIL import Image
        env, a = self.env, self.arms[self.arm]
        sapien.render.set_camera_shader_dir("default")                    # 光栅化,比原版的光线追踪快得多
        cam = env.scene.add_camera(name="replay_cam", width=width, height=height, fovy=float(np.deg2rad(42)), near=0.05, far=10.0)
        f = np.asarray(cam_look, float) - np.asarray(cam_pos, float); f /= np.linalg.norm(f)
        left = np.cross([0.0, 0.0, 1.0], f); left /= np.linalg.norm(left)
        up = np.cross(f, left)
        T = np.eye(4); T[:3, :3] = np.stack([f, left, up], 1); T[:3, 3] = cam_pos
        cam.entity.set_pose(sapien.Pose(T))
        os.makedirs(out_dir, exist_ok=True)
        ent, idx, fidx = a["entity"], a["idx"], a["fidx"]
        sub = max(1, int(round(dt_log / self.dt)))
        t, next_t, n, meta = 0.0, 0.0, 0, []
        for k in range(len(Q)):
            qfull = np.array(ent.get_qpos(), dtype=float)
            qfull[idx] = Q[k]; qfull[fidx] = np.clip(FING[k], 0.0, 0.04)
            for _ in range(sub):
                ent.set_qpos(qfull); ent.set_qvel(np.zeros_like(qfull))
                env.robot._entity_qf(ent)
                env.scene.step()
            t += dt_log
            if t + 1e-9 >= next_t:
                env.scene.update_render(); cam.take_picture()
                img = (np.asarray(cam.get_picture("Color"))[:, :, :3] * 255).clip(0, 255).astype(np.uint8)
                Image.fromarray(img).save(os.path.join(out_dir, f"{n:05d}.png"))
                meta.append({"t": t, "artics": {kk: L(aa.get_qpos()) for kk, aa in self.artics.items()}, "success": bool(env.check_success())})
                n += 1; next_t += 1.0 / fps
        return {"frames": n, "meta": meta}

    def start_record(self, out_dir: str, fps: float, cam_pos, cam_look, width: int = 640, height: int = 400) -> dict:
        """边跑边录(2026-10-21):之后每次 step / step_dual 里,仿真时间每过 1/fps 秒从固定相机拍一张 PNG(光栅化)。"""
        import sapien
        env = self.env
        sapien.render.set_camera_shader_dir("default")
        cam = env.scene.add_camera(name="rec_cam", width=width, height=height, fovy=float(np.deg2rad(42)), near=0.05, far=10.0)
        f = np.asarray(cam_look, float) - np.asarray(cam_pos, float); f /= np.linalg.norm(f)
        left = np.cross([0.0, 0.0, 1.0], f); left /= np.linalg.norm(left)
        T = np.eye(4); T[:3, :3] = np.stack([f, left, np.cross(f, left)], 1); T[:3, 3] = cam_pos
        cam.entity.set_pose(sapien.Pose(T))
        os.makedirs(out_dir, exist_ok=True)
        self.rec = {"cam": cam, "dir": out_dir, "dt": 1.0 / fps, "t": 0.0, "next": 0.0, "n": 0}
        self._rec_frame()
        return {"ok": True}

    def _rec_frame(self) -> None:
        from PIL import Image
        r = self.rec
        self.env.scene.update_render(); r["cam"].take_picture()
        img = (np.asarray(r["cam"].get_picture("Color"))[:, :, :3] * 255).clip(0, 255).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(r["dir"], f"{r['n']:05d}.png"))
        r["n"] += 1; r["next"] += r["dt"]

    def _rec_tick(self) -> None:
        r = getattr(self, "rec", None)
        if r is None:
            return
        r["t"] += self.dt
        if r["t"] + 1e-9 >= r["next"]:
            self._rec_frame()

    def link_shapes(self, key: str) -> dict:
        """调试用:铰接物体每个连杆的每个碰撞形状在世界系下的包围盒。"""
        out = {}
        for nm, link in self.artics[key].link_dict.items():
            Tl = link.get_entity_pose().to_transformation_matrix()
            boxes = []
            for sh in link.get_collision_shapes():
                T = Tl @ sh.get_local_pose().to_transformation_matrix()
                if hasattr(sh, "vertices"):
                    v = np.asarray(sh.vertices, dtype=float) * np.asarray(getattr(sh, "scale", [1, 1, 1]), dtype=float)
                elif hasattr(sh, "half_size"):
                    h = np.asarray(sh.half_size, dtype=float)
                    v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
                else:
                    continue
                w = v @ T[:3, :3].T + T[:3, 3]
                boxes.append([L(w.min(0)), L(w.max(0))])
            out[nm] = boxes
        return {"links": out}

    def scan_contacts(self, acc: dict, arm: str | None = None):
        """这一步里,被控的那只手臂(连夹爪)和别的东西之间的接触:返回机器人对环境的合力(世界系,N),并把每个对象的最大压力记进 acc。
        arm 不给就是 attach 的那只(单臂);双臂同步(step_dual)时两只手各算一次。"""
        ids, F = self.arms[arm or self.arm]["ids"], np.zeros(3)
        for c in self.env.scene.get_contacts():
            b0, b1 = c.bodies
            a0, a1 = b0.entity.per_scene_id in ids, b1.entity.per_scene_id in ids
            if a0 == a1:
                continue
            imp = np.zeros(3)
            for p in c.points:
                imp += np.asarray(p.impulse, dtype=float)
            f = imp / self.dt                                          # SAPIEN 的 impulse 是作用在 bodies[0] 上的
            F += -f if a0 else f
            other = b1.entity if a0 else b0.entity
            nm = self.names.get(other.per_scene_id) or other.get_name()
            mag = float(np.linalg.norm(f))
            if mag > acc.get(nm, 0.0):
                acc[nm] = mag
        return F

    # ───────────────────────────────────────── 走若干个物理步
    def step(self, Q, DQ, grip=None) -> dict:
        env, r, arm = self.env, self.env.robot, self.arm
        if grip is not None:
            self.grip[arm] = float(grip)
        acc, qs, dqs, Fs, fing = {}, [], [], [], []
        a = self.arms[arm]
        for q, dq in zip(Q, DQ):
            r.set_arm_joints(q, dq, arm)
            r.set_gripper(self.grip[arm], arm)
            env.scene.step()
            self._rec_tick()
            Fs.append(L(self.scan_contacts(acc)))
            qq, dd = a["entity"].get_qpos(), a["entity"].get_qvel()
            qs.append(L(qq[a["idx"]])); dqs.append(L(dd[a["idx"]])); fing.append(L(qq[a["fidx"]]))
            if not self.ever:
                try:
                    self.ever = bool(env.check_success())
                except Exception:                                      # noqa: BLE001
                    pass
        out = self.state(acc, Fs[-1] if Fs else None)
        out.update({"q_steps": qs, "dq_steps": dqs, "F_steps": Fs, "finger_steps": fing})
        return out

    def step_dual(self, left: dict, right: dict) -> dict:
        """双臂同步(2026-10-08):两只手臂各自的关节参考序列同时发下去,每个物理步两台都 set 再 step 一次场景。
        left / right = {"Q": [...], "DQ": [...], "grip": 0–1 或 None};两边的步数要一样。返回公共状态 + per_arm[臂] = 该臂的 q_steps / dq_steps / F_steps / finger_steps,
        contacts 两只手合在一起记(对象名 -> 最大压力),F 取两只手合力的最后一步。"""
        env, r = self.env, self.env.robot
        sides = {"left": left, "right": right}
        for tag, s in sides.items():
            if s.get("grip") is not None:
                self.grip[tag] = float(s["grip"])
        n = len(left["Q"])
        if len(right["Q"]) != n:
            raise ValueError(f"两臂步数不一致:left {n} right {len(right['Q'])}")
        acc, per = {}, {tag: {"q_steps": [], "dq_steps": [], "F_steps": [], "finger_steps": []} for tag in sides}
        F_last = np.zeros(3)
        for k in range(n):
            for tag, s in sides.items():
                r.set_arm_joints(s["Q"][k], s["DQ"][k], tag)
                r.set_gripper(self.grip[tag], tag)
            env.scene.step()
            self._rec_tick()
            F_last = np.zeros(3)
            for tag in sides:
                a = self.arms[tag]
                F = self.scan_contacts(acc, tag)
                F_last += F
                qq, dd = a["entity"].get_qpos(), a["entity"].get_qvel()
                per[tag]["q_steps"].append(L(qq[a["idx"]])); per[tag]["dq_steps"].append(L(dd[a["idx"]]))
                per[tag]["F_steps"].append(L(F)); per[tag]["finger_steps"].append(L(qq[a["fidx"]]))
            if not self.ever:
                try:
                    self.ever = bool(env.check_success())
                except Exception:                                      # noqa: BLE001
                    pass
        out = self.state(acc, F_last)
        out["per_arm"] = per
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--socket", required=True)
    ap.add_argument("--arm-dis", type=float, default=0.6, help="两台 Panda 基座之间的距离(原版非一体式双臂构型的 embodiment_dis)")
    args = ap.parse_args()
    if os.path.exists(args.socket):
        os.remove(args.socket)
    sess = Session(args.arm_dis)
    with Listener(args.socket, family="AF_UNIX", authkey=b"cost_layers") as listener:
        print(f"robotwin_server: 等客户端连接 {args.socket}", flush=True)
        with listener.accept() as conn:
            while True:
                try:
                    msg = conn.recv()
                except EOFError:
                    break
                cmd = msg.pop("cmd")
                if cmd == "close":
                    conn.send({"ok": True})
                    break
                try:
                    conn.send({"ok": True, **getattr(sess, cmd)(**msg)})
                except Exception:                                      # noqa: BLE001
                    conn.send({"ok": False, "error": traceback.format_exc()[-3000:]})
    if sess.env is not None:
        try:
            sess.env.close_env()
        except Exception:                                              # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
