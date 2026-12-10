#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RoboTwin 2.0 官方评测(XPolicyLab,aloha-agilex,scripts/eval_policy_xpolicylab.py)里的 Brainary「大脑」(2026-10-23)。

和 RoboDojo 版(run_robodojo.BrainaryAgent)是同一个大脑循环,这里只换「观测从哪来、动作怎么发」:
    · 观测只有官方给的:三路 RGB(这里只用头部相机)+ 它们的内外参、两臂关节(驱动目标)、夹爪指令值、link6 位姿、语言指令。
      没有物体真值、没有深度、没有判定源码;物体位姿全靠头部相机(robodojo_perception.SceneTracker,掩码视线交桌面 + 大模型估的高度)。
    · 两臂基座位姿不从仿真器读:开局用观测里的 link6 位姿 × 运动学镜像的正解反推。
    · 每局的动作条数上限取 RoboTwin 公开的 env_cfg/task_config/_eval_step_limit.yml(评测程序自己也按它截断)。
    · 大模型思考时评测端在等 get_action(请求超时 120 s),所以不回「原地保持」,超过 hold_timeout_s 才回一步保持。
    · 任务成功时评测端在物理步里就判定结束(不用回开局位姿),所以提示里去掉了「回位」那一套。
"""
from __future__ import annotations

import json
import os
import queue
import time
from pathlib import Path

import mujoco
import numpy as np
import yaml

from cost_layers.robodojo import ARMS, RoboDojoBridge, quat_R
from cost_layers.robotwin_xpl import (ALOHA_FINGER_MAX, ALOHA_GRIP_HI, ALOHA_GRIP_LO, DT_ACTION, ROBOTWIN_ROOT, load_aloha_arm,
                                      make_robotwin_loop)
from cost_layers.sim import quat_wxyz
from robodojo_perception import USD_TO_CV
from run_robodojo import FAST_V2_DOC, OLD66_LINE, REV2_DOC, ROBODOJO_DOC, BrainaryAgent, system_prompt_x5

RESULT_DIR = Path(__file__).resolve().parent / "results" / "robotwin_xpl"
VIEWS = ("cam_left_wrist", "cam_right_wrist", "cam_head")         # 多路一起识别,按这个顺序并进场景(头部最后,位置以它为准)
TABLE_Z = 0.74                      # RoboTwin 公开配置里的桌面高度(demo_clean 不随机;demo_randomized 会低 0–3 cm)

# RoboDojo 的说明里换掉的句子(找不到就打印出来,免得悄悄失效)
_DOC_EDITS = [
    ("场景:RoboDojo 的桌面任务。桌子同一侧并排两台 ARX X5(left 在左、right 在右,相距 60 cm,都朝桌子中央),你同时控制两台。",
     "场景:RoboTwin 2.0 的桌面任务。桌子同一侧并排两台 ARX5 六轴机械臂(装在 aloha-agilex 底盘上,left 在左、right 在右,相距 60 cm,都朝桌子对面),你同时控制两台。"),
    ("夹住碗沿时开度只有 3 mm 左右,这是正常的——「夹着 object:X」以输入里「夹爪」那一行为准,夹着的时候【绝不要】在半空张开。",
     "这里没有手指开度的实测:输入里「夹爪」那一行是指令值;合爪后程序按位置认定夹的是哪个物体,抬起后头部相机会核对它有没有跟着手走(没跟着走会告诉你)。夹着的时候【绝不要】在半空张开。"),
    ('夹爪:"gripper": {"width": 0.088} 张开,{"width": 0} 合上。两指相距最大 8.8 cm;', '夹爪:"gripper": {"width": 0.09} 张开,{"width": 0} 合上。两指相距最大 9 cm;'),
    ("- 收尾:做完任务后两只手回到开局的位置和姿态、张开夹爪(和示范动作一样)。写法:两只手都写 pos 目标 frame \"start\"、target [0,0,0],姿态 frame \"start_tool\"、target [0,0,0],张开夹爪,到位停稳后再写 done。\n"
     "  回位要留时间:输入里每次都给了「剩余」秒数和回位大约要几秒,剩余时间不够再做一步抓放时就立刻回位。\n",
     "- 收尾:不用回到开局位姿。评测在每个仿真步都核对任务是否完成,一完成这一局立刻结束;所以东西放到位后张开夹爪,再把手竖直抬起 5–10 cm 离开(别碰倒放好的东西),然后写 done。\n"),
    ("- 两臂已回位、剩余时间不够再做任何事时,写", "- 剩余时间不够再做任何事时,写"),
]


CAMERA_DOC = """- 物体是三路相机一起识别的:头部相机(装在两臂中间上方,只看得到桌子中间一片)、左右腕部相机(装在夹爪上,朝工具前方偏下看)。
  输入里没有任务要的东西,多半是它在头部相机视野外(靠近两侧手臂的地方):让离它可能更近的那只手抬到桌面上方 25–30 cm、工具竖直朝下停一下,
  腕部相机就会看到手下面那一片;下一次问你时物体表就更新了。不要因为一时没看到就写 hold_to_end。
"""


def _edit(s: str, edits) -> str:
    for a, b in edits:
        if s.count(a) != 1:
            print(f"[run_robotwin_xpl] 说明里找不到要改的句子:{a[:40]}…", flush=True)
        s = s.replace(a, b)
    return s


class BrainaryTwinAgent(BrainaryAgent):
    def __init__(self, cfg: dict):
        cfg = {**(cfg or {}), "perception": True, "reward_hint": False}   # 官方口径:只走感知,判定源码不给
        cfg.setdefault("result_dir", str(RESULT_DIR))
        super().__init__(cfg)
        self.make_loop = make_robotwin_loop
        self.need_home = False
        self.grip_feedback = False
        self.tracker_ws = ((-0.65, 0.65), (-0.40, 0.45))                # RoboTwin 世界系:桌面 1.2 × 0.7 m 以原点为中心,机器人在 y ≈ -0.65
        self.dt = float(self.cfg.get("dt_action", DT_ACTION))
        self.table_z = float(self.cfg.get("table_z", TABLE_Z))
        self.hold_after_s = float(self.cfg.get("hold_timeout_s", 100.0))
        try:
            self.step_lims = yaml.safe_load((ROBOTWIN_ROOT / "env_cfg" / "task_config" / "_eval_step_limit.yml").read_text()) or {}
        except Exception:                                                # noqa: BLE001
            self.step_lims = {}
        self.prev_q, self.n_obs, self.trial = None, 0, None
        self._fk_models = {}

    # ───────────────────────────────────────── 评测端的钩子
    def prepare_case(self, meta=None) -> None:
        meta = dict(meta or {})
        if meta.get("task_name"):
            self.task_name = str(meta["task_name"])
        if meta.get("seed") is not None:
            self.seed = meta["seed"]

    def on_trial_end(self, result=None) -> None:
        """评测端一局结束后告诉我们成败(只记日志)。"""
        self.trial = dict(result or {})
        try:
            self.out.mkdir(parents=True, exist_ok=True)
            with open(self.out / "trials.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.strftime("%m-%d %H:%M:%S"), "run": self.run_tag, "episode": self.episode, **self.trial}, ensure_ascii=False) + "\n")
        except Exception as e:                                           # noqa: BLE001
            print(f"[BrainaryTwin] trials.jsonl 写不进去:{e}", flush=True)

    def reset(self) -> None:
        super().reset()
        self.prev_q, self.n_obs = None, 0

    # ───────────────────────────────────────── 观测
    def push_obs(self, obs: dict) -> None:
        views = []
        for name in VIEWS:                                               # 头部相机只看得到桌子中间一片,两边靠近手臂的东西要靠腕部相机
            cam = (obs.get("vision") or {}).get(name)
            if cam is None or cam.get("color") is None:
                continue
            E = np.eye(4)
            E[:3, :4] = np.asarray(cam["extrinsics_matrix"], dtype=float).reshape(-1, 4)[:3]
            T = np.linalg.inv(E)                                         # OpenCV 相机系 → 世界
            T[:3, :3] = T[:3, :3] @ USD_TO_CV                           # SceneTracker 收的是 USD 约定(它自己再乘一次换回 OpenCV)
            views.append((name, {"rgb": np.asarray(cam["color"], dtype=np.uint8), "K": np.asarray(cam["intrinsic_matrix"], dtype=float), "T_world_cam": T}))
        if views:
            head = {"views": views}
            while not self.head_q.empty():                              # 只留最新的一帧(评测端每步都给图)
                try:
                    self.head_q.get_nowait()
                except queue.Empty:
                    break
            self.head_q.put(head)
        world = self.world_of(obs)
        self.last_world = world
        self.n_obs += 1
        if self.bridge is None:
            self.start(obs, world)
        else:
            self.bridge.obs_q.put(world)

    def world_of(self, obs: dict) -> dict:
        st = obs.get("state") or {}
        arms = {}
        for a in ARMS:
            q = np.asarray(st[f"{a}_arm_joint_state"], dtype=float).reshape(-1)[:6]
            grip = float(np.asarray(st.get(f"{a}_ee_joint_state", [1.0]), dtype=float).reshape(-1)[0])
            finger = float(np.clip(ALOHA_GRIP_LO + grip * (ALOHA_GRIP_HI - ALOHA_GRIP_LO), 0.0, ALOHA_FINGER_MAX))
            dq = np.zeros(6) if self.prev_q is None else (q - self.prev_q[a]) / self.dt
            arms[a] = {"q": q, "dq": dq, "fingers": np.array([finger, finger]), "grip_val": grip,
                       "ee_pose": np.asarray(st[f"{a}_ee_pose"], dtype=float).reshape(-1)[:7]}   # link6 的世界位姿 [x, y, z, qw, qx, qy, qz]
        self.prev_q = {a: arms[a]["q"].copy() for a in ARMS}
        objects = {}
        if self.tracker is not None:
            self.tracker.follow(arms)
            objects = self.tracker.world_objects()
        return {"step": self.n_obs, "arms": arms, "objects": objects, "instruction": obs.get("instruction")}

    def base_from_obs(self, a: str, arm: dict) -> list:
        """基座在世界系下的位姿:观测里的 link6 位姿 × 镜像正解(基座 → link6)的逆。"""
        if a not in self._fk_models:
            m, d, _ = load_aloha_arm(a)
            self._fk_models[a] = (m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link6"))
        m, d, b = self._fk_models[a]
        d.qpos[:6] = arm["q"]
        mujoco.mj_kinematics(m, d)
        T_bl = np.eye(4); T_bl[:3, :3], T_bl[:3, 3] = d.xmat[b].reshape(3, 3), d.xpos[b]
        e = arm["ee_pose"]
        T_wl = np.eye(4); T_wl[:3, :3], T_wl[:3, 3] = quat_R(e[3:7]), e[:3]
        T_wb = T_wl @ np.linalg.inv(T_bl)
        return [*T_wb[:3, 3].tolist(), *quat_wxyz(T_wb[:3, :3]).tolist()]

    def on_tracker(self, tracker) -> None:
        from robodojo_perception import PerceptionService
        if not hasattr(self, "more_svcs"):
            self.more_svcs = [PerceptionService(log_path=self.out / f"perception_service_{i}.log", tag=f"_{i}", address=self.cfg.get("perception_address") or None) for i in (1, 2)]
        tracker.more_svcs = self.more_svcs

    # ───────────────────────────────────────── 动作
    def pop_action(self) -> dict:
        t0 = time.time()
        while True:
            try:
                return self.bridge.act_q.get(timeout=0.5)
            except queue.Empty:
                if self.finished or self.thread is None or not self.thread.is_alive() or time.time() - t0 > self.hold_after_s:
                    return self.hold_action()

    # ───────────────────────────────────────── 一局
    def start(self, obs: dict, world: dict) -> None:
        import threading
        tname = self.task_name
        info = {"dt": self.dt, "table_z": self.table_z, "table_center": [0.0, 0.0, self.table_z],
                "arms": {a: {"base": self.base_from_obs(a, world["arms"][a])} for a in ARMS}, "obs": world,
                "step_lim": int(self.step_lims.get(tname, 400)), "instruction": world.get("instruction") or "", "reward_src": None, "task": tname}
        self.episode += 1
        self.finished = False
        self.trial = None
        self.bridge = RoboDojoBridge()
        self.thread = threading.Thread(target=self._episode_guard, args=(info,), name="brainary-brain", daemon=True)
        self.thread.start()

    # ───────────────────────────────────────── 给大模型的文字
    def system_text(self, info: dict) -> str:
        doc = ROBODOJO_DOC.replace(OLD66_LINE, FAST_V2_DOC) if self.fast_v2 else ROBODOJO_DOC
        tc = np.asarray(info["table_center"], dtype=float)
        pos = {}
        for a in ARMS:                                                    # 基座在 surface:table 下:x 朝桌子对面(世界 +y),y 朝 left 那一侧(世界 -x)
            p = np.asarray(info["arms"][a]["base"][:3], dtype=float) - tc
            pos[a] = (p[1], -p[0])
        doc = _edit(doc, _DOC_EDITS + [("两台基座都在 surface:table 的 x ≈ -0.40 处,left 在 y ≈ +0.30、right 在 y ≈ -0.30。",
                                        f"两台基座都在 surface:table 的 x ≈ {(pos['left'][0] + pos['right'][0]) / 2:+.2f} 处,left 在 y ≈ {pos['left'][1]:+.2f}、right 在 y ≈ {pos['right'][1]:+.2f}。")])
        s = system_prompt_x5().replace("一对 ARX X5 六轴机械臂", "一对 ARX5 六轴机械臂")
        return s + doc + CAMERA_DOC + (REV2_DOC if self.prompt_rev >= 2 else "")

    def time_text(self, info: dict, max_sim: float) -> str:
        return (f"【时间】这一局最多 {info['step_lim']} 条动作;每条动作是 {self.dt:.1f} s 的一小段规划(TCP 最快 8 cm),等效于最多 {max_sim:.0f} s 的机械臂运动"
                "(一份规格通常 1–4 s,一次抓放大约 6 份)。你思考的时间不算,但机械臂走的每一秒都算;用完了任务还没完成,这一局就是失败。")
