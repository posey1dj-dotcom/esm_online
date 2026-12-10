#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RoboDojo 评测里的 Brainary「大脑」(2026-10-19):双臂 ARX X5 由大模型指挥,每份规格分 left / right 两半,两套 MPPI 锁步执行(cost_layers.robodojo),
动作经 XPolicyLab 的策略服务端交给 RoboDojo(Isaac Sim),成败用 RoboDojo 自己的判定。

不是命令行脚本:XPolicyLab/policy/Brainary/model.py 在策略服务端进程里建一个 BrainaryAgent,评测端每一步 update_obs → get_action。
    update_obs(第一帧)  → 建两臂的循环和 RoboDojoBridge,起「大脑」线程跑 _episode()
    get_action()        → 从 bridge.act_q 取两臂拼好的动作(大脑在等大模型时取不到,就回「原地保持」,免得评测端 120 s 超时)
    update_obs(其余帧)  → 放进 bridge.obs_q,给正在 exchange 里等的循环线程
    reset()             → 结束大脑线程,下一局重来

和 run_robotwin_dual.py 的差别:
    · 任务是通用的:任务文本 = RoboDojo 给的指令 + 桌上各物体的名字 / 尺寸(评测端 deploy.py 把物体位姿、包围盒作为「特权信息」附在观测里);
      没有逐任务手写的坐标系和判定 —— 抓取姿态一律给从上往下夹的 grasp / grasp2,判定交给 RoboDojo(写 done 后看评测有没有结束这一局)。
    · reward_hint=True 时把任务 run_reward() 的源码也给大模型看(评测的判定条件,比如最后要回到初始位姿、夹爪张开)。这是本地刷分用的提示,正式提交不该开。
    · 大模型默认 Gemini(密钥 ~/.config/gemini/api_key),免费档每分钟 15 次,所以两次调用间隔 4.3 s。
"""
from __future__ import annotations

import json
import math
import os
import queue
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from cost_layers.llm import cost_llm_model, SYSTEM_PROMPT, QuotaExhausted, make_llm
from cost_layers.robodojo import ARMS, BridgeStopped, RoboDojoBridge, make_robodojo_loop, quat_R
from cost_layers.sim import quat_wxyz, rot_log

ZH = {"left": "左臂", "right": "右臂", "arm": "机械臂"}
WIDE_OBJ = 0.075                    # 水平两边都比这宽的物体(碗、盘)夹不住整体,抓取点放到边沿
RIM_IN, RIM_DOWN = 0.012, 0.015     # 边沿抓取点:离外沿往里多少、离顶面往下多少(米)
RESULT_DIR = Path(__file__).resolve().parent / "results" / "robodojo"

# ───────────────────────────────────────────────────────────── 给大模型的文字
_X5_EDITS = [
    ("你是 Franka FR3 机械臂的高层控制器", "你是一对 ARX X5 六轴机械臂(left / right)的高层控制器"),
    ("编号 1–7", "编号 1–6"),
    ('"gripper": {"width": 目标开度(米,0–0.08)', '"gripper": {"width": 目标开度(米,0–0.088)'),
    ("指尖比 TCP 再往前长 8 mm", "指尖比 TCP 再往前长 13 mm"),
    ("夹爪张开(width 0.08)", "夹爪张开(width 0.088)"),
    ("TCP 速度不超过 0.5 m/s、工作空间 x∈[0.15,0.85]、y∈[-0.60,0.60]、z∈[0.02,0.90](基座系,m)",
     "TCP 速度不超过 0.5 m/s、工作空间 x∈[0.03,0.75]、y∈[-0.70,0.70]、z∈[桌面下 3 cm,0.80](基座系,m;臂展只有约 0.6 m,离基座 55 cm 以外的点可能够不到)"),
]


def system_prompt_x5() -> str:
    s = SYSTEM_PROMPT
    for a, b in _X5_EDITS:
        if s.count(a) != 1:
            print(f"[run_robodojo] 系统提示里找不到要改的句子(cost_layers/llm.py 改过了?):{a[:30]}…", flush=True)
        s = s.replace(a, b)
    return s


ROBODOJO_DOC = """
## 这次的情况(和上面说的不一样的地方,以这里为准)
- 【最重要】碗、盘这类比夹爪宽的物体:位置目标【只能】写 frame "grasp:名字"(或 grasp2),原点已经在边沿上;写 object:名字 的中心会被整份拒绝。夹着一个物体时,位置目标不能再用那个物体自己的坐标系(它跟着手动),用 surface:table。
- 场景:RoboDojo 的桌面任务。桌子同一侧并排两台 ARX X5(left 在左、right 在右,相距 60 cm,都朝桌子中央),你同时控制两台。两台的基座系不同,但 surface:table、object:*、grasp:*、tcp:other 这些坐标系对两只手都给(各自换到自己的基座系),所以位置目标尽量写在 surface:table 或 object:* 下,不要写 base。
- 输出格式:{"intent", "memo", "done", "left": {"terms": [...], "gripper": {...}}, "right": {"terms": [...], "gripper": {...}}}。每只手的 terms 就是单臂的写法(level / attr / frame / axes / mode / target / sigma / weight);这一份不想让某只手动就写 "terms": [](程序替它保持原地)。gripper 写在各自的手下面,只在要改变那只手夹爪状态的那一份里写。
- 你写的一份规格会一直沿用,直到两只手都到位或停下(最多 4 秒)才会再来问你。所以一份规格只做一步:写清楚「到哪里、保持什么」。
- 时间很紧,不要有多余的中间步:夹着东西要放到别处时,直接写放置点正上方 8–10 cm(抬起和平移是同一份,规划器走直线,只要终点比桌上别的东西高就不会碰);
  抓取前直接到物体上方 5 cm 再下去,不用 8 cm 以上;两只手能同时做的事写在同一份里。空手时张开夹爪可以和移动同时写;【夹着东西时不行】:要先下到放置点停稳、单独一份张开,再移动(否则东西从半空掉下去,程序也不会执行这种张开)。
- 所有物体的位姿每次都给你:object:名字 是此刻实测的(原点在物体包围盒中心,z 朝上,x 沿水平面里较长的那条边);物体被夹着移动时它跟着变。每个物体的尺寸(长 × 宽 × 高)在任务说明里。
- 现成的抓取姿态 grasp:名字 / grasp2:名字(每个物体、每只手各一套,只用来写姿态):工具竖直朝下、两指对着物体的一对侧面(grasp2 比 grasp 绕竖直轴多转 90°),给的是离现在的工具姿态最近的那个。
  比夹爪宽的东西(碗、盘;尺寸在任务说明里):整体夹不住,grasp:名字 的【原点已经放在离你最近的边沿上】(顶面下 1.5 cm,手指开合方向沿半径,一指在碗内一指在碗外),grasp2:名字 是绕过去 90° 的另一处边沿。
  抓这类东西的写法:先 pos 目标 frame "grasp:名字"、target [0, 0, 0.08](边沿正上方 8 cm),姿态 frame "grasp:名字";再 pos 目标 target [0, 0, 0] 下到边沿;再合爪。【不要】去 object:名字 的中心,中心是空的,会夹空。
  比夹爪窄的东西(方块、瓶子)从侧面夹:grasp:名字 的原点就是物体中心,TCP 下到中心高度再合爪。
- 注意 grasp:名字 / grasp2:名字 / tool 这些坐标系的 z 轴是朝【下】的(工具朝下):在它们下面写「边沿上方 8 cm」是 target [0, 0, -0.08],写 +0.08 就是桌面下面。object:名字 和 surface:table 的 z 轴朝上。
- 姿态目标不要自己算旋转向量 / 四元数:ori 的 target 一律写 [0, 0, 0],用 frame 选要和哪个姿态重合(grasp:名字;保持这一刻的姿态用 tool;另一只手的姿态 tcp:other;任务开始时的姿态 start_tool)。写了别的整份会被拒绝。
- 夹爪:"gripper": {"width": 0.088} 张开,{"width": 0} 合上。两指相距最大 8.8 cm;合爪是位置驱动的,碰到东西就停住夹紧。夹住碗沿时开度只有 3 mm 左右,这是正常的——「夹着 object:X」以输入里「夹爪」那一行为准,夹着的时候【绝不要】在半空张开。合爪只在这一刻手臂已经停稳、TCP 离要夹的物体中心水平 10 cm 以内时才执行,否则不执行并告诉你差多少;所以「下降」和「合爪」要分两份写。
- 没有力传感器:接触力一律显示 0,不要写 tcp_force 项;也没有接触保护,不要把 TCP 压到桌面以下(桌面是 surface:table 的 z = 0;指尖比 TCP 低 13 mm,空手时 TCP 不要低于桌面 2 cm)。
- 规划器不会绕开别的物体:TCP 是沿直线走向位置目标的。夹着东西水平移动前,先竖直抬到比桌上别的东西都高;放下时先到目标正上方,再竖直下降到物体底面离支撑面 1 cm 左右,停稳后再松开,让它自己落下去。
  【宁高勿低】:放置高度写低了,手里的东西会被支撑面顶出夹爪(位置驱动没有力控,10-20 叠碗实测:下到下面那只碗的碗口高度,手里的碗被顶掉了)。叠碗 / 套杯时目标写在下面那只碗的 grasp 系 z = -0.03(碗口上方 3 cm)就松开;
  已经叠起来的物体位姿是估计值,可能偏高偏低几 cm,按「下面那只 + 每层 1–2 cm」自己算高度,不要直接下到估计位置。
- 两只手的手指、手腕要留出 6 cm 以上的间距,不要让两个 TCP 的位置目标相距 8 cm 以内;要两手一起抬同一个物体时,两边的位置目标写成各自现在的位置加同样的 Δz,一份一份地抬。
- 臂展有限:工具竖直朝下时 TCP 离本臂基座最远约 0.55 m,再远就停在边界上不动(输入里每个坐标系都标了「离基座」多远)。够不到的物体用另一只手;两只手都只差一点时,姿态不用 grasp:名字 而是写 frame "tool" 保持当前姿态、让工具斜着伸过去(倾斜 45° 以内能到 0.65 m)。
- surface:table 的轴和基座平行:x 轴指向桌子远离机器人的那一边,y 轴指向 left 那一侧,z 朝上。两台基座都在 surface:table 的 x ≈ -0.40 处,left 在 y ≈ +0.30、right 在 y ≈ -0.30。
- 哪只手拿哪个物体:靠近哪只手就用哪只手(y > 0 的东西离 left 近,y < 0 的离 right 近;以输入里每个坐标系标的「离基座」距离为准);左右两边的东西分别用左右手同时做,比一只手来回快得多。不用的那只手保持原地(terms 写 [])。
- 收尾:做完任务后两只手回到开局的位置和姿态、张开夹爪(和示范动作一样)。写法:两只手都写 pos 目标 frame "start"、target [0,0,0],姿态 frame "start_tool"、target [0,0,0],张开夹爪,到位停稳后再写 done。
  回位要留时间:输入里每次都给了「剩余」秒数和回位大约要几秒,剩余时间不够再做一步抓放时就立刻回位。
- 写 done 之后:任务完成的话评测会结束这一局;这一局还在继续,说明任务还没完成,程序会告诉你,继续做(先核对任务说明里的每一条要求)。
- 两臂已回位、剩余时间不够再做任何事时,写 {"hold_to_end": true}(可以不带 terms):程序原地保持到这局结束,不再问你。
"""


FAST_V2_DOC = """- 你写的一份规格,【任意一只手】到位或停下(最多 4 秒)就会再来问你;另一只手如果还没到,它会接着执行自己那一份 —— 不想改它就写 "left": {"keep": true}(或 "right"),想改就照常写 terms。
  所以两只手不用互相等:一只手放下东西时,另一只手可以正在去抓下一个。输入里会标出哪只手「还在执行上一份」。一份规格对每只手只做一步:写清楚「到哪里、保持什么」。
- 位置项的 sigma 决定什么时候算到位(残差小于 2σ):中途点(物体上方、放置点上方、抬起、换位置)写 sigma 0.015 —— 到 3 cm 以内就算到,不用停稳,下一份接着走;
  要合爪夹的那一点、要松手放的那一点才写 0.005(要停稳再动夹爪)。中途点写 0.005 会让手臂在每个中途点都减速停住,白白耗掉仿真时间。
- 时间是最紧的约束:两只手能同时做的事一定写在同一份里(各抓各的、一只放一只抓),不要让一只手干等另一只手。
"""


# 提示词第 2 版(10-23,LIBERO 基线里 7 局 6 局都是这两种失败):放置时按物体中心对准;松开碗沿后先往碗中心挪再抬
REV2_DOC = """- 【放置对准】夹着东西去放的时候,要对准的是那个物体的中心,不是 TCP:输入「夹爪」那一行给了物体中心相对 TCP 的偏移 d。要让物体中心落在点 P(比如盘子 / 篮子 / 杯垫的中心)正上方,TCP 的位置目标写 P − d(水平两轴都要减;用 surface:table 系写最方便)。抓碗沿时 d 有 5–6 cm,不减就会放到盘子边上或外面。
- 【松开碗沿】抓的是碗沿 / 杯沿(一根手指在碗里)时,张开夹爪后先让 TCP 朝碗中心水平移 3 cm(沿 d 的水平方向;记在 memo 里),再竖直抬起;直接抬起的话碗沿常挂在里面那根手指上被一起带起来。
"""


OLD66_LINE = '- 你写的一份规格会一直沿用,直到两只手都到位或停下(最多 4 秒)才会再来问你。所以一份规格只做一步:写清楚「到哪里、保持什么」。\n'


def tool_down(yaw: float) -> np.ndarray:
    """工具朝下、工具 x 轴在水平面里朝 yaw 方向(两指沿工具 y 轴开合)。"""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])


TALL_H, TALL_DOWN = 0.08, 0.035        # 高于 8 cm 的窄物体:抓取点在顶面下 3.5 cm(Franka Hand 手指长约 4.5 cm)


def obj_geometry(R_m: np.ndarray, bounds: np.ndarray):
    """一个放在桌面上的物体,给大模型看的坐标系怎么取:z 朝上,x 沿水平面里较长的那条包围盒边,原点在包围盒中心(很薄的物体原点抬到离底面 1.2 cm)。
    bounds (2, 3) 是模型坐标下的包围盒;R_m 是模型坐标 → 基座系的旋转。返回 (模型坐标 → 这个坐标系的旋转, 原点在模型坐标下的位置, (长, 宽, 高), 原点离底面多高)。"""
    b = np.asarray(bounds, dtype=float)
    ext, c = b[1] - b[0], b.mean(0)
    u = int(np.argmax(np.abs(R_m[2])))                                # 模型的哪根轴朝上
    su = float(np.sign(R_m[2, u])) or 1.0
    hor = [i for i in range(3) if i != u]
    a = hor[0] if ext[hor[0]] >= ext[hor[1]] else hor[1]
    w = hor[1] if a == hor[0] else hor[0]
    x, z = np.eye(3)[a], su * np.eye(3)[u]
    M = np.stack([x, np.cross(z, x), z], 1)
    z_off = max(float(ext[u]) / 2, 0.012)
    origin = c.copy()
    origin[u] = (b[0][u] if su > 0 else b[1][u]) + su * z_off
    return M, origin, (float(ext[a]), float(ext[w]), float(ext[u])), z_off


def chk(label: str, value, ok: bool) -> dict:
    return {"label": label, "value": value, "ok": bool(ok)}


class BrainaryAgent:
    def __init__(self, cfg: dict):
        self.cfg = dict(cfg or {})
        self.model = str(self.cfg.get("llm_model") or os.environ.get("BRAINARY_LLM") or cost_llm_model())
        self.min_interval = float(self.cfg.get("llm_min_interval", 4.3 if self.model.startswith("gemini") else 0.0))
        self.max_calls = int(self.cfg.get("max_calls", 80))
        self.reward_hint = bool(self.cfg.get("reward_hint", True))
        self.device = self.cfg.get("device") or None
        self.out = Path(os.path.expanduser(self.cfg.get("result_dir") or RESULT_DIR))
        self.task_name = str(self.cfg.get("task_name") or "task")
        self.seed = self.cfg.get("seed")
        self.hold_after_s = float(self.cfg.get("hold_timeout_s", 60.0))   # 等不到动作多久就先回「原地保持」(评测端的请求超时是 120 s)
        self.llm = None
        self.bridge, self.thread, self.finished = None, None, False
        self.arms = ARMS
        self.last_world, self.last_grip = None, {a: 1.0 for a in ARMS}
        self.episode, self.static = 0, None
        self.run_tag = time.strftime("%m%d-%H%M%S")                        # 这次启动的时间戳:不同次运行的记录不互相覆盖
        self._lock = threading.Lock()
        # 感知模式(deploy.yml perception: true):物体位姿从头部相机估计。大脑要图时置 want,评测端下一步就拍一帧放进 head_q
        self.perception = bool(self.cfg.get("perception", False))
        self.fast_v2 = bool(self.cfg.get("fast_v2", False))              # 10-22:一只手到位就回来问(另一只手接着走)+ 中途点不停稳;默认关,和基线可比
        if self.perception:
            self.reward_hint = False                                     # 判定源码也是特权信息
        self.perception_model = str(self.cfg.get("perception_model") or "gemini-flash-latest")
        self.want = threading.Event()
        self.head_q: queue.Queue = queue.Queue()
        self.svc, self.tracker, self.last_truth = None, None, None
        # 换评测(RoboTwin 等)时子类改这几项:双臂循环的工厂、要不要回开局位姿、夹爪有没有实测开度、感知的桌面范围
        self.make_loop = make_robodojo_loop
        self.need_home = True
        self.grip_feedback = True
        self.tracker_ws = ((-0.75, 0.75), (-0.65, 0.55))
        self.wide_obj = WIDE_OBJ                                         # 比这宽的物体抓边沿(夹爪最大开度减余量)
        self.reach = (0.55, 0.65)                                        # 工具竖直朝下 / 倾斜 45° 时 TCP 离基座最远多少(X5;Panda 远得多)
        self.prompt_rev = int(self.cfg.get("prompt_rev", 1))             # 提示词版本(跑分报告里逐版记改了什么)
        print(f"[Brainary] 模型 {self.model},任务 {self.task_name},结果目录 {self.out}", flush=True)

    # ───────────────────────────────────────── 给大模型的文字(子类按评测改)
    def system_text(self, info: dict) -> str:
        return system_prompt_x5() + (ROBODOJO_DOC.replace(OLD66_LINE, FAST_V2_DOC) if self.fast_v2 else ROBODOJO_DOC) + (REV2_DOC if self.prompt_rev >= 2 else "")

    def on_tracker(self, tracker) -> None:
        """每局建好 SceneTracker 之后调(子类在这里挂多路相机要用的额外感知服务)。"""

    def time_text(self, info: dict, max_sim: float) -> str:
        return (f"【时间】这一局最多 {max_sim:.0f} s 仿真时间(很紧:一份规格要 1–4 s,一次抓放大约 6 份、10–15 s);"
                "你思考的时间不算,但机械臂走的每一秒都算。到时间任务没做完、两臂没回到 start,这一局就是失败。")

    # ───────────────────────────────────────── 评测端接口(策略服务端在 update_obs / get_action / reset 里调)
    def reset(self) -> None:
        with self._lock:
            if self.bridge is not None:
                self.bridge.stop()
            if self.thread is not None and self.thread.is_alive():
                self.thread.join(timeout=60.0)
            self.bridge, self.thread, self.finished, self.last_world, self.static = None, None, False, None, None
            self.last_grip = {a: 1.0 for a in self.arms}
            self.tracker, self.last_truth = None, None
            self.want.clear()
            while not self.head_q.empty():
                self.head_q.get_nowait()

    def want_image(self) -> bool:
        return self.want.is_set()

    def push_obs(self, obs: dict) -> None:
        priv = obs.get("priv") or {}
        if priv.get("static") is not None:
            self.static = priv["static"]
        if obs.get("truth") is not None:
            self.last_truth = obs["truth"]
        if obs.get("head") is not None:
            self.want.clear()
            self.head_q.put(obs["head"])
        world = self.world_of(obs)
        self.last_world = world
        if self.bridge is None:
            self.start(obs, world)
        else:
            self.bridge.obs_q.put(world)

    def pop_action(self) -> dict:
        t0 = time.time()
        while True:
            try:
                return self.bridge.act_q.get(timeout=0.1 if self.perception else 1.0)
            except queue.Empty:
                if self.finished or self.thread is None or not self.thread.is_alive() or time.time() - t0 > self.hold_after_s:
                    return self.hold_action()
                if self.want.is_set():                                   # 大脑在等一帧图:先原地走一步,评测端就会拍照
                    return self.hold_action()

    def hold_action(self) -> dict:
        w = self.last_world
        out = {}
        for a in self.arms:
            out[f"{a}_arm_joint_state"] = np.asarray(w["arms"][a]["q"], dtype=np.float32)
            out[f"{a}_ee_joint_state"] = np.asarray([self.last_grip[a]], dtype=np.float32)
        return out

    # ───────────────────────────────────────── 观测整理
    def ee_pose_fk(self, a: str, q) -> list:
        """link6 在世界系(env 原点)下的 [x, y, z, qw, qx, qy, qz]:X5 运动学镜像 + 开局给的基座位姿。观测里没带 ee_pose 时用。"""
        import mujoco
        from cost_layers.robodojo import load_x5
        if not hasattr(self, "_fk"):
            m, d, _ = load_x5()
            self._fk = (m, d, mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "link6"))
        m, d, b = self._fk
        d.qpos[:6] = np.asarray(q, dtype=float)[:6]
        mujoco.mj_kinematics(m, d)
        base = ((self.static or {}).get("arms") or {}).get(a, {}).get("base") or [-0.3 if a == "left" else 0.3, -0.45, 0.765, 0.707, 0.0, 0.0, 0.707]
        R_wb, p_wb = quat_R(np.asarray(base[3:], dtype=float)), np.asarray(base[:3], dtype=float)
        p = R_wb @ d.xpos[b] + p_wb
        R = R_wb @ d.xmat[b].reshape(3, 3)
        return [*p.tolist(), *quat_wxyz(R).tolist()]

    def world_of(self, obs: dict) -> dict:
        st, priv = obs.get("state") or {}, obs.get("priv") or {}
        arms = {}
        for a in ARMS:
            pa = (priv.get("arms") or {}).get(a) or {}
            fingers = np.asarray(pa.get("fingers", [0.044, 0.044]), dtype=float).reshape(-1)[:2]
            g = st.get(f"{a}_ee_joint_state")
            grip = float(np.asarray(g, dtype=float).reshape(-1)[0]) if g is not None else (1.0 if fingers.sum() > 0.06 else 0.0)
            q = np.asarray(st[f"{a}_arm_joint_state"], dtype=float).reshape(-1)[:6]
            ee = st.get(f"{a}_ee_pose", pa.get("ee_pose"))
            if ee is None:                                               # 真机客户端可以不算正运动学:这里用 X5 镜像算 link6 的世界位姿
                ee = self.ee_pose_fk(a, q)
            arms[a] = {"q": q, "dq": np.asarray(pa.get("dq", np.zeros(6)), dtype=float).reshape(-1)[:6],
                       "fingers": fingers, "grip_val": grip, "ee_pose": np.asarray(ee, dtype=float).reshape(-1)[:7]}
        objects = {}
        if self.perception:
            if self.tracker is not None:
                self.tracker.follow(arms)
                objects = self.tracker.world_objects()
            return {"step": int(priv.get("step", 0)), "arms": arms, "objects": objects, "instruction": obs.get("instruction")}
        for name, o in (priv.get("objects") or {}).items():
            objects[name] = {"pos": np.asarray(o["pos"], dtype=float), "quat": np.asarray(o["quat"], dtype=float),
                             "bbox": None if o.get("bbox") is None else np.asarray(o["bbox"], dtype=float).reshape(2, 3),
                             "name": o.get("name", name), "desc": o.get("desc")}
        return {"step": int(priv.get("step", 0)), "arms": arms, "objects": objects, "instruction": obs.get("instruction")}

    # ───────────────────────────────────────── 一局
    def start(self, obs: dict, world: dict) -> None:
        s = self.static or {}
        dt = 1.0 / float(s.get("freq") or (obs.get("additional_info") or {}).get("frequency") or 25)
        info = {"dt": dt, "table_z": float(s.get("table_z", 0.765)), "table_center": s.get("table_center") or [0.0, -0.05, float(s.get("table_z", 0.765))],
                "arms": s.get("arms") or {}, "obs": world, "step_lim": int(s.get("step_lim", 800)),
                "instruction": world.get("instruction") or s.get("instruction") or "", "reward_src": s.get("reward_src") if self.reward_hint else None,
                "task": s.get("task_name") or self.task_name}
        for a in ARMS:
            info["arms"].setdefault(a, {})
            info["arms"][a].setdefault("base", [-0.3 if a == "left" else 0.3, -0.45, 0.765, 0.707, 0.0, 0.0, 0.707])
        self.episode += 1
        self.finished = False
        self.bridge = RoboDojoBridge()
        self.thread = threading.Thread(target=self._episode_guard, args=(info,), name="brainary-brain", daemon=True)
        self.thread.start()

    def _episode_guard(self, info: dict) -> None:
        try:
            self._episode(info)
        except BridgeStopped as e:
            print(f"[Brainary] 这一局被评测端结束:{e}", flush=True)
        except Exception:                                                # noqa: BLE001
            traceback.print_exc()
        finally:
            self.finished = True

    def _episode(self, info: dict) -> None:
        ARMS = self.arms                                                 # noqa: N806  双臂 ("left", "right");单臂评测(LIBERO)是 ("arm",)
        L0 = ARMS[0]
        bridge = self.bridge
        loops = {a: self.make_loop(a, info, device=self.device, strict_terms=True) for a in ARMS}
        bridge.attach(loops)
        if self.llm is None:
            self.llm = make_llm(self.model, min_interval=self.min_interval, timeout_s=float(self.cfg.get("llm_timeout_s", 110.0)))
        llm = self.llm
        tname, seed = info["task"], self.seed
        name = f"{tname}_seed{seed}_ep{self.episode}_{self.run_tag}"
        out = self.out / tname
        out.mkdir(parents=True, exist_ok=True)
        max_sim = info["step_lim"] * info["dt"]
        T_tab = {a: loops[a].to_base(list(info["table_center"]) + [1.0, 0.0, 0.0, 0.0])[1] for a in ARMS}
        for a in ARMS:
            loops[a].extra_frames["surface:table"] = (np.eye(3), T_tab[a])
        P0 = {a: loops[a].tcp()[0].copy() for a in ARMS}
        R0 = {a: loops[a].tcp()[1].copy() for a in ARMS}
        Q0 = {a: np.asarray(info["obs"]["arms"][a]["q"], dtype=float).tolist() for a in ARMS}   # 开局关节角:回 start 时用关节目标,免得 TCP 到了关节却在另一个分支
        for a in ARMS:
            loops[a].extra_frames.update({"start": (np.eye(3), P0[a]), "start_tool": (R0[a], P0[a])})
        tb = lambda a, x: np.round(np.asarray(x, float) - T_tab[a], 3).tolist()
        ang = lambda Ra, Rb: float(np.rad2deg(np.linalg.norm(rot_log(Ra.T @ Rb))))
        def refresh(why: str = "") -> dict | None:
            """感知模式:要一帧头部相机(评测端下一步拍),识别后更新两臂看到的物体。非感知模式什么都不做。"""
            if not self.perception:
                return None
            if self.head_q.empty():
                self.want.set()
            try:
                head = self.head_q.get(timeout=60.0)
            except queue.Empty:
                self.want.clear()
                print("   [感知] 60 s 没等到图像", flush=True)
                return None
            while not self.head_q.empty():                                # 只用最新的一帧
                head = self.head_q.get_nowait()
            rec = self.tracker.update(head, self.last_truth)
            objs = self.tracker.world_objects()
            for a in ARMS:
                loops[a].world["objects"] = objs
            te = rec.get("truth_error") or {}
            errs = [v["err_m"] for v in te.values() if v.get("matched")]
            print(f"   [感知{rec['k']}{('·' + why) if why else ''}] {rec['wall_s']:.1f}s,{'识别 ' + str(len(rec.get('perceived', []))) + ' 个' if rec['ok'] else '失败:' + str(rec.get('error'))[:80]},"
                  f"登记 {rec['n_objects']} 个" + (f";和真值的中心误差 中位 {np.median(errs) * 100:.1f} cm / 最大 {max(errs) * 100:.1f} cm" if errs else ""), flush=True)
            return rec

        if self.perception:
            from robodojo_perception import PerceptionService, SceneTracker
            if self.svc is None:
                self.svc = PerceptionService(log_path=self.out / "perception_service.log", address=self.cfg.get("perception_address") or None)   # host:port = 边缘卡上的感知服务
            self.tracker = SceneTracker(self.svc, Path("/dev/shm/brainary_robodojo") / name, self.perception_model, info["table_z"],
                                        timeout_s=float(self.cfg.get("llm_timeout_s", 110.0)) - 20.0,
                                        rgb_only=bool(self.cfg.get("rgb_only", True)), workspace=self.tracker_ws)   # 官方评测只有 RGB:默认不用深度
            if self.prompt_rev >= 2:
                self.tracker.hint = info["instruction"]
            self.tracker.scale = int(self.cfg.get("perception_scale", 2 if self.prompt_rev >= 3 else 1))   # 第 3 版起:图像放大 2 倍再识别
            self.on_tracker(self.tracker)
            refresh("开局")
        objects = loops[L0].world["objects"]
        cur_names = lambda: list(loops[L0].world["objects"])
        names = cur_names()

        def obj_frames(a) -> dict:
            """此刻各物体在本臂基座系下的坐标系(原点在包围盒中心、z 朝上、x 沿长边)+ 从上往下的抓取姿态。"""
            cl, w = loops[a], loops[a].world
            s_R = cl.tcp()[1]
            yaw_t = math.atan2(s_R[1, 0], s_R[0, 0])
            fr = {}
            for n in cur_names():
                o = w["objects"].get(n)
                if o is None:
                    continue
                R_m, p_m = cl.to_base(np.concatenate([o["pos"], o["quat"]]))
                dims = None
                if o["bbox"] is not None:
                    M, origin, dims, _ = obj_geometry(R_m, o["bbox"])
                    R_o, p_o = R_m @ M, p_m + R_m @ origin
                else:
                    R_o, p_o = R_m, p_m
                fr[f"object:{n}"] = (R_o, p_o)
                if dims is not None and min(dims[0], dims[1]) > self.wide_obj:
                    # 比夹爪宽的东西(碗、盘):抓取点放在离本臂基座最近的边沿上,高度在顶面下 RIM_DOWN;手指开合方向(工具 y)沿半径,一指在内一指在外
                    r_xy = -p_o[:2] / max(np.linalg.norm(p_o[:2]), 1e-6)                  # 物体中心 → 基座的水平单位向量
                    radius = min(dims[0], dims[1]) / 2
                    top = p_o[2] + dims[2] / 2
                    for tag, ang_ in ((f"grasp:{n}", 0.0), (f"grasp2:{n}", math.pi / 2)):
                        c_, s_ = math.cos(ang_), math.sin(ang_)
                        d = np.array([c_ * r_xy[0] - s_ * r_xy[1], s_ * r_xy[0] + c_ * r_xy[1]])
                        p_rim = np.array([p_o[0] + d[0] * (radius - RIM_IN), p_o[1] + d[1] * (radius - RIM_IN), top - RIM_DOWN])
                        fr[tag] = (tool_down(math.atan2(d[1], d[0]) + math.pi / 2), p_rim)   # 工具 x 沿切线 → 工具 y 沿半径
                    continue
                yaw_o = math.atan2(R_o[1, 0], R_o[0, 0])
                k = round((yaw_t - yaw_o) / (math.pi / 2))
                p_g = p_o.copy()
                if getattr(self, "tall_grasp", False) and dims is not None and dims[2] > TALL_H:
                    p_g[2] = p_o[2] + dims[2] / 2 - TALL_DOWN                 # 11-12:高的物体(瓶、盒)抓取点放在顶面下 3.5 cm;放在中心时手掌先顶到瓶顶,把它碰倒(LIBERO object t2 50 局全倒)
                fr[f"grasp:{n}"] = (tool_down(yaw_o + k * math.pi / 2), p_g.copy())
                fr[f"grasp2:{n}"] = (tool_down(yaw_o + (k + 1) * math.pi / 2), p_g.copy())
            return fr

        def dims_of(n):
            o = loops[L0].world["objects"].get(n)
            if o is None or o["bbox"] is None:
                return None
            R_m = loops[L0].to_base(np.concatenate([o["pos"], o["quat"]]))[0]
            return obj_geometry(R_m, o["bbox"])[2]

        def scene_text() -> str:
            objs = loops[L0].world["objects"]
            lines = []
            for n in cur_names():
                d = dims_of(n)
                desc = objs[n].get("desc")
                desc = ("、".join(map(str, desc[:2])) if isinstance(desc, (list, tuple)) else str(desc))[:120] if desc else ""
                lines.append(f"- object:{n}(" + (f"模型 {objs[n].get('name', '?')}," if not self.perception else "") + (f"{desc}" if desc else "")
                             + (f";长 × 宽 × 高 {d[0] * 100:.1f} × {d[1] * 100:.1f} × {d[2] * 100:.1f} cm" if d else ";尺寸未知") + ")")
            head_ = ("【桌上的物体】(头部相机识别出来的,名字就是坐标系的名字;位置和尺寸是估计值,误差约 1–2 cm;此刻的位置见「可用坐标系」)"
                     if self.perception else "【桌上的物体】(名字就是坐标系的名字;此刻的位置见「可用坐标系」)")
            return head_ + "\n" + "\n".join(lines)

        text = f"【任务】{info['instruction']}\n{{SCENE}}\n" + self.time_text(info, max_sim)
        if info.get("reward_src"):
            text += "\n【评测的判定条件】(评测程序的源码,逐条满足才算成功;is_axis_up 是物体某根轴朝上的角度阈值,is_stacked 是上下叠放、水平偏差阈值,all_robot_back_to_origin 是两臂回到初始位姿)\n```python\n" + str(info["reward_src"]).strip() + "\n```"
        system = self.system_text(info)
        (out / "system_prompt.txt").write_text(system, encoding="utf-8")
        kerr = {a: loops[a].kinematics_error() for a in ARMS}
        print(f"\n━━ {name}({self.model};运动学镜像差 " + " / ".join(f"{a} {kerr[a][0] * 1e3:.1f} mm" for a in ARMS) + f"):{info['instruction'][:100]}", flush=True)

        mem = {"init": {n: objects[n]["pos"].copy() for n in names}, "events": []}

        def remember(s: str) -> None:
            mem["events"].append(f"t={loops[L0].t:.1f}s {s}")

        def memory_message() -> str:
            w = loops[L0].world
            Ls = ["", "## 工作记忆(程序根据实测位姿自动记的)",
                  "开局时各物体的中心(RoboDojo 世界坐标,m):" + ";".join(f"object:{n} {np.round(p_, 3).tolist()}" for n, p_ in mem["init"].items())]
            moved = [f"object:{n} 离开局位置 {np.linalg.norm(w['objects'][n]['pos'] - p_) * 100:.1f} cm" for n, p_ in mem["init"].items()
                     if n in w["objects"] and np.linalg.norm(w["objects"][n]["pos"] - p_) > 0.01]
            Ls.append("现在和开局相比:" + (";".join(moved) if moved else "所有物体都还在开局的位置"))
            ev = mem["events"]
            Ls.append("到现在发生过的事(按时间" + (f",只列最近 16 条,前面还有 {len(ev) - 16} 条" if len(ev) > 16 else "") + "):")
            Ls.extend(f"{i + 1}. {e}" for i, e in list(enumerate(ev))[-16:]) if ev else Ls.append("(还没有)")
            return "\n".join(Ls)

        def snapshot(a) -> dict:
            cl = loops[a]
            p, R = cl.tcp()
            v = cl.log["v"][-1] if len(cl.log["v"]) else np.zeros(6)
            return {"p": p.copy(), "R": R.copy(), "v": np.asarray(v), "gripper": dict(cl.tcp_state()["gripper"])}

        def all_frames(a, s) -> dict:
            cl = loops[a]
            fr = obj_frames(a)
            cl.extra_frames.update(fr)
            return {"base": (np.eye(3), np.zeros(3)), "tool": (s["R"], s["p"]), "start": (np.eye(3), P0[a]), "start_tool": (R0[a], P0[a]),
                    "surface:table": (np.eye(3), T_tab[a]), **({"tcp:other": cl.extra_frames["tcp:other"]} if "tcp:other" in cl.extra_frames else {}), **fr}

        def held(a, s, fr, closing=False):
            g = s["gripper"]
            if not self.grip_feedback:                                   # 没有手指实测(RoboTwin):合爪那一刻按距离认;之后只认登记过的(感知核对没掉才算)
                if g["target_width"] >= 0.01:
                    return None
                if not closing and self.tracker is not None:
                    return next((f"object:{oid}" for oid, (arm_, _) in self.tracker.attached.items() if arm_ == a and f"object:{oid}" in fr), None)
            elif not (g["width"] > 0.002 and g["force"] > 5.0 and g["target_width"] < 0.01):   # 碗壁 3 mm:夹住后开度只有 3 mm
                return None
            if self.tracker is not None:                                 # 感知模式:夹住时登记过的就是它(碗夹着会绕指尖转,估计的中心离 TCP 可能超过 12 cm,按距离找会丢)
                for oid, (arm_, _) in self.tracker.attached.items():
                    if arm_ == a and f"object:{oid}" in fr:
                        return f"object:{oid}"
            cands = {k: float(np.linalg.norm(v[1] - s["p"])) for k, v in fr.items() if k.startswith("object:")}
            if not cands:
                return None
            k = min(cands, key=cands.get)
            return k if cands[k] < 0.12 else None                        # 碗、杯子夹的是边沿,TCP 离中心有 6–7 cm

        def home_s(S) -> float:
            """两臂回到 start 大约要几秒(按实测均速 0.25 m/s 加 1 s 停稳估;10-20 原来按 0.15 + 1.5 再留 4 s,8 s 的任务一步没做就回位了)。"""
            if not self.need_home:
                return 0.0
            return max(float(np.linalg.norm(S[a]["p"] - P0[a])) for a in ARMS) / 0.25 + 1.0

        def message(S, F, last, notes, calls) -> str:
            left_s = max_sim - loops[L0].t
            need = home_s(S)
            Ls = [f"## 任务\n{text.replace('{SCENE}', scene_text())}",
                  f"\n## 当前状态(第 {calls + 1} 次,t = {loops[L0].t:.1f} s / {max_sim:.0f} s,【剩余 {left_s:.1f} s】"
                  + ((f";两臂回到 start 大约要 {need:.0f} s" + (",【剩余时间只够回位了:这一份就写回 start、张开夹爪】" if left_s < need + 2.0 else f",所以留给任务本身的只有约 {left_s - need:.0f} s"))
                     if self.need_home else "") + f";最多 {self.max_calls} 次)"]
            for a in ARMS:
                s, fr = S[a], F[a]
                h = held(a, s, fr)
                if fast and busy[a]:
                    Ls.append(f"### {a}({ZH[a]})【还在执行上一份,还没到位:{str(cur[a]['intent'])[:60]}】不改就写 \"{a}\": {{\"keep\": true}}")
                Ls.append(f"### {a}({ZH[a]})\nTCP 在 surface:table 下 {tb(a, s['p'])}(z 是离桌面的高度);速度 {np.linalg.norm(s['v'][:3]):.3f} m/s;"
                          f"工具 z 轴朝 {np.round(s['R'][:, 2], 2).tolist()};离开始位置 {np.linalg.norm(s['p'] - P0[a]) * 100:.1f} cm,姿态和开始时差 {ang(R0[a], s['R']):.0f}°\n"
                          f"夹爪:开度 {s['gripper']['width'] * 100:.1f} cm → " + (f"夹着 {h}" if h else "合上了但没夹着东西" if s["gripper"]["target_width"] < 0.01 else "张开着")
                          + (f"(它的中心相对 TCP 偏 d = {np.round(fr[h][1] - s['p'], 3).tolist()} m,surface:table 的轴;要让它的中心落到点 P 上方,TCP 目标写 P − d)"
                             if (h and h in fr and self.prompt_rev >= 2) else "")
                          + (f"\n另一只手 tcp:other 在本臂 surface:table 下 {tb(a, fr['tcp:other'][1])}" if "tcp:other" in fr else ""))
                r0, r1 = self.reach
                Ls.append(f"可用坐标系(本臂基座系下的原点 / 轴;「离基座」是原点离本臂基座的水平距离,竖直朝下抓最远约 {r0:.2f} m,工具倾斜 45° 以内最远约 {r1:.2f} m):")
                for k, (R, p) in fr.items():
                    if k in ("base", "tool", "tcp:other"):
                        continue
                    dist = float(np.linalg.norm(p[:2]))
                    reach = "" if not k.startswith(("object:", "grasp")) else (f";离基座 {dist * 100:.0f} cm" + ("(竖直朝下够不到,倾斜可能够到)" if r0 < dist <= r1 else ("(够不到,换另一只手)" if len(ARMS) == 2 else "(够不到)") if dist > r1 else ""))
                    Ls.append(f"- {k}:原点(surface:table 下){tb(a, p)}" + reach + ("" if k.startswith(("object:", "surface", "start")) and not k.startswith("start_tool") else
                              f";工具 z 轴应朝 {np.round(R[:, 2], 2).tolist()},和现在的姿态相差 {ang(R, s['R']):.0f}°"))
            Ls.append(memory_message())
            if last is not None:
                Ls.append("\n## 上一份规格\n你的备忘:" + str(last.get("memo")) + "\n你写的:" + json.dumps({a: last["spec"].get(a) for a in ARMS}, ensure_ascii=False)[:1500])
                for a in ARMS:
                    r = (last.get("records") or {}).get(a)
                    if r is not None:
                        Ls.append(f"{a}:校验 {'采用' if r['accepted'] else '被拒:' + str(r['reason']) + str(r.get('rejected_terms') or '')}")
                        for f in (last.get("feedback") or {}).get(a, [])[:8]:
                            Ls.append(f"  - {f['id']}({f['attr']}):值 {np.round(np.asarray(f.get('value', 0.0), float), 3).tolist()},residual_sigma {f.get('residual_sigma', 0):.2f}")
            if notes:
                Ls.append("\n## 系统提示\n" + "\n".join(f"- {n}" for n in notes))
            Ls.append("\n写出下一份规格(left 和 right 两部分)。" if len(ARMS) == 2 else f"\n写出下一份规格(写在 \"{L0}\" 下面)。")
            return "\n".join(Ls)

        def guards(own, s, a=None, holding=None):
            attrs = {(t.get("level"), t.get("attr")) for t in own if isinstance(t, dict)}
            extra = []
            if holding and ("tcp_motion", "speed") not in attrs:
                # 夹着东西时限速:仿真里夹爪夹持力有限,提速后薄的数字块在抬起 / 平移时被甩出去(10-20 arrange_largest_number 两次「掉了」都是开度 1 s 内归零)
                extra.append({"id": "_hold_speed", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": 0.35, "sigma": 0.02, "penalty": "hard"})
            if a is not None and any(t.get("frame") in ("start", "start_tool") and t.get("mode") == "target" for t in own if isinstance(t, dict)):
                # 回开局位姿:加一项关节目标。只写 TCP 目标的话,关节可能停在另一个分支上(肘关节绕过去了)、TCP 到了但「回到初始位姿」判定过不了
                extra.append({"id": "_home_q", "level": "joint", "attr": "q", "joints": list(range(1, len(Q0[a]) + 1)), "mode": "target", "target": Q0[a], "sigma": 0.05, "weight": 3})
            if not ({("tcp_motion", "pos"), ("tcp_motion", "pos_ball"), ("joint", "q")} & attrs):
                extra.append({"id": "_stay", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x", "y", "z"], "mode": "target", "target": [float(x) for x in s["p"]], "sigma": 0.005, "weight": 2})
            if not ({("tcp_motion", "ori"), ("tcp_motion", "ori_cone"), ("joint", "q")} & attrs):
                extra.append({"id": "_keep_ori", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target", "target": quat_wxyz(s["R"]).tolist(), "sigma": 0.03, "weight": 2})
            return extra

        def check_side(a, part, fr, holding=None):
            if not isinstance(part, dict) or not isinstance(part.get("terms"), list):
                return f"{a} 下面没有 terms 列表"
            for t in part["terms"]:
                if not isinstance(t, dict):
                    return f"{a}:terms 里有不是对象的项"
                if t.get("level") == "tcp_motion" and t.get("attr") in ("pos", "pos_ball") and isinstance(t.get("frame"), str):
                    fname = t["frame"].split(":", 1)[-1] if ":" in t["frame"] else None
                    if t.get("attr") == "pos" and t.get("mode") == "target" and t["frame"] in fr:    # 目标换到基座系,不许低于桌面(指尖比 TCP 低 13 mm)
                        R_f, p_f = fr[t["frame"]]
                        tv = np.asarray(t.get("target", []), dtype=float).reshape(-1)
                        axes = t.get("axes") or ["x", "y", "z"]
                        if tv.size == len(axes):
                            cur = R_f.T @ (S[a]["p"] - p_f)                                   # 没写的轴取当前值
                            vec = cur.copy()
                            for i, ax in enumerate(axes):
                                if ax in ("x", "y", "z"):
                                    vec["xyz".index(ax)] = tv[i]
                            z_b = float((R_f @ vec + p_f)[2])
                            if z_b < T_tab[a][2] + 0.012:
                                return (f"{a} 项 {t.get('id')}:这个目标换算到基座系后 TCP 高度 = 桌面 {'下' if z_b < T_tab[a][2] else '上'} {abs(z_b - T_tab[a][2]) * 100:.1f} cm,指尖会插进桌面。"
                                        f"注意 frame {t['frame']} 的 z 轴朝{'下' if R_f[2, 2] < 0 else '上'}:" + ("「上方」要写负的 z(比如 [0,0,-0.08])" if R_f[2, 2] < 0 else "「上方」是正的 z"))
                    if holding and fname == holding.split(":", 1)[-1] and t["frame"].startswith(("object:", "grasp")):
                        return f"{a} 项 {t.get('id')}:正夹着 {holding},它的坐标系跟着手一起动,不能用来写位置目标(目标会跟着手跑);改用 surface:table 或 tool"
                    d = dims_of(fname) if t["frame"].startswith("object:") else None
                    if d is not None and min(d[0], d[1]) > self.wide_obj and t.get("mode") == "target":
                        tv = np.asarray(t.get("target", [0, 0, 0]), dtype=float).reshape(-1)
                        axes = t.get("axes") or ["x", "y", "z"]
                        xy = [float(tv[i]) for i, ax in enumerate(axes) if ax in ("x", "y") and i < tv.size]
                        z = next((float(tv[i]) for i, ax in enumerate(axes) if ax == "z" and i < tv.size), None)
                        if z is not None and z < d[2] / 2 + 0.03 and (not xy or np.linalg.norm(xy) < min(d[0], d[1]) / 2 - 0.01):
                            return (f"{a} 项 {t.get('id')}:object:{fname} 比夹爪宽({min(d[0], d[1]) * 100:.0f} cm),中心是空的,下到中心夹不住;"
                                    f"位置目标改写 frame \"grasp:{fname}\"(原点已经在边沿上),先 target [0,0,0.08] 再 [0,0,0]")
                if str(t.get("id", "")).startswith("_"):
                    return f"{a} 项 {t.get('id')}:id 不能以下划线开头"
                if t.get("level") == "tcp_force":
                    return f"{a} 项 {t.get('id')}:这个场景没有力传感,不能写 tcp_force"
                if t.get("attr") == "ori" and t.get("mode") == "target":
                    tv = np.asarray(t.get("target", [1]), dtype=float).reshape(-1)
                    zero = (tv.size == 3 and float(np.abs(tv).max()) < 1e-3) or (tv.size == 4 and abs(abs(tv[0]) - 1.0) < 1e-3 and float(np.abs(tv[1:]).max()) < 1e-3)
                    if not zero:
                        return f"{a} 项 {t.get('id')}:姿态目标只能写 [0,0,0] 并用 frame 选姿态(grasp:*、tool、start_tool、tcp:other)"
                if t.get("frame") not in fr and t.get("level") == "tcp_motion":
                    return f"{a} 项 {t.get('id')}:frame {t.get('frame')} 不存在;可用:" + "、".join(fr)
            return None

        fast = self.fast_v2
        front = getattr(self, "front", None)                             # 11-12:LIBERO 对照行(None = Ours)
        busy = {a: False for a in ARMS}                                  # fast_v2:这只手的上一份还没到位(接着执行)
        cur = {a: {"terms": [], "intent": ""} for a in ARMS}              # 每只手正在执行的那份(给 transit 判定和提示用)

        def transit(a) -> bool:
            """这只手现在这份的位置目标都是中途点(sigma ≥ 1.5 cm):到了就算,不用停稳。"""
            pos = [t for t in cur[a]["terms"] if isinstance(t, dict) and t.get("attr") == "pos" and t.get("mode") == "target" and not str(t.get("id", "")).startswith("_")]
            return bool(pos) and all(float(t.get("sigma", 0.0) or 0.0) >= 0.015 for t in pos)

        def arrived(a) -> bool:
            """这只手这份规格的各项都到了(窗口末端残差都在 2σ 以内)。"""
            cl = loops[a]
            rep = cl.term_report(cl.arrays(), len(cl.windows) - 1)
            return all(f.get("residual_end_sigma", 0.0) < 2.0 for f in rep if not str(f.get("id", "")).startswith("_"))   # 11-12:代价代码那一条没有残差

        def settle(grip_cmd: bool) -> float:   # fast_v2 时:任一只「在忙」的手到位 / 停住就回去问;中途点不要求慢下来
            """第一个窗口跑完后,按半个窗口(0.24 s)看两臂:到了目标、或者几乎不动了就回去问大模型;最多共等 3.8 s。
            旧版是等到速度 < 15 mm/s,规划器靠近目标时速度指数衰减,每份规格平均多耗 1.5–2.5 s,大多数任务时间不够用(10-20)。"""
            half = max(1, int(round(0.24 / loops[L0].dt_sim)))
            t0 = loops[L0].t
            p_prev = {a: loops[a].tcp()[0].copy() for a in ARMS}
            i = 0
            while loops[L0].t - t0 < 3.4:
                if grip_cmd and i < 1:                                          # 夹爪 0.16 s 就合到位,再多等半个窗口就够
                    pass
                else:
                    fin = {}
                    for a in ARMS:
                        v = loops[a].log["v"][-1]
                        p = loops[a].tcp()[0]
                        slow = np.linalg.norm(v[:3]) < 0.03 and np.linalg.norm(v[3:]) < 0.1
                        stalled = np.linalg.norm(p - p_prev[a]) < 0.003 and np.linalg.norm(v[:3]) < 0.05
                        p_prev[a] = p.copy()
                        fin[a] = bool(((slow or (fast and transit(a))) and arrived(a)) or (stalled and i > 0))
                    act = [a for a in ARMS if busy[a]] if fast else []
                    ok = any(fin[a] for a in act) if act else all(fin.values())
                    if ok:
                        for a in ARMS:
                            if fin[a]:
                                busy[a] = False
                        break
                bridge.step_windows(None, None, cycles=half); i += 1
            return loops[L0].t - t0 + loops[L0].window

        def speeds() -> str:
            return "/".join(f"{np.linalg.norm(loops[a].log['v'][-1][:3]) * 1000:.0f}mm/s" for a in ARMS)

        records, notes, last, calls, done, aborted, misses, done_fails = [], [], None, 0, False, None, 0, 0
        try:
            while not done and aborted is None:
                if calls >= self.max_calls:
                    aborted = "调用次数用完"; break
                if loops[L0].t >= max_sim - 1.0:
                    aborted = "仿真时间用完"; break
                if calls > 0:
                    refresh()
                    for oid in (getattr(self.tracker, "slipped", None) or []):     # 感知核对:登记成「夹着」的东西还留在原处 → 其实没夹住
                        notes.append(f"注意:头部相机看到 object:{oid} 还在原来的位置,它没有被夹起来(夹空了或滑掉了);重新对准再夹。")
                        remember(f"感知核对:object:{oid} 没被夹起来")
                    if getattr(self.tracker, "slipped", None):
                        self.tracker.slipped.clear()
                S = {a: snapshot(a) for a in ARMS}
                F = {a: all_frames(a, S[a]) for a in ARMS}
                msg = message(S, F, last, notes, calls)
                notes_now = list(notes)
                notes = []
                try:
                    if front is None:
                        reply = llm.ask(system, msg)
                    else:                                                       # 11-12 LIBERO 对照行(libero_fronts.py):基线自己问大模型,回一份本格式的规格
                        reply = front.ask(llm, {"name": name, "out": out, "s": S[L0], "fr": F[L0], "held": held(L0, S[L0], F[L0]), "cl": loops[L0], "t": loops[L0].t,
                                                "max_sim": max_sim, "notes": notes_now, "instruction": info["instruction"], "calls": calls, "last": last, "busy": busy[L0],
                                                "T_tab": T_tab[L0], "P0": P0[L0], "dims": {n: dims_of(n) for n in cur_names()},
                                                "state_msg": message(S, F, None, notes_now, calls).rsplit("\n", 1)[0]})
                except QuotaExhausted as e:
                    aborted = f"大模型额度用完:{e}"; break
                calls += 1
                spec, err = None, reply["error"]
                if not err:
                    t = reply["text"].strip().strip("`")
                    t = t[4:] if t.lower().startswith("json") else t
                    i = t.find("{")
                    try:                                                          # 取第一个完整的 JSON 对象(模型偶尔连着输出两个)
                        spec = json.JSONDecoder().raw_decode(t[i:])[0] if i >= 0 else None
                        err = None if isinstance(spec, dict) else "输出里没有 JSON 对象"
                    except json.JSONDecodeError as e:
                        err = f"JSON 解析失败: {e}"
                rec = {"call": calls, "t": loops[L0].t, "step": bridge.steps, "latency_s": reply["latency_s"], "prompt": msg, "reply": reply["text"], "error": err, "spec": spec}
                records.append(rec)
                why = None
                if spec is not None and len(ARMS) == 1 and spec.get(L0) is None and isinstance(spec.get("terms"), list):
                    spec[L0] = {k: spec[k] for k in ("terms", "gripper", "keep") if k in spec}   # 单臂:也收单臂系统提示里的顶层写法
                if spec is not None:
                    for a in ARMS:
                        if spec.get(a) is None:
                            spec[a] = {"terms": []}
                        if fast and isinstance(spec[a], dict) and spec[a].get("keep"):
                            if busy[a]:
                                continue
                            spec[a] = {"terms": []}                       # 这只手没有在执行的规格:keep 就是原地保持
                        why = why or (None if front is not None else check_side(a, spec[a], F[a], holding=held(a, S[a], F[a])))   # 基线的规格是程序渲染的,合不合格由编译器判
                if spec is None or why:
                    misses += 1
                    rec.update({"accepted": False, "reason": err or why})
                    last = {"memo": (spec or {}).get("memo") or (last or {}).get("memo"), "spec": spec or {}, "records": None, "feedback": None}
                    notes.append("上一份没被采用:" + str(err or why))
                    remember("一份规格没被采用:" + str(err or why)[:60])
                    print(f"   [{calls:>2}] t={loops[L0].t:5.1f}s LLM {reply['latency_s']:4.1f}s 没有采用:{(err or why)[:100]}", flush=True)
                    if misses >= 8:
                        aborted = "连续 8 次没有给出可用的规格"
                    continue                                                   # 大模型思考时仿真是停着的,被拒的这份不用再走一个窗口
                if spec.get("hold_to_end"):                               # 剩余时间做不了任何事:原地保持到这局结束,不再一份一份地问
                    rec.update({"kind": "hold_to_end"})
                    print(f"   [{calls:>2}] t={loops[L0].t:5.1f}s LLM {reply['latency_s']:4.1f}s 原地保持到结束", flush=True)
                    while aborted is None:
                        bridge.step_windows(None, None)
                        if loops[L0].t >= max_sim - 0.5:
                            aborted = "仿真时间用完"
                    continue
                if spec.get("done"):
                    done_fails += 1
                    rec.update({"kind": "done"})
                    print(f"   [{calls:>2}] t={loops[L0].t:5.1f}s LLM {reply['latency_s']:4.1f}s 写了 done,等评测判定…", flush=True)
                    bridge.step_windows(None, None)                     # 评测判定通过的话这一局会在这里被结束(BridgeStopped)
                    bridge.step_windows(None, None)
                    notes.append("你写了 done,但这一局还在继续(任务还没完成)。按任务说明逐条核对实测状态,继续做。")
                    remember("写了 done 但这一局还在继续")
                    if done_fails >= 4:
                        aborted = "四次写 done 但任务没完成"
                        continue
                specs, gcmds, h_before = {}, {}, {}
                for a in ARMS:
                    part, s, fr = spec[a], S[a], F[a]
                    h_before[a] = held(a, s, fr)
                    if fast and part.get("keep") and busy[a]:                  # 接着执行上一份
                        specs[a], gcmds[a] = None, None
                        continue
                    own = [t for t in part["terms"] if isinstance(t, dict)]
                    g = part.get("gripper")
                    gcmd = None
                    if isinstance(g, dict) and "width" in g:
                        want_open = float(g["width"]) >= 0.04
                        cur_open = s["gripper"]["target_width"] >= 0.04
                        if want_open == cur_open:
                            gcmd = None
                        elif not want_open:
                            speed = float(np.linalg.norm(s["v"][:3]))
                            cands = {k: v for k, v in fr.items() if k.startswith("object:")}
                            if cands:
                                k = min(cands, key=lambda k_: float(np.linalg.norm(cands[k_][1][:2] - s["p"][:2])))
                                rel = s["p"] - cands[k][1]
                                if speed > 0.04 or np.linalg.norm(rel[:2]) > 0.10:
                                    notes.append(f"{a} 的合爪没执行:要停稳并且 TCP 在要夹的物体上(现在速度 {speed * 1000:.0f} mm/s,离最近的 {k} 水平 {np.linalg.norm(rel[:2]) * 1000:.0f} mm,要 100 mm 以内)。先到位,下一份再合爪。")
                                else:
                                    gcmd = g
                            else:
                                gcmd = g
                        else:
                            far = None                                  # 夹着东西时,张开和大幅移动不能写在同一份:东西会从半空掉下去(10-20 stack_bowls 实测)
                            if h_before[a]:
                                for t in own:
                                    if t.get("level") == "tcp_motion" and t.get("attr") == "pos" and t.get("mode") == "target" and t.get("frame") in fr:
                                        R_f, p_f = fr[t["frame"]]
                                        tv = np.asarray(t.get("target", []), dtype=float).reshape(-1)
                                        axes = t.get("axes") or ["x", "y", "z"]
                                        if tv.size == len(axes):
                                            vec = R_f.T @ (s["p"] - p_f)
                                            for i_, ax in enumerate(axes):
                                                if ax in ("x", "y", "z"):
                                                    vec["xyz".index(ax)] = tv[i_]
                                            d_ = float(np.linalg.norm(R_f @ vec + p_f - s["p"]))
                                            if d_ > 0.03:
                                                far = d_
                            if far is not None:
                                notes.append(f"{a} 的张开没执行:正夹着 {h_before[a]},这份还要移动 {far * 100:.0f} cm,松手会从半空掉下去。先只写移动到放置点并停稳,下一份再张开。")
                            else:
                                gcmd = g
                    gcmds[a] = gcmd
                    specs[a] = {"intent": spec.get("intent") or "", "terms": own + guards(own, s, a, h_before[a] or (gcmd is not None and float(gcmd.get("width", 1)) < 0.04)),
                                **({"gripper": gcmd} if gcmd is not None else {})}
                    if front is not None:
                        specs[a] = front.finalize(specs[a])
                if fast:
                    for a in ARMS:
                        if specs[a] is not None:
                            cur[a] = {"terms": specs[a]["terms"], "intent": spec.get("intent") or ""}
                            busy[a] = any(not str(t.get("id", "")).startswith("_") for t in specs[a]["terms"]) or gcmds[a] is not None
                W = bridge.step_windows(None, specs=specs)
                if fast:
                    for a in ARMS:
                        if specs[a] is None:
                            W[a] = {**W[a], "accepted": True, "reason": None, "rejected_terms": []}
                for a in ARMS:
                    self.last_grip[a] = loops[a]._grip_val
                wrec = {a: {"accepted": W[a]["accepted"], "reason": W[a]["reason"], "rejected_terms": [x for x in (W[a]["rejected_terms"] or []) if not str(x[0]).startswith("_")]} for a in ARMS}
                rec.update({"records": wrec})
                if not all(W[a]["accepted"] for a in ARMS):
                    misses += 1
                    last = {"memo": spec.get("memo"), "spec": spec, "records": wrec, "feedback": None}
                    bad = "; ".join(f"{a}:{W[a]['reason']} {wrec[a]['rejected_terms']}" for a in ARMS if not W[a]["accepted"])
                    remember("规格被拒:" + bad[:80])
                    print(f"   [{calls:>2}] t={loops[L0].t:5.1f}s LLM {reply['latency_s']:4.1f}s 规格被拒:{bad}"[:220], flush=True)
                    if misses >= 8:
                        aborted = "连续 8 次没有给出可用的规格"
                    continue
                misses = 0
                n_win = settle(any(g is not None for g in gcmds.values()))
                S2 = {a: snapshot(a) for a in ARMS}
                F2 = {a: all_frames(a, S2[a]) for a in ARMS}
                for a in ARMS:
                    h2 = held(a, S2[a], F2[a], closing=gcmds[a] is not None)
                    if gcmds[a] is not None:
                        if S2[a]["gripper"]["target_width"] < 0.01:
                            if self.grip_feedback:
                                notes.append(f"{a} 合爪完成:" + (f"夹住了 {h2}" if h2 else "没有夹住任何东西"))
                            else:
                                notes.append(f"{a} 合爪完成(没有手指开度的实测,按位置认为夹的是 {h2};抬起之后头部相机会核对它有没有跟着手走)" if h2
                                             else f"{a} 合爪完成,但 TCP 附近 12 cm 内没有物体,应该是夹空了")
                            remember(f"{a} 合爪:" + (f"夹住了 {h2}" if h2 else "没夹住"))
                            if h2 and self.tracker is not None:
                                self.tracker.attach(h2.split(":", 1)[1], a, loops[a].world["arms"][a]["ee_pose"])
                        else:
                            if h_before[a] and self.tracker is not None:
                                self.tracker.detach(h_before[a].split(":", 1)[1])
                            notes.append(f"{a} 夹爪已张开" + (f",松开了 {h_before[a]}" if h_before[a] else ""))
                            remember(f"{a} 张开" + (f",松开了 {h_before[a]}(在 surface:table 下 {tb(a, F2[a][h_before[a]][1])})" if h_before[a] and h_before[a] in F2[a] else ""))
                    elif h_before[a] and not h2:
                        if self.tracker is not None:
                            self.tracker.detach(h_before[a].split(":", 1)[1])
                        notes.append(f"注意:{a} 刚才夹着 {h_before[a]},现在不在手里了。")
                        remember(f"{a} 夹着的 {h_before[a]} 掉了")
                    moved = float(np.linalg.norm(S2[a]["p"] - S[a]["p"]))
                    if specs[a] is not None and specs[a]["terms"] and not gcmds[a] and moved < 0.005 and any(not str(t.get("id", "")).startswith("_") for t in specs[a]["terms"]):
                        remember(f"{a} 这份规格执行后 TCP 几乎没动({moved * 1000:.0f} mm):目标可能够不到或和别的项冲突")
                fb = {a: [f for f in loops[a].term_report(loops[a].arrays(), len(loops[a].windows) - 1) if "attr" in f and not str(f.get("id", "")).startswith("_")] for a in ARMS}
                last = {"memo": spec.get("memo"), "spec": spec, "records": wrec, "feedback": fb}
                rec.update({"exec_s": round(n_win, 2), "held_after": {a: held(a, S2[a], F2[a]) for a in ARMS}})
                print(f"   [{calls:>2}] t={loops[L0].t:5.1f}s LLM {reply['latency_s']:4.1f}s 采用(" + " / ".join(f"{a} {'接着走' if specs[a] is None else str(len(spec[a].get('terms', []))) + ' 项'}" for a in ARMS)
                      + "".join(f",{a} 夹爪 {gcmds[a]}" for a in ARMS if gcmds[a] is not None) + f",执行 {n_win:.1f} s,末速度 {speeds()}):{(spec.get('intent') or '')[:50]}", flush=True)
                print("        规划耗时(累计中位/p95 ms):" + " / ".join(f"{a} {np.median(loops[a].plan_ms[3:]):.1f}/{np.percentile(loops[a].plan_ms[3:], 95):.1f}(n={len(loops[a].plan_ms) - 3})" for a in ARMS if len(loops[a].plan_ms) > 3), flush=True)
            if aborted:
                print(f"   ⇒ 中止:{aborted}(调用 {calls} 次,仿真 {loops[L0].t:.0f} s)", flush=True)
                remember("中止:" + aborted)
            while aborted is None and not done:                          # done 了但还没被判定通过(上面的 continue 跳过了):原地等到评测端结束
                bridge.step_windows(None, None)
        finally:
            ended_by_env = bridge.stopped
            print(f"   ⇒ {name}:{'评测端结束了这一局(判定通过或步数用完)' if ended_by_env else '大脑先停了'};调用 {calls} 次,仿真 {loops[L0].t:.0f} s,步数 {bridge.steps},误报 done {done_fails} 次"
                  + (f",中止:{aborted}" if aborted else ""), flush=True)
            lats = [r["latency_s"] for r in records if r.get("latency_s")]
            result = {"task": name, "robodojo_task": tname, "seed": seed, "episode": self.episode, "instruction": info["instruction"], "model": self.model,
                      "ended_by_env": ended_by_env, "aborted": aborted, "done_fails": done_fails, "llm_calls": calls, "sim_time_s": loops[L0].t,
                      "steps": bridge.steps, "step_lim": info["step_lim"], "windows": len(loops[L0].windows), "latency_s": lats,
                      "specs_rejected": sum(1 for r in records if r.get("accepted") is False), "events": mem["events"], "records": records,
                      "perception": None if self.tracker is None else self.tracker.history,
                      "front": None if front is None else front.dump(),
                      "plan_ms": {a: [float(x) for x in loops[a].plan_ms] for a in ARMS}}   # 每个 MPPI 周期的规划耗时
            dump = lambda o: o.tolist() if hasattr(o, "tolist") else str(o)
            (out / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=dump), encoding="utf-8")
            try:                                                                 # 每一步的实测 / 参考轨迹,离线查规划器的问题用
                arrs = {}
                for a in ARMS:
                    for k in ("t", "q", "dq", "p", "v", "q_ref", "dq_ref", "p_ref", "window", "qpos"):
                        if loops[a].log.get(k):
                            arrs[f"{a}_{k}"] = np.asarray(loops[a].log[k], dtype=float)
                    arrs[f"{a}_q_min"], arrs[f"{a}_q_max"] = loops[a].lim.q_min, loops[a].lim.q_max
                if bridge.history:
                    arrs["hist_step"] = np.asarray([h["step"] for h in bridge.history], dtype=float)
                    arrs["hist_grip"] = np.asarray([h["grip"] for h in bridge.history], dtype=float)                 # (N, 2) left/right 夹爪指令
                    for n in cur_names():
                        arrs[f"obj_{n}"] = np.asarray([h["objects"].get(n, [np.nan] * 3) for h in bridge.history], dtype=float)
                np.savez_compressed(out / f"{name}_log.npz", **arrs)
            except Exception as e:                                               # noqa: BLE001
                print(f"[Brainary] 轨迹没存下来:{e}", flush=True)
