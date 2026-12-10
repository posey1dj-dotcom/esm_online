#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""仿真:抓起桌上的笔,在纸上写字 / 画线。代价规格 → MPPI → 力矩执行器 → MuJoCo FR3(和 run_llm.py 同一套闭环)。

    MUJOCO_GL=egl .venv/bin/python sim_write.py "用笔在纸上写一个『永』字"                 # Gemini 理解任务 + Gemini 每一步写代价规格
    MUJOCO_GL=egl .venv/bin/python sim_write.py --text 永 --source oracle                # 不调 API:手写的规格生成器,当对照
    --height 0.06(字高,米)  --grip-force 40  --k-nib 500(笔尖刚度 N/m)  --press 2(名义笔压 N)  --tilt 30
    --nib-err 0.003(笔尖位置的感知误差,沿笔杆,米)  --video(另存一段渲染)  --out results/write/名字
    MUJOCO_GL=egl .venv/bin/python sim_write.py --render results/write/名字                # 把已有的一次运行渲染成视频

通用的部分(写什么字、画什么图都走同一条路):
    1. 一句话任务 → Gemini 整理成「内容」:文字(字库出笔画)或它自己给的折线(strokes.layout)。
    2. 内容 → 笔尖要走的三维折线(strokes.pen_path),登记成名叫 write 的路径(cl.paths)。
    3. 规格里用两个通用字段去走它:point(被控点 = 笔尖)+ profile "path"(目标沿折线走)。见 cost_layers/spec.py 取舍 9、10。

笔的模型:笔杆(圆柱)+ 细的笔头 + 软笔尖。软笔尖 = 一个小球,用三根互相垂直的弹簧(刚度 k_nib)连在笔头上:
往下压 d 毫米,笔压就是 k_nib·d;沿纸面拖的时候笔尖会被摩擦力往后带 μF/k。笔压由「笔尖名义上压进纸面多深」来定(位置控制),
不走力控 —— 1–3 N 低于真机外力估计的可信范围。
成败由 check() 按仿真里的真实量判定:墨迹(笔尖压在纸上时的位置)和目标笔画的偏差、笔压、笔在手里有没有滑。
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import numpy as np

from cost_layers import strokes as S
from cost_layers.config import make_loop
from cost_layers.llm import cost_llm_model, Gemini, QuotaExhausted, SYSTEM_PROMPT, make_llm, parse_reply, state_message
from cost_layers.robot import TABLE_Z, mj_tcp
from cost_layers.sim import quat_wxyz, rot_log

WINDOW = 0.5
GRIP_KP, GRIP_KD = 20000.0, 800.0                                   # 夹爪位置环(见 run 里的说明);阻尼取到「合爪速度约 0.1 m/s」,和真机的 Franka Hand 相当
PAPER_C, PAPER_HALF, PAPER_T = np.array([0.52, -0.06]), np.array([0.085, 0.115]), 0.002      # 纸(一小本):中心、半边长(基座 x、y)、厚度
PAPER = (np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), np.array([PAPER_C[0], PAPER_C[1], TABLE_Z + PAPER_T]))
# surface:paper:原点在纸面中心;x = 字的右方(基座 -y),y = 字的上方(基座 +x,离机械臂远的一侧),z 朝上
PEN0 = np.array([0.45, 0.14])                                       # 笔一开始平放的位置(笔的中点),笔尖朝基座 +x
PEN = {"radius": 0.008, "back": -0.067, "front": 0.043, "nose_r": 0.0025, "nose_end": 0.053, "nib_x": 0.065, "nib_r": 0.002,
       "mass": 0.018, "nib_mass": 0.002, "mu_grip": 0.8, "mu_paper": 0.4, "grasp_up": 0.004}
# mu_grip:指尖垫和笔杆之间的摩擦系数(手模型自带的是 2,偏乐观);grasp_up:抓取点比笔杆轴线高多少(指尖比 TCP 长 8 mm,不抬高会顶到桌面)


HARD = {"solref": [0.004, 1.0], "solimp": [0.95, 0.99, 0.001, 0.5, 2.0]}   # 和 load_scene 里方块用的接触参数相同(默认值太软,夹爪会陷进笔杆 5 mm)


def pen_builder(k_nib: float, yaw: float = 0.0, mu_grip: float | None = None):
    mu_g = PEN["mu_grip"] if mu_grip is None else float(mu_grip)

    def build(spec):
        G = mujoco.mjtGeom
        spec.worldbody.add_geom(name="paper", type=G.mjGEOM_BOX, size=[PAPER_HALF[0], PAPER_HALF[1], PAPER_T / 2],
                                pos=[PAPER_C[0], PAPER_C[1], TABLE_Z + PAPER_T / 2], rgba=[0.97, 0.97, 0.94, 1.0],
                                friction=[PEN["mu_paper"], 0.005, 0.0001], priority=3, **HARD)
        # MuJoCo 的摩擦是「软」的:没到最大静摩擦也会慢慢蠕动(笔在手里光靠自重就以 0.02°/s 转,笔尖一碰纸转得更快)。
        # noslip 迭代把摩擦锥以内的滑动消掉,剩下的才是真的打滑(超过 μN)。
        spec.option.noslip_iterations = 10
        pen = spec.worldbody.add_body(name="pen", pos=[PEN0[0], PEN0[1], TABLE_Z + PEN["radius"]], quat=[math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        pen.add_freejoint(name="pen_joint")
        pen.add_geom(name="pen_barrel", type=G.mjGEOM_CYLINDER, fromto=[PEN["back"], 0, 0, PEN["front"], 0, 0], size=[PEN["radius"], 0, 0],
                     mass=PEN["mass"], rgba=[0.15, 0.25, 0.6, 1.0], friction=[mu_g, 0.005, 0.002], priority=2, condim=6, **HARD)
        # condim 6 + 滚动摩擦:圆柱平放在桌上会自己慢慢滚(真的笔有笔夹、笔帽,不会)
        pen.add_geom(name="pen_nose", type=G.mjGEOM_CYLINDER, fromto=[PEN["front"], 0, 0, PEN["nose_end"], 0, 0], size=[PEN["nose_r"], 0, 0],
                     mass=0.0005, rgba=[0.2, 0.2, 0.2, 1.0], friction=[mu_g, 0.005, 0.0001], priority=2, **HARD)
        nib = pen.add_body(name="nib", pos=[PEN["nib_x"], 0, 0])
        c = 2.0 * math.sqrt(k_nib * PEN["nib_mass"])                 # 临界阻尼
        for i, ax in enumerate("xyz"):
            nib.add_joint(name=f"nib_{ax}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=np.eye(3)[i].tolist(), stiffness=k_nib, damping=c,
                          range=[-0.012, 0.012], limited=True)
        nib.add_geom(name="nib_geom", type=G.mjGEOM_SPHERE, size=[PEN["nib_r"], 0, 0], mass=PEN["nib_mass"], rgba=[0.05, 0.05, 0.05, 1.0],
                     friction=[PEN["mu_paper"], 0.005, 0.0001], priority=3, **HARD)
    return build


Rz = lambda a: np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def ik_dls(m, site, lim, p_t, R_t, q0, iters: int = 300):
    """数值逆解(阻尼最小二乘),从 q0 出发,得到【同一支】解;不收敛返回 None。"""
    from cost_layers.robot import mj_tcp
    d = mujoco.MjData(m)
    q = np.array(q0, dtype=float)
    for _ in range(iters):
        d.qpos[:7] = q
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        p, R, J = mj_tcp(m, d, site)
        e = np.concatenate([p_t - p, rot_log(R_t @ R.T)])
        if np.linalg.norm(e[:3]) < 3e-4 and np.linalg.norm(e[3:]) < 1.5e-3:
            return q
        q = np.clip(q + np.clip(J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e), -0.12, 0.12), lim.q_min + 0.05, lim.q_max - 0.05)
    return None


def yaw_interval(m, site, lim, R_nom, nib_target, nib_tool, q_seed, step_deg: float = 10.0, margin_min: float = 0.25, max_deg: float = 180.0, wrist_dev: float = 1.0):
    """书写姿态绕竖直轴能转多少(2026-10-11,拖笔用):从 R_nom 起每 step 转一点,用上一步的解做种子解 IK(保证是手臂连续转得过去的那一支位形),
    解不出、关节余量 < margin_min、或者 1–6 关节有哪个离 ψ=0 的解超过 wrist_dev(rad)就停 —— 绕竖直轴转手主要该由关节 7 完成,
    其它关节大动说明 IK 顺着连续解滑进了翻腕的那一支位形(10-11:q5 从 −6° 滑到 150°,IK 余量还有 14°,但规划器在那儿跟不住)。
    仿真里不这么限的话,70° + 100° 的转角把手腕拧到 q5 ≈ 150°(离限位 8°),姿态跟踪变差、笔压 2.5 → 4.5 N。"""
    q0 = ik_dls(m, site, lim, nib_target - R_nom @ nib_tool, R_nom, q_seed)
    if q0 is None:
        return 0.0, 0.0, None
    out = [0.0, 0.0]
    for k, sign in enumerate((-1.0, 1.0)):
        q, psi = q0, 0.0
        while abs(psi) + step_deg <= max_deg + 1e-9:
            psi_try = psi + sign * step_deg
            R = Rz(math.radians(psi_try)) @ R_nom
            q_try = ik_dls(m, site, lim, nib_target - R @ nib_tool, R, q)
            if q_try is None or float(np.minimum(q_try - lim.q_min, lim.q_max - q_try).min()) < margin_min or float(np.abs(q_try[:6] - q0[:6]).max()) > wrist_dev:
                break
            q, psi = q_try, psi_try
        out[k] = math.radians(psi)
    return out[0], out[1], q0


def axis_angle(n, a):
    n = np.asarray(n, float) / np.linalg.norm(n)
    K = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * (K @ K)


# ───────────────────────────────────────────────────────────── 任务理解(Gemini)
PLAN_PROMPT = """你把一句「让机械臂用笔在纸上写字 / 画图」的话整理成 JSON,只输出 JSON:
{"items": [ 内容, ... ], "height_m": 数或 null, "press_n": 数或 null}
- items 按书写顺序排,每个内容是下面两种之一:
  · {"text": "要写的字"}:文字(汉字、英文、数字、标点都可以,换行用 \\n)。字的笔画由字库给,你只管写哪些字。
  · {"strokes": [[[x,y],[x,y],...], ...], "width": 数}:字库里没有的图形(三角形、五角星、笑脸、箭头……)由你自己画:每一笔是一条折线,
    坐标在单位方框里(x 向右 0–1,y 向上 0–1),曲线用足够多的点近似(一个圆至少 24 个点);width 是这个图形占几个字宽(一般 1)。
- items 只放【要写 / 画的内容本身】,每个字只出现一遍。话里说的写法(「三种不同的方式」「不同的速度 / 姿态 / 力度」「每个字各用一种写法」)是怎么写,不是内容:
  不要因此把内容重复几遍,也不要自己加空格、换行、不同排版。只有话里明确要求重复(「写三遍」)才重复。
- height_m:一个字(或图形方框)的高度,米。话里说了大小就照写(「5 厘米大」= 0.05),没说写 null。
- press_n:笔压,牛。话里说了就照写,没说写 null。
例:「用笔在纸上写『你好』,字高 4 厘米」→ {"items": [{"text": "你好"}], "height_m": 0.04, "press_n": null}
例:「在纸上以三种不同的方式写山水木」→ {"items": [{"text": "山水木"}], "height_m": null, "press_n": null}
例:「画一个三角形」→ {"items": [{"strokes": [[[0.1,0.1],[0.9,0.1],[0.5,0.9],[0.1,0.1]]], "width": 1}], "height_m": null, "press_n": null}"""


def plan_content(sentence: str, llm) -> dict:
    reply = llm.ask(PLAN_PROMPT, sentence)
    if reply["error"]:
        raise RuntimeError(f"任务理解失败: {reply['error']}")
    d = json.loads(reply["text"][reply["text"].find("{"):reply["text"].rfind("}") + 1])
    items = [it for it in d.get("items", []) if isinstance(it, dict) and (it.get("text") or it.get("strokes"))]
    if not items:
        raise RuntimeError(f"任务理解没有给出内容: {reply['text'][:200]}")
    num = lambda v, lo, hi: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= float(v) <= hi else None
    return {"items": items, "height_m": num(d.get("height_m"), 0.01, 0.2), "press_n": num(d.get("press_n"), 0.3, 5.0), "latency_s": reply["latency_s"], "raw": reply["text"]}


# ───────────────────────────────────────────────────────────── 给 LLM 的补充说明(只在这个脚本里接在 SYSTEM_PROMPT 后面)
WRITE_ADDENDUM = """
## 补充:用夹着的工具沿一条线走(写字、画线)
pos / pos_ball 项多了两个可选字段:
- point:[x,y,z](工具坐标,米)。写了它,这一项管的就不是 TCP,而是固连在工具上的这个点。夹着笔的时候,输入里「夹着的工具」一行会给出笔尖的 point。
- 沿折线走:pos 项、mode "target"、axes ["x","y","z"],加上 "profile": "path",再用下面两种方式之一给出折线(不用写 target):
    · "path": "名字" —— 用输入里「可用路径」列出的现成路径(frame 必须写它所在的坐标系);
    · "waypoints": [[x,y,z], ...] 再加 "speed": 速度上限(m/s)—— 你自己给的折线(frame 下的坐标)。
  规划器会从被控点现在的位置出发,先走到折线的第一个点,再沿折线走到最后一个点停住;拐角自动减速。
  一条路径要走很多个窗口:采用之后系统会一直沿用这份规格直到走完,走完了才会再来问你,所以这一份里要把该保持的量(姿态)都写上。
  重新发同一条路径会让它从头再走一遍;输入里写着【已经走完】就不要再发。

用笔写字分下面几步,【一份规格只做一步】,上一步到位并停稳(看输入里的实测数值)之后才写下一步;位置一律用输入里「写字任务的补充信息」给的基座系坐标(frame "base"),不要用 object:pen 写位置目标(夹住之后它跟着手一起动):
姿态一律这样写:ori 项、axes ["rx","ry","rz"]、mode "target"、target [0, 0, 0],frame 写 "pose:grasp"(抓笔姿态:工具朝下、工具 x 轴沿笔杆)或 "pose:write"(书写姿态:抓笔姿态再绕两指连线倾斜,笔尖朝下)。这两个坐标系只用来写姿态。
1. 张爪(gripper width 0.08),TCP 到「抓取点上方」,姿态 = 抓笔姿态(frame "pose:grasp")。
2. 竖直下到「抓取点」,姿态不变。这一步不写 gripper。
3. TCP 离抓取点不到 3 mm 并停稳之后:位置保持在抓取点,这一份单独写 gripper {"width": 0, "force": 夹持力}。输入里夹爪那一行写着「夹住了东西」才算成功。
4. 竖直抬到「抓取点上方」。
5. 倾斜:位置保持在「抓取点上方」,ori 项的 frame 换成 "pose:write"(profile "ramp_from_current"、t_ramp 0.4、sigma 0.03)。和书写姿态相差 < 2° 并停稳再做下一步。
6. 写:一份规格 = 路径项(point = 笔尖,frame "surface:paper","profile": "path","path": "write",sigma 0.0005,weight 5)+ 保持书写姿态的 ori 项(frame "pose:write",sigma 0.02,weight 5)。只写这两项:不要加 force 项、force_norm 项和 speed 上界 —— 笔压已经含在路径的高度里,速度由路径自己管。
7. 路径【已经走完】之后:TCP 竖直抬高 8 cm(当前 TCP 位置的 z 加 0.08,frame "base"),姿态保持书写姿态;到位停稳后 done。全程不要松开夹爪。
"""


TOOL_DOC = WRITE_ADDENDUM.split("\n用笔写字分下面几步")[0] + "\n"       # 不给菜谱(--recipe none)时只给这一段:point 和「沿折线走」这两个字段怎么写,不讲做法

# 给工具、不给菜谱(--recipe tools):说明有哪些现成的东西和通用的物理常识,不说先做什么后做什么
TOOLS_DOC = """
## 现成可用的东西(用不用、什么时候用,由你决定)
- 两个只能用来写姿态的坐标系(ori 项、axes ["rx","ry","rz"]、mode "target"、target [0,0,0];离目标姿态远时加 "profile": "ramp_from_current"):
  · "pose:grasp":工具竖直朝下、两指正好从两侧夹住平放的笔杆时的姿态。
  · "pose:write":夹着笔书写用的姿态 —— 在抓笔姿态的基础上让笔尖那一头朝下倾斜;这时笔尖是工具上最低的点,笔杆和手指都碰不到纸。
- 输入里的「几何提示」:程序按【现在的姿态】算出来的事实(笔尖是不是工具上最低的点)。
- 输入里「现场的补充信息」会报现在的姿态离这两个姿态各差多少度。

## 通用的物理常识
- 夹着东西要转动工具或者水平移动之前,先把它竖直抬离桌面 / 纸面至少 5 cm。贴着表面转,东西的一头会顶在表面上,在手里被别歪,之后它的位置就和你以为的不一样了。
- 合爪之后先确认输入里夹爪那一行写着「夹住了东西」,再做别的。
"""

PATH_NOTE = """
## 沿折线走(profile "path")的脾气
- 路径是按时间表走的:目标点按配好的速度沿折线前进,【不等】被控点。所以发路径之前,被控点应该已经在路径第一个点附近(几厘米以内、高度也差不多);
  离得远就先用普通的 pos 目标把被控点移过去、停稳,再发路径。
- 路径项自己带着速度,不要再加比它更慢的限速(speed 上界),也不要加当前值不在界内的 hard 项;否则被控点跟不上,路径的前一部分就等于没走。
- 每次路径走完,输入里会有一行「路径跟随情况」:路径上有没有哪一段被控点没有走到。没走到的部分没有做成,需要的话重新走一遍(重新发同一条路径会从头再走);都走到了就不要重走。
"""

TRAIL_HEAD = """
## 这次写字要兼顾力度:笔压均匀、笔不在手里转(2026-10-11 加的写法,写字那一步(第 6 步)用上)
纸对笔尖的力 = 法向压力 + 摩擦力(摩擦反着笔尖的运动方向)。这个合力对抓点有力矩,力矩大了笔就在两指之间转、笔画断掉。
- 落笔时的笔压不用你管:底层按已知刚度 × 压入深度给定(写的时候竖直方向已经放软),不要加 force 项。
"""
TRAIL_ORI_DOC = """- 姿态沿路径转:让笔杆的倾斜方位跟着笔画方向转(笔尖在前、被「拖」着走),合力就穿过抓点、力矩接近零。写字那一份规格里的 ori 项不要再写固定的 pose:write,改成沿路径 write 变:
    {"id": "ori", "level": "tcp_motion", "attr": "ori", "frame": "surface:paper", "axes": ["rx","ry","rz"], "mode": "target", "profile": "path", "path": "write", "sigma": 0.02, "weight": 5}
  (frame 必须和路径一样写 surface:paper;不写 target。路径 write 里已经带着每个路点笔杆该转到的方位,规划器按时间表取。)
"""
LEVER_DOC = """- 抓点力臂上界(可选,写在写字那一份里,和路径项、姿态项一起):
    {"id": "lever", "level": "tcp_force", "attr": "grasp_lever", "frame": "surface:paper", "mode": "upper", "ub": %(lever)g, "point": 笔尖的 point, "mu": %(mu)g, "sigma": 0.005, "weight": 2}
  grasp_lever 是「抓点到合力作用线的距离」(米):合力穿过抓点时为 0。它是纯几何量(不是力控),写了不算力项,也不会让整份被拒。
"""


def trail_doc(trail: bool, lever_ub: float, mu: float) -> str:
    """给大模型的「兼顾力度」说明:开了拖笔才讲姿态沿路径转(路径不带姿态时写了会被拒);给了 lever_ub 才讲 grasp_lever。"""
    return TRAIL_HEAD + (TRAIL_ORI_DOC if trail else "") + (LEVER_DOC % {"lever": lever_ub, "mu": mu} if lever_ub > 0 else "")


TRAIL_ADDENDUM = TRAIL_HEAD + TRAIL_ORI_DOC + LEVER_DOC.replace("%(lever)g", "0.02").replace("%(mu)g", "0.4")   # 兼容:旧名字

TOUCH_ADDENDUM = """
## 这次要先碰纸(按压力找纸面),再写
笔尖的位置是相机估的,会差几毫米,纸面的高度也不一定准,所以写之前先让笔尖碰一下纸,由系统按接触力量出纸面在哪、笔尖有多软。
在上面第 5 步(倾斜到书写姿态)和第 6 步(写)之间,多做两步:
5a. 笔尖到「碰纸点」上方 12 mm:pos 项加 "point"(笔尖),frame "surface:paper",target = [碰纸点 x, 碰纸点 y, 0.012],姿态保持书写姿态(ori 项 frame "pose:write")。到位并停稳。
5b. 碰纸:让笔尖沿一条竖直的短路径慢慢往下 —— pos 项、"point"(笔尖)、frame "surface:paper"、axes ["x","y","z"]、mode "target"、"profile": "path"、
    "waypoints": [[碰纸点 x, 碰纸点 y, 0.012], [碰纸点 x, 碰纸点 y, -0.010]]、"speed": 0.003、sigma 0.002、weight 5(不写 target,也【不要】加 speed 上界:限速太低时规划器会不动);
    姿态项同 5a;再加一项保护:
    · {"id": "touch", "level": "tcp_force", "attr": "force_norm", "frame": "surface:paper", "mode": "upper", "ub": 输入里给的「碰纸阈值」, "sigma": 1.0, "penalty": "hard"}
    接触力一超过阈值,系统会让机械臂原地停住,并量出纸面高度和笔尖刚度;输入里「碰纸标定」一行变成【已完成】,路径 write 这时才可用。
    没碰到之前「碰纸标定」是【还没做】:继续发 5b,不要去写。碰到之后不要再往下,直接做第 6 步(路径会先把笔尖抬起来再走到第一笔)。
碰纸时触发的那一次接触保护是预期的,不算出错。
"""


# ───────────────────────────────────────────────────────────── 手写的规格生成器(对照)
def make_oracle(cfg):
    def oracle(s, memo):
        ph = memo.setdefault("phase", 0)
        Rg, Rw = s["R_grasp"], s["R_write"]
        ori = lambda R, **kw: {"id": "ori", "level": "tcp_motion", "attr": "ori", "frame": "base", "axes": ["rx", "ry", "rz"], "mode": "target",
                               "target": quat_wxyz(R).tolist(), "sigma": 0.03, "weight": 5, **kw}
        reach = lambda p, v, R, **kw: {"terms": [
            {"id": "reach", "level": "tcp_motion", "attr": "pos", "frame": "base", "axes": ["x", "y", "z"], "mode": "target", "target": [float(x) for x in p],
             "sigma": 0.004, "weight": 3, "profile": "ramp_from_current", "t_ramp": 0.4},
            {"id": "speed_limit", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": v, "sigma": 0.01, "penalty": "hard"}, ori(R)],
            "done": False, **kw}
        near = lambda p, tol=0.004: np.linalg.norm(s["p"] - p) < tol and np.linalg.norm(s["v"][:3]) < 0.01
        if ph == 0:
            memo.setdefault("pen0", s["frames"]["object:pen"][1].copy())
            if near(memo["pen0"] + [0, 0, 0.10], 0.006) and np.linalg.norm(rot_log(Rg.T @ s["R"])) < 0.05:
                memo["phase"] = ph = 1
            else:
                return {**reach(memo["pen0"] + [0, 0, 0.10], 0.25, Rg, gripper={"width": 0.08}), "intent": "张爪,到笔上方"}
        if ph == 1:
            if near(memo["pen0"], 0.003):
                memo["phase"] = ph = 2
            else:
                return {**reach(memo["pen0"], 0.10, Rg), "intent": "下到抓取高度"}
        if ph == 2:
            if s["gripper"]["force"] > 0.6 * cfg["grip_force"] and s["gripper"]["target_width"] < 0.01:
                memo["phase"] = ph = 3
            else:
                return {**reach(memo["pen0"], 0.05, Rg, gripper={"width": 0.0, "force": cfg["grip_force"]}), "intent": "合爪"}
        if ph == 3:
            if near(memo["pen0"] + [0, 0, 0.10], 0.006):
                memo["phase"], memo["tilt_p"] = 4, s["p"].copy()
                ph = 4
            else:
                return {**reach(memo["pen0"] + [0, 0, 0.10], 0.15, Rg), "intent": "抬起"}
        if ph == 4:
            if np.rad2deg(np.linalg.norm(rot_log(Rw.T @ s["R"]))) < 2.0 and np.linalg.norm(s["v"][3:]) < 0.03:
                memo["phase"] = ph = 5
            else:
                t = reach(memo["tilt_p"], 0.10, Rw)
                t["terms"][2].update({"profile": "ramp_from_current", "t_ramp": 0.4})
                return {**t, "intent": "倾斜到书写姿态"}
        if ph == 5 and cfg.get("touch") and s["touch"] is None:           # 碰纸:先到碰纸点上方 12 mm,再带着 force_norm 保护慢慢往下
            tp = s["touch_point"]
            nib_t = lambda z: {"id": "reach", "level": "tcp_motion", "attr": "pos", "frame": "surface:paper", "axes": ["x", "y", "z"], "mode": "target",
                               "target": [float(tp[0]), float(tp[1]), z], "point": [float(x) for x in s["nib_point"]], "sigma": 0.004, "weight": 3,
                               "profile": "ramp_from_current", "t_ramp": 0.4}
            spd = lambda v: {"id": "speed_limit", "level": "tcp_motion", "attr": "speed", "frame": "base", "mode": "upper", "ub": v, "sigma": 0.01, "penalty": "hard"}
            nib_now = s["frames"]["surface:paper"][0].T @ (s["p"] + s["R"] @ s["nib_point"] - s["frames"]["surface:paper"][1])
            if not memo.get("above_touch"):
                if np.linalg.norm(nib_now - [tp[0], tp[1], 0.012]) < 0.003 and np.linalg.norm(s["v"][:3]) < 0.01:
                    memo["above_touch"] = True
                else:
                    return {"intent": "笔尖到碰纸点上方", "done": False, "terms": [nib_t(0.012), spd(0.10), ori(Rw)]}
            probe = {"id": "probe", "level": "tcp_motion", "attr": "pos", "frame": "surface:paper", "axes": ["x", "y", "z"], "mode": "target", "profile": "path",
                     "waypoints": [[float(tp[0]), float(tp[1]), 0.012], [float(tp[0]), float(tp[1]), -0.010]], "speed": 0.003,
                     "point": [float(x) for x in s["nib_point"]], "sigma": 0.002, "weight": 5}
            return {"intent": "慢速下探碰纸", "done": False, "terms": [probe, ori(Rw),
                    {"id": "touch", "level": "tcp_force", "attr": "force_norm", "frame": "surface:paper", "mode": "upper", "ub": float(s["touch_ub"]), "sigma": 1.0, "penalty": "hard"}]}
        if ph == 5:
            if s.get("path_done"):
                memo["phase"], memo["end_p"] = 6, s["p"].copy()
                ph = 6
            else:
                terms_ = [{"id": "write", "level": "tcp_motion", "attr": "pos", "frame": "surface:paper", "axes": ["x", "y", "z"], "mode": "target", "profile": "path",
                           "path": "write", "point": [float(x) for x in s["nib_point"]], "sigma": cfg["path_sigma"], "weight": cfg["path_weight"]}]
                if cfg.get("trail"):                                 # 第 2 层:姿态沿路径转(笔杆的倾斜方位跟着笔画方向)
                    terms_.append({"id": "ori", "level": "tcp_motion", "attr": "ori", "frame": "surface:paper", "axes": ["rx", "ry", "rz"], "mode": "target", "profile": "path",
                                   "path": "write", "sigma": 0.02, "weight": 5})
                    if s.get("q_posture") is not None:               # 轻轻把冗余关节(3、5)拉向 IK 给的「正常」位形,免得转手时手腕翻过去
                        terms_.append({"id": "posture", "level": "joint", "attr": "q", "joints": [3, 5], "mode": "target", "target": [float(s["q_posture"][2]), float(s["q_posture"][4])],
                                       "sigma": 0.3, "weight": 0.5})
                else:
                    terms_.append(ori(Rw, sigma=0.02))
                if cfg.get("lever_ub"):                              # 第 2 层的代价写法:抓点力臂系数上界(规划器自己把合力方向往笔杆上靠)
                    terms_.append({"id": "lever", "level": "tcp_force", "attr": "grasp_lever", "frame": "surface:paper", "mode": "upper", "ub": float(cfg["lever_ub"]),
                                   "point": [float(x) for x in s["nib_point"]], "mu": PEN["mu_paper"], "sigma": 0.005, "weight": 2})
                return {"intent": "沿路径写", "done": False, "terms": terms_}
        top = memo["end_p"] + [0, 0, 0.08]
        return {**reach(top, 0.15, Rw), "intent": "抬起离开", "done": bool(near(top, 0.006))}
    return oracle


# ───────────────────────────────────────────────────────────── 闭环
def run(cfg: dict, content: dict, source: str, llm, out: Path, task_text: str) -> dict:
    height = content.get("height_m") or cfg["height"]
    press = content.get("press_n") or cfg["press"]
    # 第 1 层(软轴):笔压 = 串联刚度 × 指令压入深度。软轴(执行器沿笔杆放软到 soft_k)和软笔尖串联;软轴关着时就是原来的 press / k_nib
    #   软轴沿笔杆(soft_axis = pen)时竖直方向看到的刚度不是 soft_k:笔尖只被纸面约束竖直位置、水平可滑,N = d / [(1 − u_z²)/k_hard + u_z²/k_soft](u_z = 笔杆方向的竖直分量,
    #   k_hard = 执行器运动轴刚度 1500)。笔越平 u_z 越小,软轴越帮不上忙(10-11 仿真:笔离竖直 60° 时 2 N 的名义笔压实际 4 N 以上);软轴竖直(z)时没有这个耦合,N = k_soft·d
    u_z2 = math.cos(math.radians(cfg["tilt"])) ** 2 if cfg.get("soft_axis", "z") == "pen" else 1.0      # sim 的 tilt 是笔杆离纸面的角度 → 离竖直 90° − tilt
    k_soft_eff = None if not cfg.get("soft_k") else 1.0 / ((1.0 - u_z2) / 1500.0 + u_z2 / cfg["soft_k"])
    k_ser = cfg["k_nib"] if k_soft_eff is None else 1.0 / (1.0 / cfg["k_nib"] + 1.0 / k_soft_eff)
    depth = press / k_ser
    strokes2d, height, owners = S.layout(content["items"], height, width_max=2 * PAPER_HALF[1] - 0.03, height_max=2 * PAPER_HALF[0] - 0.03)
    # 第 2 层:书写姿态的基准方位 —— 让笔杆的倾斜方位先对着笔画的主方向(按长度加权的平均方向),各笔再在 ±yaw_max 内微调;
    #   不这么做的话汉字里向下的笔画要转 180°,关节 7 转不到,只能停在上限上(10-11 仿真:±100° 顶死)
    base_yaw = 0.0
    if cfg.get("trail"):
        segs = np.concatenate([np.diff(np.asarray(s_, float), axis=0) for s_ in strokes2d])
        base_yaw = float(math.atan2(np.sum(segs[:, 1]), np.sum(segs[:, 0]))) if np.linalg.norm(segs.sum(0)) > 1e-6 else 0.0
    yaw_max, rot_rate = math.radians(cfg.get("yaw_max", 100.0)), math.radians(cfg.get("rot_rate", 120.0))
    pre_dwell = (yaw_max / rot_rate + 0.3) if cfg.get("trail") else 0.0     # 第 2 层(拖笔):每一笔落笔前先在起点上方把笔杆转到位
    probe = bool(cfg.get("probe"))
    pb_ = dict(depth=float(cfg.get("probe_below", 0.003)), land_z=float(cfg.get("probe_slow_mm", 3.5)) / 1000.0, v_land=float(cfg.get("probe_v_land", 3.0)) / 1000.0,
               zon=(None if cfg.get("probe_zon_mm") is None else float(cfg["probe_zon_mm"]) / 1000.0),
               dwell=float(cfg.get("probe_settle", 1.0)), end_dwell=float(cfg.get("probe_end_dwell", 0.5)))   # 落笔后原地停 settle 秒(定压期间不横移,起笔不丢);笔尾停 end_dwell 秒再抬(参考落后时间表时尾巴不丢)   # 盯力起始高度(纸面上方);None = 慢落段顶 + 0.5 mm。仿真可取 hover − 1.5 mm:笔在指间转了、笔尖估计偏 1 cm 也探得到
    if probe:                                                                 # 每笔探到力再走(2026-10-12 晚):落笔深度不再由笔压 / 刚度算,参考压到纸面以下 probe_below,靠接触力定高
        depth = pb_["depth"]
        cfg["hover"] = max(float(cfg["hover"]), 0.015)                         # 悬空至少 15 mm(抬笔判定在接触点上方 8 mm)
    wp, spd, spans = (S.pen_path(strokes2d, depth=depth - cfg["z_err"], hover=cfg["hover"], v_draw=cfg["v_draw"], tip_radius=PEN["nib_r"], pre_dwell=pre_dwell,
                                 land_z=pb_["land_z"], v_land=pb_["v_land"], dwell=pb_["dwell"], end_dwell=pb_["end_dwell"]) if probe else
                      S.pen_path(strokes2d, depth=depth - cfg["z_err"], hover=cfg["hover"], v_draw=cfg["v_draw"], tip_radius=PEN["nib_r"], pre_dwell=pre_dwell))
    cl = make_loop("tuned", frames={"surface:paper": PAPER}, strict_terms=True, scene={"cubes": {}, "customize": pen_builder(cfg["k_nib"], cfg["yaw"], cfg.get("mu_grip"))},
                   seed=cfg["seed"], **({"executor_kwargs": {**({"k_trans": float(cfg["k_trans"])} if cfg.get("k_trans") else {}), **({"d_scale": float(cfg["d_scale"])} if cfg.get("d_scale") else {})}}
                                        if (cfg.get("k_trans") or cfg.get("d_scale")) else {}))
    cl.exe.friction_ff, cl.exe.friction_eps = float(cfg.get("friction_ff", 0.0)), float(cfg.get("friction_eps", 0.02))   # 关节摩擦前馈(见 sim.Executor;sim_write3 默认 0.9)
    if cfg.get("joint_friction_scale") is not None:                        # 模型关节干摩擦的倍率(2026-10-12 晚:探到力行笔中 2–3 Hz 的力脉冲是 1.1 Nm 粘滑摩擦下执行器跟不上 0.2 mm 级指令;真机内部有摩擦补偿)
        cl.m.dof_frictionloss[:7] *= float(cfg["joint_friction_scale"])
    m, d = cl.m, cl.d
    # 夹爪位置环:模型里是 5000 N/m、60 Ns/m。夹 16 mm 粗的笔时两指各只差 8 mm,力最多到 20 N,所以增益提到 2 万,夹持力才由 force 说了算;
    # 原来的阻尼下手指以约 0.7 m/s 合上,20 g 的笔会被第一根碰到它的手指打飞,所以阻尼也加大。
    m.actuator_gainprm[cl._grip_id, 0], m.actuator_biasprm[cl._grip_id, 1:3] = GRIP_KP, [-GRIP_KP, -GRIP_KD]
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    pen_b, nib_b = bid("pen"), bid("nib")
    cl.watch_contacts([("nib_geom", "paper"), ("pen_nose", "paper"), ("pen_barrel", "paper"), ("nib_geom", "table"), ("pen_nose", "table")])
    p0, R0 = (a.copy() for a in cl.tcp())
    cl.extra_frames.update({"start": (np.eye(3), p0), "start_tool": (R0, p0)})

    def pen_frame():
        """感知给的笔:原点 = 抓取点(笔的中点,比轴线高 grasp_up),x 轴 = 笔杆方向(指向笔尖),z 轴朝上。"""
        Rp = d.xmat[pen_b].reshape(3, 3)
        a = Rp[:, 0] * [1, 1, 0]; a /= np.linalg.norm(a)
        return np.stack([a, np.cross([0, 0, 1.0], a), [0, 0, 1.0]], 1), d.xpos[pen_b] + [0, 0, PEN["grasp_up"]]

    Rp0, grasp_p = pen_frame()                                                  # 任务开始时感知到的笔:抓取点和笔杆方向
    grasp_p = grasp_p.copy()
    a0 = Rp0[:, 0]
    grasp_poses = lambda flip: (lambda Rg: (Rg, axis_angle(Rg[:, 1], -flip * math.radians(cfg["tilt"])) @ Rg))(
        np.stack([flip * a0, np.cross([0, 0, -1.0], flip * a0), [0, 0, -1.0]], 1))             # 工具 z 朝下,工具 x 沿 / 逆着笔杆,两指沿 y 夹;书写姿态 = 绕两指连线转,笔尖那头朝下
    flip = 1.0
    R_grasp, R_write = grasp_poses(flip)
    u_tool = np.array([PEN["nib_x"], 0.0, -PEN["grasp_up"]]); u_tool /= np.linalg.norm(u_tool)     # 抓点 → 笔尖(工具坐标;flip=1 时工具 x 指向笔尖,抓点比轴线高 grasp_up)
    yaw_lo, yaw_hi, q_write_ik = -math.pi, math.pi, None
    if cfg.get("trail"):                                                                            # 基准方位:笔尖的水平方向对着笔画主方向(绕竖直轴转整只手)
        # 两个抓取朝向(从笔的哪一侧去夹)各算一遍:手臂从现在的位形连续转过去、关节余量够的转角区间(nib 放在纸面中心上方 1 cm 处解 IK),
        # 取「对齐笔画主方向损失最小」的那个;基准方位和各笔的方位都卡在区间里(和真机脚本按 IK 余量选抓取朝向是同一个思路)
        nib_tgt = np.array([PAPER_C[0], PAPER_C[1], PAPER[1][2] + 0.01])
        bmax = math.radians(cfg.get("base_yaw_max", 70.0))
        best = None
        for fl in (1.0, -1.0):
            Rg_, Rw_ = grasp_poses(fl)
            nib_tool_ik = np.array([fl * PEN["nib_x"], 0.0, -PEN["grasp_up"]])
            lo_, hi_, q0_ = yaw_interval(m, cl.kin.site, cl.lim, Rw_, nib_tgt, nib_tool_ik, cl.d.qpos[:7].copy(), margin_min=cfg.get("yaw_margin", 0.25))
            if q0_ is None:
                continue
            h_ = (PAPER[0].T @ (Rw_ @ (nib_tool_ik / np.linalg.norm(nib_tool_ik)))) * [1, 1, 0]
            want = (base_yaw - math.atan2(h_[1], h_[0]) + math.pi) % (2 * math.pi) - math.pi
            got = float(np.clip(want, max(-bmax, lo_), min(bmax, hi_)))
            loss = abs(want - got)
            print(f"   [拖笔] 抓取朝向 {'顺' if fl > 0 else '逆'}着笔尖:可转区间 {math.degrees(lo_):+.0f}° … {math.degrees(hi_):+.0f}°,对齐笔画主方向要转 {math.degrees(want):+.0f}°,能转 {math.degrees(got):+.0f}°", flush=True)
            if best is None or loss < best[0] - 1e-6 or (abs(loss - best[0]) < 1e-6 and fl > 0):
                best = (loss, fl, Rg_, Rw_, lo_, hi_, q0_, got, nib_tool_ik)
        if best is None:
            raise RuntimeError("两个抓取朝向的书写姿态都解不出 IK")
        loss_, flip, R_grasp, R_write, yaw_lo, yaw_hi, q_write_ik, dpsi, nib_tool_ik = best
        if math.degrees(loss_) > cfg.get("trail_auto_deg", 45.0):
            # 笔画主方向对不上(手臂转不过去):拖笔只能部分对齐,收益抵不过转手的代价(10-12 仿真),这一次不用拖笔。要用的话把笔摆成笔尖大致朝笔画主方向
            print(f"   [拖笔] 对齐笔画主方向还差 {math.degrees(loss_):.0f}°(> {cfg.get('trail_auto_deg', 45.0):g}°),这一次不用拖笔;"
                  f"要用它请把笔摆成笔尖朝纸面坐标 ({math.cos(base_yaw):+.2f}, {math.sin(base_yaw):+.2f}) 方向(字的右方 = x,上方 = y)", flush=True)
            cfg = {**cfg, "trail": False}
            flip, (R_grasp, R_write), yaw_lo, yaw_hi, q_write_ik, dpsi = 1.0, grasp_poses(1.0), -math.pi, math.pi, None, 0.0
        u_tool = nib_tool_ik / np.linalg.norm(nib_tool_ik)
        R_write = PAPER[0] @ axis_angle([0.0, 0.0, 1.0], dpsi) @ PAPER[0].T @ R_write
        hold_base_yaw_deg = math.degrees(dpsi)
        if cfg.get("trail"):
            print(f"   [拖笔] 选抓取朝向 {'顺' if flip > 0 else '逆'}着笔尖,书写姿态基准方位转 {math.degrees(dpsi):+.0f}°,区间 {math.degrees(yaw_lo):+.0f}° … {math.degrees(yaw_hi):+.0f}°", flush=True)
        if q_write_ik is not None:
            q_b = ik_dls(m, cl.kin.site, cl.lim, nib_tgt - R_write @ nib_tool_ik, R_write, q_write_ik)
            q_write_ik = q_write_ik if q_b is None else q_b
    else:
        hold_base_yaw_deg = 0.0
    poses = {"pose:grasp": (R_grasp, grasp_p), "pose:write": (R_write, grasp_p + [0, 0, 0.10])}   # 两个只用来写姿态的坐标系(四元数让 LLM 照抄容易抄错)
    h0 = (PAPER[0].T @ (R_write @ u_tool)) * [1, 1, 0]
    h0 = h0 / max(np.linalg.norm(h0), 1e-9)                                                        # 书写姿态下笔尖相对抓点的水平方向(纸面坐标)

    def register_write(wp_, spd_) -> None:
        """登记路径 write;开了拖笔就一并给出每个路点笔杆该绕纸面法向转多少(strokes.trail_yaw),ori 项写 "path": "write" 就沿它转。"""
        cl.paths["write"] = {"waypoints": wp_, "speed": spd_, "frame": "surface:paper", "accel": cfg["accel"]}
        if cfg.get("trail"):
            b = math.radians(hold["base_yaw_deg"])
            psi = S.trail_yaw(wp_, h0, yaw_max=min(yaw_max, yaw_hi - b), yaw_min=max(-yaw_max, yaw_lo - b), z_on=float(wp_[:, 2].min()) + 0.0005)
            cl.paths["write"].update({"rot": psi[:, None], "R0": R_write.copy(), "rot_rate": rot_rate})
            hold["trail_yaw_deg"] = [float(np.degrees(psi.min())), float(np.degrees(psi.max()))]

    hold = {"nib_point": None, "path_done": False, "path_T": 0.0, "touch": None, "touch_ub": None, "touch_from": None, "pen_tool": None, "trips_seen": 0, "path_report": None,
            "soft_on": False, "trail_yaw_deg": None, "base_yaw_deg": hold_base_yaw_deg}
    if not cfg.get("touch"):
        register_write(wp, spd)
    recipe = cfg.get("recipe", "full")
    if recipe in ("full", "tools"):
        cl.extra_frames.update(poses)

    def soft_mode(on: bool) -> None:
        """第 1 层:沿路径写的时候执行器沿笔杆(或竖直)放软到 soft_k;规划器在这根轴上不补跟踪误差(参考故意压在纸面以下 depth)。"""
        if not cfg.get("soft_k") or hold["soft_on"] == on:
            return
        hold["soft_on"] = on
        if on:
            n_tool = (hold["nib_point"] / np.linalg.norm(hold["nib_point"])) if (cfg.get("soft_axis", "z") == "pen" and hold["nib_point"] is not None) else None
            cl.exe.soft = {"n_tool": n_tool, "k": float(cfg["soft_k"])} if n_tool is not None else {"n": np.array([0.0, 0.0, 1.0]), "k": float(cfg["soft_k"])}
            cl.soft_axis_tool, cl.soft_axis = (n_tool, None) if n_tool is not None else (None, np.array([0.0, 0.0, 1.0]))
            if n_tool is None and hold["nib_point"] is not None and not probe:   # 探到力模式:高度由接触力定,软轴方向的跟踪偏差整个不补(不用预期偏移)
                # 预期偏移(见 sim.ClosedLoop.soft_expect):参考笔尖压到接触高度以下多少,实际就高出多少 × 软轴在串联里占的份额
                z_c = PAPER[1][2] + hold.get("z_contact_nib", PEN["nib_r"])
                share = cfg["k_nib"] / (cfg["k_nib"] + cfg["soft_k"])
                nib_ = hold["nib_point"].copy()
                cl.soft_expect = lambda p_, R_: np.array([0.0, 0.0, share * max(0.0, z_c - float((p_ + R_ @ nib_)[2]))])
        else:
            cl.exe.soft, cl.soft_axis_tool, cl.soft_axis, cl.soft_expect = None, None, None, None
    touch_point = np.array(strokes2d[0][0], dtype=float)                        # 碰纸点:第一笔的起点(那里本来就要落笔,多一个点不碍事)
    path_ref = {"wp": wp, "spd": spd, "spans": spans}

    def path_report(t_install: float, frames_now: dict) -> dict | None:
        """刚走完的那条路径:被控点和路径目标(按时间表)差多少。只用关节角算出来的位姿和路径本身,真机上也算得出。"""
        term = next((t_ for t_ in cl.cost_new.terms if "path_t" in t_.extra), None)
        if term is None or np.asarray(term.extra["path_x"]).shape[1] != 3 or term.frame not in frames_now:
            return None
        pt, px = np.asarray(term.extra["path_t"], float), np.asarray(term.extra["path_x"], float)
        Rf, pf = (np.asarray(a, float) for a in frames_now[term.frame])
        point = np.asarray(term.extra.get("point", np.zeros(3)), float)
        L = cl.arrays()
        sel = (L["t"] >= t_install) & (L["t"] <= t_install + pt[-1])
        if sel.sum() < 10:
            return None
        tau = L["t"][sel] - t_install
        actual = ((L["p"][sel] + np.einsum("nij,j->ni", L["R"][sel], point) - pf) @ Rf)[::10]
        # 路径上每一处(每 1 mm 取一个点,不含「从当前位置走到第一个点」那一段)被控点有没有到过 4 mm 以内 —— 看的是「走没走到」,不是「同一时刻差多少」:
        # 2026-10-05 第一版按同一时刻的差距算,抬笔之间快速移动时正常的 5–7 mm 滞后被当成「没跟上」,大模型因此把同一条路径重画了 5 遍。
        dense = np.concatenate([px[i] + (px[i + 1] - px[i]) * np.linspace(0, 1, max(2, int(np.linalg.norm(px[i + 1] - px[i]) / 0.001) + 1))[:, None]
                                for i in range(1, len(px) - 1)]) if len(px) > 2 else px[1:]
        dmin = np.concatenate([np.linalg.norm(dense[i:i + 500, None] - actual[None], axis=-1).min(1) for i in range(0, len(dense), 500)])
        missed = dmin > 0.004
        where = np.nonzero(missed)[0]
        return {"missed_frac": float(missed.mean()), "worst_mm": float(dmin.max() * 1000), "T": float(pt[-1]),
                "missed_from": float(where[0] / len(dense)) if len(where) else None, "missed_to": float(where[-1] / len(dense)) if len(where) else None,
                "approach_mm": float(np.linalg.norm(px[1] - px[0]) * 1000)}

    def finish_touch() -> None:
        """碰到纸了(接触保护触发):按这一段下探的记录量出「被控点(以为的笔尖)碰纸时的高度」和接触刚度,路径按它重排。
        高度是在 surface:paper 下、按以为的笔尖位置算的,所以笔尖位置估偏、纸面高度不准都被这一下量进去了。"""
        trip = cl.guard_trips[-1]
        L = cl.arrays()
        sel = L["t"] >= hold["touch_from"]
        t, F = L["t"][sel], L["F"][sel]
        nz = ((L["p"][sel] + np.einsum("nij,j->ni", L["R"][sel], hold["nib_point"]) - PAPER[1]) @ PAPER[0])[:, 2]
        kt = min(int(np.searchsorted(t, trip["t"])), len(t) - 1)
        base = float(F[:max(10, kt // 5), 2].mean())                            # 碰到之前的读数(夹着的笔的重量)
        press_f = -(F[:, 2] - base)                                             # 笔尖压纸的力
        i1 = kt
        while i1 > 0 and press_f[i1] > 0.08:
            i1 -= 1
        up = np.arange(i1, kt + 1)[press_f[i1:kt + 1] > 0.3 * press_f[kt]]      # 刚度只用力已经涨起来的那一段拟合(刚碰上的那一小段力是慢慢起来的,连它一起拟合会低估约 15%)
        k_meas = float(abs(np.polyfit(nz[up], press_f[up], 1)[0])) if (len(up) >= 5 and np.ptp(nz[up]) > 1e-4) else float("nan")
        z0 = float(nz[up[0]]) + (float(press_f[up[0]]) / k_meas if np.isfinite(k_meas) and k_meas > 50 else 0.0) if len(up) else float(nz[i1])
        # 落笔高度从「停住那一刻」(量到的力最大、离目标笔压最近的一点)按刚度往下推,不从外推出来的零点推:力 - 高度不是严格的直线,从零点推会多压约 0.5 mm
        z_down = float(nz[kt]) - max(0.0, press - float(press_f[kt])) / k_meas if np.isfinite(k_meas) and k_meas > 50 else z0 - depth
        if k_soft_eff is not None:                                               # 软轴(第 1 层):碰纸是在硬模式下量的;写的时候执行器放软,笔压 = 串联刚度 × 压入深度,深度从接触零点起算
            k_use = 1.0 / (1.0 / k_soft_eff + 1.0 / (k_meas if np.isfinite(k_meas) and k_meas > 50 else cfg["k_nib"]))
            z_down = z0 - press / k_use
        d_new = float(np.clip(z0 - z_down, 0.0005, 0.008))
        if probe:
            d_new = pb_["depth"]
            if abs(z0) > 0.004:                                             # 离谱的着纸高度(gemini5:笔杆压到纸 8.7 N 误触发,z0 = +8 mm → 路径摆高 8 mm,整篇没墨迹)
                print(f"   [碰纸] 量到的着纸高度 {z0 * 1000:+.1f} mm 离名义纸面超过 4 mm(多半是笔杆 / 笔头误触发),探到力模式下不采用,路径按名义纸面摆", flush=True)
                z0 = 0.0
            wp2, spd2, spans2 = S.pen_path(strokes2d, depth=d_new, hover=cfg["hover"], v_draw=cfg["v_draw"], tip_radius=0.0, pre_dwell=pre_dwell,
                                           land_z=pb_["land_z"], v_land=pb_["v_land"], dwell=pb_["dwell"], end_dwell=pb_["end_dwell"])
        else:
            wp2, spd2, spans2 = S.pen_path(strokes2d, depth=d_new, hover=cfg["hover"], v_draw=cfg["v_draw"], tip_radius=0.0, pre_dwell=pre_dwell)
        wp2[:, 2] += z0
        register_write(wp2, spd2)
        path_ref.update({"wp": wp2, "spd": spd2, "spans": spans2})
        hold["z_contact_nib"] = float(z0)                                       # 被控点(笔尖球心)着纸时在纸面坐标的高度,软轴预期偏移用
        hold["touch"] = {"t": float(trip["t"]), "z0_mm": z0 * 1000, "k_n_per_mm": k_meas / 1000 if np.isfinite(k_meas) else None, "depth_mm": d_new * 1000,
                         "force_at_stop": float(trip["force"]), "limit": float(trip["limit"])}
        print(f"   [碰纸] 接触力 {trip['force']:.2f} N 超过 {trip['limit']:.2f} N 停住;量到:被控点碰纸时在纸面坐标 z = {z0 * 1000:+.2f} mm(0 = 完全准),"
              f"笔尖刚度 {k_meas / 1000:.2f} N/mm(实际 {cfg['k_nib'] / 1000:.2f});落笔深度改成 {d_new * 1000:.2f} mm(目标笔压 {press:.2f} N);路径 write 已按它重排", flush=True)

    def state():
        p, R = cl.tcp()
        v = cl.log["v"][-1] if cl.log["v"] else np.zeros(6)
        ts = cl.tcp_state()
        return {"q": d.qpos[:7].copy(), "dq": d.qvel[:7].copy(), "p": p.copy(), "R": R.copy(), "v": np.asarray(v), "p0": p0, "R0": R0,
                "q_min": cl.lim.q_min, "q_max": cl.lim.q_max, "gripper": ts["gripper"], "force": ts["force"], "R_grasp": R_grasp, "R_write": R_write,
                "nib_point": hold["nib_point"], "path_done": hold["path_done"], "touch": hold["touch"], "touch_point": touch_point, "touch_ub": hold["touch_ub"],
                "q_posture": q_write_ik}

    def extra_message(s, frames) -> str:
        if recipe in ("none", "tools"):                                # 不给菜谱:只报事实(夹着什么、笔尖在哪、有哪条路径),不给做法、不给现成的姿态
            L = ["", "## 现场的补充信息"]
            if s["nib_point"] is not None:
                nib = s["p"] + s["R"] @ s["nib_point"]
                tcp_pp = (s["p"] - PAPER[1]) @ PAPER[0]
                L.append(f"夹着的工具:笔。笔尖的 point(工具坐标,m)= {np.round(s['nib_point'], 4).tolist()};笔尖现在在 surface:paper 下的位置 {np.round((nib - PAPER[1]) @ PAPER[0], 4).tolist()},"
                         f"TCP 在 surface:paper 下的位置 {np.round(tcp_pp, 4).tolist()}(z 是离纸面的高度)")
                if recipe == "tools":
                    L.append(f"现在的姿态和 pose:write 相差 {np.rad2deg(np.linalg.norm(rot_log(R_write.T @ s['R']))):.1f}°,和 pose:grasp 相差 {np.rad2deg(np.linalg.norm(rot_log(R_grasp.T @ s['R']))):.1f}°")
                if (cfg.get("hint") or recipe == "tools") and hold["pen_tool"] is not None:
                    c_t, a_t = hold["pen_tool"]
                    c, a = s["p"] + s["R"] @ c_t, s["R"] @ a_t
                    flat = math.sqrt(max(0.0, 1.0 - a[2] ** 2))                    # 圆柱端面最低点比端面中心低 半径 × 这个数
                    barrel = min((c + a * x)[2] - PEN["radius"] * flat for x in (PEN["back"], PEN["front"]))
                    fingers = min((s["p"] + s["R"] @ np.array([0.0, y, 0.008]))[2] for y in (-0.012, 0.012)) - 0.004
                    tip = nib[2] - PEN["nib_r"]
                    low = lambda z: f"{'低' if z < tip else '高'} {abs(z - tip) * 1000:.0f} mm"
                    need = float(-path_ref["wp"][:, 2].min() + PEN["nib_r"]) * 1000
                    ok_geo = barrel - tip > need / 1000 + 0.002 and fingers - tip > need / 1000 + 0.002
                    L.append("## 几何提示(程序按【现在的姿态】算的,只是事实,怎么做由你定)")
                    L.append(f"工具上各处的最低点和笔尖最低点比:笔杆最低处比笔尖{low(barrel)},指尖最低处比笔尖{low(fingers)}。")
                    L.append(f"路径 write 落笔时要把笔尖压到纸面以下约 {need:.0f} mm。只有笔尖比笔杆、指尖都低出这个量还多,才可能只有笔尖碰纸;"
                             f"现在{'满足' if ok_geo else '【不满足】:照现在的姿态去走路径,先碰到纸的会是比笔尖低(或者不够高)的那些部位,笔尖压不到纸'}。")
                    if len(cl.guard_trips) > 0:
                        L.append(f"到现在接触保护一共触发了 {len(cl.guard_trips)} 次。触发说明有东西顶在了纸面或桌面上;按上面的几何,顶上去的多半不是笔尖。原样重发同一份规格不会有不同的结果。")
            else:
                L.append("夹着的工具:无(还没夹住笔)")
                if recipe == "tools":
                    L.append(f"现在的姿态和 pose:grasp 相差 {np.rad2deg(np.linalg.norm(rot_log(R_grasp.T @ s['R']))):.1f}°")
            L.append("## 可用路径")
            wp_, spans_ = path_ref["wp"], path_ref["spans"]
            L.append(f"- write(frame surface:paper,笔尖要走的折线):{''.join(dict.fromkeys(owners))} 共 {len(spans_)} 笔,{len(wp_)} 个点,已经含每一笔的落笔和抬笔;"
                     f"第一个点 {np.round(wp_[0], 4).tolist()},最后一个点 {np.round(wp_[-1], 4).tolist()};走完约 {hold['path_T'] or float('nan'):.0f} s。"
                     + ("【已经走完】" if s["path_done"] else "【还没走】"))
            pr = hold.get("path_report")
            if pr is not None:
                if pr["missed_frac"] < 0.02:
                    L.append(f"路径跟随情况(上一次沿路径走):整条路径都走到了(路径上每一处,被控点都到过 4 mm 以内)。")
                else:
                    L.append(f"路径跟随情况(上一次沿路径走):路径有 {pr['missed_frac'] * 100:.0f}% 的长度【没有走到】(被控点离那些地方始终在 4 mm 以外,最远差 {pr['worst_mm']:.0f} mm),"
                             f"集中在路径的 {pr['missed_from'] * 100:.0f}%–{pr['missed_to'] * 100:.0f}% 这一段;其余部分走到了。"
                             f"(发路径时被控点离路径第一个点 {pr['approach_mm']:.0f} mm。)")
            return "\n".join(L)
        L = ["", "## 写字任务的补充信息",
             f"书写姿态 pose:write = 抓笔姿态 pose:grasp 绕两指连线倾斜 {cfg['tilt']:g}°。现在的姿态和书写姿态相差 {np.rad2deg(np.linalg.norm(rot_log(R_write.T @ s['R']))):.1f}°,和抓笔姿态相差 {np.rad2deg(np.linalg.norm(rot_log(R_grasp.T @ s['R']))):.1f}°",
             f"抓取点(基座系,m):{np.round(grasp_p, 4).tolist()};抓取点上方:{np.round(grasp_p + [0, 0, 0.10], 4).tolist()};TCP 现在离抓取点 {np.linalg.norm(s['p'] - grasp_p) * 1000:.1f} mm,离抓取点上方 {np.linalg.norm(s['p'] - grasp_p - [0, 0, 0.10]) * 1000:.1f} mm",
             f"夹持力用 {cfg['grip_force']:g} N。"]
        if s["nib_point"] is not None:
            nib = s["p"] + s["R"] @ s["nib_point"]
            L.append(f"夹着的工具:笔。笔尖的 point(工具坐标,m)= {np.round(s['nib_point'], 4).tolist()};按它算,笔尖现在在 surface:paper 下的位置 {np.round((nib - PAPER[1]) @ PAPER[0], 4).tolist()}")
        else:
            L.append("夹着的工具:无(还没夹住笔)")
        if cfg.get("touch"):
            L.append(f"碰纸点(surface:paper 下的 x, y,m):{np.round(touch_point, 4).tolist()};碰纸阈值(force_norm 的 ub,N):{hold['touch_ub'] if hold['touch_ub'] is not None else '夹住笔之后给出'}")
            L.append("碰纸标定:" + (f"【已完成】量到纸面比名义高度{'高' if hold['touch']['z0_mm'] >= 0 else '低'} {abs(hold['touch']['z0_mm']):.1f} mm,路径 write 已按它重排,可以写了(不要再碰纸)"
                                    if hold["touch"] else "【还没做】(先做 5a、5b)"))
        L.append("## 可用路径")
        if cfg.get("touch") and hold["touch"] is None:
            L.append("- write:碰纸标定完成之后才可用")
            return "\n".join(L)
        wp, spans = path_ref["wp"], path_ref["spans"]
        L.append(f"- write(frame surface:paper,笔尖的路径):{''.join(dict.fromkeys(owners))} 共 {len(spans)} 笔,{len(wp)} 个点,含每一笔之间的抬笔和落笔;"
                 f"第一个点 {np.round(wp[0], 4).tolist()},最后一个点 {np.round(wp[-1], 4).tolist()};预计用时 {hold['path_T'] or float('nan'):.0f} s(速度已配好)。"
                 + ("【已经走完】" if s["path_done"] else "【还没走】"))
        return "\n".join(L)

    oracle = make_oracle(cfg)
    system = SYSTEM_PROMPT + (TOOL_DOC + PATH_NOTE if recipe == "none" else TOOL_DOC + PATH_NOTE + TOOLS_DOC if recipe == "tools"
                              else WRITE_ADDENDUM + (TOUCH_ADDENDUM if cfg.get("touch") else ""))
    if cfg.get("trail") or cfg.get("lever_ub"):
        system += trail_doc(bool(cfg.get("trail")), cfg.get("lever_ub") or 0.0, PEN["mu_paper"])
    records, memo, last, k, done, t_grasp, t_write = [], {}, None, 0, False, None, None
    print(f"\n━━ 写字({source}):{task_text}  字高 {height * 100:.1f} cm,{len(spans)} 笔,名义笔压 {press:.2f} N(压深 {depth * 1000:.1f} mm)")
    while k < cfg["max_calls"] and not done:
        g_now = cl.tcp_state()["gripper"]
        # 夹没夹住:给了菜谱时夹持力是说明里指定的(grip_force),按它的六成判;不给菜谱时大模型自己定夹持力(默认 20 N),按「被东西挡住、有夹持力」判
        held_now = (g_now["force"] > 0.6 * cfg["grip_force"]) if cfg.get("recipe", "full") == "full" else (g_now["width"] > 0.004 and g_now["force"] > 5.0 and g_now["target_width"] < 0.01)
        if hold["nib_point"] is None and held_now:
            # 夹住了:笔尖在工具坐标下的位置按这一刻感知到的笔的位姿算一次,之后不再更新(手里的笔看不见)。nib_err 是沿笔杆的感知误差。
            Rp, pp = pen_frame()
            p, R = cl.tcp()
            nib_seen = pp - [0, 0, PEN["grasp_up"]] + Rp[:, 0] * (PEN["nib_x"] + cfg["nib_err"])
            hold["nib_point"], t_grasp = R.T @ (nib_seen - p), cl.t
            cl.grasp_point = hold["nib_point"]                                 # 抓点力矩监控(第 3 层)从这里起有被控点
            hold["pen_tool"] = (R.T @ (pp - [0, 0, PEN["grasp_up"]] - p), R.T @ Rp[:, 0])        # 笔的中点和笔杆方向(工具坐标;按感知到的笔算,夹住之后固定)
        if cfg.get("touch") and hold["touch_ub"] is None and hold["nib_point"] is not None and cl.t - t_grasp > 1.0:
            hold["touch_ub"] = round(float(np.linalg.norm(cl.F_filt)) + cfg["touch_margin"], 2)     # 碰纸阈值 = 现在的读数(夹着的笔的重量)+ 余量
        s = state()
        frames = {"base": (np.eye(3), np.zeros(3)), "start": (np.eye(3), p0), "start_tool": (R0, p0), "tool": (s["R"], s["p"]),
                  "surface:paper": PAPER, "object:pen": pen_frame(), **(poses if recipe != "none" else {})}
        cl.extra_frames["object:pen"] = frames["object:pen"]
        s["frames"] = frames
        rec = {"k": k, "t": cl.t}
        if source == "oracle":
            spec, err, lat = oracle(s, memo), None, 0.0
        else:
            msg = state_message(task_text, k, cfg["max_calls"], cl.t, s, frames, last).replace("\n写出下一个窗口的规格。", extra_message(s, frames) + "\n\n写出下一份规格。")
            reply = llm.ask(system, msg)
            lat = reply["latency_s"]
            spec, err = (None, reply["error"]) if reply["error"] else parse_reply(reply["text"])
            rec.update({"prompt": msg, "reply": reply["text"], "usage": reply["usage"]})
        if probe and spec and isinstance(spec.get("terms"), list):
            for t_ in spec["terms"]:
                if isinstance(t_, dict) and t_.get("path") == "write" and t_.get("attr") == "pos" and float(t_.get("sigma", 0.002)) > cfg["path_sigma"]:
                    t_["sigma"] = float(cfg["path_sigma"])                       # 路径项 sigma 太大 = 死区:规划器在 σ 内偷懒、超出才冲,10 mm/s 时 2.3 Hz 停走;收到 path_sigma
        trips0, t_spec = len(cl.guard_trips), cl.t
        w = cl.step_window(spec)
        wi = len(cl.windows) - 1
        n_win = 1
        touching = bool(cfg.get("touch") and hold["touch"] is None and hold["nib_point"] is not None and w["accepted"] and cl.cost_new.guard is not None)
        if touching and hold["touch_from"] is None:
            hold["touch_from"] = t_spec
        path_T = max([t.extra.get("path_T", 0.0) for t in cl.cost_new.terms], default=0.0) if w["accepted"] else 0.0
        if touching:                                                 # 碰纸那一步:一直沿用到碰到(接触保护触发),最多 12 s;不算「开始写」
            for _ in range(24):
                if len(cl.guard_trips) > trips0:
                    break
                cl.step_window(None); n_win += 1
            path_T = 0.0
        elif path_T > 0.0:                                           # 路径:沿用这份规格直到走完(再多留一个窗口停稳);触发接触保护就提前回来
            hold["path_T"], t_write = path_T, cl.t - WINDOW
            is_write = any(isinstance(t_, dict) and t_.get("path") == "write" for t_ in (spec or {}).get("terms", []))
            if is_write:
                soft_mode(True)                                      # 第 1 层:写的时候沿笔杆放软(第一个窗口已经按硬模式规划了 0.5 s,路径开头是抬着的,不碍事)
                if probe and hold["nib_point"] is not None:
                    # 2026-10-12 晚:接触中规划器参考横速 2.3 Hz 停走(0.6 ↔ 30 mm/s),力随之 0.8 ↔ 4 N;悬空时参考是平滑的 → 是偏差反馈在低速接触下把摩擦造成的横向滞后当稳态偏差补,过冲后再停。
                    #   写字时按 cfg 改偏差反馈:probe_offset_gate(m/s,速度门限;很小 = 一直只补垂直于运动方向的分量)、probe_offset_tau(低通)、probe_offset_off(整个关掉)
                    hold["_offset_saved"] = (cl.offset_feedback, cl.offset_gate, cl.offset_tau)
                    if cfg.get("probe_offset_off"):
                        cl.offset_feedback, cl.offset = False, None
                    if cfg.get("probe_offset_gate") is not None:
                        cl.offset_gate = float(cfg["probe_offset_gate"])
                    if cfg.get("probe_offset_tau") is not None:
                        cl.offset_tau = float(cfg["probe_offset_tau"])
                    z_c = PAPER[1][2] + float(hold.get("z_contact_nib", PEN["nib_r"]))     # 碰纸量到的着纸高度(基座系;没碰纸就按名义纸面)
                    k_env_ = (hold["touch"]["k_n_per_mm"] * 1000.0) if (hold.get("touch") and hold["touch"].get("k_n_per_mm")) else None
                    cl.press_on(n=[0.0, 0.0, -1.0], point=hold["nib_point"], z_on=z_c + (pb_["zon"] if pb_.get("zon") is not None else pb_["land_z"] + 0.0005), z_off=z_c + (pb_["zon"] + 0.001 if pb_.get("zon") is not None else pb_["land_z"] + 0.0035),
                                F_des=press, F_touch=float(cfg.get("probe_force", 0.8)), settle=float(cfg.get("probe_settle", 1.0)), d_max=float(cfg.get("probe_dmax_mm", 4.0)) / 1000.0,
                                k=cfg.get("probe_gain"), k_env=k_env_, rate=float(cfg.get("probe_rate_mm_s", 3.0)) / 1000.0, probe_lim=pb_["depth"] + 0.008,
                                track_gain=float(cfg.get("probe_track_gain", 0.0)), hold_ref=bool(cfg.get("probe_hold_ref", True)))
                    print(f"   [探到力] 回路已开:参考进纸面上方 {pb_['land_z'] * 1000:.1f} mm 起盯力,过 {cfg.get('probe_force', 0.8):g} N 记接触,接触后 {cfg.get('probe_settle', 1.0):g} s 内按 "
                          f"{cl.press['k'] * 1000:.2f} mm/s/N 调压深(≤ {cfg.get('probe_dmax_mm', 4.0):g} mm),行笔中增益 ×{cfg.get('probe_track_gain', 0.0):g}", flush=True)
            trips = len(cl.guard_trips)
            for _ in range(int(math.ceil(path_T / WINDOW))):
                cl.step_window(None); n_win += 1
                if len(cl.guard_trips) > trips:
                    break
            else:
                hold["path_done"] = True
            hold["path_report"] = path_report(t_spec, frames)
            if is_write:
                soft_mode(False)
                if hold.get("_offset_saved") is not None:
                    cl.offset_feedback, cl.offset_gate, cl.offset_tau = hold.pop("_offset_saved")
                st_ = cl.press_off()
                if st_ is not None:
                    hold["probe"] = st_
                    zc_ = [x for x in st_["strokes"] if x.get("z_contact") is not None]
                    print(f"   [探到力] {st_['n_contact']} 笔探到了纸,{st_['n_miss']} 笔悬空;接触高度(相对碰纸量到的) "
                          + ",".join(f"{(x['z_contact'] - (PAPER[1][2] + float(hold.get('z_contact_nib', PEN['nib_r'])))) * 1000:+.2f}" for x in zc_) + " mm;压深 "
                          + ",".join(f"{x['d_mm']:.2f}" for x in zc_) + " mm;每笔平均力 " + ",".join(f"{x.get('F_mean_n', x['F_n']):.2f}" for x in zc_)
                          + f" N;落笔期间平均 {st_['F_mean_n'] if st_['F_mean_n'] is None else round(st_['F_mean_n'], 2)} N(目标 {press:g})", flush=True)
        elif w["accepted"]:                                          # 其它规格:最多再沿用 3 个窗口(共 2 s),停稳了就提前回来
            for i in range(16 if touching else 3):                   # 碰纸那一步:一直沿用到碰到(接触保护触发)为止
                if touching and len(cl.guard_trips) > trips0:
                    break
                v = cl.log["v"][-1]
                if np.linalg.norm(v[:3]) < 0.004 and np.linalg.norm(v[3:]) < 0.02 and not (i == 0 and spec.get("gripper")):   # 动了夹爪:至少等 1 s 让它开 / 合完
                    break
                cl.step_window(None); n_win += 1
        if touching and len(cl.guard_trips) > trips0:
            finish_touch()
        feedback = cl.term_report(cl.arrays(), len(cl.windows) - 1) if w["accepted"] else None
        done = bool(spec and spec.get("done")) and w["accepted"]
        last = {"memo": (spec or {}).get("memo") if spec else (last or {}).get("memo"), "spec": spec, "record": w, "feedback": feedback, "error": err}
        rec.update({"latency_s": lat, "error": err, "spec": spec, "accepted": w["accepted"], "reason": w["reason"], "rejected_terms": w["rejected_terms"],
                    "warnings": w["warnings"], "windows": n_win, "path_T": path_T, "guard": w.get("guard")})
        records.append(rec)
        k += 1
        tag = "采用" if w["accepted"] else f"未采用({w['reason'] or err})"
        print(f"   第 {k:>2} 次  t={rec['t']:5.1f}s  LLM {lat:4.1f}s  {tag}  沿用 {n_win} 个窗口"
              + (f"(路径 {path_T:.1f} s)" if path_T else "") + f"  done={bool(spec and spec.get('done'))}  {((spec or {}).get('intent') or '')[:40]}", flush=True)
    if done:
        cl.step_window(None)
    log = cl.arrays()
    res = evaluate(cl, log, strokes2d, path_ref["spans"], hold, t_grasp, t_write, cfg, R_write)
    ok = all(c["ok"] for c in res["checks"])
    print(f"   ⇒ {'成功' if ok else '失败'}(自报 done = {done},{k} 次规格 / 仿真 {cl.t:.1f} s)")
    for c in res["checks"]:
        print(f"      {'✓' if c['ok'] else '✗'} {c['label']}:{c['value']}")
    out.mkdir(parents=True, exist_ok=True)
    lats = [r["latency_s"] for r in records if r.get("latency_s")]
    result = {"probe": hold.get("probe"), "task": task_text, "source": source, "content": {k_: v for k_, v in content.items() if k_ != "raw"}, "height_m": height, "press_n": press, "depth_m": depth,
              "k_series": k_ser, "k_soft_eff": k_soft_eff, "layers": {"soft_k": cfg.get("soft_k", 0.0), "soft_axis": cfg.get("soft_axis", "z"), "trail": bool(cfg.get("trail")), "trail_yaw_deg": hold.get("trail_yaw_deg"),
                                            "base_yaw_deg": hold.get("base_yaw_deg"), "yaw_interval_deg": [math.degrees(yaw_lo), math.degrees(yaw_hi)], "grasp_flip": flip,
                                            "lever_ub": cfg.get("lever_ub", 0.0), "mu_grip": cfg.get("mu_grip")},
              "cfg": cfg, "success": ok, "claimed_done": done, "calls": k, "sim_time_s": cl.t, "checks": res["checks"], "metrics": res["metrics"],
              "llm_calls": len(lats), "latency_s": lats, "plan_ms_mean": float(np.mean(cl.plan_ms)), "records": records}
    (out / "write.json").write_text(json.dumps(result, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    np.savez_compressed(out / "write_log.npz", t=log["t"][::5], qpos=log["qpos"][::5], F=log["F"][::5], M=log["M"][::5], watch=log["watch"][::5], press_d=np.asarray(log.get("press_d", []))[::5], p=log["p"][::5],
                        p_ref=log["p_ref"][::5], q_ref=log["q_ref"][::5], R=log["R"][::5], ink=res["ink"], ink_f=res["ink_f"], ink_t=res["ink_t"],
                        nib_point=np.zeros(3) if hold["nib_point"] is None else hold["nib_point"])
    plot(out, task_text, source, strokes2d, res, height)
    if cfg.get("video"):
        render(out)
    return result


# ───────────────────────────────────────────────────────────── 判定
def nearest(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a 里每个点到 b 里最近点的距离。"""
    return np.concatenate([np.linalg.norm(a[i:i + 2000, None] - b[None], axis=-1).min(1) for i in range(0, len(a), 2000)])


def evaluate(cl, log, strokes2d, spans, hold, t_grasp, t_write, cfg, R_write) -> dict:
    chk = lambda label, value, ok: {"label": label, "value": value, "ok": bool(ok)}
    m = cl.m
    dd = mujoco.MjData(m)
    bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
    pen_b, nib_b = bid("pen"), bid("nib")
    idx = np.arange(0, len(log["t"]), 5)
    t = log["t"][idx]
    nib, pen_in_tool, axis_in_tool, tilt, mount = [], [], [], [], []
    for i in idx:
        dd.qpos[:] = log["qpos"][i]
        mujoco.mj_kinematics(m, dd)
        p, R, _ = mj_tcp(m, dd, cl.kin.site)
        Rp = dd.xmat[pen_b].reshape(3, 3)
        nib.append(dd.xpos[nib_b].copy())
        mount.append(dd.xpos[pen_b] + Rp[:, 0] * PEN["nib_x"])                          # 笔尖的安装点(软笔尖不变形时笔尖该在的地方)
        pen_in_tool.append(R.T @ (dd.xpos[pen_b] + Rp[:, 0] * PEN["nib_x"] - p))      # 笔头上「笔尖安装点」在工具坐标下的位置(不含软笔尖自己的变形)
        axis_in_tool.append(R.T @ Rp[:, 0])
        tilt.append(np.degrees(np.arcsin(np.clip(-Rp[2, 0], -1, 1))))
    nib, pen_in_tool, axis_in_tool, tilt, mount = map(np.array, (nib, pen_in_tool, axis_in_tool, tilt, mount))
    W = log["watch"][idx]                                              # 列:笔尖-纸、笔头-纸、笔杆-纸、笔尖-桌、笔头-桌
    f_nib = W[:, 0]
    on = f_nib > 0.15
    if t_write is not None:
        on &= t >= t_write                                             # 碰纸标定时点的那一下不算墨迹
    allowed_trips = 1 if hold.get("touch") else 0                      # 碰纸那一次接触保护是预期的
    ink = (nib[on] - PAPER[1]) @ PAPER[0]
    checks, metrics = [], {}
    if t_grasp is None or t_write is None or not on.any():
        checks.append(chk("夹住笔并开始写", f"夹住: {t_grasp is not None},开始写: {t_write is not None},有墨迹: {bool(on.any())}", False))
        return {"checks": checks, "metrics": metrics, "ink": ink, "ink_f": f_nib[on], "ink_t": t[on], "t": t, "f_nib": f_nib, "tilt": tilt,
                "slip_mm": np.zeros(len(t)), "slip_deg": np.zeros(len(t)), "t_grasp": t_grasp, "t_write": t_write, "W": W}
    # —— 墨迹和目标笔画
    target = np.concatenate([S.densify(s, 0.0005) for s in strokes2d])
    shift = np.zeros(2)                                               # 整个字在纸上平移了多少(笔尖位置估偏了就会整体平移,字形不受影响):单独报,不算进偏差
    for _ in range(8):
        j = np.linalg.norm((ink[:, None, :2] - shift) - target[None], axis=-1).argmin(1) if len(ink) * len(target) < 4e7 else None
        if j is None:
            break
        shift = (ink[:, :2] - target[j]).mean(0)
    ink = ink - [shift[0], shift[1], 0.0]
    d_ink = nearest(ink[:, :2], target) * 1000                        # 每个墨迹点到最近的目标笔画,mm
    d_cov = nearest(target, ink[:, :2]) * 1000                        # 每个目标点到最近的墨迹,mm
    d_mount = nearest(((mount[on] - PAPER[1]) @ PAPER[0])[:, :2] - shift, target) * 1000   # 同一时刻笔尖安装点到目标笔画:手臂本身跟得多准(不含软笔尖被拖歪的部分)
    per = [float((nearest(S.densify(s, 0.0005), ink[:, :2]) * 1000 < 2.0).mean()) for s in strokes2d]
    w_t = t >= t_write
    n_edge = int(round(0.3 / (t[1] - t[0])))                          # 笔画中段:落笔 0.3 s 之后、抬笔 0.3 s 之前(落笔 / 抬笔的那一小段压力本来就在爬升 / 下降)
    mid = on.copy()
    for sh in range(1, n_edge + 1):
        mid[sh:] &= on[:-sh]; mid[:-sh] &= on[sh:]
    f_w, f_mid = f_nib[on & w_t], f_nib[mid & w_t]
    f_mid = f_mid if len(f_mid) else f_w
    other = W[w_t][:, 1:].max(0)
    g0 = np.argmax(t >= t_grasp + 0.5)
    slip_mm = np.linalg.norm(pen_in_tool - pen_in_tool[g0], axis=1) * 1000
    slip_deg = np.degrees(np.arccos(np.clip(axis_in_tool @ axis_in_tool[g0], -1, 1)))
    held = t >= t_grasp + 0.5
    # 抓点力矩(第 3 层监控的量):接触力对 TCP 的力矩 |M|,以及力臂 |M| / |F|(米)—— 拖笔有没有把合力拉到笔杆上,看这个
    Mn = np.linalg.norm(log["M"][idx], axis=1) if "M" in log and len(log["M"]) else np.zeros(len(t))
    Fn_ = np.linalg.norm(log["F"][idx], axis=1)
    sel_m = on & w_t & (Fn_ > 0.5)
    lever = Mn[sel_m] / Fn_[sel_m] if sel_m.any() else np.zeros(1)
    metrics = {"moment_mean_nm": float(Mn[on & w_t].mean()) if (on & w_t).any() else 0.0, "moment_p95_nm": float(np.percentile(Mn[on & w_t], 95)) if (on & w_t).any() else 0.0,
               "lever_mean_mm": float(lever.mean() * 1000), "lever_p95_mm": float(np.percentile(lever, 95) * 1000),
               "ink_dev_mean_mm": float(d_ink.mean()), "ink_dev_p95_mm": float(np.percentile(d_ink, 95)), "ink_dev_max_mm": float(d_ink.max()),
               "coverage_2mm": float((d_cov < 2.0).mean()), "shift_mm": (shift * 1000).tolist(),
               "mount_dev_mean_mm": float(d_mount.mean()), "mount_dev_p95_mm": float(np.percentile(d_mount, 95)), "coverage_per_stroke": per, "press_mean_n": float(f_w.mean()), "press_std_n": float(f_w.std()),
               "press_p5_n": float(np.percentile(f_w, 5)), "press_p95_n": float(np.percentile(f_w, 95)), "press_max_n": float(f_w.max()),
               "press_in_1_3_frac": float(((f_w >= 1.0) & (f_w <= 3.0)).mean()),
               "press_mid_mean_n": float(f_mid.mean()), "press_mid_min_n": float(f_mid.min()), "press_mid_max_n": float(f_mid.max()),
               "press_mid_in_1_3_frac": float(((f_mid >= 1.0) & (f_mid <= 3.0)).mean()), "other_contact_max_n": other.tolist(),
               "slip_mm_end": float(slip_mm[-1]), "slip_mm_max": float(slip_mm[held].max()), "slip_deg_end": float(slip_deg[-1]), "slip_deg_max": float(slip_deg[held].max()),
               "tilt_deg_writing": float(np.median(tilt[on])), "write_time_s": float(hold["path_T"]), "guard_trips": len(cl.guard_trips), "touch": hold.get("touch"),
               "pen_dropped": bool(nib[-1, 2] < TABLE_Z + 0.03)}
    checks = [chk("每一笔都写出来了(目标笔画 2 mm 内有墨迹的比例 >= 90%)", f"整体 {metrics['coverage_2mm'] * 100:.0f}%,最差的一笔 {min(per) * 100:.0f}%", min(per) >= 0.9),
              chk("墨迹偏离目标笔画(扣除整体平移):平均 < 1.5 mm、95% < 3 mm", f"平均 {metrics['ink_dev_mean_mm']:.2f} mm,95% {metrics['ink_dev_p95_mm']:.2f} mm,最大 {metrics['ink_dev_max_mm']:.2f} mm;整个字平移 {np.linalg.norm(shift) * 1000:.1f} mm(已扣除)(同一时刻笔头自己的偏差:平均 {metrics['mount_dev_mean_mm']:.2f},95% {metrics['mount_dev_p95_mm']:.2f} —— 偏差主要来自手臂跟踪,不是软笔尖被拖歪)",
                  metrics["ink_dev_mean_mm"] < 1.5 and metrics["ink_dev_p95_mm"] < 3.0),
              chk("笔画中段(落笔后、抬笔前各去掉 0.3 s)笔压在 1–3 N 内的时间 >= 90%",
                  f"{metrics['press_mid_in_1_3_frac'] * 100:.0f}%(中段平均 {metrics['press_mid_mean_n']:.2f} N,{metrics['press_mid_min_n']:.2f}–{metrics['press_mid_max_n']:.2f};含落笔抬笔全程 {metrics['press_in_1_3_frac'] * 100:.0f}%,峰值 {metrics['press_max_n']:.2f})",
                  metrics["press_mid_in_1_3_frac"] >= 0.9),
              chk("只有笔尖碰纸(笔头、笔杆没蹭到纸和桌面)", f"其它接触力最大 {max(other):.2f} N", max(other) < 0.2),
              chk("笔在手里没滑(笔头相对夹爪移动 < 2 mm、转动 < 2°)", f"最大 {metrics['slip_mm_max']:.2f} mm / {metrics['slip_deg_max']:.2f}°,结束时 {metrics['slip_mm_end']:.2f} mm / {metrics['slip_deg_end']:.2f}°"
                  f"(落笔时接触力对抓点的力矩:平均 {metrics['moment_mean_nm'] * 1000:.1f} mNm、95% {metrics['moment_p95_nm'] * 1000:.1f} mNm;力臂平均 {metrics['lever_mean_mm']:.1f} mm)",
                  metrics["slip_mm_max"] < 2.0 and metrics["slip_deg_max"] < 2.0),
              chk("写完后笔还夹在手里、已抬离纸面", f"笔尖离纸 {(nib[-1, 2] - PAPER[1][2]) * 1000:.0f} mm", nib[-1, 2] - PAPER[1][2] > 0.03 and slip_mm[-1] < 20.0),
              chk("没有触发接触保护" + ("(碰纸标定那一次除外)" if allowed_trips else ""), f"{len(cl.guard_trips) - allowed_trips} 次", len(cl.guard_trips) == allowed_trips)]
    return {"checks": checks, "metrics": metrics, "ink": ink, "ink_f": f_nib[on], "ink_t": t[on], "t": t, "f_nib": f_nib, "tilt": tilt,
            "slip_mm": slip_mm, "slip_deg": slip_deg, "t_grasp": t_grasp, "t_write": t_write, "W": W, "d_ink": d_ink}


def plot(out: Path, text: str, source: str, strokes2d, res, height) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    plt.rcParams["font.sans-serif"] = [next((f.name for f in font_manager.fontManager.ttflist if "Sans CJK" in f.name), "DejaVu Sans"), "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig = plt.figure(figsize=(12.5, 6.2))
    ax = fig.add_axes([0.04, 0.08, 0.46, 0.84])
    for i, s in enumerate(strokes2d):
        ax.plot(s[:, 0] * 1000, s[:, 1] * 1000, color="#b8bcc4", lw=5, solid_capstyle="round", zorder=1, label="目标笔画" if i == 0 else None)
    if len(res["ink"]):
        sc = ax.scatter(res["ink"][:, 0] * 1000, res["ink"][:, 1] * 1000, c=res["ink_f"], cmap="viridis", s=5, vmin=0, vmax=3.5, zorder=2)
        fig.colorbar(sc, ax=ax, fraction=0.035, pad=0.02, label="笔压 (N)")
    ax.set_aspect("equal"); ax.set_xlabel("纸面 x (mm,字的右方)"); ax.set_ylabel("纸面 y (mm,字的上方)")
    ax.set_title(f"墨迹(笔尖压在纸上时的位置) vs 目标;字高 {height * 100:.1f} cm,{source}", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.grid(alpha=0.2)
    t = res["t"]
    a1 = fig.add_axes([0.58, 0.56, 0.40, 0.36])
    a1.plot(t, res["f_nib"], lw=0.8, color="#2a6fbb"); a1.axhspan(1.0, 3.0, color="#3cb371", alpha=0.12)
    a1.set_ylabel("笔尖压纸的力 (N)"); a1.set_title("笔压(绿带 = 1–3 N)", fontsize=10); a1.grid(alpha=0.2)
    a2 = fig.add_axes([0.58, 0.10, 0.40, 0.34])
    held = t >= (res.get("t_grasp") or 0.0) + 0.5
    a2.plot(t[held], res["slip_mm"][held], lw=0.9, color="#c0392b", label="笔头相对夹爪的位移 (mm)")
    a2.plot(t[held], res["slip_deg"][held], lw=0.9, color="#8e44ad", label="笔杆相对夹爪的转角 (°)")
    a2.set_xlabel("时间 (s)"); a2.set_title("笔在手里滑了多少(夹住后 0.5 s 为零点)", fontsize=10); a2.legend(frameon=False, fontsize=8); a2.grid(alpha=0.2)
    for a in (a1, a2):
        if res.get("t_write") is not None:
            a.axvline(res["t_write"], color="k", lw=0.6, ls=":")
    fig.savefig(out / "write.png", dpi=130)
    plt.close(fig)


VIEWS = {"front": (180.0, -40.0, 0.75),     # 2026-10-12 默认:从机械臂对面(纸的前方)斜上方看回去,手臂不挡字(字对观众是倒的)
         "robot": (-30.0, -50.0, 0.62),     # 原来的:从机械臂这一侧看,字是正的,但手臂本体常挡住纸
         "top": (180.0, -80.0, 0.6),
         "side": (120.0, -20.0, 1.05)}       # 斜侧方、略高:整条手臂都在画面里,看整体位形用


def render(out: Path, fps: int = 25, speed: float = 2.0, view: str = "front") -> None:
    """把 out 里存下来的一次运行渲染成视频(write.mp4)和最后一帧(write_final.png),墨迹用小黑点画在纸上。speed = 相对实时的倍速;view 见 VIEWS(默认前置视角)。"""
    from PIL import Image

    from cost_layers.robot import load_scene
    from render_llm import write_video
    cfg, L = json.loads((out / "write.json").read_text(encoding="utf-8"))["cfg"], np.load(out / "write_log.npz")
    m, d, _ = load_scene(cubes={}, visual=True, customize=pen_builder(cfg["k_nib"], cfg["yaw"]))
    r = mujoco.Renderer(m, 720, 1280)
    cam = mujoco.MjvCamera()
    az, el, dist = VIEWS[view]
    cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0.52, -0.06, TABLE_Z + (0.12 if view == "side" else 0.02)], dist, az, el
    ink3 = L["ink"] @ PAPER[0].T + PAPER[1]
    ink3[:, 2] = PAPER[1][2] + 0.0004
    step = max(1, int(round(speed / fps / (L["t"][1] - L["t"][0]))))
    frames = []
    for i in range(0, len(L["t"]), step):
        d.qpos[:] = L["qpos"][i]
        mujoco.mj_forward(m, d)
        r.update_scene(d, cam)
        pts = ink3[L["ink_t"] <= L["t"][i]]
        for p in pts[::max(1, len(pts) // (r.scene.maxgeom - r.scene.ngeom - 1) + 1)]:
            g = r.scene.geoms[r.scene.ngeom]; r.scene.ngeom += 1
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.0011, 0, 0]), p, np.eye(3).flatten(), np.array([0.05, 0.05, 0.1, 1.0], np.float32))
        frames.append(r.render().copy())
    suffix = "" if view == "front" else f"_{view}"
    Image.fromarray(frames[-1]).save(out / f"write_final{suffix}.png")
    write_video(out / f"write{suffix}.mp4", frames, fps)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", nargs="?", default="", help="一句话任务,例如:用笔在纸上写一个『永』字")
    ap.add_argument("--text", default=None, help="直接给要写的字(不调 Gemini 做任务理解)")
    ap.add_argument("--source", choices=("llm", "oracle"), default="llm", help="规格由谁写:Gemini / 手写的生成器")
    ap.add_argument("--model", default=cost_llm_model(), help="代价生成模型；默认读取项目 COST_LLM_MODEL；gpt-* 使用官方 OpenAI")
    ap.add_argument("--height", type=float, default=0.06, help="字高(米);任务那句话里说了大小就用话里的")
    ap.add_argument("--press", type=float, default=2.0, help="名义笔压(N);任务那句话里说了就用话里的")
    ap.add_argument("--k-nib", type=float, default=500.0, help="软笔尖的刚度(N/m)")
    ap.add_argument("--grip-force", type=float, default=40.0, help="每根手指的夹持力(N)")
    ap.add_argument("--tilt", type=float, default=30.0, help="书写时工具绕两指连线倾斜多少度")
    ap.add_argument("--v-draw", type=float, default=0.02, help="写的速度(m/s)")
    ap.add_argument("--accel", type=float, default=0.2, help="路径的加减速上限(m/s²)")
    ap.add_argument("--path-sigma", type=float, default=0.002, help="路径项的 sigma(oracle 直接用;探到力模式下大模型写的 write 路径项也被收到这个值)。2026-10-12 晚:硬接触下 2 mm 是死区 → 规划器 2.3 Hz 停走、力 0.8↔4 N;0.5 mm 时带内 99–100%")
    ap.add_argument("--path-weight", type=float, default=5.0, help="(对照用)路径项的 weight")
    ap.add_argument("--hover", type=float, default=0.010, help="抬笔高度(笔尖离纸,米)")
    ap.add_argument("--nib-err", type=float, default=0.0, help="笔尖位置的感知误差(沿笔杆,米;正 = 以为笔尖更靠前)")
    ap.add_argument("--recipe", choices=("full", "none", "tools"), default="full",
                    help="full:系统说明里写明每一步怎么做(默认);none:不给做法,只给目标和现场情况;tools:不给做法,但给现成的姿态坐标系、几何提示和通用的物理常识(none / tools 只用于 --source llm)")
    ap.add_argument("--hint", action="store_true", help="(--recipe none 时)每次多给一段几何事实:按现在的姿态,笔尖是不是工具上最低的点;以及接触保护触发过几次。不规定做法")
    ap.add_argument("--touch", action="store_true", help="先碰纸(按接触力找纸面、量笔尖刚度),路径按量到的重排;不依赖笔尖位置和纸面高度估得准")
    ap.add_argument("--touch-margin", type=float, default=0.5, help="--touch:碰纸阈值 = 夹着笔静止时的读数 + 这么多牛")
    ap.add_argument("--z-err", type=float, default=0.0, help="纸面高度的误差(米;正 = 以为纸面更高,压得更浅)")
    ap.add_argument("--yaw", type=float, default=0.0, help="笔一开始在桌上的朝向(度)")
    # ── 2026-10-11 写字力度三层改造(默认全开;--no-trail / --soft-k 0 / --lever-ub 0 关)
    ap.add_argument("--soft-k", type=float, default=600.0, help="第 1 层:写字时执行器沿软轴的刚度(N/m;0 = 不放软,和原来一样)。笔压 = 串联刚度 × 压入深度")
    ap.add_argument("--soft-axis", choices=("pen", "z"), default="z", help="软轴方向:z = 竖直(默认;笔压 = 刚度 × 压入深度,没有耦合),pen = 沿笔杆(笔尖会沿倾斜方向滑 1–2 mm,笔越平越不管用,见 run 里的说明)")
    ap.add_argument("--trail", action=argparse.BooleanOptionalAction, default=False,
                    help="第 2 层:笔杆的倾斜方位跟着笔画方向转(笔尖在前,被拖着走),ori 项沿路径 write 变。2026-10-11 仿真:力臂 14 → 9 mm,但每笔之间绕竖直转手让笔尖落点 / 高度跟踪变差"
                         "(笔压 2.9 → 4.8 N、覆盖率 100% → 81%),所以默认关;要用先调规划器的姿态跟踪")
    ap.add_argument("--yaw-max", type=float, default=100.0, help="拖笔时绕纸面法向最多转多少度(关节 7 行程有限)")
    ap.add_argument("--base-yaw-max", type=float, default=70.0, help="书写姿态的基准方位(笔尖水平方向对着笔画主方向)最多绕竖直转多少度;剩下的由各笔的 ±yaw-max 补")
    ap.add_argument("--trail-auto-deg", type=float, default=45.0, help="开了拖笔但笔画主方向在手臂可转区间外超过这么多度时,这一次自动不用拖笔(部分对齐的收益抵不过转手的代价)")
    ap.add_argument("--rot-rate", type=float, default=120.0, help="拖笔姿态目标的角速度上限(度/秒)")
    ap.add_argument("--lever-ub", type=float, default=0.02, help="第 2 层的代价写法:grasp_lever 上界(米;0 = 不加这一项)。只当粗对齐的保护,设太小(0.01)规划器会在行笔中转手,笔压反而不稳")
    ap.add_argument("--mu-grip", type=float, default=None, help="指垫和笔杆的摩擦系数(默认用 PEN 里的 0.8;压测用 0.4 让笔更容易在手里转)")
    # ── 2026-10-12 晚「每笔落笔探到力再走」(用户定;硬笔尖 + 硬桌面下靠碰纸一次算出的高度写字没有余量)
    ap.add_argument("--probe", action=argparse.BooleanOptionalAction, default=False, help="每笔落笔段参考压到纸面以下、慢落,读数过阈值记接触、按力定压深,行笔中保持(仿真版 press_on)")
    ap.add_argument("--probe-below", type=float, default=0.003, help="探到力:落笔段参考压到纸面以下多少(米)")
    ap.add_argument("--probe-slow-mm", type=float, default=3.5, help="探到力:从纸面上方这么多 mm 起慢落")
    ap.add_argument("--probe-v-land", type=float, default=3.0, help="探到力:慢落速度 mm/s")
    ap.add_argument("--probe-force", type=float, default=0.8, help="探到力:过这个力(N)算碰到")
    ap.add_argument("--probe-settle", type=float, default=1.0, help="探到力:接触后按读数调压深的时间(s)")
    ap.add_argument("--probe-dmax-mm", type=float, default=4.0, help="探到力:接触后最多再压深多少 mm")
    ap.add_argument("--probe-gain", type=float, default=None, help="探到力:压深调节增益 m/s 每 N(默认按碰纸量到的刚度取)")
    ap.add_argument("--probe-rate-mm-s", type=float, default=3.0, help="探到力:压深每秒最多变多少 mm")
    ap.add_argument("--probe-track-gain", type=float, default=0.0, help="探到力:定压之后行笔中继续调的增益倍率(0 = 冻住)")
    ap.add_argument("--probe-hold-ref", action=argparse.BooleanOptionalAction, default=True, help="探到力:行笔中抵消参考高度的起伏(锁住指令笔尖高度)")
    ap.add_argument("--probe-end-dwell", type=float, default=0.5, help="探到力:每笔走到终点后原地停这么多秒再抬(参考落后时间表时笔画尾巴不丢)")
    ap.add_argument("--probe-zon-mm", type=float, default=None, help="探到力:从纸面上方这么多 mm 起盯力(默认 = 慢落段顶 + 0.5);仿真取 8.5(悬空 10 mm 以下就盯),笔尖估计偏 1 cm 也探得到")
    ap.add_argument("--friction-ff", type=float, default=0.0, help="执行器的关节摩擦前馈比例(0 = 不补;sim_write3 用 0.9):补掉慢速行笔时关节干摩擦折射出的竖直力")
    ap.add_argument("--friction-eps", type=float, default=0.02)
    ap.add_argument("--k-trans", type=float, default=None, help="执行器的平移刚度 N/m(默认按 tuned 配置 1500;真机关节位置控制更硬,对照真机可取 3000–5000)")
    ap.add_argument("--d-scale", type=float, default=None, help="执行器阻尼倍率(默认 1 = 临界阻尼;探到力行笔中 2–3 Hz 的力振荡可试 1.5–2)")
    ap.add_argument("--joint-friction-scale", type=float, default=None, help="模型关节干摩擦(dof_frictionloss,默认 1.1 Nm)的倍率;真机关节控制器内部补偿了大半摩擦,对照真机可取 0.3")
    ap.add_argument("--probe-offset-gate", type=float, default=None, help="写字时规划器偏差反馈的速度门限 m/s(tuned 是 0.02;写字 10 mm/s 低于它时整个偏差都补 → 停走极限环;取 0.001 = 只补垂直分量)")
    ap.add_argument("--probe-offset-tau", type=float, default=None, help="写字时偏差反馈的低通时间常数 s(tuned 0.1)")
    ap.add_argument("--probe-offset-off", action="store_true", help="写字时关掉偏差反馈")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-calls", type=int, default=40)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--render", default=None, help="只把已有的一次运行(结果目录)渲染成视频,不跑仿真")
    ap.add_argument("--view", choices=tuple(VIEWS), default="front", help="渲染视角:front 前置(默认,手臂不挡字)/ robot 机械臂一侧 / top 俯视")
    args = ap.parse_args()
    if args.render:
        render(Path(args.render), view=args.view)
        print(f"视频在 {args.render}/write.mp4")
        return 0
    cfg = {"height": args.height, "press": args.press, "k_nib": args.k_nib, "grip_force": args.grip_force, "tilt": args.tilt, "v_draw": args.v_draw,
           "hover": args.hover, "path_sigma": args.path_sigma, "path_weight": args.path_weight, "accel": args.accel, "nib_err": args.nib_err, "z_err": args.z_err, "yaw": math.radians(args.yaw), "seed": args.seed, "max_calls": args.max_calls,
           "video": args.video, "touch": args.touch, "touch_margin": args.touch_margin, "recipe": args.recipe, "hint": args.hint,
           "soft_k": args.soft_k, "soft_axis": args.soft_axis, "trail": bool(args.trail), "yaw_max": args.yaw_max, "rot_rate": args.rot_rate, "lever_ub": args.lever_ub, "base_yaw_max": args.base_yaw_max,
           "trail_auto_deg": args.trail_auto_deg,
           "mu_grip": args.mu_grip,
           "probe": bool(args.probe), "probe_below": args.probe_below, "probe_slow_mm": args.probe_slow_mm, "probe_v_land": args.probe_v_land, "probe_force": args.probe_force,
           "probe_settle": args.probe_settle, "probe_dmax_mm": args.probe_dmax_mm, "probe_gain": args.probe_gain, "probe_rate_mm_s": args.probe_rate_mm_s,
           "probe_track_gain": args.probe_track_gain, "probe_hold_ref": bool(args.probe_hold_ref), "probe_zon_mm": args.probe_zon_mm, "probe_end_dwell": args.probe_end_dwell,
           "friction_ff": args.friction_ff, "friction_eps": args.friction_eps, "k_trans": args.k_trans, "d_scale": args.d_scale, "joint_friction_scale": args.joint_friction_scale,
           "probe_offset_gate": args.probe_offset_gate, "probe_offset_tau": args.probe_offset_tau, "probe_offset_off": bool(args.probe_offset_off)}
    llm = None
    if args.source == "llm" or args.text is None:
        llm = make_llm(args.model, thinking=True, timeout_s=120.0, min_interval=0.0)
    try:
        if args.text is not None:
            content = {"items": [{"text": args.text}], "height_m": None, "press_n": None}
        else:
            content = plan_content(args.task, llm)
            print(f"任务理解(Gemini,{content['latency_s']:.1f} s):{json.dumps({k: v for k, v in content.items() if k in ('items', 'height_m', 'press_n')}, ensure_ascii=False)[:300]}")
        what = "、".join(it.get("text") or "图形" for it in content["items"])
        task = args.task or f"用笔在纸上写「{what}」"
        task_text = (f"{task}\n(桌上平放着一支笔 object:pen,纸是 surface:paper。先抓笔、抬起、倾斜到书写姿态,{'先碰纸找到纸面(见「这次要先碰纸」),' if args.touch else ''}再让笔尖沿路径 write 走完,最后抬起停稳。"
                     f"各步的做法见系统说明「用笔写字的做法」。)")
        if args.recipe in ("none", "tools"):                          # 不给菜谱:任务 + 现场的事实;怎么抓、怎么拿、按什么顺序,一概不说
            task_text = (f"{task}\n现场:桌上平放着一支笔 object:pen —— 这个坐标系的原点在笔的中点(略高于笔杆轴线,是适合 TCP 去夹的位置),x 轴沿笔杆指向笔尖,z 轴朝上;"
                         f"笔长 {(PEN['nib_x'] - PEN['back']) * 1000:.0f} mm,笔杆粗 {PEN['radius'] * 2000:.0f} mm,笔尖在笔杆轴线上、离笔的中点 {PEN['nib_x'] * 1000:.0f} mm,是软的(压进纸面几毫米就有 1–3 N 的笔压)。"
                         f"纸是 surface:paper,平铺在桌上。\n要写的笔画已经排好,登记成了路径 write:它是【笔尖】在 surface:paper 下要走的折线,落笔的深度、每一笔之间的抬笔都已经含在里面,"
                         f"笔尖沿它走完,字就写好了。\n怎么抓笔、怎么拿、按什么顺序做,都由你决定。要求:只有笔尖碰纸(笔杆、手指不能碰到纸和桌面);写完后笔留在手里,笔尖抬离纸面 5 cm 以上并停稳。")
        out = Path(args.out or f"results/write/{time.strftime('%m%d_%H%M%S')}_{args.source}")
        res = run(cfg, content, args.source, llm, out, task_text)
    except QuotaExhausted as e:
        print(f"Gemini 限额用完:{str(e)[:200]}")
        return 3
    print(f"结果在 {out}/")
    return 0 if res["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
