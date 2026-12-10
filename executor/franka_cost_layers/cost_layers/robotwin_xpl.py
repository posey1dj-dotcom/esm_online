# -*- coding: utf-8 -*-
"""RoboTwin 2.0 官方评测(XPolicyLab,aloha-agilex 双臂)上的闭环(2026-10-23):和 RoboDojo 版(cost_layers.robodojo)同一套循环 / 双臂碰头,
只换了被控对象的运动学和夹爪换算。

    规格(LLM)→ MPPI(每个规划周期 DT_ACTION 秒)→ q_ref → RoboTwin take_action(qpos:原版用 TOPP 插值走到这个关节目标,一条动作算一步)
                                                   ← 官方观测:三路 RGB + 相机内外参、两臂关节(驱动目标)、夹爪指令值、link6 位姿

和 RoboDojo 的差别:
    · aloha-agilex 的两条臂是 ARX5(fl_* / fr_* 两套关节),运动学镜像从 RoboTwin 自带的 URDF 里把一条臂的链拆出来建(load_aloha_arm),
      TCP 取 link6 沿 x 0.12 m(和 RoboTwin 的 get_*_tcp_pose / gripper_bias 一致)。
    · 夹爪 0–1 指令 → 每指目标 -0.01 + 0.055 × 指令(gripper_scale [-0.01, 0.045]),全开两指相距 9 cm。
    · 官方观测里没有手指实际开度,只有指令值:fingers 按指令换算,所以 tcp_state 判断不出「夹住了」,这件事交给大脑那边的感知核对。
    · 时间按「步」算:评测每局有动作条数上限(_eval_step_limit.yml,400–1700),每条动作原版都用 TOPP 走到位;大模型思考时评测端在等,不耗步数。
"""
from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .robodojo import RoboDojoLoop, X5_SIGMA_DQ, load_arm_urdf

ROBOTWIN_ROOT = Path(os.environ.get("ROBOTWIN_PATH", "~/RoboTwin")).expanduser()
ALOHA_URDF = ROBOTWIN_ROOT / "assets" / "embodiments" / "aloha-agilex" / "urdf" / "arx5_description_isaac.urdf"
ALOHA_TCP = 0.12                    # link6 → TCP(RoboTwin 的 gripper_bias)
ALOHA_FINGER_MAX = 0.045            # 每指最大目标(gripper_scale 上限;URDF 行程 0.04765)
ALOHA_GRIP_LO, ALOHA_GRIP_HI = -0.01, 0.045
PREFIX = {"left": "fl_", "right": "fr_"}
DT_ACTION = 0.1                     # 一条动作对应的规划时长(秒):TOPP 会全速走到位,所以这只决定一步迈多大(TCP 限速 0.8 m/s → 每步最多 8 cm)


def aloha_arm_urdf(arm: str, out_dir: Path | None = None) -> Path:
    """从 aloha-agilex 的整机 URDF 里取出一条臂(<前缀>base_link → link1…link8),去掉前缀,只留惯量(不要网格:镜像只做运动学)。"""
    pre = PREFIX[arm]
    out_dir = Path(out_dir or Path.home() / ".cache" / "brainary_robotwin")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"aloha_{arm}_arm.urdf"
    if out.exists() and out.stat().st_mtime >= ALOHA_URDF.stat().st_mtime:
        return out
    root = ET.parse(ALOHA_URDF).getroot()
    keep_links = {f"{pre}base_link"} | {f"{pre}link{i}" for i in range(1, 9)}
    new = ET.Element("robot", {"name": f"aloha_{arm}_arm"})
    for ln in root.findall("link"):
        if ln.get("name") in keep_links:
            el = ET.SubElement(new, "link", {"name": ln.get("name")[len(pre):]})
            inert = ln.find("inertial")
            if inert is not None:
                el.append(inert)
    for j in root.findall("joint"):
        n = j.get("name")
        if not (n.startswith(pre) and n[len(pre):].startswith("joint")):
            continue
        j.set("name", n[len(pre):])
        j.find("parent").set("link", j.find("parent").get("link")[len(pre):])
        j.find("child").set("link", j.find("child").get("link")[len(pre):])
        for mm in j.findall("mimic"):
            j.remove(mm)
        new.append(j)
    ET.ElementTree(new).write(out, encoding="utf-8", xml_declaration=True)
    return out


def load_aloha_arm(arm: str, q_min=None, q_max=None, dq_max=None, timestep: float = DT_ACTION):
    return load_arm_urdf(aloha_arm_urdf(arm), ALOHA_TCP, q_min, q_max, dq_max, timestep)


def width_of_grip(val: float) -> float:
    """0–1 夹爪指令 → 两指间距(米)。"""
    return max(0.0, 2.0 * (ALOHA_GRIP_LO + float(val) * (ALOHA_GRIP_HI - ALOHA_GRIP_LO)))


class RoboTwinArmLoop(RoboDojoLoop):
    FINGER_MAX, GRIP_LO, GRIP_HI = ALOHA_FINGER_MAX, ALOHA_GRIP_LO, ALOHA_GRIP_HI
    H_SECONDS = 0.6

    def arm_loader(self, a: dict):
        return lambda: load_aloha_arm(self.arm, a.get("q_min"), a.get("q_max"), a.get("dq_max"), timestep=self.dt_sim)

    def tcp_state(self) -> dict:
        """没有手指实测:开度按指令算;「夹着东西」交给大脑用感知核对(force 恒为 0)。"""
        tgt = width_of_grip(self._grip_val)
        w = width_of_grip(float(self.world["arms"][self.arm]["grip_val"]))
        return {"force": self.F_filt.copy(), "contact": False, "gripper": {"width": w, "force": 0.0, "target_width": tgt}}


def make_robotwin_loop(arm: str, info: dict, config: str = "tuned", **kw) -> RoboTwinArmLoop:
    from .config import CONFIGS
    c = CONFIGS[config]
    mppi = {**c["mppi"], "sigma_dq": X5_SIGMA_DQ, **(kw.pop("mppi_kwargs", None) or {})}
    exe = {**c["exe"], **(kw.pop("executor_kwargs", None) or {})}
    return RoboTwinArmLoop(arm, info, mppi_kwargs=mppi, executor_kwargs=exe, **{**c["loop"], **kw})
