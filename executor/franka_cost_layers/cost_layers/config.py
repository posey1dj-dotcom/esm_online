# -*- coding: utf-8 -*-
"""两套配置。

DOC:全部按设计文档 v0.1 的数值和公式。
TUNED:在文档基础上改六处,第 1、2 层的闭环验证(run_validation.py)是在这套配置下通过的:
    1. 采样噪声改成多尺度:K 条样本轮流用 0.15 / 0.045 / 0.015 rad/s(文档只有 0.15 一档)
    2. 有效样本比例 0.2 → 0.05
    3. 计划交接连续:规划起点取旧计划在【新计划生效时刻】的参考,首个节点钉在那一刻的参考速度上,
       第 2 个节点提前到 40 ms(其余 4 个在 40–500 ms 均匀分布),免得钉住首节点后开头 100 ms 调不动
    4. 分层优先:固定项的 hard 限值 > 规格里的 hard 项 > 其余代价(文档是把三档系数 100 / 10 / 1 直接相加)
    5. 规划器补上执行器的跟踪偏差(实测 - 参考,低通 0.1 s;位置和姿态都补;参考速度 > 2 cm/s 或 0.1 rad/s 时
       只去掉沿运动方向的那部分 —— 那是跟踪滞后,补进去会超调 —— 垂直于运动方向的偏差照样补)
    6. 执行器零空间阻尼改成对 (dq_ref - dq),零空间刚度 10 → 40 Nm/rad(文档是 -D_n·dq、K_n = 10)
"""
TUNED_MPPI = {"sigma_scales": (1.0, 0.3, 0.1), "ess_frac": 0.05, "pin_first": True, "first_gap": 0.04}
TUNED_LOOP = {"offset_feedback": True, "offset_tau": 0.1, "offset_gate": 0.02, "offset_lateral": True, "offset_ori": True,
              "predict_start": True, "tiered": True}
TUNED_EXE = {"k_null": 40.0, "null_damp_ref": True}

CONFIGS = {
    "doc": {"mppi": {}, "loop": {}, "exe": {}},
    "tuned": {"mppi": TUNED_MPPI, "loop": TUNED_LOOP, "exe": TUNED_EXE},
}


def make_loop(config: str = "tuned", **kw):
    """按配置名建一个闭环仿真;kw 里的 mppi_kwargs / executor_kwargs 会叠加在配置之上。"""
    from .sim import ClosedLoop
    c = CONFIGS[config]
    mppi = {**c["mppi"], **(kw.pop("mppi_kwargs", None) or {})}
    exe = {**c["exe"], **(kw.pop("executor_kwargs", None) or {})}
    return ClosedLoop(mppi_kwargs=mppi, executor_kwargs=exe, **{**c["loop"], **kw})
