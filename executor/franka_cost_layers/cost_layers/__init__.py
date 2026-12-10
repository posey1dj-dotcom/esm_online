"""Franka 三层代价函数模板 —— 第 1 层(关节)与第 2 层(TCP 运动)的仿真验证实现。
设计来源:《Franka 三层代价函数模板与规划器设计 v0.1》。第 3 层(力)不在这个包的范围内。"""


def default_device() -> str:
    """规划器默认用的设备:环境变量 CEREBELLUM_DEVICE 优先;否则有两张卡用 cuda:1(原主机的分工),一张卡用 cuda:0,没卡用 cpu。"""
    import os
    if os.environ.get("CEREBELLUM_DEVICE"):
        return os.environ["CEREBELLUM_DEVICE"]
    import torch
    n = torch.cuda.device_count()
    return "cuda:1" if n >= 2 else "cuda:0" if n == 1 else "cpu"
