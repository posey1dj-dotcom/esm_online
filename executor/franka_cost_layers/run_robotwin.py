#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RoboTwin 2.0 的长程任务,在本项目的 MuJoCo 场景里重建(FR3 单臂 + Franka Hand),接到「大模型写代价规格 → MPPI → 力矩执行器」流程上。

    MUJOCO_GL=egl .venv/bin/python run_robotwin.py --source oracle                     # 手写规格:只用来验证重建的场景做得通,不给大模型看
    MUJOCO_GL=egl .venv/bin/python run_robotwin.py --model gemini-flash-lite-latest    # Gemini 在环,无示教,一句话下达完整任务
    --tasks stack_blocks_three,blocks_ranking_rgb,blocks_ranking_size   --seeds 0,1,2   --device cuda:0   --out results/robotwin/…

重建的是什么:
    · 布局:照 RoboTwin/envs/<任务>.py 的 load_actors 重写(同样的取值范围、同样的拒绝条件),用 --seeds 给的种子取样。
    · 判定:照同一个文件的 check_success 重写,在回合【结束时】核对;「过程中是否曾经满足」另记一行(RoboTwin 评测是每步核对、一满足就结束)。
    · 坐标:RoboTwin 世界系(x 朝右,y 朝前,桌面 z = 0.74)→ FR3 基座系:x_b = y_rt + 0.50,y_b = -x_rt,z_b = z_rt - 0.74 + 桌面高度。
      所以 RoboTwin 的「左」是基座 +y,「从左到右」是基座 y 递减;surface:table 的原点取 RoboTwin 的桌面中心。
和原版不一样的地方(汇报结果时要带上):单臂 FR3 代替双臂 aloha(夹爪最大开度 8 cm);MuJoCo 代替 SAPIEN;方块之间摩擦系数 1.0、
    方块和桌面 0.3(原版都是 0.5);方块质量按密度 1000 kg/m³ 算;没有相机,物体位姿每个窗口直接给大模型(全部可见)。
大模型看到的只有:cost_layers.llm 的系统提示(和别的任务完全一样)+ 下面每个任务的一句话说明 + 每个窗口的实测状态和物体坐标系。没有示教,没有分步指令。
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import time
from pathlib import Path

import numpy as np

import run_llm
from cost_layers.config import make_loop
from cost_layers.llm import cost_llm_model, make_llm, SYSTEM_PROMPT, Gemini, QuotaExhausted
from cost_layers.robot import TABLE_Z
from run_llm import SPEED, chk, reach_term
from cost_layers.sim import rot_log

X0 = 0.50                                                            # RoboTwin 的 y = 0 落在基座系 x = X0
RT_TABLE_Z = 0.74
TABLE = (np.eye(3), np.array([X0, 0.0, TABLE_Z]))                    # surface:table:原点在 RoboTwin 的桌面中心,轴和基座平行
TRANSIT_Z = TABLE_Z + 0.22                                           # 手写对照搬运时方块中心的高度(高过叠起来的三块)
COLORS = {"red": [0.9, 0.1, 0.1, 1.0], "green": [0.1, 0.75, 0.2, 1.0], "blue": [0.15, 0.3, 0.95, 1.0]}
ZH = {"red": "红色", "green": "绿色", "blue": "蓝色"}


def rt2base(x_rt: float, y_rt: float, z_above_table: float = 0.0) -> np.ndarray:
    return np.array([y_rt + X0, -x_rt, TABLE_Z + z_above_table])


def rand_xy(rng, xlim, ylim):
    """envs/utils/rand_create_actor.py 的 rand_pose(ylim_prop=True)里取 x、y 的那部分。"""
    x, y = rng.uniform(*xlim), rng.uniform(*ylim)
    while abs(x) < 0.15 and y > 0:
        y = rng.uniform(ylim[0], 0)
    return np.array([x, y])


def sample_blocks(rng, n: int, keep_out: float, reject_sorted: bool):
    """三个方块的 (x_rt, y_rt, 转角)。keep_out:离 (0, -0.1) 的距离平方下限;reject_sorted:开局就已经排好的布局重取(两个排序任务)。"""
    while True:
        poses = []
        for _ in range(n):
            while True:
                xy, yaw = rand_xy(rng, [-0.28, 0.28], [-0.08, 0.05]), rng.uniform(-0.75, 0.75)
                if abs(xy[0]) >= 0.05 and np.sum((xy - [0, -0.1]) ** 2) >= keep_out and all(np.sum((xy - p[:2]) ** 2) >= 0.01 for p in poses):
                    break
            poses.append(np.array([xy[0], xy[1], yaw]))
        a, b, c = (p[:2] for p in poses)
        if reject_sorted and np.all(np.abs(a - b) < [0.12, 0.03]) and np.all(np.abs(b - c) < [0.12, 0.03]) and a[0] < b[0] < c[0]:
            continue
        return poses


def cube(pose_rt, half: float, rgba) -> dict:
    return {"pos": rt2base(pose_rt[0], pose_rt[1], half).tolist(), "half": float(half), "yaw": float(pose_rt[2]), "mass": float(1000.0 * (2 * half) ** 3),
            "rgba": [float(v) for v in rgba]}


def live_frames(names):
    import mujoco

    def live(cl):
        out = {}
        for n in names:
            b = mujoco.mj_name2id(cl.m, mujoco.mjtObj.mjOBJ_BODY, n)
            out[f"object:{n}"] = (cl.d.xmat[b].reshape(3, 3).copy(), cl.d.xpos[b].copy())
        return out
    return live


def block_xyz(log, i: int) -> np.ndarray:
    """第 i 个方块中心的轨迹 (T, 3)。qpos:7 个关节 + 2 根手指 + 每个方块 7 个。"""
    return log["qpos"][:, 9 + 7 * i: 12 + 7 * i]


def ever(mask) -> str:
    return "曾经满足" if bool(np.any(mask)) else "从未满足"


# ───────────────────────────────────────────────────────────── 手写对照:逐个「抓 → 抬 → 平移 → 放 → 松开 → 抬起」
def pick_place_oracle(order, target_of, final_z: float = TABLE_Z + 0.25):
    """order:物体名字的顺序;target_of(名字, s, memo) → 放下时方块中心该在的位置(基座系)。只用来验证场景做得通。"""
    def oracle(s, memo):
        ph = memo.setdefault("phase", 0)
        ez = s["R0"].T @ np.array([0.0, 0.0, 1.0])                   # 基座 z 轴在 start_tool 下的表示:绕它转就是绕竖直轴转
        ori = lambda yaw: {"id": "ori", "level": "tcp_motion", "attr": "ori", "frame": "start_tool", "axes": ["rx", "ry", "rz"], "mode": "target",
                           "target": (yaw * ez).tolist(), "sigma": 0.02, "weight": 5}
        yaw_now = float(rot_log(s["R0"].T @ s["R"]) @ ez)
        reach = lambda p, v, yaw, **kw: {"terms": [reach_term(p, sigma=0.004, weight=3, t_ramp=0.4), SPEED(v), ori(yaw)], "done": False, **kw}
        near = lambda p, yaw, tol=0.005: np.linalg.norm(s["p"] - p) < tol and np.linalg.norm(s["v"][:3]) < 0.01 and abs(yaw_now - yaw) < 0.03
        i, sub = divmod(ph, 8)
        if i >= len(order):
            top = np.array([memo["last"][0], memo["last"][1], final_z])
            return {**reach(top, 0.20, 0.0), "intent": "全部放好,抬起", "done": bool(near(top, 0.0, 0.008))}
        name = order[i]
        if sub == 0:                                                  # 记下方块位置和转角(方块四重对称,取 ±45° 以内的那个)
            R, p = s["frames"][f"object:{name}"]
            memo["c0"], memo["yaw"] = p.copy(), float((math.atan2(R[1, 0], R[0, 0]) + math.pi / 4) % (math.pi / 2) - math.pi / 4)
            memo["phase"] = ph = ph + 1; sub = 1
        c0, yaw = memo["c0"], memo["yaw"]
        up0 = np.array([c0[0], c0[1], TRANSIT_Z])
        if sub == 1:
            if near(up0, yaw, 0.008):
                memo["phase"] = ph = ph + 1; sub = 2
            else:
                return {**reach(up0, 0.25, yaw, gripper={"width": 0.08}), "intent": f"张爪,到 {name} 上方并对准转角"}
        if sub == 2:
            if near(c0, yaw, 0.004):
                memo["phase"] = ph = ph + 1; sub = 3
            else:
                return {**reach(c0, 0.10, yaw), "intent": f"下到 {name} 中心"}
        if sub == 3:
            if s["gripper"]["force"] > 15.0 and s["gripper"]["target_width"] < 0.01:
                memo["phase"] = ph = ph + 1; sub = 4
            else:
                return {**reach(c0, 0.05, yaw, gripper={"width": 0.0, "force": 20.0}), "intent": f"合爪夹 {name}"}
        if sub == 4:
            if near(up0, yaw, 0.008):
                memo["tgt"] = np.asarray(target_of(name, s, memo), dtype=float)
                memo["phase"] = ph = ph + 1; sub = 5
            else:
                return {**reach(up0, 0.15, yaw), "intent": f"抬起 {name}"}
        tgt = memo["tgt"]
        up1 = np.array([tgt[0], tgt[1], TRANSIT_Z])
        if sub == 5:
            if near(up1, 0.0, 0.006):
                memo["phase"] = ph = ph + 1; sub = 6
            else:
                return {**reach(up1, 0.25, 0.0), "intent": f"把 {name} 移到放置点上方,转角回正"}
        down = tgt + [0, 0, 0.003]                                    # 离支撑面 3 mm 松开
        if sub == 6:
            if near(down, 0.0, 0.004):
                memo["phase"] = ph = ph + 1; sub = 7
            else:
                return {**reach(down, 0.08, 0.0), "intent": f"下放 {name}"}
        if s["gripper"]["width"] > 0.07 and s["gripper"]["target_width"] > 0.07:
            memo["last"] = tgt.copy()
            memo["phase"] = ph + 1
            return {**reach(up1, 0.20, 0.0), "intent": f"{name} 已松开,抬起"}
        return {**reach(down, 0.05, 0.0, gripper={"width": 0.08}), "intent": f"松开 {name}"}
    return oracle


COMMON = ("【场景】这是 RoboTwin 2.0 的任务,场景按原任务的随机布局重建,由这一台 FR3 单臂完成。桌面是 surface:table(原点在桌面中心,z 轴朝上,x、y 轴和基座平行)。"
          "站在机械臂的位置朝桌子看:基座 +x 是前方,基座 +y 是左,基座 -y 是右。每个方块有自己的坐标系 object:名字(原点在方块中心;方块平放在桌面上,绕竖直轴有随机转角,"
          "它的 x、y 轴沿方块的边)。夹爪最大张开 8 cm。")
ENDING = "全部完成后松开夹爪,把 TCP 抬到离桌面 20 cm 以上并停稳,然后结束。"


# ───────────────────────────────────────────────────────────── 三个任务
def task_stack_blocks_three(seed: int) -> dict:
    """envs/stack_blocks_three.py:三个 5 cm 方块,红在下、绿在中、蓝在上。"""
    rng = np.random.RandomState(seed)
    h, names = 0.025, ["red", "green", "blue"]
    poses = sample_blocks(rng, 3, keep_out=0.0225, reject_sorted=False)
    spot = rt2base(0.0, -0.13, h)                                    # 原任务规定的堆叠位置(block1_target_pose)

    def check(log, c):
        b = [block_xyz(log, i) for i in range(3)]
        eps = np.array([0.025, 0.025, 0.012])
        on = lambda top, bot: np.all(np.abs(top - (bot + [0, 0, 2 * h])) < eps, axis=1)
        g_on_r, b_on_g, opened = on(b[1], b[0]), on(b[2], b[1]), log["grip"][:, 0] > 0.07
        d = lambda top, bot: (top[-1] - bot[-1] - [0, 0, 2 * h]) * 1000
        return [chk("绿块在红块正上方(水平 25 mm、高度 12 mm 以内)", f"偏差 {np.round(d(b[1], b[0]), 1).tolist()} mm", g_on_r[-1]),
                chk("蓝块在绿块正上方(水平 25 mm、高度 12 mm 以内)", f"偏差 {np.round(d(b[2], b[1]), 1).tolist()} mm", b_on_g[-1]),
                chk("夹爪最后是张开的(开度 > 7 cm)", f"{log['grip'][-1, 0] * 100:.1f} cm", opened[-1]),
                chk("(仅记录,不计入成败)原版判定在过程中", ever(g_on_r & b_on_g & opened), True)]

    oracle = pick_place_oracle(names, lambda n, s, m: spot if n == "red" else s["frames"][f"object:{names[names.index(n) - 1]}"][1] + [0, 0, 2 * h])
    text = (COMMON + "\n【任务】桌上有三个边长 5 cm 的方块:红色 object:red、绿色 object:green、蓝色 object:blue。把三个方块移到桌面中央并叠成一摞:"
            "红色在最下面,绿色叠在红色上,蓝色叠在绿色上。原任务规定的堆叠位置在 surface:table 坐标 (-0.13, 0) 处(开局时它周围 15 cm 以内没有方块)。"
            "判定:绿块中心在红块中心正上方 5 cm(水平误差 2.5 cm、高度误差 1.2 cm 以内),蓝块中心同样在绿块中心正上方 5 cm。" + ENDING)
    return {"text": text, "max_windows": 200, "check": check, "oracle": oracle, "scene": {"cubes": {n: cube(poses[i], h, COLORS[n]) for i, n in enumerate(names)}},
            "frames": {"surface:table": TABLE}, "live_frames": live_frames(names), "meta": {"poses_rt": [p.tolist() for p in poses], "half": [h] * 3}}


def ranking_check(log, order, labels):
    """envs/blocks_ranking_*.py 的 check_success:order 是从左到右该有的方块下标。RoboTwin 的 x(左右)是基座 -y,y(前后)是基座 x。"""
    b = [block_xyz(log, i) for i in order]
    lr = [-p[:, 1] for p in b]                                       # RoboTwin 的 x
    fb = [p[:, 0] for p in b]                                        # RoboTwin 的 y
    adj = lambda i, j: (np.abs(lr[i] - lr[j]) < 0.13) & (np.abs(fb[i] - fb[j]) < 0.03)
    a01, a12, sorted_ = adj(0, 1), adj(1, 2), (lr[0] < lr[1]) & (lr[1] < lr[2])
    opened = log["grip"][:, 0] > 0.07
    gap = lambda i, j: f"左右 {abs(lr[i][-1] - lr[j][-1]) * 100:.1f} cm,前后 {abs(fb[i][-1] - fb[j][-1]) * 100:.1f} cm"
    return [chk(f"{labels[0]}和{labels[1]}相邻(左右间距 < 13 cm,前后相差 < 3 cm)", gap(0, 1), a01[-1]),
            chk(f"{labels[1]}和{labels[2]}相邻(左右间距 < 13 cm,前后相差 < 3 cm)", gap(1, 2), a12[-1]),
            chk(f"从左到右依次是 {'、'.join(labels)}", "基座 y(左为正):" + "、".join(f"{-v[-1]:+.3f}" for v in lr), sorted_[-1]),
            chk("夹爪最后是张开的(开度 > 7 cm)", f"{log['grip'][-1, 0] * 100:.1f} cm", opened[-1]),
            chk("(仅记录,不计入成败)原版判定在过程中", ever(a01 & a12 & sorted_ & opened), True)]


ROW = ("排成一排的意思是:沿左右方向(基座 y)排开、前后方向(基座 x)对齐。原任务把这一排放在靠近机械臂一侧的空位:surface:table 坐标 x 在 -0.20 到 -0.10 之间"
       "(三块取同一个 x)、中间那块在 y = 0 附近,相邻两块中心相隔 8–10 cm。判定:相邻两块中心的左右间距小于 13 cm、前后相差小于 3 cm,并且从左到右的顺序正确。")


def task_blocks_ranking_rgb(seed: int) -> dict:
    """envs/blocks_ranking_rgb.py:三个同样大的方块(边长 3–5 cm),从左到右排成 红、绿、蓝。"""
    rng = np.random.RandomState(seed)
    names = ["red", "green", "blue"]
    poses = sample_blocks(rng, 3, keep_out=0.01, reject_sorted=True)
    h = float(rng.uniform(0.015, 0.025))
    y_row = float(rng.uniform(-0.2, -0.1))
    tx = [float(rng.uniform(-0.09, -0.08)), float(rng.uniform(-0.01, 0.01)), float(rng.uniform(0.08, 0.09))]
    targets = {n: rt2base(tx[i], y_row, h) for i, n in enumerate(names)}
    text = (COMMON + f"\n【任务】桌上有三个边长 {2 * h * 100:.1f} cm 的方块:红色 object:red、绿色 object:green、蓝色 object:blue。"
            "把它们从左到右按 红、绿、蓝 的顺序排成一排。" + ROW + ENDING)
    return {"text": text, "max_windows": 200, "check": lambda log, c: ranking_check(log, [0, 1, 2], ["红", "绿", "蓝"]),
            "oracle": pick_place_oracle(names, lambda n, s, m: targets[n]),
            "scene": {"cubes": {n: cube(poses[i], h, COLORS[n]) for i, n in enumerate(names)}},
            "frames": {"surface:table": TABLE}, "live_frames": live_frames(names),
            "meta": {"poses_rt": [p.tolist() for p in poses], "half": [h] * 3, "targets_rt": [[x, y_row] for x in tx]}}


def task_blocks_ranking_size(seed: int) -> dict:
    """envs/blocks_ranking_size.py:三个大小不同的方块(边长约 6.3 / 5.1 / 3.9 cm,颜色随机),从左到右按 大、中、小 排成一排。
    名字 a / b / c 和大小的对应关系是打乱的,大小只在任务说明里用数字给出。"""
    rng = np.random.RandomState(seed)
    colors = [[float(rng.random_sample()), float(rng.random_sample()), float(rng.random_sample()), 1.0] for _ in range(3)]
    halves = [float(rng.uniform(0.03, 0.033)), float(rng.uniform(0.024, 0.027)), float(rng.uniform(0.018, 0.021))]   # 大、中、小
    poses = sample_blocks(rng, 3, keep_out=0.01, reject_sorted=True)
    y_row = float(rng.uniform(-0.2, -0.1))
    tx = [float(rng.uniform(-0.1, -0.09)), float(rng.uniform(0.01, 0.02)), float(rng.uniform(0.08, 0.09))]
    perm = [int(v) for v in rng.permutation(3)]                       # 第 j 个名字(a / b / c)对应第 perm[j] 号方块(0 大 1 中 2 小)
    names = ["block_a", "block_b", "block_c"]
    idx_of_size = [perm.index(k) for k in range(3)]                   # 大、中、小 分别是第几个名字
    targets = {names[idx_of_size[k]]: rt2base(tx[k], y_row, halves[k]) for k in range(3)}
    sizes = ",".join(f"object:{names[j]} 边长 {2 * halves[perm[j]] * 100:.1f} cm" for j in range(3))
    text = (COMMON + f"\n【任务】桌上有三个大小不同的方块:{sizes}。把它们从左到右按 从大到小 的顺序排成一排(最大的在最左边)。" + ROW + ENDING)
    order = [names[idx_of_size[2]], names[idx_of_size[1]], names[idx_of_size[0]]]   # 原任务的演示顺序:先放小的
    return {"text": text, "max_windows": 200, "check": lambda log, c: ranking_check(log, idx_of_size, ["大块", "中块", "小块"]),
            "oracle": pick_place_oracle(order, lambda n, s, m: targets[n]),
            "scene": {"cubes": {names[j]: cube(poses[perm[j]], halves[perm[j]], colors[perm[j]]) for j in range(3)}},
            "frames": {"surface:table": TABLE}, "live_frames": live_frames(names),
            "meta": {"poses_rt": [p.tolist() for p in poses], "half": halves, "names_large_medium_small": [names[i] for i in idx_of_size],
                     "targets_rt": [[x, y_row] for x in tx]}}


BUILDERS = {"stack_blocks_three": task_stack_blocks_three, "blocks_ranking_rgb": task_blocks_ranking_rgb, "blocks_ranking_size": task_blocks_ranking_size}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=",".join(BUILDERS))
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--source", choices=["llm", "oracle"], default="llm")
    ap.add_argument("--model", default=cost_llm_model(), help="代价生成模型；默认读取项目 COST_LLM_MODEL；gpt-* 使用官方 OpenAI")
    ap.add_argument("--min-interval", type=float, default=0.0, help="两次调用之间至少隔多少秒")
    ap.add_argument("--timeout", type=float, default=180.0, help="单次调用的超时(带推理的模型一次可能要几十秒)")
    ap.add_argument("--max-windows", type=int, default=None, help="每个回合最多多少个 0.5 s 窗口(默认 200)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    out = args.out or Path(__file__).parent / "results" / "robotwin" / f"{time.strftime('%Y%m%d_%H%M%S')}_{args.source if args.source == 'oracle' else args.model}"
    out.mkdir(parents=True, exist_ok=True)
    run_llm.make_loop = functools.partial(make_loop, device=args.device)
    llm = make_llm(args.model, min_interval=args.min_interval, timeout_s=args.timeout) if args.source == "llm" else None
    if llm:
        (out / "system_prompt.txt").write_text(SYSTEM_PROMPT, encoding="utf-8")
    results = []
    try:
        for tname in [t.strip() for t in args.tasks.split(",") if t.strip()]:
            for seed in [int(s) for s in args.seeds.split(",")]:
                name = f"{tname}_seed{seed}"

                def build(tname=tname, seed=seed):
                    task = BUILDERS[tname](seed)
                    if args.max_windows:
                        task["max_windows"] = args.max_windows
                    return task
                run_llm.TASKS[name] = build
                t0 = time.time()
                r = run_llm.run_task(name, args.source, llm, "zero", out, model=args.model if llm else "")
                r.update({"robotwin_task": tname, "seed": seed, "wall_s": time.time() - t0, "meta": BUILDERS[tname](seed)["meta"]})
                (out / f"{name}.json").write_text(json.dumps(r, ensure_ascii=False, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)),
                                                  encoding="utf-8")
                results.append(r)
                (out / "summary.json").write_text(json.dumps([{k: v for k, v in x.items() if k != "records"} for x in results], ensure_ascii=False, indent=1,
                                                             default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")
    except QuotaExhausted as e:
        print(f"\nGemini 的限额 / 余额用完,停止:{str(e)[:200]}")
    print(f"\n=== 汇总({args.source}" + (f",模型 {args.model},共调用 {llm.calls} 次" if llm else "") + ") ===")
    for r in results:
        bad = ";".join(c["label"] for c in r["checks"] if not c["ok"])
        print(f"  {r['task']:<28} {'成功' if r['success'] else '失败'}  窗口 {r['windows']:>3}  自报 done {str(r['claimed_done']):<5}  整份被拒 {r['specs_rejected']:>2}  "
              f"用时 {r['wall_s'] / 60:.1f} min" + (f"  未过:{bad}" if bad else ""))
    print(f"\n记录在 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
