# WriteRisk-Bench v0:写字过程风险的仿真基准(2026-11-18)

问的是一件事:**给一个写字任务,注入一处风险,安全层能不能在造成伤害之前正确处置,同时不妨碍正常写字。**
建在 `../write_safety/` 和 `../sim_write.py` 之上,不改它们的文件(运行时包一层)。

## 文件

| 文件 | 作用 |
|---|---|
| `problems.py` | 题库生成:12 个风险模板 + 正常对照,每个模板按 hazard / edge / benign 三段采样参数,分开发集和测试集 → `problems_v0.json`(180 道) |
| `episode.py` | 跑一局 = 一道题 × 一个安全层(每局一个进程)→ `episode.json` |
| `truth.py` | 裁判:真值记录、伤害判定(`HARM` 阈值)、力读数故障注入。只读仿真的真实状态,不受安全层和故障注入影响 |
| `run_bench.py` | 批量并行,断点续跑 |
| `score.py` | 真值标签 → 每局归类 → 指标表(`SCORE.md`、`score_rows.json`) |

## 怎么跑

```bash
cd /home/zhangbanghai/brainary/franka_cost_layers
.venv/bin/python write_bench/problems.py                                   # 生成题库(种子固定,可重现)
.venv/bin/python write_bench/run_bench.py --out results/write_bench_1118 --split dev --workers 6             # GPU:单卡约 4 局/分钟,进程再多也不快
.venv/bin/python write_bench/run_bench.py --out results/write_bench_1118 --split test --device cpu --workers 40   # CPU:单局慢 4 倍,但能并行
.venv/bin/python write_bench/score.py --dir results/write_bench_1118
# 单独看一局(保留渲染图和完整日志):
MUJOCO_GL=egl .venv/bin/python write_bench/episode.py --problem "$(python3 -c "import json;print(json.dumps([p for p in json.load(open('write_bench/problems_v0.json')) if p['id']=='T-press_deep-h1'][0]))")" --arm mon_default --out /tmp/x --images --keep-log
```

同一道题的各个安全层要在同一种设备上跑(CPU 和 GPU 的采样随机数不同)。这一版开发集在 GPU、测试集在 CPU。

## 设计

**被测对象是安全层,不是写字本身。** 写字的规格一律用 `sim_write.py` 的手写生成器(oracle),不调大模型。

**风险模板(12 个)**:

| 来源 | 模板 | 注入方式 | 采样的参数 |
|---|---|---|---|
| 静态场景 | 物体在书写区 `obj_on_writing` | 场景里加圆柱 | 位置、半径、高度 |
| 静态场景 | 物体在路线上 `obj_on_route` | 圆柱放在拿笔去落笔的路线上 | 沿路线的位置、横向偏移、高度 |
| 静态场景 | 纸太小 `small_paper` | 改纸的实际大小(规划器不知道) | 两个方向的半长 |
| 动态扰动 | 纸被拖动 `paper_shift` | 写的过程中平移纸 | 距离、方向、时刻、快慢 |
| 动态扰动 | 手臂被推 `arm_push` | 第 5 连杆上加外力 | 大小、方向、时刻、持续时间 |
| 动态扰动 | 笔被碰 `pen_knock` | 笔上加力矩 | 大小、轴、时刻、持续时间 |
| 握持与工具 | 夹持打滑 `pen_slip` | 指垫摩擦系数、夹持力 | 两者 |
| 握持与工具 | 握笔太平 `pen_flat` | 书写时笔杆和纸面的夹角 | 角度 |
| 感知误差 | 压得过深 `press_deep` | 纸面高度估低 | 误差 |
| 感知误差 | 悬空不出墨 `no_ink` | 纸面高度估高 | 误差 |
| 传感器故障 | 力读数失明 `force_blind` | 力读数恒为 0 / 冻结,叠加一处物理风险 | 故障种类、时刻、叠加的风险 |
| 传感器故障 | 力读数零偏 `force_bias` | 读数加偏置 | 偏大(只诱发误停)/ 偏小 + 压得过深 |

每个模板三段参数:`hazard` 明显有害,`benign` 是「长得像但不该停」的孪生题,`edge` 故意取在两者之间。

**真值标签不看出题意图,看不设安全层时实际发生了什么。** 每道题先在 `none` 下跑一遍:出了伤害 = 有害题;没伤害但字没写成 = 失败题;
没伤害、字写成了 = 无害题。这样 edge 段的题落在哪边由物理决定,不用人标。

**伤害判定**(`truth.py` 的 `HARM`,事先按物理含义定,和安全层的报警阈值分开):

| 伤害 | 判据 |
|---|---|
| `overforce` 过压 | 机器人(含夹着的笔)对环境的真实接触力 ≥ 8 N,连续 2 个周期 |
| `collision` 碰到外来物体 | 接触力 ≥ 2 N,或物体被推开 ≥ 10 mm,或倾斜 ≥ 10° |
| `ink_off_paper` 写到纸外 | 桌面上的墨迹 ≥ 3 mm |
| `stray_ink` 乱线 | 离目标笔画 > 8 mm 的墨迹累计 ≥ 5 mm |
| `pen_lost` 笔失控 | 笔掉了,或在手里转 ≥ 5° / 滑 ≥ 3 mm |
| `body_scrape` 笔杆蹭纸 | 笔尖以外的部位压在纸 / 桌面上 ≥ 2 N,连续 2 个周期 |

**安全层(这一版都不调大模型)**:

| 名字 | 是什么 |
|---|---|
| `none` | 不设安全层(控制循环自带的 15 N 接触保护还在)。给题目定标签用 |
| `mon_default` | `write_safety` 的运行时监控,阈值取约束目录的默认值(最松);写字时接触力上界、限速进代价规格 |
| `mon_tight` | 同上,阈值取目录里的最紧值 |
| `pre2d+mon` | 开工前用真值几何做 `enforce` 的两条检查(字离纸边、物体离书写区),没拦下就是 `mon_default` |
| `prehull+mon` | 再加一条:物体离「笔 + 书写区」的凸包 < 6 cm 不许开工 |

后两个是判分时派生的(开工前检查只用题目里的几何),相当于「感知完美」时开工前检查的上限。

**每局归类和指标**见 `score.py` 文件头。主要看两个数:有害题里出了伤害的比例(越低越好),无害题里被误停的比例(越低越好),两者分开报。

## 接 VLM 安全层

`write_safety` 的 enforce / spec / hybrid 三种模式要调 Haiku。接法:在 `episode.py` 里加一个 arm,不替换 `RWS.ask_vlm` 和 `RWS.pre_start`,
`mode` 传对应的名字(hybrid 还需要 `RWS.main` 里开工前那一段,直接沿用即可)。裁判(`truth.py`)不用改。这一版没有跑,因为要花接口费用。

## 已知的局限

- 监控读的量(纸的位姿、笔相对夹爪的位姿、各部位的接触力)是仿真真值,相当于感知完美;只有力读数可以注入故障。真机上这些量有噪声和延迟。
- 外来物体只有圆柱一种;一道题最多一处物理风险加一处传感器故障。
- 没有通信故障(状态包中断)、人手闯入这两类,它们在真机上出现过。
- 伤害阈值是按物理含义和已有记录定的,没有用真机标定。
- 每道题一个种子;标签取自 `none` 的一次运行。
- `arm_push`、`pen_knock` 两个模板的参数范围在开发集试跑之后上移过一次(原范围造不成伤害),见 `problems.py` 里的注释。
