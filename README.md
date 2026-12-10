# esm_online：写字监控上真机（感知 + 规则，ROS2）

把仿真里的写字监控（R39 规则 + R44 感知）搬到真机上，在线运行，同时记日志，方便找瓶颈。

## 组成

| 文件 | 作用 |
|---|---|
| `esm_online/ros2_node.py` | ROS2 节点：读相机、机器人状态和执行器发来的阶段与规格，按 10 Hz 跑感知和规则，发报警，记日志 |
| `esm_online/percep.py` | 感知（与 R44 相同的算法，几何、颜色、力的方向可在配置里改） |
| `esm_online/core.py` | 在线监控核心（与离线评测同一套规则、观测和报警逻辑，逐帧运行）、日志读写、校准 |
| `esm_online/executor_bridge.py` | 你的执行器需要发布的四样东西（开始/结束、阶段、规格） |
| `esm_online/esm/` | 规则引擎（`src/esm` 的 monitor、obs、events 三个文件的副本） |
| `tools/` | 打印标记、相机外参标定、色带颜色调参、监控阈值校准、日志回放、仿真等价性检查 |
| `config.example.yaml` | 配置模板 |

## 仓库里还有什么

| 目录 | 内容 |
|---|---|
| `executor/franka_cost_layers/` | 写字执行器：参数化运动规格 + MPPI（`cost_layers/`），仿真入口 `sim_write.py`，真机闭环 `cost_layers/real.py`（MPPI 50 Hz → UDP → libfranka 关节位置桥接程序），写字 bench（`write_bench/`）和安全检查（`write_safety/`），字体与笔画数据（`data/`）。来自服务器 `write_sim/write_sim_pkg/franka_cost_layers`，没带 `.venv` 和缓存 |
| `executor/rcs_assets/` | FR3 和 Franka Hand 的 MuJoCo 模型。运行前设 `export BRAINARY_RCS_ASSETS=<仓库路径>/executor/rcs_assets`，否则 `cost_layers/robot.py` 会去找原来的默认路径 |
| `data/sim_normals/write/` | 仿真写字正常局（无风险，`ink_L0`），人/十/土/工 各 12 局：s0–s4 来自 `results/mon_bench/wv/write`（R39 校准和留出用），s5–s11 来自 `results/mon_bench/normals_r41/write`（R41 新种子）。每局有 `trace.json`、`episode.json`、`safety.json`、`sim/`、`snaps/` |
| `data/sim_normals/online_logs/` | 上面 s0–s4 正常局经 R44 感知后转成的在线日志格式（`*.jsonl`），可直接给 `tools/calibrate_monitor.py --logs` 和 `tools/replay_log.py` 用 |

注意：
- `cost_layers/real.py` 依赖的关节位置桥接程序 `franka_joint_bridge`（C++，GELLO 遥操作用的那个）不在这个仓库里，服务器上也没找到，需要从机器人那台电脑上拿。要用接触力（`--probe` / `--touch`、监控的笔尖接触判断）必须是状态包带 `O_F_ext_hat_K` 的新版本（`franka_joint_bridge_rt`，包头 0x53544133）；旧版桥接没有力，`real.py` 会拒绝带 `tcp_force` 项的规格。
- LLM 相关脚本只读环境变量或 `~/.config/...` 里的密钥，仓库里没有任何密钥。

## 依赖

`requirements/` 里有三份：
- `executor.txt`：执行器真机运行的最少依赖（Python 3.10，torch 2.11、mujoco 3.14、numpy 2.2.6，和作者环境一致）。torch 按机器选 CUDA / CPU 版，见文件里的说明。
- `executor-freeze-py310.txt`：服务器上作者环境的完整冻结列表，出现版本问题时对照。
- `monitor.txt`：监控节点的 Python 依赖。ROS2（Humble 或更新）、`cv_bridge`、ZED ROS2 wrapper、`realsense2_camera` 用 apt 装；`opencv-contrib-python>=4.8`（需要新版 aruco 接口；apt 自带的 4.5 不够）。franka_ros2 只在标定外参、或者不用 `real_write.py` 驱动手臂时才需要。

每局监控日志（`*.jsonl` 的第一行）和 `real_write.py` 的 `run_real.json` 都记了当时代码的 git commit（`code_version`，有未提交改动时带 `+dirty`），出问题时能对上是哪一版代码。

## 真机写字：`executor/franka_cost_layers/real_write.py`

和 `sim_write.py` 同一套流程（手写规格 oracle：张爪到笔上方 → 下到抓取高度 → 合爪 → 抬起 → 倾斜到书写姿态 → [碰纸] → 沿路径写 → 抬起离开），控制换成 `RealLoop`（MPPI 50 Hz → UDP → `franka_joint_bridge` → FR3），同时把 episode 开始/结束、阶段、每份规格、机器人状态发给监控节点。

```bash
cd executor/franka_cost_layers
cp real_write.example.yaml real_write.yaml        # 逐项量准「要量」的几项:桌面、纸、笔的位置,笔尖离笔中点的距离
# 空跑(假桥接,不连机器人,不需要 ROS):
python real_write.py --config real_write.yaml --fake --esm jsonl -- --text 十 --probe --soft-k 0 --k-nib 4000
# 真机(先在机器人那边起 franka_joint_bridge;监控节点同时开着):
python real_write.py --config real_write.yaml -- --text 十 --probe --soft-k 0 --k-nib 4000
```

- `--` 后面原样交给 `sim_write.py`（字、字高、笔压、写字速度等）。真机上建议 `--probe --soft-k 0 --k-nib 4000`：`--soft-k` 是仿真力矩执行器的软轴，真机是关节位置控制，用不上；不开 `--probe` 时落笔深度按仿真的软笔尖算（约 7 mm），真机硬接触下会压出十几牛、触发接触保护（假桥接上复现过）。
- 开跑前打印几何和安全设置，按回车才开始跟随；规格里的限速和规划器的 TCP 速度上限都压到 `safety.max_speed_mps`（默认 0.10 m/s）。结束（正常、故障、Ctrl-C）时让桥接原地保持，写 `results/real/<时间>_<字>/run_real.json`（阶段时间、规划超时、接触保护、代码版本）。
- 机器人状态由执行器转发到 `/esm/robot_state`（手臂由桥接控制时 FCI 被占用，franka_ros2 连不上）；监控节点按 `config.example.yaml` 里 `robot_state` 下面那段注释改成读它，夹爪开度也从它取。
- 验证到什么程度：只在假桥接（`tools/fake_joint_bridge.py`，带假想纸面的接触力）上跑通过整套流程：六个阶段齐全、两笔都探到纸、落笔平均 1.99 N（目标 2 N）、没有触发保护；把发出的消息喂给监控节点（ROS 用桩代替）也跑通了一整局。那次空跑在 2 核 CPU 上，MPPI 采样减到 256 仍然每拍约 33 ms，跟不上 50 Hz，路径有 19% 没走到 4 mm 以内 —— 真机上规划要放在 GPU 上（看 `run_real.json` 的 `overruns`）。**没有在真机上跑过。**
- 抓笔：桥接的夹爪是二值的、读不到夹持力，这里按「发了合爪、开度停在 `gripper.held_width_range` 里 0.3 s 不变」判夹住。桥接的夹爪线程会打断 1 kHz 通信的机器上，改用独立夹爪程序（`bridge.external_gripper`）。

## 上真机的步骤

1. **准备标记**
   - 纸：`python tools/make_tags.py --width-mm 210 --height-mm 148 --out tags.png`，按 100% 打印，量一个 tag 确认是 16 mm；把输出的 `tags_mm` 填进配置。纸在桌上可以不固定（要监控纸被拖），但开始时要放在规划器以为的位置附近。
   - 笔：在笔杆上缠两圈彩色胶带（绿、品红），离抓笔中心各 3 cm；量出笔尖到中心的距离填 `pen.nib_x_m`，笔杆半径（含胶带）填 `pen.radius_m`。
2. **相机**
   - D405 装在手上，对着两指之间（D405 最近 7 cm），对齐深度到彩色：`align_depth.enable:=true`。
   - ZED 固定在能同时看到纸和 4 个 tag 的地方。R44 仿真里从正后方看会被手挡住纸，最后放在机器人侧面、仰角约 40°、距纸约 0.7 m；写字时手仍会挡住正在写的地方，墨迹主要靠 D405 看。
3. **外参标定**（要求：约 1 mm / 0.1°。仿真里 ZED 有 2 mm / 0.2° 误差时，两路相机看到的同一笔画错开约 3.5 mm）
   - `python tools/make_board.py --out board.png`，打印贴在硬板上。
   - D405（手上）：板子固定在桌上，`python tools/collect_calib.py --config config.yaml --camera d405 --out s_d405.npz`，换 15–25 个姿态各按一次回车。
   - ZED（固定）：板子固定在手上，`--camera zed --out s_zed.npz`，同样采 15–25 个姿态。
   - `python tools/solve_calib.py --samples s_d405.npz --out extrinsics.yaml`，ZED 同理。看输出的一致性（位置散布、角度）是否在 1 mm / 0.1° 左右。
4. **力的方向和接触阈值**：拿笔悬空时看 `/esm/status` 里的 `fz`，再把笔压在纸上，看 fz 往哪个方向变、变多少；`contact.sign` 填 +1（压纸时变大）或 −1，`enter_N` 取压纸变化量的一半左右。
5. **色带颜色**：先跑一局只记录（`monitor.frozen` 留空，`save_images_every: 5`），从保存的 D405 图里量出两段色带的位置，`python tools/tune_hsv.py xxx_d405.jpg --green x y w h --magenta x y w h`，把输出填进配置。
6. **执行器对接**：用 `real_write.py` 写字时已经接好（见上一节）。用别的执行器时，用 `executor_bridge.EsmPublisher` 发布开始/结束（带要写的笔画 `path_mm`，纸面坐标，和仿真的 target_mm 一样）、每次阶段切换（approach / grasp / lift / tilt / write / retreat）、每个新的规格窗口（与仿真 trace 里的 specs 同格式，含 `frames_world` 里的 `surface:paper`）。
   外参标定（第 3 步）如果用 franka_ros2 的 `O_T_EE` 采样，而写字时用的是执行器转发的 `T_ee`，两者要是同一个坐标系：`T_ee` 是规划器的 TCP（法兰 + 0.1034 m、绕 z 转 −45°），等于 Desk 里 Franka Hand 默认的末端设置；改过 Desk 的末端设置就要重新对一下。
7. **校准监控阈值**：同一个字写 8–12 局正常的（至少 4 局），只记录（`monitor.frozen` 留空）；仓库里 `data/sim_normals/` 的仿真正常局只能用来检查流程，阈值要用真机正常局；然后
   `python tools/calibrate_monitor.py --rules <R39 rules/write_十_frozen.json> --logs logs/*.jsonl --out frozen_write_十.json`
   规则是按字生成的（现有 人、十、土、工 四个字）；写别的字要先用生成流程为它生成规则。
8. **在线监控**：`monitor.frozen` 填上一步的文件，运行节点：
   `python -m esm_online.ros2_node --ros-args -p config:=config.yaml`
   报警发在 `/esm/alarm`，同时打印；每局日志在 `log_dir`。
9. **事后分析**：`python tools/replay_log.py --frozen frozen.json --log logs/xxx.jsonl --c 1.5` 换阈值重放；日志里每帧有感知是否成功、tag 个数、色带像素、各模块耗时。

## 上真机时重点看的瓶颈（仿真里已经暴露或无法验证的）

| 项目 | 仿真里的情况 | 真机上看什么 |
|---|---|---|
| 运行速度 | 感知约 0.1 s/帧（CPU），规则 < 1 ms | `/esm/status` 的 `ms_percep`；超过 0.1 s 会掉帧 |
| ZED 被手挡住 | 写字时正在写的区域基本看不到 | 墨迹靠 D405；ZED 主要用来看纸位姿 |
| 两路相机对不齐 | 外参误差 0.2° / 2 mm 时同一笔画出现两条 | 外参标定的一致性；日志里墨迹是否有平行重复线 |
| 纸位姿 | PnP 在 tag 少时会跳（p95 约 10 mm）；改用桌面平面 + 二维拟合后 p95 约 1.4 mm（默认） | `n_tags`；手挡住几个 tag；`paper.surface_z` 要量准 |
| 笔尖碰纸 | 仿真力没噪声，加了 0.3 N 噪声仍可判断 | Franka 外力估计的噪声和漂移；轻笔压时能否分出来 |
| 墨迹检测 | 仿真里是最大短板：断墨一局也没提前报（真值 21 局提前）；笔尖附近 7 mm 看不到、ZED 被手挡，墨迹中位延迟约 1 s | 真实笔迹线宽、反光、阴影；D405 能否看到笔尖后方刚写下的墨迹（可调 D405 安装角度）；`marks` 是否和真实笔画一致 |
| 色带检测 | 仿真颜色纯 | 真实光照下的颜色阈值；手指遮挡 |
| 阈值 | 现行校准取正常局单帧最大残差，感知噪声会把阈值抬高（R42：约为每帧噪声的 5–8 倍） | 校准后各规则的阈值是否大到失去意义（看 calibrate_monitor 的输出） |

## 和离线评测一致性的检查

`python tools/replay_sim.py 十` 在服务器上用仿真局检查：在线监控逐帧运行的结果，应和 R44 离线评测的校准量、每局首次报警完全一致。
