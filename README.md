# esm_online：写字监控上真机（感知 + 规则，ROS2）

把仿真里的写字监控（R39 规则 + R44 感知）搬到真机上，在线运行，同时记日志，方便找瓶颈。

**要搬到真机上，从 [DEPLOY.md](DEPLOY.md) 开始：装环境 → 填配置 → 标定 → 自检 → 空跑 → 只看不管 → 打开叫停。**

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

## 三相机 + 按单笔判断 + 抬笔补写（2026-12-22 新增，还没上过真机）

原来的 `ros2_node.py`（ZED + D405 + 色带）没动。新的一套给腕部 D435 + ZED 2i + ZED Mini 用：

| 文件 | 作用 |
|---|---|
| `esm_online/ros2_node3.py` | 三相机监控节点。报警照旧发 `/esm/alarm`，另外向执行器发请求 `/esm/action` |
| `esm_online/three_cams.py` | 一局的处理流程，不依赖 ROS。哪台相机看什么写在配置里：ZED Mini 看纸和墨迹，ZED 2i 看笔；D435 离笔 5–7 cm，低于最近测距，只存图 |
| `esm_online/strokes.py` | 单笔完成度：笔尖走过、相机也看得见的地方有没有墨；以及该怎么处理 |
| `esm_online/markerless.py` | 不贴色带的笔位姿 |
| `executor/franka_cost_layers/stroke_repair.py` | 执行器这一侧：抬笔保持、补写、接着写、等人 |
| `esm_online/evidence.py` | 叫停时存证据：标注图、原图、之前几秒的视频、数值 |
| `tools/preflight.py` | 上真机前自检：环境、两份配置、外参、相机话题、关节桥接。只读，不发动作 |
| `config.three_cams.example.yaml` | 配置模板，标了 CHECK 的几项上真机前要核对 |
| `tools/calibrate_strokes.py` | 用正常局标定墨迹的固定偏移，并报出会误停几局 |
| `tools/fake_monitor.py`、`tools/sim_three_cams.py`、`tools/eval_strokes.py` | 不用真机的三种测试：闭环空跑、渲染图像、离线回放 |
| `executor/franka_cost_layers/tools/send_action.py` | 机械臂等人时回答它：resume / repair / abort |

处理流程：

1. 一笔缺墨达到 10%（而且至少 3 mm 长）→ `pause`：抬笔 2 cm，保持不动。
2. 笔离开后再看一遍。墨其实在 → `resume` 接着写；确实缺 → `repair`，只补缺的那几段（两头各多写 1.5 mm），补完再看。
3. 下面几种不补，直接等人：补过一次还是没墨（换笔）、墨写在别处、纸动了、笔在手里动了、监控不回话。机械臂保持不动，最多等 `human_timeout_s`，之后放弃并抬起离开。
4. 写完最后一笔也抬 2 cm 复查一遍，通过了才离开。

一笔缺到 30% 记为这一笔失败（日志里的 `stroke_failed`），处理方式相同。`ask_vlm: true` 只是标出以后该交给大模型的情况，现在不调用任何大模型。

监控和动作一起开始：`repair.require_monitor: true` 时，执行器收不到监控的心跳就不开写；监控节点只有在用到的相机都有新图时才发心跳。写到一半监控断了，机械臂会写完，但结果里“写完后监控复查过”记为否。

### 两个演示：没墨水的笔、抓歪的笔

两个都是：监控发现 → 机械臂停住不动 → 留下当时的画面。先按 [DEPLOY.md](DEPLOY.md) 做完第 1–6 步。

监控配置 `config3.yaml`：`strokes.act: true`、`strokes.stop_only: true`（确认断墨就停，不补写）。执行器配置 `real_write.yaml`：`repair.enable: true`（`gate`、`require_monitor` 保持 true）。

**演示 1，没墨水的笔**：换上没墨的笔，照常写。
```bash
python real_write.py --config real_write.yaml -- --text 十 --probe --soft-k 0 --k-nib 4000
```
一笔缺到 10% 时抬笔 2 cm，再看一眼，确认没墨就停在那里，程序返回 4。

**演示 2，故意抓歪**：用有墨的笔，让机械臂自己抓歪 10°（0–12 可调）。
```bash
python real_write.py --config real_write.yaml --askew 10 -- --text 十 --probe --soft-k 0 --k-nib 4000
```
去抓笔时整只手绕两指连线多转 10°，夹住后再回到原来的姿态，笔在手里就歪了 10°，笔尖偏高（万一没拦住，笔尖是悬空，不会扎进纸）。监控在抬起、倾斜途中量角度，超过 `pen.max_tilt_deg`（5°）就停；倾斜到位、靠近纸之前执行器还会再问一次，没有得到“可以”就不落笔。不想改程序也可以在笔尾下面垫一块 1 cm 高的东西，效果一样。只能这样造歪：水平方向的歪会被平行夹爪夹正。

`calibrate_strokes.py` 会顺带给出 `pen.tilt_ref_deg`（笔夹正时量出来是几度），填进配置再演示。

**证据**在 `<log_dir>/<局名>_evidence/`：`alarm.jpg`（左边原图，右边标注）、`second_look.jpg`（抬笔后的确认，只有断墨有）、每台相机的原图、报警前 4 秒的 `before.mp4`、`evidence.json`。同时发到 `/esm/evidence`（路径和数值）和 `/esm/evidence/image/compressed`（标注图，可以用 rqt_image_view 看）。

**笔的方向**：监控量的是笔相对手的角度，所以手和笔一起斜着 45° 写不影响。如果笔是在手指里就斜夹着 45°，把 `pen.nib_dir_in_ee` 改成 `[0.707, 0, 0.707]`；这种夹法下仿真里量角误差约 3°（垂直夹时约 0.5°），用前先录几局正常的看角度散布。

### 上真机的顺序

1. 按 `config.three_cams.example.yaml` 摆相机、改话题名。标定两台 ZED：`python tools/collect_calib.py --config config3.yaml --camera zedmini --out s1.npz`，再 `python tools/solve_calib.py --samples s1.npz --out extrinsics.yaml`；`zed2i` 同样做一遍。
2. **只看不管**：`strokes.act: false`、`repair.enable: false`。写 8–12 局正常的，看 `/esm/status` 里 `paper_ok`、`pen_ok`、`strokes`、`ms_total` 是否正常。
3. `python tools/calibrate_strokes.py logs/*.jsonl`，把打印的 `ink_dx_mm`、`ink_dy_mm` 填进配置。正常局里还有误停就先不要往下走。
4. 仍然只看不管，用没墨的笔写几局，看日志里 `would request pause` 出现得对不对。
5. 都对了再打开：`strokes.act: true`、`repair.enable: true`。第一次手放在急停上，`safety.max_speed_mps` 降到 0.03–0.05。

```bash
python -m esm_online.ros2_node3 --ros-args -p config:=config3.yaml            # 终端 1
cd executor/franka_cost_layers && python real_write.py --config real_write.yaml -- --text 十 --probe --soft-k 0 --k-nib 4000   # 终端 2
python tools/send_action.py repair                                            # 终端 3：换好笔以后
```

### 测到什么程度（全部是仿真，2026-12-22）

| 测试 | 结果 |
|---|---|
| 闭环空跑：假机器人 + 假墨迹，14 局 | 4 局正常全写完、没有误停；6 局中途断墨或断续缺墨，5 局停下补齐（其中 1 局等人换笔后补齐），1 局缺得太少没有触发；1 局误报在复查后接着写；没换笔、写偏的 2 局停下等人；监控中途断掉的 1 局写完但标为“没复查” |
| 渲染图像：ZED Mini + ZED 2i，1080p，带噪声和 0.1° / 1 mm 标定误差 | 正常 8 局 0 误停；断墨 12 局全部叫停，并给出正确的补写段；从断墨到叫停多数 0.7–1.8 s（跨笔时最长 3.3 s）；笔位置误差约 1.8 mm；每帧约 40 ms（2 核 CPU） |
| 渲染图像再加深度误差：整体偏 ±1%，外加 0.5% 的起伏（ZED 手册给的量级是 1% 左右） | 6 局：正常 2 局 0 误停；断墨 4 局全部叫停，3 局给出正确补写段，1 局误判成写偏、停下等人；笔位置误差从 1.8 mm 升到 5–7 mm |
| 断墨基准（渲染图像，整局回放，机械臂不响应）：28 局写失败的断墨 + 32 局正常 | 28 局全部叫停，没有漏报和断墨前误报；正常局 0/32 误停。以“整个字缺 10%”为失败线，提前 5 局、偏晚 23 局，偏晚中位 0.42 s、最多 0.68 s（上一版 R49 同样 28 局：提前 2、偏晚 20、漏 4、断墨前就报 2，偏晚中位 2.26 s、最多 5.38 s）。抬笔确认时这一笔已经缺了约 40%（中位 16 mm）。复查 27 局判补写，1 局误判成写偏、等人。相机和规则都换了，不能把改进只算在按单笔判断上 |
| 笔的角度（渲染图像，加深度误差）：垂直夹笔，歪 0、±2、±4.5、±8、±10° | 量角误差约 0.7° 以内；歪 8°、10° 在抬起途中就停。笔在手指里斜 45° 时误差约 3°，0° 放行、±8° 都停 |
| 离线回放：48 局 × 11 种情况 | 会失败的断墨局全部叫停；纸动 6 mm 以上 95/96 叫停并等人；标定偏差 1.5 mm 时正常局误停升到 16/48，所以一定要先做 `calibrate_strokes.py` |

已知的不足：
- 停下时通常已经缺了 6–17 mm，短笔画会超过 30%，靠补写救回来。笔尖周围 7 mm 看不见（`ink.nib_excl_mm`）是主要原因，真笔尖细的话可以调小。
- 笔在手里动了约 8 mm、墨写到旁边时，只看墨迹约 1/3 会当成断墨去补写；所以另外用 ZED 2i 看笔有没有动，这一条还没用图像测过。
- 相机看不见某一笔时（遮挡、标定错、`occlusion_m` 太小），抬笔后会报 `not_visible` 并等人，不会当成写好了。
- 真机上力读数悬空时有约 ±1 N 的漂移（`cost_layers/real.py` 里的真机记录），而接触阈值默认 0.6 N，需要按压纸试验重新定。
- ROS2 部分只用桩测过（`python -m pytest tests`），没有在真 ROS 环境里跑过。ZED 真实深度的伪影、反光和阴影都没有模拟。

顺带修了一个原来就有的问题：`real_write.py` 运行到第 14 秒左右会整体卡住 0.2–0.3 s（Python 垃圾回收），超过 0.15 s 的安全检查，会随机以“状态包中断”或“关节参考跳变”中止。现在手臂跟随期间关掉垃圾回收，不再卡住。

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
