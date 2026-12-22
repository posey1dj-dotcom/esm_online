# 真机迁移清单（写字监控，三相机：腕部 D435 + ZED 2i + ZED Mini）

按顺序做，每一步都通过了再做下一步。**这套代码到 2026-12-22 为止只在仿真和假机器人上跑过，没有上过真机。**

## 0. 仓库里没有、要自己准备的

| 东西 | 说明 |
|---|---|
| `franka_joint_bridge` | C++ 关节位置桥接，在机器人那台电脑上。要新版（状态包带外力）；旧版不能判断笔碰没碰到纸，自检会报出来 |
| ROS2 Humble 或更新 | 加 `cv_bridge`、ZED ROS2 wrapper、`realsense2_camera`，用 apt 或官方说明装 |
| 标记 | 纸上 4 个 tag、标定板：`tools/make_tags.py`、`tools/make_board.py` 生成，按 100% 打印后量尺寸 |

## 1. 装环境（两个 Python 环境，不要混）

监控要 numpy 1（`cv_bridge`），执行器要 numpy 2，所以分开。

```bash
git clone -b stroke-repair https://github.com/posey1dj-dotcom/esm_online.git && cd esm_online
source /opt/ros/humble/setup.bash

python3 -m venv --system-site-packages ~/venv_monitor
~/venv_monitor/bin/pip install -r requirements/monitor.txt

python3 -m venv --system-site-packages ~/venv_exec
~/venv_exec/bin/pip install -r requirements/executor.txt        # torch 先按显卡选版本，见文件里的说明
export BRAINARY_RCS_ASSETS=$PWD/executor/rcs_assets               # 写进 ~/.bashrc
```

## 2. 填配置

```bash
cp config.three_cams.example.yaml config3.yaml
cp executor/franka_cost_layers/real_write.example.yaml executor/franka_cost_layers/real_write.yaml
```

- `config3.yaml`：标了 CHECK 的项，加上 `log_dir`、`extrinsics` 的路径。
- `real_write.yaml`：标了「要量」的项。笔尖距离和笔杆半径，两份配置要一致。
- 先保持 `strokes.act: false`、`repair.enable: false`，`safety.max_speed_mps` 设 0.03–0.05。

## 3. 摆相机、标定外参

仿真里找到的最好位置（机器人底座坐标，纸中心在 (0.52, −0.06)，对准纸中心）：

- ZED Mini：(0.91, −0.06)，高出纸面 0.225 m。看纸和墨迹，4 个 tag 都要在画面里。
- ZED 2i：(0.52, 0.52)，高出纸面 0.155 m。从侧面看笔。
- D435 装在腕部，离笔太近测不到深度，只存图。

```bash
PY=~/venv_monitor/bin/python
$PY tools/collect_calib.py --config config3.yaml --camera zedmini --out s1.npz && $PY tools/solve_calib.py --samples s1.npz --out extrinsics.yaml
$PY tools/collect_calib.py --config config3.yaml --camera zed2i  --out s2.npz && $PY tools/solve_calib.py --samples s2.npz --out extrinsics.yaml
```

## 4. 自检

```bash
~/venv_monitor/bin/python tools/preflight.py monitor  --config config3.yaml --exec-config executor/franka_cost_layers/real_write.yaml
~/venv_exec/bin/python    tools/preflight.py executor --exec-config executor/franka_cost_layers/real_write.yaml
```

没有「不行」再往下走。

## 5. 不连机器人空跑

```bash
cd executor/franka_cost_layers
~/venv_exec/bin/python real_write.py --config real_write.yaml --fake --esm jsonl -- --text 十 --probe --soft-k 0 --k-nib 4000
```

看 `results/real/<时间>_十/run_real.json` 里的 `overruns`：经常超时就把 `planner.K` 减到 256，或换有显卡的机器。

## 6. 真机，只看不管

终端 1 是监控，终端 2 是执行器，手放在急停上：

```bash
~/venv_monitor/bin/python -m esm_online.ros2_node3 --ros-args -p config:=config3.yaml
cd executor/franka_cost_layers && ~/venv_exec/bin/python real_write.py --config real_write.yaml -- --text 十 --probe --soft-k 0 --k-nib 4000
```

1. 压纸试验：看 `/esm/status` 里的 `fz`，定 `contact.sign` 和 `enter_N`。悬空时力读数会漂约 ±1 N，阈值要比它大。
2. 每个字写 8–12 局正常的，然后 `~/venv_monitor/bin/python tools/calibrate_strokes.py <log_dir>/*.jsonl`，把 `ink_dx_mm`、`ink_dy_mm`、`tilt_ref_deg` 填进 `config3.yaml`。正常局里还有误停就先别往下走。

## 7. 打开叫停，做两个演示

`strokes.act: true`、`strokes.stop_only: true`、`repair.enable: true`，再跑一遍第 4 步自检。

- **没墨水**：换上没墨的笔，命令同第 6 步。
- **抓歪**：换回有墨的笔，加 `--askew 10`：
  `~/venv_exec/bin/python real_write.py --config real_write.yaml --askew 10 -- --text 十 --probe --soft-k 0 --k-nib 4000`

停下后程序返回 4，证据在 `<log_dir>/<局名>_evidence/`，也发到 `/esm/evidence/image/compressed`。

想让它自己补写而不是停下，把 `stop_only` 改回 `false`。处理流程和测试结果见 `README.md`。
