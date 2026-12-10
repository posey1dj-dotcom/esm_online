# write_safety:仿真写字的安全约束(2026-11-17)

不改 `../sim_write.py`:`run_write_safety.py` 在运行时把它的 `make_loop / make_oracle / pen_builder / strokes.layout` 包一层。

- `constraints.py`:13 条约束的目录(纸和笔 6、机器人姿态 4、写出来的字 3),给 VLM 的提示词,对 VLM 输出的检查 `check()`。
- `monitor.py`:运行时监控,每 20 ms 一次(挂在 `ClosedLoop._sync`)。量直接读仿真状态,相当于真机上的 pen_guard / ZED / 关节状态。
- `run_write_safety.py`:入口,9 个场景(`SCENARIOS`),两种模式。

```bash
cd /home/zhangbanghai/brainary/franka_cost_layers
export MUJOCO_GL=egl BRAINARY_ANTHROPIC_KEY_FILE=$HOME/.config/anthropic/api_key_haiku_bench
.venv/bin/python write_safety/run_write_safety.py --scenario s3_paper_shift --mode enforce --out results/write_safety_1117/enforce/s3_paper_shift
```

- `--mode observe`:不问 VLM,约束用默认值,只记录第一次越界,照常写完。
- `--mode enforce`:开工前 VLM(Haiku 5.5)看两张图给约束 → `check()` → 用它给的框做几何检查(可能不许开工)→ 运行中越界就原地保持 0.3 s 后结束 → 停下后 VLM 仲裁 → 有墨迹就让 VLM 看字。
- 结果:`<out>/safety.json`,图 `pre_top.png / pre_front.png / final_*.png`。11-17 的结果在 `results/write_safety_1117/{observe,enforce}/`。

已知问题:停下时俯视图被手臂挡住,仲裁那一步实际没用上图;阈值是在这 9 个场景上调的。

## VLM 直接写代价规格项(`--mode spec`,2026-11-17)

`spec_terms.py`:两步——VLM 看图给框和大小 → 程序换算成带坐标的物体表 → VLM 写「安全项」(代价规格的原子项 + phases + why)。
检查:只能写界(range / upper / lower)、level / attr 白名单、最多 8 条、过编译器;注入时再查 hard 的界包不包住当前值,包不住这一份规格就不用它。
监控用默认阈值兜底(越界就停)。`--spec-doc v1|v2` 选说明版本。结果在 `results/write_safety_1117/spec_v1`(没有当前值检查)、`spec_v1_checked`、`spec_v2_checked`。

## 折中做法(`--mode hybrid`,2026-11-17/18)

`hybrid.py`:VLM 一次调用只做声明(物体的框 / 高度 / 危险属性 / 避让余量 + 5 个上限),几何全部由程序算:
- 按 VLM 看到的纸的大小重新排版(放不下就缩小,小于 1.5 cm 不许开工);
- 开工前把抓笔、写字时手和笔会在的位置都算出来(夹爪本体宽 20 cm 也算进去),离物体留不出 1 cm 就不许开工,否则把余量缩到放得下;
- 有物体时生成三步「安全过渡」规格:竖直抬到笔尖高过物体(估计高度 × 1.3 + 余量)→ 平移到第一笔起点上方 → 竖直降到离纸 3 cm,再交回去落笔;
- 每份规格附加硬项:避让球(手和笔上 6 个点 × 沿物体高度叠的球)、笔尖高度下界、接触力上界、倾角、限速;界包不住当前值的不用。
- 卡住检测:同一步骤连续 12 份规格没过去就停。监控用默认阈值兜底。

结果:`results/write_safety_1117/hybrid`、`hybrid_rep2`、`hybrid_rep3`(8 个场景 × 3 次)。新场景 s9 / s10 / s11 见 `SCENARIOS`。
已知问题:物体高度靠 VLM 估(9 cm 的杯子估成 6–10 cm),估低时过渡高度不够(s11 第 3 次擦到杯子);倾角那一项从来没生效过。
