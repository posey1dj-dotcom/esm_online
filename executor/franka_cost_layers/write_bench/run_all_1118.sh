#!/usr/bin/env bash
# WriteRisk-Bench 11-18 这一轮的总调度:脱离终端跑(tmux / nohup),可以重复执行 —— 已经有结果的局会跳过。
#   开发集 + 测试集的一半(ids_test_gpu.json)在 GPU 上,测试集的另一半(ids_test_cpu.json)在 CPU 上;同一道题的各个安全层在同一种设备上。
#   进度:tail -f results/write_bench_1118/driver.log;全部结束后生成 results/write_bench_1118/SCORE.md 和 DONE。
cd "$(dirname "$0")/.." || exit 1
R=results/write_bench_1118
PY=.venv/bin/python
ARMS_MON=mon_default,mon_tight_ns,mon_tight
say() { echo "[$(date '+%H:%M:%S')] $*"; }

say "GPU:开发集 + 测试集 GPU 那一半的三种监控"
$PY write_bench/run_bench.py --out $R --split all --workers 6 --arms $ARMS_MON --ids $R/ids_gpu_all.json > $R/run_gpu_mon.log 2>&1 &
GPU1=$!

say "等之前在 CPU 上起的「无安全层」那些局收尾"
while [ "$(pgrep -fc '[e]pisode.py --problem .*"id": "T-.*--arm none')" -gt 0 ]; do sleep 10; done
if [ ! -f $R/.moved ]; then                       # 测试集 GPU 那一半里,已经在 CPU 上跑过的「无安全层」结果挪到 none_r2cpu(留着对比两种设备)
    python3 -I - <<'EOF'
import json, os, shutil
R = 'results/write_bench_1118'
os.makedirs(R + '/none_r2cpu', exist_ok=True)
n = 0
for i in json.load(open(R + '/ids_test_gpu.json')):
    d = f'{R}/none/{i}'
    if os.path.isdir(d):
        if os.path.exists(d + '/episode.json'):
            shutil.move(d, f'{R}/none_r2cpu/{i}'); n += 1
        else:
            shutil.rmtree(d)
for i in json.load(open(R + '/ids_test_cpu.json')):
    d = f'{R}/none/{i}'
    if os.path.isdir(d) and not os.path.exists(d + '/episode.json'):
        shutil.rmtree(d)
print('挪到 none_r2cpu 的局数', n)
EOF
    touch $R/.moved
fi

say "CPU:测试集 CPU 那一半的全部安全层"
$PY write_bench/run_bench.py --out $R --split test --device cpu --workers 36 --arms none,$ARMS_MON --ids $R/ids_test_cpu.json > $R/run_cpu.log 2>&1 &
CPU1=$!

wait $GPU1
say "GPU:测试集 GPU 那一半的「无安全层」"
$PY write_bench/run_bench.py --out $R --split test --workers 6 --arms none --ids $R/ids_test_gpu.json > $R/run_gpu_none.log 2>&1
wait $CPU1
say "判分"
$PY write_bench/score.py --dir $R > $R/score.log 2>&1
touch $R/DONE
say "全部结束:$R/SCORE.md"
