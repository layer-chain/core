#!/bin/bash
# 启动 101 上的 worker2（末段 16..21 + final_norm + lm_head），CPU fp16 / 3 线程
set -u
cd "$HOME/m0" || exit 1
pkill -f shard_worker.py 2>/dev/null && { echo "killed stale worker"; sleep 1; }

nohup "$HOME/m0/venv/bin/python" "$HOME/m0/shard_worker.py" \
  --model-dir "$HOME/m0/models/TinyLlama-shard2" \
  --host 0.0.0.0 --port 19083 \
  --advertise 101.34.68.22:19083 \
  --layer-from 16 --layer-to 21 --shard-idx 2 \
  --device cpu --dtype fp16 --threads 3 \
  --l2 http://127.0.0.1:9080 --pool m0-cross --slots 2 \
  > "$HOME/m0/w2.out" 2> "$HOME/m0/w2.err" &
echo "started pid=$!"

for i in $(seq 1 40); do
  sleep 2
  H=$(curl -s --max-time 2 http://127.0.0.1:19083/health 2>/dev/null)
  if [ -n "$H" ]; then
    # /health 里没有 ready 字段：能返回 shard 就说明权重已加载、监听就绪
    echo "health($((i*2))s): $H"
    case "$H" in *'"shard"'*) sleep 1; break;; esac
  else
    echo "($((i*2))s) not listening yet"
  fi
done
echo
echo "=== rss ==="
ps -o pid,rss,etime,cmd -C python3 2>/dev/null | head -3 || pgrep -af shard_worker.py
echo "=== free ==="
free -m | head -2
echo "=== err tail ==="
tail -8 "$HOME/m0/w2.err" 2>/dev/null
