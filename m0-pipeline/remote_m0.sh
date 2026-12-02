#!/bin/bash
# M0 Step1 remote control for 101 (worker2 = tail shard, CPU fp16)
# usage: remote_m0.sh {status|l2-config|start-worker|stop-worker|log|health}
set -u
VENV="$HOME/m0/venv"
CODE="$HOME/m0/shard_worker.py"
MODEL="$HOME/m0/models/TinyLlama-shard2"
PORT=19083

case "${1:-}" in
  status)
    echo "=== l2d ==="
    systemctl is-active l2d; pgrep -a l2d | head -1
    echo "=== worker2 ==="
    pgrep -af shard_worker.py | head -2 || echo "(not running)"
    echo "=== ports ==="
    sudo ss -lntp | grep -E ":(9080|19083) " || echo "(none)"
    echo "=== mem/diary ==="
    free -m | head -2
    ;;
  l2-config)
    # M0 需要 3 分片；per-layer 用本机 GPU 实测的 1.694ms 作为估算系数
    sudo cp /etc/systemd/system/l2d.service /etc/systemd/system/l2d.service.bak
    sudo sed -i 's|^ExecStart=.*|ExecStart=/opt/l2d/l2d -listen 127.0.0.1:9080 -shards 3 -layer-ms 1.694 -state /var/lib/l2d/state.json|' \
      /etc/systemd/system/l2d.service
    # 归档旧快照：里面是上次冒烟测试留下的 9 个节点，M0 不需要
    sudo mv /var/lib/l2d/state.json /var/lib/l2d/state.json.prev 2>/dev/null || true
    sudo systemctl daemon-reload
    sudo systemctl restart l2d
    sleep 1
    echo "active: $(systemctl is-active l2d)"
    echo -n "healthz: "; curl -s http://127.0.0.1:9080/healthz
    echo
    ;;
  start-worker)
    cd "$HOME/m0" || exit 1
    nohup "$VENV/bin/python" "$CODE" \
      --model-dir "$MODEL" --port "$PORT" \
      --layer-from 16 --layer-to 21 --shard-idx 2 \
      --device cpu --dtype fp16 --threads 3 \
      --l2 http://127.0.0.1:9080 --pool m0-cross --slots 2 \
      > "$HOME/m0/w2.out" 2> "$HOME/m0/w2.err" &
    echo "worker2 started pid=$!"
    sleep 3
    echo -n "health: "; curl -s --max-time 3 "http://127.0.0.1:$PORT/health" || echo "(not up yet)"
    echo
    ;;
  stop-worker)
    if pkill -f shard_worker.py; then echo "killed"; else echo "not running"; fi
    sleep 1
    ;;
  log)
    echo "=== stderr (tail 25) ==="; tail -25 "$HOME/m0/w2.err" 2>/dev/null
    echo "=== stdout (tail 15) ==="; tail -15 "$HOME/m0/w2.out" 2>/dev/null
    ;;
  health)
    curl -s --max-time 5 "http://127.0.0.1:$PORT/health"; echo
    ;;
  *)
    echo "usage: $0 {status|l2-config|start-worker|stop-worker|log|health}"
    ;;
esac
