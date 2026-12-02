#!/usr/bin/env bash
# L2 控制面验收补充：信誉变化 + 重启后快照恢复。
# 与 smoke.sh 分离，避免污染主冒烟的可重复性。
set -u
B=http://127.0.0.1:9080

echo "=== A. current node table ==="
curl -s "$B/v1/nodes" | python3 -c '
import json,sys
d = json.load(sys.stdin)["nodes"]
print("total=%d" % len(d))
for n in sorted(d, key=lambda x: (x["shard_idx"], x["addr"])):
    print("  shard=%d %-16s nat=%-14s rep=%.4f slots=%d" % (
        n["shard_idx"], n["addr"], n["nat_type"], n["reputation"], n["free_slots"]))
'

echo
echo "=== B. force a snapshot, then restart ==="
# 不能直接调 Save()，只能等后台 saveLoop（60s）或重启触发退出前保存。
# 这里先记下当前节点数，重启后对比。
BEFORE=$(curl -s "$B/healthz" | python3 -c 'import json,sys; print(json.load(sys.stdin)["store"]["nodes_total"])')
echo "  nodes_total before restart = $BEFORE"

sudo systemctl restart l2d
sleep 2

AFTER=$(curl -s "$B/healthz" | python3 -c 'import json,sys; print(json.load(sys.stdin)["store"]["nodes_total"])')
echo "  nodes_total after  restart = $AFTER"
if [ "$BEFORE" = "$AFTER" ]; then
  echo "  RESULT: snapshot restore OK"
else
  echo "  RESULT: MISMATCH (snapshot lost or duplicated)"
fi

echo
echo "=== C. route still works after restart ==="
curl -s -X POST "$B/v1/route" -H 'Content-Type: application/json' \
  -d '{"model":"llama3-70b","prompt_tokens":1024,"max_new_tokens":256}' \
  | python3 -c '
import json,sys
r = json.load(sys.stdin)
print("  chain_id=%s hops=%d est_token_ms=%d timeout_ms=%d" % (
    r["chain_id"], len(r["chain"] or []), r["est_token_ms"], r["timeout_ms"]))
'

echo
echo "=== D. journal tail (should be quiet) ==="
sudo journalctl -u l2d -n 8 --no-pager -o cat | sed 's/^/  /'
