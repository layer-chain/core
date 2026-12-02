#!/usr/bin/env bash
# L2 控制面冒烟测试。在目标机上直接运行，不依赖 PowerShell 引号转义。
set -u
B=http://127.0.0.1:9080

echo "=== 1. healthz (before) ==="
curl -s "$B/healthz"
echo

echo "=== 2. register 8 shards ==="
for i in 0 1 2 3 4 5 6 7; do
  curl -s -X POST "$B/v1/nodes" \
    -H 'Content-Type: application/json' \
    -d "{\"addr\":\"10.0.0.$((i+10)):9100\",\"pool\":\"sz-ct\",\"model\":\"llama3-70b\",\"nat_type\":\"full-cone\",\"shard_idx\":$i,\"layer_from\":$((i*10)),\"layer_to\":$((i*10+9)),\"gpu_mem_mb\":24576,\"up_mbps\":20,\"total_slots\":48}" \
    -o /dev/null -w "  shard $i -> HTTP %{http_code}\n"
done

# 再加一个对称 NAT 节点，验证它会被拒绝而不是被选进链
curl -s -X POST "$B/v1/nodes" \
  -H 'Content-Type: application/json' \
  -d '{"addr":"10.0.0.99:9100","pool":"sz-ct","model":"llama3-70b","nat_type":"symmetric","shard_idx":3,"layer_from":30,"layer_to":39,"gpu_mem_mb":24576,"up_mbps":20,"total_slots":48}' \
  -o /dev/null -w "  symmetric-nat probe -> HTTP %{http_code}\n"

echo
echo "=== 3. healthz (after register) ==="
curl -s "$B/healthz"
echo

echo "=== 4. route: prompt=1024 max_new=256 ==="
ROUTE=$(curl -s -X POST "$B/v1/route" \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama3-70b","prompt_tokens":1024,"max_new_tokens":256,"client_pool":"sz-ct"}')
echo "$ROUTE"
# 抽出 chain_id 供第 8 项复用。注意必须锚定 "chain_id":" 整体，
# 否则 grep -m1 '"id"' 会先命中 JSON 的 key 而不是值。
CID=$(echo "$ROUTE" | grep -o '"chain_id":"[^"]*"' | head -1 | cut -d'"' -f4)
echo "  extracted chain_id: $CID"

echo "=== 5. route: prompt=128 max_new=64 (对照，看 prefill 项) ==="
curl -s -X POST "$B/v1/route" \
  -H 'Content-Type: application/json' \
  -d '{"model":"llama3-70b","prompt_tokens":128,"max_new_tokens":64,"client_pool":"sz-ct"}' \
  | tr ',' '\n' | grep -E 'est_token_ms|timeout_ms|chain_id'
echo

echo "=== 6. route a model nobody registered (debug) ==="
curl -s -X POST "$B/v1/route" \
  -H 'Content-Type: application/json' \
  -d '{"model":"ghost-model","prompt_tokens":16,"max_new_tokens":16,"debug":true}' \
  -w "\n  http_status=%{http_code}\n" | head -c 400
echo

echo "=== 7. beat with sentinel (free_slots omitted) ==="
NID=$(curl -s "$B/v1/nodes" | grep -o '"id":"[^"]*"' | head -1 | cut -d'"' -f4)
echo "  picked node: $NID"
curl -s -X POST "$B/v1/nodes/$NID/beat" -H 'Content-Type: application/json' -d '{}' -w "\n  beat -> HTTP %{http_code}\n"

echo
echo "=== 8. report: known chain then unknown chain ==="
curl -s -X POST "$B/v1/report" -H 'Content-Type: application/json' \
  -d "{\"chain_id\":\"$CID\",\"ok\":true,\"tokens\":256,\"elapsed_ms\":90000}" \
  -w "\n  known chain -> HTTP %{http_code}\n"
curl -s -X POST "$B/v1/report" -H 'Content-Type: application/json' \
  -d '{"chain_id":"chain-that-never-existed","ok":true}' \
  -w "\n  unknown chain -> HTTP %{http_code}\n"

echo
echo "=== 9. resource footprint ==="
systemctl show l2d -p MemoryCurrent -p MemoryMax -p TasksCurrent -p CPUUsageNSec 2>/dev/null | sed 's/^/  /'
echo "  --- process ---"
ps -o pid,rss,etime,cmd -C l2d --no-headers 2>/dev/null | sed 's/^/  /'
