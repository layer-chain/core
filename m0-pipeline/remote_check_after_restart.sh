#!/bin/bash
set -u

# 1) restart l2d + clear state
echo "=== restart l2d ==="
sudo rm -f /var/lib/l2d/state.json
sudo systemctl restart l2d
sleep 2
echo -n "healthz: "; curl -s --max-time 3 http://127.0.0.1:9080/healthz; echo

# 2) wait for 3 workers to re-register + heartbeat
echo ""
echo "=== wait 15s for workers ==="
sleep 15

# 3) healthz again
echo ""
echo "=== final healthz ==="
curl -s --max-time 3 http://127.0.0.1:9080/healthz; echo

# 4) list nodes with python3
echo ""
echo "=== /v1/nodes (sorted by shard_idx) ==="
python3 -c '
import sys, json
data = json.loads(sys.stdin.read())
nodes = sorted(data["nodes"], key=lambda n: n["shard_idx"])
for n in nodes:
    print(f"  {n[\"id\"][:12]}  shard={n[\"shard_idx\"]}  addr={n[\"addr\"]}  layer={n[\"layer_from\"]}-{n[\"layer_to\"]}  pool={n[\"pool\"]}")
' < <(curl -s --max-time 3 http://127.0.0.1:9080/v1/nodes)

# 5) try /v1/route with raw python json
echo ""
echo "=== /v1/route (debug mode) ==="
python3 -c '
import sys, json, urllib.request
body = json.dumps({"model":"tinyllama-1.1b","prompt_tokens":16,"max_new_tokens":8,"debug":True}).encode()
req = urllib.request.Request("http://127.0.0.1:9080/v1/route", data=body, headers={"Content-Type":"application/json"})
try:
    resp = urllib.request.urlopen(req, timeout=5)
    data = json.loads(resp.read())
    print(f"chain_id={data.get(\"chain_id\",\"\")} est_token_ms={data.get(\"est_token_ms\")} timeout_ms={data.get(\"timeout_ms\")}")
    for h in data.get("chain", []):
        print(f"  hop shard={h[\"shard_idx\"]} addr={h[\"addr\"]} layer={h[\"layer_from\"]}-{h[\"layer_to\"]}")
except urllib.error.HTTPError as e:
    print(f"HTTP {e.code}: {e.read().decode()}")
'
