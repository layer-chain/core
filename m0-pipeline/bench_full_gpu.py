"""bench_full_gpu.py —— 三节点全 CUDA 跨主机 bench

拓扑：
  w0 (本地 RTX 3060 CUDA)  layer 0-7   port 19081
    └─ loopback
  w1 (本地 RTX 3060 CUDA)  layer 8-15  port 19082
    └─ 公网直连 (跨运营商 RTT)
  w2 (青岛 T4 CUDA 15GiB)  layer 16-21 port 19083

L2 注册继续走 SSH -L → 101:9080
"""
import statistics, sys, time
import requests
import torch
from transformers import AutoTokenizer

W0 = "http://127.0.0.1:19081"
W1 = "http://127.0.0.1:19082"
W2_PUB = "http://47.104.129.146:19083"   # 青岛 T4 公网直连

MODEL = "D:/mddz/models/TinyLlama-1.1B-Chat"
tok = AutoTokenizer.from_pretrained(MODEL)

print("=" * 70)
print("BENCH — 三节点全 CUDA 跨主机链 (RTX3060→RTX3060→T4)")
print("=" * 70)

# ---- 1. connectivity ----
print()
print("=== 0. connectivity check ===")
for name, url in [("w0 local", W0 + "/health"),
                   ("w1 local", W1 + "/health"),
                   ("w2 T4 PUB", W2_PUB + "/health")]:
    try:
        r = requests.get(url, timeout=5)
        d = r.json()
        print(f"  OK  {name:14s} shard={d.get('shard','?')} device={d.get('device','?')} dtype={d.get('dtype','?')}")
    except Exception as e:
        print(f"  FAIL {name:14s}: {e}")
        sys.exit(1)

# ---- 2. ping baseline ----
print()
print("=== 1. ping baselines (30 rounds each) ===")
baselines = []
for label, url in [("w0↔w1 loopback", W0 + "/ping"),
                   ("local→w2 T4 PUB (跨运营商)", W2_PUB + "/ping")]:
    vals = []
    for _ in range(30):
        t0 = time.perf_counter()
        try:
            requests.get(url, timeout=8)
            vals.append((time.perf_counter() - t0) * 1e3)
        except Exception:
            break
    if vals:
        med = statistics.median(vals)
        p90 = sorted(vals)[int(len(vals) * 0.9)]
        print(f"  {label:26s}: median={med:.2f}ms  p90={p90:.2f}ms  min={min(vals):.2f}ms")
        baselines.append((label, med, p90))

# ---- 3. prefill + 10 decodes ----
print()
print("=== 2. prefill + 10 decode rounds ===")
ids = tok.encode("The capital of France is")
arr = torch.tensor(ids, dtype=torch.int32).numpy().tobytes()

headers = {"Content-Type": "application/octet-stream",
           "X-Req-Id": "m0-gpu", "X-Start-Pos": "0", "X-Encoding": "raw"}
t0 = time.perf_counter()
r = requests.post(f"{W0}/forward", data=arr, headers=headers, timeout=600)
prefill_dt = (time.perf_counter() - t0) * 1000
data = r.json()
next_id = data["next_token_id"]
print(f"  prefill e2e={prefill_dt:.0f}ms  first new token id={next_id}")

# 10 decodes, capture traces
all_hop0_net, all_hop1_net = [], []
step_e2e = []
step_fwd = {0: [], 8: [], 16: []}
step_down = {0: [], 8: [], 16: []}
incomplete = 0

for i in range(10):
    t0 = time.perf_counter()
    arr1 = torch.tensor([next_id], dtype=torch.int32).numpy().tobytes()
    headers1 = {"Content-Type": "application/octet-stream",
                "X-Req-Id": "m0-gpu", "X-Start-Pos": str(len(ids) + i), "X-Encoding": "raw"}
    r = requests.post(f"{W0}/forward", data=arr1, headers=headers1, timeout=600)
    dt = (time.perf_counter() - t0) * 1000
    step_e2e.append(dt)
    data = r.json()
    next_id = data["next_token_id"]
    trace = data.get("trace", "")
    segs = trace.split(";")
    h = {}
    for s in segs:
        parts = s.split(",")
        if len(parts) == 5:
            h[int(parts[0])] = [int(x) for x in parts]
    if set(h.keys()) != {0, 8, 16}:
        incomplete += 1
        print(f"    round {i}: trace incomplete! idx={sorted(h.keys())}, raw={trace!r}", flush=True)
    for idx in (0, 8, 16):
        if idx in h:
            step_fwd[idx].append(h[idx][2])   # fwd_us
            step_down[idx].append(h[idx][4])  # down_us
        else:
            step_fwd[idx].append(None)
            step_down[idx].append(None)
    # net 反解
    if 0 in h and 8 in h:
        hop0_down = h[0][4]
        hop1_sum = h[8][1] + h[8][2] + h[8][3] + h[8][4]
        all_hop0_net.append(max(0, hop0_down - hop1_sum))
    if 8 in h and 16 in h:
        hop1_down = h[8][4]
        hop2_sum = h[16][1] + h[16][2] + h[16][3] + h[16][4]
        all_hop1_net.append(max(0, hop1_down - hop2_sum))

# ---- 4. 汇总 ----
print()
print("=" * 70)
print("RESULTS — 三节点全 CUDA 跨主机链")
print("=" * 70)
print(f"  trace 不完整轮次: {incomplete}/10")
print()
print("  ping 基线:")
for label, med, p90 in baselines:
    print(f"    {label:26s}: median={med:.2f}ms  p90={p90:.2f}ms")
print()
med_e2e = statistics.median(step_e2e)
print(f"  decode e2e (median/mean/min): {med_e2e:.1f} / {statistics.mean(step_e2e):.1f} / {min(step_e2e):.1f} ms/token")
print(f"  稳态 tok/s = {1000 / med_e2e:.2f}")
print()
def mednz(vals):
    v = [x for x in vals if x is not None and x > 0]
    return statistics.median(v) / 1000 if v else float("nan")

fwd0 = mednz(step_fwd[0]); fwd1 = mednz(step_fwd[8]); fwd2 = mednz(step_fwd[16])
print("  per-hop fwd (ms, 中位数):")
print(f"    hop0 (w0 CUDA RTX3060, 8层) : {fwd0:.2f}  → β0 = {fwd0/8:.3f} ms/layer")
print(f"    hop1 (w1 CUDA RTX3060, 8层) : {fwd1:.2f}  → β1 = {fwd1/8:.3f} ms/layer")
print(f"    hop2 (w2 CUDA T4, 6层)      : {fwd2:.2f}  → β_t4 = {fwd2/6:.3f} ms/layer")
print()
print("  per-hop net 反解 (ms, 中位数):")
if all_hop0_net:
    n0 = statistics.median(all_hop0_net)/1000
    print(f"    hop0→hop1 (loopback)       : {n0:.2f}")
else:
    n0 = float("nan"); print(f"    hop0→hop1: NO DATA")
if all_hop1_net:
    n1 = statistics.median(all_hop1_net)/1000
    print(f"    hop1→hop2 (跨运营商)        : {n1:.2f}")
else:
    n1 = float("nan"); print(f"    hop1→hop2: NO DATA")
print()
# 理论 T_token 对比
theory = n0 + n1 + fwd0 + fwd1 + fwd2
print(f"  理论合成 T_token (fwd+net): {theory:.2f} ms")
print(f"  实测 T_token              : {med_e2e:.2f} ms")
print(f"  比值 (实测/理论)          : {med_e2e/theory:.2f}")
print()
print("  DESIGN §10 回填值:")
print(f"    α (hop1→hop2, 公网直连) = {n1:.2f} ms/hop")
print(f"    β_cuda (RTX3060, per layer) = {fwd1/8:.3f} ms/layer")
print(f"    β_t4 (per layer)           = {fwd2/6:.3f} ms/layer")
print(f"    稳态 tok/s (三节点全 CUDA, 公网跨运营商 RTT) = {1000/med_e2e:.2f}")
