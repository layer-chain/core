"""Cross-host M0 benchmark — workers use PUBLIC IP for w1→w2, L2 registration via SSH tunnel.

目的：拿到真实公网 RTT（无 SSH 加密封装）+ 稳态 tok/s，与 SSH 隧道基线对比。
"""
import statistics, sys, time, os, signal
import requests
import torch
from transformers import AutoTokenizer

# ===== 拓扑 =====
# w0/w1: 本地 RTX 3060, next_addr 同机 loopback
# w2:    101.34.68.22 腾讯云轻量, 公网直连 19083
# L2:    101.34.68.22:9080, 继续走 SSH -L 127.0.0.1:9080 注册
W0 = "http://127.0.0.1:19081"
W1 = "http://127.0.0.1:19082"
W2_PUB = "http://101.34.68.22:19083"   # 公网直连！

MODEL = "D:/mddz/models/TinyLlama-1.1B-Chat"
tok = AutoTokenizer.from_pretrained(MODEL)

# ---- 1. 验证直连通（w1→w2） ----
print("=== 0. connectivity check ===")
for name, url in [("w0 local", W0 + "/health"),
                   ("w1 local", W1 + "/health"),
                   ("w2 PUB", W2_PUB + "/health")]:
    try:
        r = requests.get(url, timeout=5)
        d = r.json()
        print(f"  OK  {name:12s} shard={d.get('shard','?')} device={d.get('device','?')}")
    except Exception as e:
        print(f"  FAIL {name:12s}: {e}")
        sys.exit(1)

# ---- 2. ping baseline: 3 段（loopback / tunnel入口 / 公网直连） ----
print()
print("=== 1. ping baselines (30 rounds each) ===")
baselines = []
for label, url in [("w0↔w1 loopback", W0 + "/ping"),
                   ("local→w2 PUB (公网直连)", W2_PUB + "/ping")]:
    vals = []
    for _ in range(30):
        t0 = time.perf_counter()
        try:
            requests.get(url, timeout=8)
            vals.append((time.perf_counter() - t0) * 1e3)
        except Exception as e:
            break
    if vals:
        med = statistics.median(vals)
        p90 = sorted(vals)[int(len(vals) * 0.9)]
        print(f"  {label:24s}: median={med:.2f}ms  p90={p90:.2f}ms  min={min(vals):.2f}ms")
        baselines.append((label, med, p90))

# ---- 3. prefill + 10 decodes ----
print()
print("=== 2. prefill + 10 decode rounds ===")
ids = tok.encode("The capital of France is")
arr = torch.tensor(ids, dtype=torch.int32).numpy().tobytes()

headers = {"Content-Type": "application/octet-stream",
           "X-Req-Id": "m0", "X-Start-Pos": "0", "X-Encoding": "raw"}
t0 = time.perf_counter()
r = requests.post(f"{W0}/forward", data=arr, headers=headers, timeout=600)
prefill_dt = (time.perf_counter() - t0) * 1000
data = r.json()
next_id = data["next_token_id"]
print(f"  prefill e2e={prefill_dt:.0f}ms  first new token id={next_id}")

# 10 decodes, capture traces
all_hop0_net, all_hop1_net = [], []
step_e2e = []
step_fwd = {0: [], 8: [], 16: []}   # keyed by layer idx
incomplete_traces = 0

for i in range(10):
    t0 = time.perf_counter()
    arr1 = torch.tensor([next_id], dtype=torch.int32).numpy().tobytes()
    headers1 = {"Content-Type": "application/octet-stream",
                "X-Req-Id": "m0", "X-Start-Pos": str(len(ids) + i), "X-Encoding": "raw"}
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
        incomplete_traces += 1
        print(f"    round {i}: trace incomplete! idx={sorted(h.keys())}, raw={trace!r}", flush=True)
    # net 反解
    if 0 in h and 8 in h:
        hop0_down = h[0][4]
        hop1_sum = h[8][1] + h[8][2] + h[8][3] + h[8][4]
        all_hop0_net.append(max(0, hop0_down - hop1_sum))
    if 8 in h and 16 in h:
        hop1_down = h[8][4]
        hop2_sum = h[16][1] + h[16][2] + h[16][3] + h[16][4]
        all_hop1_net.append(max(0, hop1_down - hop2_sum))
    for idx in (0, 8, 16):
        if idx in h:
            step_fwd[idx].append(h[idx][2])
        else:
            step_fwd[idx].append(None)

# ---- 4. 汇总 ----
print()
print("=" * 70)
print("RESULTS — w1→w2 公网直连 (101.34.68.22:19083)")
print("=" * 70)
print(f"  trace 不完整轮次: {incomplete_traces}/10")
print()
print("  ping 基线（含 Python/HTTP 栈，30 轮中位数）:")
for label, med, p90 in baselines:
    print(f"    {label:24s}: median={med:.2f}ms  p90={p90:.2f}ms")
print()
med_e2e = statistics.median(step_e2e)
print(f"  decode e2e (median/mean/min): {med_e2e:.1f} / {statistics.mean(step_e2e):.1f} / {min(step_e2e):.1f} ms/token")
print(f"  steady tok/s = {1000 / med_e2e:.2f}")
print()
def med_nonempty(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else float("nan")
print("  per-hop fwd (ms, 中位数):")
fwd0 = med_nonempty(step_fwd[0])/1000
fwd1 = med_nonempty(step_fwd[8])/1000
fwd2 = med_nonempty(step_fwd[16])/1000
print(f"    hop0 (w0 CUDA, 8 层)   : {fwd0:.2f}  → β0 = {fwd0/8:.3f} ms/layer")
print(f"    hop1 (w1 CUDA, 8 层)   : {fwd1:.2f}  → β1 = {fwd1/8:.3f} ms/layer")
print(f"    hop2 (w2 CPU fp16, 6层): {fwd2:.2f}  → β_cpu = {fwd2/6:.3f} ms/layer")
print()
print("  per-hop net 反解 (ms, 中位数):")
if all_hop0_net:
    print(f"    hop0→hop1 (loopback)   : {statistics.median(all_hop0_net)/1000:.2f}")
else:
    print(f"    hop0→hop1: NO DATA")
if all_hop1_net:
    med_cross_net = statistics.median(all_hop1_net)/1000
    print(f"    hop1→hop2 (公网直连)   : {med_cross_net:.2f}")
else:
    med_cross_net = float("nan")
    print(f"    hop1→hop2: NO DATA")
print()
print("  DESIGN 参数回填:")
alpha_vals = all_hop0_net + all_hop1_net
alpha_vals = [v for v in alpha_vals if v > 0]
if alpha_vals:
    alpha = statistics.median(alpha_vals) / 1000
    print(f"    α (跨主机, pooled median) = {alpha:.3f} ms/hop")
print(f"    β_cuda = {fwd1/8:.3f} ms/layer")
print(f"    β_cpu  = {fwd2/6:.3f} ms/layer")

# ---- 5. 与 SSH 隧道基线对比 ----
print()
print("  对比 SSH 隧道基线（上一轮数据）:")
print(f"    SSH tunnel hop1→hop2 反解  = 36.19 ms")
if not (med_cross_net != med_cross_net):   # NaN guard
    print(f"    公网直连 hop1→hop2 反解    = {med_cross_net:.2f} ms")
    diff = med_cross_net - 36.19
    print(f"    差异 (直连 - 隧道)         = {diff:.2f} ms  ({'直连更差' if diff>0 else '直连更好'})")
print(f"    SSH tunnel w2 ping median  = 123.96 ms")
if any("公网直连" in l for l, _, _ in baselines):
    pub_med = [m for l, m, _ in baselines if "公网直连" in l][0]
    print(f"    公网直连 w2 ping median    = {pub_med:.2f} ms")
    print(f"    ping 基线差异              = {pub_med - 123.96:.2f} ms  (SSH 加密开销 ≈ {123.96 - pub_med:.1f} ms)")
