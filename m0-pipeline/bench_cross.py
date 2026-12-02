"""Cross-host M0 benchmark — 10 decode rounds + SSH ping baseline."""
import statistics, sys, time
import requests
import torch
from transformers import AutoTokenizer

W0 = "http://127.0.0.1:19081"
W2_TUNNEL = "http://127.0.0.1:19083"   # SSH tunnel -> 101 w2
W0_LOCAL = "http://127.0.0.1:19081"
W1_LOCAL = "http://127.0.0.1:19082"
MODEL = "D:/mddz/models/TinyLlama-1.1B-Chat"

tok = AutoTokenizer.from_pretrained(MODEL)

# ---- SSH tunnel ping baseline (pure net, no model) ----
print("=== ping baselines (30 rounds each) ===")
for label, url in [("loopback 0-1", W0_LOCAL + "/ping"),
                   ("loopback 1-2(tunnel)", W1_LOCAL + "/ping"),
                   ("w2 via tunnel", W2_TUNNEL + "/ping")]:
    vals = []
    for _ in range(30):
        t0 = time.perf_counter()
        try:
            requests.get(url, timeout=5)
            vals.append((time.perf_counter() - t0) * 1e3)
        except Exception as e:
            print(f"  {label}: FAIL {e}")
            break
    if vals:
        med = statistics.median(vals)
        p90 = sorted(vals)[int(len(vals) * 0.9)]
        print(f"  {label:22s}: median={med:.2f}ms  p90={p90:.2f}ms  min={min(vals):.2f}ms")

# ---- 10 decode rounds ----
print()
print("=== 10 decode rounds (prefill once first) ===")
ids = tok.encode("The capital of France is")
arr = torch.tensor(ids, dtype=torch.int32).numpy().tobytes()

# prefill once
headers = {"Content-Type": "application/octet-stream",
           "X-Req-Id": "m0", "X-Start-Pos": "0", "X-Encoding": "raw"}
r = requests.post(f"{W0}/forward", data=arr, headers=headers, timeout=600)
data = r.json()
next_id = data["next_token_id"]
print(f"prefill ok, first new token id={next_id}")

# 10 decodes, capture all traces
all_hop0_net, all_hop1_net = [], []
step_e2e = []
step_fwd = {0: [], 8: [], 16: []}   # keyed by layer idx, not hop num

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
        print(f"  round {i}: trace incomplete! got idx={sorted(h.keys())}, raw={trace!r}", flush=True)
    # hop0 net = down - downstream(all four)
    if 0 in h and 8 in h:
        hop0_down = h[0][4]
        hop1_sum = h[8][1] + h[8][2] + h[8][3] + h[8][4]
        net0 = hop0_down - hop1_sum
        all_hop0_net.append(max(0, net0))
    if 8 in h and 16 in h:
        hop1_down = h[8][4]
        hop2_sum = h[16][1] + h[16][2] + h[16][3] + h[16][4]
        net1 = hop1_down - hop2_sum
        all_hop1_net.append(max(0, net1))
    for idx in (0, 8, 16):
        if idx in h:
            step_fwd[idx].append(h[idx][2])
        else:
            step_fwd[idx].append(None)

print()
print("DECODE RESULTS (10 rounds)")
print(f"  e2e per token: median={statistics.median(step_e2e):.1f}ms  mean={statistics.mean(step_e2e):.1f}ms  min={min(step_e2e):.1f}")
print(f"  tok/s steady  = {1000 / statistics.median(step_e2e):.2f}")
print()
print("  per-hop fwd (ms, median):")
# filter None out before median
def med_nonempty(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else float("nan")
print(f"    hop0 (w0 cuda, 8 layers): {med_nonempty(step_fwd[0])/1000:.2f}")
print(f"    hop1 (w1 cuda, 8 layers): {med_nonempty(step_fwd[8])/1000:.2f}")
print(f"    hop2 (w2 cpu, 6 layers)  : {med_nonempty(step_fwd[16])/1000:.2f}")
# beta mid-layer
beta_vals = [v for v in step_fwd[8] if v is not None]
beta = statistics.median(beta_vals) / 1000 / 8 if beta_vals else float("nan")
print(f"    beta mid-layer = {beta:.3f} ms/layer  (hop1 / 8 layers)")
print()
print("  per-hop net (ms, median, 反解)")
if all_hop0_net:
    print(f"    hop0->hop1 (local loopback): {statistics.median(all_hop0_net)/1000:.2f}")
else:
    print(f"    hop0->hop1: NO DATA")
if all_hop1_net:
    print(f"    hop1->hop2 (SSH tunnel cross-host): {statistics.median(all_hop1_net)/1000:.2f}")
else:
    print(f"    hop1->hop2: NO DATA")

alpha_vals = all_hop0_net + all_hop1_net
alpha_vals = [v for v in alpha_vals if v > 0]
if alpha_vals:
    alpha = statistics.median(alpha_vals) / 1000
    print()
    print(f"  DESIGN alpha (all non-tail pooled median) = {alpha:.3f} ms/hop")
