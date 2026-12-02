"""Quick trace debugger — print raw trace for prefill + 1 decode step."""
import sys, time
import requests
import torch
from transformers import AutoTokenizer

W0 = "http://127.0.0.1:19081"
MODEL = "D:/mddz/models/TinyLlama-1.1B-Chat"

tok = AutoTokenizer.from_pretrained(MODEL)
ids = tok.encode("The capital of France is")
arr = torch.tensor(ids, dtype=torch.int32).numpy().tobytes()
headers = {"Content-Type": "application/octet-stream",
           "X-Req-Id": "m0",
           "X-Start-Pos": "0",
           "X-Encoding": "raw"}

print("=== prefill ===")
t0 = time.perf_counter()
r = requests.post(f"{W0}/forward", data=arr, headers=headers, timeout=600)
dt = (time.perf_counter() - t0) * 1000
print(f"status={r.status_code}  e2e={dt:.0f}ms")
data = r.json()
next_id = data["next_token_id"]
trace = data.get("trace", "")
print(f"next_token_id={next_id}")
print(f"raw trace ({len(trace)} chars) => {trace!r}")
for i, seg in enumerate(trace.split(";")):
    print(f"  [{i}] {seg}")

# Also check w2 health + stderr to make sure it's alive
print()
print("=== w2 health via tunnel ===")
try:
    h = requests.get("http://127.0.0.1:19083/health", timeout=3).json()
    print(f"w2 health = {h}")
except Exception as e:
    print(f"w2 health FAIL: {e}")

# decode 1 step
time.sleep(0.3)
one_id = [next_id]
arr1 = torch.tensor(one_id, dtype=torch.int32).numpy().tobytes()
headers1 = {"Content-Type": "application/octet-stream",
            "X-Req-Id": "m0",
            "X-Start-Pos": str(len(ids)),
            "X-Encoding": "raw"}
print()
print("=== decode step 1 ===")
t0 = time.perf_counter()
r = requests.post(f"{W0}/forward", data=arr1, headers=headers1, timeout=600)
dt = (time.perf_counter() - t0) * 1000
print(f"status={r.status_code}  e2e={dt:.0f}ms")
data = r.json()
trace = data.get("trace", "")
print(f"next_token_id={data['next_token_id']}")
print(f"raw trace ({len(trace)} chars) => {trace!r}")
for i, seg in enumerate(trace.split(";")):
    print(f"  [{i}] {seg}")
