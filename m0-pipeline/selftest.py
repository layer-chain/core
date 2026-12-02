"""M0 数值自检：3 段拼接的 logits 必须与完整模型一致。

切分逻辑有四类容易出错的地方，这个脚本一次性覆盖：
  1. safetensors key 重映射（model.layers.8.* -> layers.0.*）错位
  2. embed_tokens 只挂在首段、lm_head 只挂在末段
  3. position_ids 跨段续接（第二段必须从 start_pos=0 开始对齐全局位置）
  4. 段间 hidden states 的 dtype/形状转换

对比口径：最后一个位置的 logits，max_abs_diff 与 argmax 是否一致。
"""
import os

import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from shard_worker import ShardEngine, build_shard

MD = r"D:\mddz\models\TinyLlama-1.1B-Chat"
DEV = os.environ.get("M0_DEV", "cpu")
SPLIT = [(0, 7), (8, 15), (16, 21)]
PROMPT = "The capital of France is"

tok = AutoTokenizer.from_pretrained(MD, local_files_only=True)
ids = tok.encode(PROMPT)
print(f"prompt={PROMPT!r} ids={ids}")

# ---- 1) 分片路径 ----
engines = []
for a, b in SPLIT:
    cfg, model, head = build_shard(MD, a, b, DEV)
    engines.append(ShardEngine(cfg, model, head, a, b, DEV))

with torch.inference_mode():
    h = engines[0].embed(torch.tensor([ids], dtype=torch.long, device=DEV))
    for e in engines:
        h = e.forward(h, 0, "selftest")
    shard_logits = engines[-1].logits(h)[0]

# ---- 2) 完整模型 ----
cfg_full = LlamaConfig.from_pretrained(MD, local_files_only=True)
# 完整模型也必须用同一精度，否则 fp16 vs fp32 的差异会掩盖分片 bug
FULL_DTYPE = torch.float16 if DEV.startswith("cuda") else torch.float32
full = LlamaForCausalLM.from_pretrained(MD, dtype=FULL_DTYPE, local_files_only=True).to(DEV).eval()
with torch.inference_mode():
    ref_logits = full(torch.tensor([ids], device=DEV)).logits[0, -1, :]

diff = (shard_logits - ref_logits).abs().max().item()
a1 = int(shard_logits.argmax())
a2 = int(ref_logits.argmax())
print()
print(f"shard_logits {tuple(shard_logits.shape)}  ref_logits {tuple(ref_logits.shape)}")
print(f"max_abs_diff = {diff:.6f}")
print(f"argmax shard={a1} ({tok.decode([a1])!r})  ref={a2} ({tok.decode([a2])!r})")

# fp16 下 logits 量级 ±20，绝对误差 0.02 属于正常的量化噪声（相对误差 <0.2%），
# 不是分片 bug。fp32 路径才需要 1e-2 的严阈值。
TOL = 5e-2 if DEV.startswith("cuda") else 1e-2
ok = diff < TOL and a1 == a2
print(f"tolerance = {TOL} (device={DEV})")
print("RESULT:", "PASS" if ok else "FAIL")

# ---- 3) 增量 decode 一致性（KV cache 是否正确续接）----
if ok:
    with torch.inference_mode():
        # 分片路径：先 prefill，再逐 token
        h = engines[0].embed(torch.tensor([ids], dtype=torch.long, device=DEV))
        for e in engines:
            h = e.forward(h, 0, "dec")
        cur = int(engines[-1].logits(h)[0].argmax())
        pos = len(ids)
        shard_gen = [cur]
        for _ in range(5):
            inp = torch.tensor([[cur]], dtype=torch.long, device=DEV)
            h = engines[0].embed(inp)
            for e in engines:
                h = e.forward(h, pos, "dec")
            cur = int(engines[-1].logits(h)[0].argmax())
            shard_gen.append(cur)
            pos += 1

        # 完整模型：同一路径
        with torch.inference_mode():
            out = full(torch.tensor([ids], device=DEV)).logits[0, -1, :]
        ref_gen = []
        cur2 = int(out.argmax())
        past = None
        full_ids = list(ids)
        for _ in range(6):
            ref_gen.append(cur2)
            full_ids.append(cur2)
            with torch.inference_mode():
                o = full(torch.tensor([full_ids], device=DEV))
            cur2 = int(o.logits[0, -1, :].argmax())

    print(f"shard gen ids = {shard_gen}")
    print(f"ref   gen ids = {ref_gen}")
    print(f"shard text = {tok.decode(shard_gen)!r}")
    print("DECODE:", "PASS" if shard_gen == ref_gen else "FAIL")
