#!/usr/bin/env python3
"""M0 流水线客户端：向 L2 要一条链，驱动 prefill + decode，采集实测指标。

要回答的问题只有一个：
    把 DESIGN.md 5.5 里那个 Σc_i = n × 17ms 的假设，换成实测的 β，
    70B/8 节点那套数字还站得住吗？

所以输出必须是可回填的数字，而不是"跑通了"。每次响应都带上逐跳
(fwd_us, down_us)，客户端据此反解出纯网络时间：

    net_i = down_us[i] - (fwd_us[i+1] + down_us[i+1])

统计口径：
    TTFT   = 发出 prefill 到拿到第一个新 token
    tok/s  = 稳态 decode 阶段（排除首 token）
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

import requests
import torch
from transformers import AutoTokenizer

DTYPE = torch.float16


# --------------------------------------------------------------------------
# 路由
# --------------------------------------------------------------------------

def route_from_l2(l2: str, model: str, prompt_tokens: int, max_new: int, pool: str) -> list[str]:
    body = {
        "model": model,
        "prompt_tokens": prompt_tokens,
        "max_new_tokens": max_new,
        "client_pool": pool,
        "debug": True,
    }
    r = requests.post(f"{l2.rstrip('/')}/v1/route", json=body, timeout=10)
    if r.status_code != 200:
        raise SystemExit(f"route failed HTTP {r.status_code}: {r.text[:400]}")
    data = r.json()
    chain = data.get("chain") or []
    if not chain:
        raise SystemExit(f"empty chain: {data}")
    print(f"[l2] chain_id={data['chain_id']} hops={len(chain)} "
          f"est_token_ms={data.get('est_token_ms')} timeout_ms={data.get('timeout_ms')}")
    for h in chain:
        print(f"     shard={h['shard_idx']} {h['addr']} layers={h['layer_from']}..{h['layer_to']}")
    return [h["addr"] for h in chain]


def report_to_l2(l2: str, chain_id: str, ok: bool, tokens: int, elapsed_ms: int, bad_node: str = ""):
    body = {"chain_id": chain_id, "ok": ok, "tokens": tokens, "elapsed_ms": elapsed_ms}
    if bad_node:
        body["bad_node"] = bad_node
    try:
        requests.post(f"{l2.rstrip('/')}/v1/report", json=body, timeout=10)
    except Exception as e:
        print(f"[l2] report failed: {e}")


# --------------------------------------------------------------------------
# 单轮调用
# --------------------------------------------------------------------------

def call_chain(first_addr: str, token_ids: list[int], start_pos: int, encoding: str,
               timeout: float) -> tuple[int, str, float]:
    """把 token_ids 送进链首，返回 (next_token_id, trace, e2e_seconds)。"""
    arr = torch.tensor(token_ids, dtype=torch.int32).numpy().tobytes()
    headers = {
        "Content-Type": "application/octet-stream",
        "X-Req-Id": "m0",
        "X-Start-Pos": str(start_pos),
        "X-Encoding": encoding,
    }
    t0 = time.perf_counter()
    r = requests.post(f"http://{first_addr}/forward", data=arr, headers=headers, timeout=timeout)
    dt = time.perf_counter() - t0
    if r.status_code != 200:
        raise SystemExit(f"chain returned HTTP {r.status_code}: {r.text[:400]}")
    data = r.json()
    return int(data["next_token_id"]), data.get("trace", ""), dt


def parse_trace(trace: str) -> list[dict]:
    """trace = 'idx,unpack_us,fwd_us,pack_us,down_us;...'

    四段分开计时是 M0 第一轮踩到的坑：最初只记 fwd 和 down，
    结果 loopback 上算出 alpha=10ms/hop。拆开后才看清那 10ms 里
    大半是 fp16->fp32 的类型转换和 tobytes()，真正网络不到 1ms。
    """
    hops = []
    for part in trace.split(";"):
        part = part.strip()
        if not part:
            continue
        f = part.split(",")
        if len(f) != 5:
            continue
        hops.append({
            "idx": int(f[0]),
            "unpack_us": int(f[1]),
            "fwd_us": int(f[2]),
            "pack_us": int(f[3]),
            "down_us": int(f[4]),
        })
    hops.sort(key=lambda x: x["idx"])
    return hops


def split_net(hops: list[dict]) -> list[float]:
    """反解每跳的纯网络往返。

    down_us[i] = 发请求 + 下游(unpack+fwd+pack+down) + 收响应
    所以  net_i = down_us[i] - 下游四段总和
    最后一跳没有下游，返回 0。
    """
    net = []
    for i in range(len(hops)):
        if i == len(hops) - 1:
            net.append(0.0)
        else:
            d = hops[i + 1]
            downstream = d["unpack_us"] + d["fwd_us"] + d["pack_us"] + d["down_us"]
            net.append(max(0.0, float(hops[i]["down_us"] - downstream)))
    return net


def measure_wire(addrs: list[str], rounds: int = 30) -> tuple[float, float]:
    """纯网络基线：只打 /ping，不传任何张量。

    这个数是 alpha 的下界。如果实际 net_i 远高于它，多出来的就是
    序列化/框架开销，而不是网络——这个差值才是值得优化的部分。
    """
    s = requests.Session()
    vals = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        try:
            s.get(f"http://{addrs[0]}/ping", timeout=5)
        except Exception:
            return -1.0, -1.0
        vals.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(vals), min(vals)


# --------------------------------------------------------------------------
# 主流程
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="与 worker 相同的模型目录，用于 tokenizer")
    ap.add_argument("--l2", default="", help="L2 地址；给了就向它要路由")
    ap.add_argument("--addrs", default="", help="不给 L2 时手工指定链，逗号分隔")
    ap.add_argument("--model-name", default="tinyllama-1.1b")
    ap.add_argument("--pool", default="local-m0")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--prompt-tokens", type=int, default=0,
                    help="忽略 --prompt，用重复文本精确生成 N 个 token（测 γ 用）")
    ap.add_argument("--max-new", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=1, help="预热轮数，不计入统计")
    ap.add_argument("--encoding", default="raw", choices=["raw", "b64"])
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model_dir)
    if args.prompt_tokens > 0:
        seed = "The quick brown fox jumps over the lazy dog. "
        pool_ids = tok.encode(seed * (args.prompt_tokens // 8 + 8))
        prompt_ids = pool_ids[:args.prompt_tokens]
        print(f"[prompt] {len(prompt_ids)} tokens (synthetic, repeated filler)")
    else:
        prompt_ids = tok.encode(args.prompt)
        print(f"[prompt] {len(prompt_ids)} tokens: {args.prompt!r}")

    chain_id = ""
    if args.l2:
        r = requests.post(
            f"{args.l2.rstrip('/')}/v1/route",
            json={"model": args.model_name, "prompt_tokens": len(prompt_ids),
                  "max_new_tokens": args.max_new, "client_pool": args.pool, "debug": True},
            timeout=10,
        )
        if r.status_code != 200:
            raise SystemExit(f"route failed HTTP {r.status_code}: {r.text[:500]}")
        data = r.json()
        chain = data.get("chain") or []
        if not chain:
            raise SystemExit(f"empty chain: {data}")
        chain_id = data.get("chain_id", "")
        print(f"[l2] chain_id={chain_id} hops={len(chain)} "
              f"est_token_ms={data.get('est_token_ms')} model_timeout_ms={data.get('timeout_ms')}")
        for h in chain:
            print(f"     shard={h['shard_idx']} {h['addr']} layers={h['layer_from']}..{h['layer_to']}")
        addrs = [h["addr"] for h in chain]
    else:
        addrs = [a.strip() for a in args.addrs.split(",") if a.strip()]
        if not addrs:
            raise SystemExit("need --l2 or --addrs")

    device_label = "?"
    for i, a in enumerate(addrs):
        try:
            h = requests.get(f"http://{a}/health", timeout=5).json()
            if i == 0:
                device_label = h.get("device", "?")
            print(f"[health] {a} shard={h['shard']} head={h['is_head']} tail={h['is_tail']}")
        except Exception as e:
            raise SystemExit(f"worker {a} unreachable: {e}")

    # 纯网络基线：alpha 的下界。net_i 与它的差值才是序列化/框架开销。
    wire_med, wire_min = measure_wire(addrs)
    print(f"[wire] /ping RTT median={wire_med / 1000:.3f}ms  min={wire_min / 1000:.3f}ms")

    # ---- 预热 ----
    for _ in range(args.warmup):
        _, tr, _ = call_chain(addrs[0], prompt_ids, 0, args.encoding, args.timeout)
        _ = parse_trace(tr)
    if args.warmup:
        print(f"[warmup] {args.warmup} round(s) done")

    # ---- prefill（TTFT 的核心）----
    t_start = time.perf_counter()
    next_id, trace, prefill_dt = call_chain(addrs[0], prompt_ids, 0, args.encoding, args.timeout)
    ttft = time.perf_counter() - t_start
    prefill_hops = parse_trace(trace)

    generated = [next_id]
    pos = len(prompt_ids)
    step_dts: list[float] = []
    step_hops: list[list[dict]] = []

    # ---- decode ----
    for i in range(args.max_new - 1):
        next_id, trace, dt = call_chain(addrs[0], [generated[-1]], pos, args.encoding, args.timeout)
        generated.append(next_id)
        pos += 1
        step_dts.append(dt)
        step_hops.append(parse_trace(trace))

    text = tok.decode(generated)
    print()
    print(f"[output] {text!r}")

    # ---- 指标 ----
    print()
    print("=" * 66)
    print("M0 MEASURED")
    print("=" * 66)
    print(f"  prompt_tokens            {len(prompt_ids)}")
    print(f"  generated_tokens         {len(generated)}")
    print(f"  TTFT                     {ttft * 1000:.1f} ms   (prefill + 1st token)")
    if step_dts:
        steady = statistics.mean(step_dts)
        print(f"  decode per token         {steady * 1000:.1f} ms   "
              f"(min {min(step_dts) * 1000:.1f} / max {max(step_dts) * 1000:.1f})")
        print(f"  steady tok/s             {1.0 / steady:.2f}")
    vram = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0
    print(f"  client-side torch VRAM   {vram:.0f} MB (only tokenizer here, ~0)")
    print()

    n = len(addrs)

    def summarize(label: str, hops: list[dict], total_dt: float | None = None):
        if not hops:
            return None
        net = split_net(hops)
        unpack = sum(h["unpack_us"] for h in hops)
        fwd = sum(h["fwd_us"] for h in hops)
        pack = sum(h["pack_us"] for h in hops)
        netv = sum(net)
        print(f"  [{label}]")
        if total_dt:
            e2e = total_dt * 1e6
            print(f"    e2e={e2e / 1000:.2f}ms | fwd={fwd / 1000:.2f}  "
                  f"unpack={unpack / 1000:.2f}  pack={pack / 1000:.2f}  "
                  f"net={netv / 1000:.2f}  | net_share={netv / e2e * 100:.1f}%")
        for i, h in enumerate(hops):
            tag = "head" if i == 0 else ("tail" if i == n - 1 else "mid ")
            net_s = f"{net[i] / 1000.0:7.2f}" if i < n - 1 else "      -"
            print(f"    hop{i} ({tag})  unpack={h['unpack_us'] / 1000.0:6.2f}  "
                  f"fwd={h['fwd_us'] / 1000.0:7.2f}  pack={h['pack_us'] / 1000.0:5.2f}  "
                  f"net={net_s}")
        return net

    print("  -- prefill --")
    pnet = summarize("prefill", prefill_hops, prefill_dt)
    dnet = None
    if step_hops:
        print()
        print("  -- decode (mean over steps) --")
        mean_hops = []
        for i in range(n):
            mean_hops.append({
                "idx": i,
                "unpack_us": int(statistics.mean(h[i]["unpack_us"] for h in step_hops)),
                "fwd_us": int(statistics.mean(h[i]["fwd_us"] for h in step_hops)),
                "pack_us": int(statistics.mean(h[i]["pack_us"] for h in step_hops)),
                "down_us": int(statistics.mean(h[i]["down_us"] for h in step_hops)),
            })
        dnet = summarize("decode", mean_hops, statistics.mean(step_dts))

    # ---- 回填 DESIGN.md 需要的三个数 ----
    if step_hops and pnet and dnet:
        # beta 用中间段算：首段含 embed，末段含 lm_head，都不是纯 transformer 层。
        # 用 median 而不是 mean：3 个 worker 共享同一块 GPU，CUDA context 切换与
        # 显存竞争会让个别轮次的 fwd 突然拉长几毫秒，均值会被拖高。
        mid = 1 if n >= 3 else 0
        mid_layers = _local_layers([addrs[mid]])
        mid_fwd = [h[mid]["fwd_us"] for h in step_hops if h[mid]["fwd_us"] > 0]
        beta_layer = statistics.median(mid_fwd) / 1000.0 / max(1, mid_layers)
        # alpha：逐轮反解每一跳，把所有 (step, hop) 的样本合起来取 median。
        # 注意不能先对各段均值再相减——均值相减会把不同轮次的抖动错配到某一跳上。
        all_nets: list[float] = []
        for hops in step_hops:
            nets = split_net(hops)
            all_nets.extend(nets[:-1])
        all_nets = [x for x in all_nets if x > 0]
        alpha = statistics.median(all_nets) / 1000.0 if all_nets else 0.0
        alpha_p90 = (statistics.quantiles(all_nets, n=10)[-1] / 1000.0) if len(all_nets) >= 10 else alpha
        seq = len(prompt_ids)
        hidden = 2048
        prefill_mb = seq * hidden * 2 / 1e6
        print()
        print("  -- 回填 DESIGN.md 的参数 --")
        print(f"    alpha  per-hop wire RTT (decode)   {alpha:7.3f} ms  p90={alpha_p90:.3f}"
              f"   [ping baseline {wire_med / 1000:.3f} ms]")
        print(f"    beta   per-layer forward            {beta_layer:7.3f} ms/layer"
              f"   (hop{mid}, {mid_layers} layers, {device_label}, median)")
        print(f"    gamma  prefill net per hop          {sum(pnet) / 1000:7.2f} ms"
              f"   for {seq} tok / {prefill_mb:.2f} MB per hop")
        if alpha > 0 and wire_med > 0:
            overhead = alpha - wire_med / 1000.0
            print(f"    alpha 中非网络部分                    {overhead:7.3f} ms"
                  f"   ({overhead / alpha * 100:.0f}% of alpha，序列化/框架开销)")

    if chain_id:
        total_ms = int((ttft + sum(step_dts)) * 1000)
        report_to_l2(args.l2, chain_id, True, len(generated), total_ms)
        print(f"\n  reported to L2: chain={chain_id} ok=true tokens={len(generated)}")


def _local_layers(addrs: list[str]) -> int:
    """从第一个 worker 的 /health 里取本地层数，用于把 fwd_us 折成 per-layer。"""
    try:
        h = requests.get(f"http://{addrs[0]}/health", timeout=5).json()
        a, b = h["shard"]
        return max(1, b - a + 1)
    except Exception:
        return 1


if __name__ == "__main__":
    main()
