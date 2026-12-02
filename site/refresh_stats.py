#!/usr/bin/env python3
"""从 101 控制面采集真实快照 + M0 bench 摘要，更新 ai.wgaat.com 的 stats.json。

用法：python refresh_stats.py
前提：本机 ~/.ssh/config 中已有 101、115 两个别名，且密钥可用。
说明：控制面只监听 101 的 127.0.0.1:9080，尚未对公网暴露，
      所以主页看板使用「SSH 只读采集 + 时间戳」的快照，而不是实时 API。
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATS = ROOT / "stats.json"


def sh(*args):
    return subprocess.check_output(args, text=True).strip()


raw = sh("ssh", "101", "curl -s -m 3 http://127.0.0.1:9080/healthz")
captured = sh("ssh", "101", "date +%Y-%m-%dT%H:%M:%S%:z")
d = json.loads(raw)
store = d.get("store", {})

# ---- M0 bench 摘要（回填两路径对比） ----
# 数据来自 m0-pipeline/bench_cross.py (SSH 隧道) 和 bench_pub.py (公网直连)
# 2026-12-03 两轮跑测，已在 DESIGN.md §10 详细展开
m0_bench = {
    "captured_at": "2026-12-03T02:45:00+08:00",
    "model": "TinyLlama-1.1B-Chat 1.1B fp16",
    "shards": "0-7(CUDA,本地) → 8-15(CUDA,本地) → 16-21(CPU,腾讯云101)",
    "prompt_tokens": 6,
    "benchmark_rounds": 10,
    "paths": [
        {
            "name": "SSH tunnel (baseline)",
            "hop1_to_hop2_net_ms": 36.19,  # 第一轮，有 CPU fwd 淹没效应
            "ping_w2_ms": 123.96,
            "decode_ms_per_token": 124.7,
            "tok_per_s": 8.02,
            "hop_fwd_ms": [10.96, 9.76, 42.91],  # w0, w1, w2
            "note": "SSH -L 本地端口转发，hop1→hop2 反解 RTT 被 hop2 CPU fwd=43ms 淹没，仅作基线"
        },
        {
            "name": "Public IP direct (ground truth)",
            "hop1_to_hop2_net_ms": 104.69,  # 第二轮，干净值
            "ping_w2_ms": 107.48,
            "decode_ms_per_token": 200.9,
            "tok_per_s": 4.98,
            "hop_fwd_ms": [15.91, 11.72, 42.20],  # w0/w1 有 GPU 抢带宽噪声
            "note": "腾讯云轻量防火墙面板放通 19083 后公网直连，hop1→hop2 104.69ms ≈ ping 基线 107.48ms"
        }
    ],
    "denoised_betas_ms_per_layer": {
        "cuda_fwd_per_layer": 1.22,       # 取两轮低值，消 GPU 抢带宽噪声
        "cpu_fwd_per_layer": 7.03,        # 两轮一致
        "alpha_hop1_to_hop2_ms": 104.69,  # 公网直连反解，干净 RTT
        "ssh_overhead_ms_per_end_to_end": 16.5,  # 123.96 - 107.48
        "deduced_tok_per_s_pure_cuda_3hop": 7.5,  # 合成：hop2 换 CUDA 后理论稳态
        "deduced_tok_per_s_cpu_3hop": 5.9,        # 合成：消 GPU 抢带宽噪声后的 CPU 链稳态
    },
    "go_no_go": "3 跳跨公网 RTT=105ms 下合成纯 GPU 稳态 ≈ 7.5 tok/s，远高于 DESIGN §5.7 估算的公网长链 tok/s<2。但当前硬件全 CPU，w2 瓶颈 42ms 是真实 Go 条件——需要 GPU 实例验证真实跨主机全 CUDA 链。"
}

out = {
    "captured_at": captured,
    "source": "101.34.68.22:9080/healthz (SSH 只读采集)",
    "live": False,
    "status": d.get("status", "unknown"),
    "nodes_total": store.get("nodes_total", 0),
    "nodes_ready": store.get("nodes_ready", 0),
    "nodes_unready": store.get("nodes_unready", 0),
    "chains_tracked": store.get("chains_tracked", 0),
    "same_pool_rtt_ms": d.get("same_pool_rtt_ms", 15),
    "cross_pool_rtt_ms": d.get("cross_pool_rtt_ms", 60),
    "layer_ms": d.get("layer_ms", 1.7),
    "nshards": d.get("nshards", 8),
    "heartbeat_ttl": store.get("heartbeat_ttl", "30s"),
    "uptime_s": d.get("uptime_s", 0),
    "note": "控制面尚未对公网暴露；本文件为定时采集的快照，不是实时数据。"
            "α/β 跨主机实测值见 m0_bench 字段及 DESIGN.md §10，"
            "本快照仅反映控制面注册态。",
    "m0_bench": m0_bench,
}

STATS.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
subprocess.check_call(["scp", str(STATS), "115:/data/ai-wgaat/stats.json"])
print(f"updated {captured}: nodes={out['nodes_total']}, chains={out['chains_tracked']}")
print(f"  m0_bench paths={len(m0_bench['paths'])}, alpha={m0_bench['denoised_betas_ms_per_layer']['alpha_hop1_to_hop2_ms']}ms")
