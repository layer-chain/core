#!/usr/bin/env python3
"""从 101 控制面采集真实快照，更新 ai.wgaat.com 的 stats.json。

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
            "RTT 门限为配置值；α/β 跨主机实测值见 DESIGN.md §10，本快照仅反映控制面注册态。",
}

STATS.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
subprocess.check_call(["scp", str(STATS), "115:/data/ai-wgaat/stats.json"])
print(f"updated {captured}: nodes={out['nodes_total']}, chains={out['chains_tracked']}")
