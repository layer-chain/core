# CONTRIBUTING — P2P LLM 推理链 (mddmx)

这个仓库不是一个"通用框架"，而是一个带 **M0/M1/M2/M3 里程碑 + 硬约束 Go/No-Go 判据** 的分布式分片推理原型。提交代码前，必须先读 `docs/p2p-llm/DESIGN.md` 第 1 节到第 10 节，否则很可能做出与项目方向相反的改动。

## 提交前必做

| 改动范围 | 必做 |
|---|---|
| `shard_worker.py` 任何改动 | 跑 `selftest.py`（数值对拍 + trace 格式），输出 `max_abs_diff` < 0.05 才准合 |
| 跨主机拓扑改动 | 必须同时更新 `m0-pipeline/bench_cross.py` 和 `bench_pub.py`，提供两路径对比数据 |
| L2 控制面 Go 代码 | 跑 `go test ./...`，router/chain 的单测覆盖率保持 ≥ 70% |
| benchmark 数据更新 | 同时更新 `site/stats.json` 中 `m0_bench` 字段 + `DESIGN.md` §10 回填 |

## 分支策略

- `main`：里程碑 tag（M0 / M0.1 / M1 ...），每一个 tag 对应 DESIGN.md 一章
- 功能分支命名：`<milestone>-<area>-<short>`，例如 `m0-fault-36ms-sinkhole`
- 合并前必须附 `benchmark.yml` 填的 issue 或 PR 描述（M0/M1 里程碑强制要求）

## 不做的事（提前封杀常见方向）

1. **跳过 benchmark 直接改协议**：DESIGN §11 的风险登记表 R3-R6 覆盖了协议层可能引发的错误（序列化 → 延迟测量污染、NAT 假设 → 直连率虚高、心跳松弛 → 路由风暴），协议层改动必须附两路径 benchmark 数据
2. **把 CPU 节点当作 GPU 节点对待**：M0 bench 已测出 β_cpu = 7.03ms/layer vs β_cuda = 1.22ms/layer，5.8× 差距。任何涉及"节点对等假设"的协议改动必须先声明假设适用的硬件范围
3. **放宽心跳 TTL**：DESIGN §5.6 固定 30s，放宽到 120s 会导致"被 NAT 回收的僵尸节点"在路由表里存活 2 分钟以上——这个改动必须在 M2 穿透成功率实测 > 70% 后才能考虑
4. **用 SSH 隧道掩盖真实网络问题**：benchmark 中可以用 SSH 隧道作为开发期 baseline，但最终 Go/No-Go 判据必须基于**公网直连**数据（不带加密封装的 RTT）
5. **生产服务器上传源码**：DESIGN §11 红线，`dist/` 目录只放二进制，部署脚本只拷 dist + 配置

## Benchmark 数据口径（非 negotiable）

- 每 hop 四段打点：`unpack / fwd / pack / down`，网络 RTT 通过差分反解 `net = down - 下游(unpack+fwd+pack+down)`
- 外部基线用 `/ping` 端点（纯 HTTP 往返，非 `ping -c`），避免操作系统级调度差
- 跨主机场景必须同时跑 SSH 隧道 + 公网直连两条路径，差值 ≥ 10ms 视为"SSH 淹没效应"被引入了
- 不做 NTP 对齐声明的跨主机数据不入库，timestamp 偏差 > 5ms 的段自动丢弃

## 许可证

`LICENSE` 文件声明的 MIT 适用整个仓库。benchmark 数据（`site/stats.json` 的 `m0_bench` 字段）同时受 `DESIGN.md` §12 知识产权声明覆盖。
