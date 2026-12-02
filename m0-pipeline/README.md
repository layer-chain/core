# M0：本机三分片流水线实测

这不是生产代码，是 `docs/p2p-llm/DESIGN.md` 里 **M0 门槛**的验证实现：用 3 个真实进程跑通
分片前向，把 α / β / γ 从公式里的符号变成秒表上的数字。

```
                 ┌──────────────┐
  orchestrator ──│ L2 :9080     │  POST /v1/route  → 拿到 [w0,w1,w2] 链
  (客户端视角)    └──────────────┘
       │
       │ token ids (int32) 或 hidden (fp16 raw)
       ▼
  ┌─────────┐   hidden   ┌─────────┐   hidden   ┌─────────┐
  │ worker0 │ ─────────► │ worker1 │ ─────────► │ worker2 │
  │ :19081  │            │ :19082  │            │ :19083  │
  │ 0..7    │            │ 8..15   │            │16..21   │
  │ +embed  │            │         │            │+norm+head│
  └─────────┘            └─────────┘            └─────────┘
     每个 worker 只从 safetensors 里读自己那几层的 tensor，
     从不构造完整模型（验证"节点只需持有分片"这个工程前提）
```

## 文件

| 文件 | 作用 |
|---|---|
| `shard_worker.py` | 分片进程。加载本段权重、链式转发、raw fp16 传输、逐跳埋点、`/ping` 端点 |
| `orchestrator.py` | 驱动端。向 L2 要路由、embed、逐跳 POST、反解网络时间、汇总 α/β/γ/TTFT/tok-s |
| `run_m0.ps1` | 一键起停 l2d + 3 个 worker（`-Stop` / `-Status`） |
| `selftest.py` | 数值自检：3 段拼接的 logits 必须与完整模型一致，含增量 decode 一致性 |
| `probe_api.py` | 探明 transformers 5.x 的 `cache` / `out.cache` API 变更 |
| `m0f_fault.ps1` | 故障注入：kill -9 末段 worker，验证 L2 心跳熔断与 503 拒绝路由 |

## 跑法

```powershell
# 0) 数值正确性先行。不要跳过这步：分片拼接有 4 类典型错位
python selftest.py                 # 期望 max_abs_diff < 1e-5, DECODE PASS

# 1) 起 L2 + 3 个 worker
.\run_m0.ps1 -Device cuda          # CPU 机器用 -Device cpu

# 2) 驱动一次生成
python orchestrator.py --model-dir "D:\mddz\models\TinyLlama-1.1B-Chat" `
    --l2 http://127.0.0.1:9080 --prompt "The capital of France is" --max-new 16

# 3) 故障注入（会杀掉 worker2，之后重跑 run_m0.ps1 恢复）
.\m0f_fault.ps1
```

## 分片方案

TinyLlama-1.1B-Chat：22 层 / hidden 2048 / 32 attn heads / 4 kv heads / vocab 32000 / `tie_word_embeddings=false`。

| 分片 | 层 | 额外权重 | 参数量占比 |
|---|---|---|---|
| w0 | 0..7 | `embed_tokens` | ~41% |
| w1 | 8..15 | — | ~36% |
| w2 | 16..21 | `final_norm` + `lm_head` | ~23% |

**两处不改就必错的地方**：

1. **key 重映射**。safetensors 里是 `model.layers.8.*`，装进 `LlamaModel` 必须变成
   `layers.0.*`，否则内部层索引跳号，`DynamicCache` 会出现空洞。
2. **中间段的 `model.norm` 必须换成恒等模块**。`LlamaModel.forward` 结尾无条件执行
   `self.norm`，而 final_norm 属于末段。不管的话，每个中间分片都在用一个**随机初始化**的
   RMSNorm 污染 hidden states —— 不报错、不崩，只是 logits 慢慢烂掉。这是本仓最容易复发的坑，
   `selftest.py` 就是为了钉死它。

## 计时口径（重要）

朴素的"发请求前存时间、收响应后存时间"会把**反序列化和 dtype 转换**算进网络耗时。
实测这么干会得到 α≈10ms 的假象，而真实 loopback 网络只有 0.6ms。所以每个 worker 内部把
一次请求切成四段：

| 段 | 含义 |
|---|---|
| `unpack_us` | 反序列化 + dtype 转换（fp16→fp32 on CPU） + `.to(device)` |
| `fwd_us` | embed（仅首段）+ 分片前向（末段含 lm_head + argmax） |
| `pack_us` | `.cpu()` + `tobytes()` + base64（若 b64） |
| `down_us` | POST 下游并**阻塞**等到下游完整返回（末段为 0） |

`/ping` 端点只回 12 字节 JSON，作为**纯网络基线**，是 α 的下界。

网络时间靠**差分反解**，不靠埋点：

```
net_i = down_us[i] − (unpack_us[i+1] + fwd_us[i+1] + pack_us[i+1] + down_us[i+1])
```

因为 `down_us[i]` 里包含了第 i+1 段的全部处理时间，减掉就是第 i 跳的纯传输。

**CUDA 上必须 `torch.cuda.synchronize()`**。`.to()` / `.cpu()` 是异步的，不同步会把搬运时间
记到相邻的段里，导致"网络耗时"虚高、计算耗时虚低。

## 实测数据

### CPU 基线（i7-12700KF，3 worker × 4 线程，fp32 计算 / fp16 传输）

```
wire baseline (/ping RTT)   median 0.607 ms   min 0.488 ms

prefill  e2e=315.94  fwd=309.70  unpack=0.63  pack=0.13  net=3.35   net_share=1.1%
decode   e2e=254.64  fwd=229.49  unpack=0.45  pack=0.10  net=10.23  net_share=4.0%

TTFT 316.1 ms    decode 254.6 ms/token    steady 3.93 tok/s
α = 5.117 ms/hop   (其中 4.510 ms = 88% 是框架/调度开销，不是网络)
β = 9.592 ms/layer (hop1, 8 layers, cpu)
γ = 4 KB/token/hop (raw fp16, 无压缩)
```

**CPU 数字的用途仅限验证口径，不能拿来外推 70B**：CPU 上计算太慢，把通信占比压到了 4%，
恰好掩盖了真正的问题。看 GPU。

### CUDA（RTX 3060 12GB，fp16 计算 / fp16 传输，3 进程共享一卡）

```
wire baseline (/ping RTT)   median 0.543 ms

prompt=6 tok
  TTFT 29.2 ms   decode 47.5 ms/token   steady 21.07 tok/s
  prefill  e2e=28.87  fwd=21.87  unpack=0.96  pack=0.17  net=3.86  | net_share=13.4%
  decode   fwd=34.15  unpack=1.20  pack=0.18  net=11.21 | net_share=20.2%

prompt=1024 tok
  TTFT 168.4 ms  decode 46.7 ms/token   steady 21.44 tok/s
  prefill  e2e=168.11 fwd=143.02 unpack=6.01  pack=3.06  net=12.39 | net_share=7.4%

α = 2.371 ms/hop (median, p90=18.287)   其中 1.828 ms = 77% 是非网络开销
β = 1.694 ms/layer (hop1, 8 layers)     两次独立测量 1.681 / 1.694
γ = 4.19 MB/hop @ 1024 tok              loopback 有效吞吐 ≈ 676 MB/s
```

**β 的 6 倍差距是本轮最有价值的发现**：TinyLlama 单层 100 MB，3060 带宽 360 GB/s，
理论 memory-bound = 0.28 ms/layer，实测 1.69 ms。说明 8 层的小分片在 GPU 上不是带宽受限，
而是被 kernel launch 支配。**分片太细会让计算效率跌到 1/6** —— 这反向支持了
DESIGN 的“每段 ≥ 10 层”约束。

α 的 p90 = 18.3 ms 是测量 artifact：三个 worker 共享一张卡，CUDA context 切换与显存竞争
会让个别轮次的 `fwd` 突然拉长，反解时被错算到网络上。所以 α/β 都用 **median** 而不是 mean。
真实部署是一进程一卡，不会有这个长尾。

## 已知坑

| 坑 | 现象 | 处置 |
|---|---|---|
| transformers 5.x API 破坏性变更 | `past_key_values` 参数不存在 | 改传 `cache=`，读 `out.cache` |
| `load_state_dict` 返回值顺序 | 诊断信息把 missing 当 unexpected | 顺序是 `(missing, unexpected)` |
| 中间段 `model.norm` | logits 缓慢烂掉，不报错 | 非末段替换成 `_Identity()` |
| Windows 上 l2d 的 `-state /var/lib/...` | `mkdir \var: Access is denied` | 传 `-state ""`，M0 不需要持久化 |
| 3 个 worker 抢满 CPU 核 | 延迟抖动、数据不可信 | `--threads 4` 显式限制 |
| PowerShell 5.1 空数组 | `if ($j.rejected)` 对空数组返回 false | 用 `@($j.rejected).Count -gt 0` |

## 它证明了什么 / 没证明什么

**证明了**：

- 分片前向的数值正确性（`max_abs_diff` ~7e-6，增量 decode 与完整模型逐 token 一致）
- 节点只需持有本分片权重（safetensors 按 key 懒加载，全程未构造完整模型）
- L2 的心跳熔断是"拒绝整链"而不是"截短后返回 200"——这条在 P2P 里是正确性的底线
- α 的构成可以拆开：loopback 上 88% 的"通信开销"其实是序列化与调度

**没证明**（M1 之后的事）：

- 跨公网的真实 RTT 下表现如何（需要两台异地机器）
- 多序列并发时的 KV cache 调度与显存压力
- 节点掉线后的中间态恢复（当前只验证了"拒绝新路由"）

---

## 跨机实验（M0 Step 1）：把末段放到远端 CPU

上面是单机三分片的 loopback 基线。跨机实验把 worker2（末段 16..21 + norm + lm_head）
放到一台远端机器，用 SSH 隧道跨过云防火墙，测真实公网 RTT 下的 α / β。

**拓扑**：本地两张 GPU 跑 shard 0/1，远端 CPU 跑 shard 2；L2 控制面在远端，本地经隧道访问。

| 端口 | 用途 |
|---|---|
| `29080` → 远端 `9080` | L2 控制面（`/v1/route`、`/healthz`） |
| `29083` → 远端 `19083` | worker2 的推理端点 |

**先开隧道**（否则 w1 的下一跳是死地址，链会在运行期才炸）：

```bash
ssh -N -L 29080:127.0.0.1:9080 -L 29083:127.0.0.1:19083 <remote>
```

**Windows（本地侧）**：`.\run_cross.ps1` 启动 w0/w1；`-Stop` 停止；`-Status` 看端口。
脚本假设远端控制面已就绪、隧道已通，不会自己建隧道。

**远端侧脚本**（在远端机器上执行，按用途分）：

| 脚本 | 作用 | 注意 |
|---|---|---|
| `remote_probe.sh` / `remote_status.sh` | 只读巡检：OS / 依赖 / 权重 / 端口 / 内存 | 无副作用 |
| `remote_pip_probe.sh` / `remote_deps.sh` / `remote_setup.sh` | 探测镜像速度、安装 torch(CPU) + transformers | 会写 venv |
| `remote_ports.sh` / `remote_fw.sh` | 查端口归属、判定防火墙拦截点 | 只读 |
| `remote_deploy.sh` / `remote_m0.sh` | 改 l2d 单元为 3 分片、归档旧 state、起停 worker2 | **会 `systemctl restart` 并改 systemd 配置，先确认目标机器** |
| `remote_start_w2.sh` | 起 worker2（含 `--advertise` 对外地址） | 会 `pkill -f shard_worker.py` |

`shard_worker.py` 为跨机新增 `--host`（监听地址）与 `--advertise`（注册到 L2 的对外地址）；
单机 loopback 不传这两个参数，行为与之前完全一致。

**安全提醒**：这些脚本会 `sudo sed` 改 systemd 单元、`pkill` 进程、`restart l2d`。
只在实验机上跑，不要对生产机执行；脚本里的 IP / 端口是示例值，使用前按实际环境改。
