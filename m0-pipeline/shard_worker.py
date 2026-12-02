#!/usr/bin/env python3
"""TinyLlama 单分片 worker —— M0 流水线实测用。

三个刻意的设计决定：

1. 只加载自己那几层的权重。用 safetensors.safe_open 按 key 过滤，
   不把 2.2GB 全量权重读进来。这条性质本身就是 DESIGN.md 里
   "节点只需持有分片" 的前提，M0 顺手验证它。

2. 链式转发而非逐跳回调。上游算完直接 POST 给下游并阻塞等待，
   于是单请求延迟严格等于 T = Σc_i + Σnet_i，与 DESIGN.md 5.2 对齐。
   如果改成客户端逐跳调用，中途的控制权往返会污染 α 的测量。

3. 跳间用 raw float16，不用 JSON/base64。base64 会让体积膨胀 33%
   并引入一次编解码，那属于"待优化的开销"，不能混进 baseline 的 α。
   想对比优化收益时用 --encoding b64 跑第二组。

埋点格式（响应头 X-Trace）：
    idx,fwd_us,down_us;idx,fwd_us,down_us;...
其中 down_us 是从"开始 POST 下游"到"收到下游完整响应"的时间，
它包含了下游的全部耗时。所以纯网络时间要反解：
    net_i = down_us[i] - (fwd_us[i+1] + down_us[i+1])
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import requests
import torch
from safetensors import safe_open
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaModel

DTYPE = torch.float16  # 线格式：跳间传输永远是 fp16，与计算精度解耦
MAX_CACHES = 16  # 单 worker 同时保留的会话数上限，超出按 LRU 淘汰


def compute_dtype(device: str, force: str = "auto") -> torch.dtype:
    """决定计算精度。

    auto：CUDA 用 fp16；CPU 默认 fp32（算子覆盖最全）。
    内存紧张的 CPU 节点可以显式 --dtype fp16：实测 Llama 在 CPU fp16 能跑通，
    权重与激活内存减半，代价是慢 2-3 倍。101 云主机只有 1.7GB 可用内存，
    6 层 fp32 要 1.45GB，会直接 OOM，必须走 fp16。
    """
    if force == "fp16":
        return torch.float16
    if force == "fp32":
        return torch.float32
    return DTYPE if device.startswith("cuda") else torch.float32


def _sync(device: torch.device) -> None:
    """CUDA 的 .to()/.cpu() 是异步的，不同步会把搬数据的耗时记到下一段。"""
    if device.type == "cuda":
        torch.cuda.synchronize()


# --------------------------------------------------------------------------
# 权重分片加载
# --------------------------------------------------------------------------

def pick_ckpts(model_dir: str) -> list[str]:
    """定位 safetensors 分片文件（单文件或 model-0000N-of-0000M 都支持）。"""
    files = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not files:
        raise SystemExit(f"no .safetensors under {model_dir}")
    # index 文件不是权重
    return [f for f in files if not f.endswith(".index.json")]


def load_shard_weights(ckpt_files, layer_from: int, layer_to: int, total_layers: int):
    """从 safetensors 里只取出本分片需要的张量。

    返回 (state_dict_for_LlamaModel, lm_head_weight_or_None)。
    键名从 model.layers.{global}.* 重映射为 layers.{local}.*，
    这样 LlamaModel 内部看到的层索引永远是 0..n_local-1，KV cache 不会出现空洞。
    """
    want_embed = layer_from == 0
    want_head = layer_to == total_layers - 1
    state: dict[str, torch.Tensor] = {}
    lm_head = None
    seen_layers: set[int] = set()

    for path in ckpt_files:
        with safe_open(path, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("model.layers."):
                    idx = int(key.split(".")[2])
                    if not (layer_from <= idx <= layer_to):
                        continue
                    local = idx - layer_from
                    new_key = key.replace(f"model.layers.{idx}.", f"layers.{local}.")
                    state[new_key] = f.get_tensor(key)
                    seen_layers.add(idx)
                elif want_embed and key == "model.embed_tokens.weight":
                    state["embed_tokens.weight"] = f.get_tensor(key)
                elif want_head and key == "model.norm.weight":
                    state["norm.weight"] = f.get_tensor(key)
                elif want_head and key in ("lm_head.weight", "model.lm_head.weight"):
                    lm_head = f.get_tensor(key)

    missing = set(range(layer_from, layer_to + 1)) - seen_layers
    if missing:
        raise SystemExit(f"checkpoint missing layers {sorted(missing)} of {layer_from}..{layer_to}")
    return state, lm_head


class _Identity(torch.nn.Module):
    """占位模块。

    LlamaModel.forward 在最后会无条件执行 self.norm，但流水线中间段的输出
    不应该被 final_norm 处理（它属于末段）。如果放任不管，中间段的 norm
    是一个随机初始化的 RMSNorm，会把每跳 hidden states 彻底污染——
    实测表现为 logits 全错，argmax 与完整模型完全无关。
    """

    def forward(self, x):
        return x


def build_shard(model_dir: str, layer_from: int, layer_to: int, device: str,
                dtype_force: str = "auto"):
    cfg = LlamaConfig.from_pretrained(model_dir)
    total_layers = cfg.num_hidden_layers
    if not (0 <= layer_from <= layer_to < total_layers):
        raise SystemExit(f"bad range {layer_from}..{layer_to}, model has {total_layers} layers")

    ckpts = pick_ckpts(model_dir)
    state, lm_head_w = load_shard_weights(ckpts, layer_from, layer_to, total_layers)

    cfg.num_hidden_layers = layer_to - layer_from + 1
    cfg.use_cache = True
    # 不强制 attn 实现：transformers 5.x 默认走 sdpa，比 eager 更接近生产。
    # M0 要测的是"真实链路延迟"，不是"最保守实现"。

    t0 = time.perf_counter()
    cdt = compute_dtype(device, dtype_force)
    # 用目标精度直接构造，避免“fp32 临时模型 + fp16 state”的双份内存峰值。
    # 101 节点可用内存只有 1.7GB，这一步是它能不能跑起来的关键。
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(cdt)
    try:
        model = LlamaModel(cfg)
    finally:
        torch.set_default_dtype(prev_dtype)
    t_init = time.perf_counter()
    # 注意：load_state_dict 返回 (missing_keys, unexpected_keys)
    missing, unexpected = model.load_state_dict(state, strict=False)
    t_load = time.perf_counter()
    is_tail = layer_to == total_layers - 1

    # 非末段：把 final_norm 换成恒等，否则中间段输出会被随机 RMSNorm 污染。
    if not is_tail:
        model.norm = _Identity()
        missing = [m for m in missing if m != "norm.weight"]

    # 非首段：embed_tokens 没加载（仍是随机初始化），而前向只走 inputs_embeds，
    # 永远不会调用它。换成恒等模块，省 131MB 显存（fp16），也让 embed 标志不再骗人。
    if layer_from != 0:
        model.embed_tokens = _Identity()
        missing = [m for m in missing if not m.startswith("embed_tokens.")]

    if unexpected:
        print(f"[warn] unexpected keys: {unexpected[:5]}", flush=True)
    if missing:
        print(f"[warn] missing keys: {missing[:5]}", flush=True)

    model = model.to(device=device, dtype=cdt).eval()
    t_move = time.perf_counter()

    head = None
    if lm_head_w is not None:
        vocab, hidden = lm_head_w.shape
        # 必须在构造时就指定 dtype：copy_ 不会改变目标 tensor 的 dtype，
        # 否则 head 停在 fp32，前向时 fp16 activation 会和它撞出 Half != float。
        head = torch.nn.Linear(hidden, vocab, bias=False, device=device, dtype=cdt)
        with torch.no_grad():
            head.weight.copy_(lm_head_w.to(dtype=cdt))
        head = head.eval()

    print(
        f"[worker] layers {layer_from}..{layer_to} of {total_layers} "
        f"({layer_to - layer_from + 1} local) embed={layer_from == 0} "
        f"lm_head={head is not None} device={device} dtype={cdt} "
        f"init_ms={(t_init - t0) * 1000:.0f} load_ms={(t_load - t_init) * 1000:.0f} "
        f"move_ms={(t_move - t_load) * 1000:.0f}",
        flush=True,
    )
    return cfg, model, head


# --------------------------------------------------------------------------
# KV cache
# --------------------------------------------------------------------------

class CachePool:
    """按 req_id 隔离 KV cache。decode 每一轮复用同一份。"""

    def __init__(self):
        self._d: dict[str, object] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()

    def new(self):
        try:
            from transformers.cache_utils import DynamicCache

            return DynamicCache()
        except Exception:
            return None  # 老版本 transformers 传 None 让其内部按 tuple 管理

    def get(self, req_id: str):
        with self._lock:
            if req_id in self._d:
                return self._d[req_id]
            return None

    def put(self, req_id: str, cache) -> None:
        with self._lock:
            if req_id not in self._d:
                self._order.append(req_id)
            self._d[req_id] = cache
            while len(self._order) > MAX_CACHES:
                old = self._order.pop(0)
                self._d.pop(old, None)

    def drop(self, req_id: str) -> bool:
        with self._lock:
            if req_id in self._order:
                self._order.remove(req_id)
            return self._d.pop(req_id, None) is not None

    def size(self) -> int:
        with self._lock:
            return len(self._d)


# --------------------------------------------------------------------------
# 前向
# --------------------------------------------------------------------------

class ShardEngine:
    def __init__(self, cfg, model, head, layer_from, layer_to, device, dtype_force="auto"):
        self.cfg = cfg
        self.model = model
        self.head = head
        self.layer_from = layer_from
        self.layer_to = layer_to
        self.device = torch.device(device)
        self.cdt = compute_dtype(device, dtype_force)
        self.hidden = cfg.hidden_size
        self.is_head = layer_from == 0
        self.is_tail = head is not None
        self.caches = CachePool()

    def forward(self, h: torch.Tensor, start_pos: int, req_id: str) -> torch.Tensor:
        """h: [1, seq_len, hidden]，已在 device 上。start_pos 是本轮第一 token 的全局位置。"""
        seq_len = h.shape[1]
        kv_len = start_pos + seq_len

        pos = torch.arange(start_pos, kv_len, device=self.device, dtype=torch.long).unsqueeze(0)
        # 2D 全 1 的 mask，LlamaModel 内部会再叠因果掩码。
        mask = torch.ones((1, kv_len), device=self.device, dtype=torch.long)

        cache = self.caches.get(req_id)
        with torch.inference_mode():
            out = self.model(
                inputs_embeds=h,
                attention_mask=mask,
                position_ids=pos,
                cache=cache,  # transformers 5.x 把 past_key_values 改名成了 cache
                use_cache=True,
            )
        if out.cache is not None:
            self.caches.put(req_id, out.cache)
        return out.last_hidden_state

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        with torch.inference_mode():
            return self.model.embed_tokens(input_ids)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        """只取最后一个位置的 logits——生成下一个 token 只需要它。"""
        with torch.inference_mode():
            return self.head(h[:, -1:, :])


# --------------------------------------------------------------------------
# L2 注册与心跳
# --------------------------------------------------------------------------

class L2Reporter(threading.Thread):
    def __init__(self, l2, payload, interval=10.0):
        super().__init__(daemon=True)
        self.l2 = l2.rstrip("/")
        self.payload = payload
        self.interval = interval
        self.node_id = None
        self.stop_evt = threading.Event()

    def run(self):
        s = requests.Session()
        while not self.stop_evt.is_set():
            try:
                if self.node_id is None:
                    r = s.post(f"{self.l2}/v1/nodes", json=self.payload, timeout=5)
                    r.raise_for_status()
                    self.node_id = r.json()["id"]
                    print(f"[l2] registered as {self.node_id}", flush=True)
                else:
                    r = s.post(
                        f"{self.l2}/v1/nodes/{self.node_id}/beat",
                        json={"free_slots": self.payload["total_slots"]},
                        timeout=5,
                    )
                    if r.status_code == 404:
                        self.node_id = None  # L2 重启过，重新注册
                    else:
                        r.raise_for_status()
            except Exception as e:
                print(f"[l2] {type(e).__name__}: {e}", flush=True)
                self.node_id = None
            self.stop_evt.wait(self.interval)


# --------------------------------------------------------------------------
# HTTP 层
# --------------------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    engine: ShardEngine = None
    args = None
    # 每个线程一个 Session，复用 TCP 连接，避免把握手时间算进 net_i
    _tls = threading.local()

    def log_message(self, fmt, *a):
        pass  # 关掉逐请求访问日志，否则 journal/控制台会被刷爆

    def _session(self) -> requests.Session:
        s = getattr(Handler._tls, "s", None)
        if s is None:
            s = requests.Session()
            Handler._tls.s = s
        return s

    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/ping":
            # 专用于测纯网络往返：不碰张量、不碰模型，只验证 HTTP+loopback 基线。
            # α 里到底有多少是网络、多少是序列化，全靠这个端点的对照。
            self._send(200, b'{"pong":1}', "application/json")
            return
        if self.path == "/health":
            body = json.dumps({
                "shard": [self.engine.layer_from, self.engine.layer_to],
                "is_head": self.engine.is_head,
                "is_tail": self.engine.is_tail,
                "hidden": self.engine.hidden,
                "caches": self.engine.caches.size(),
                "device": str(self.engine.device),
            }).encode()
            self._send(200, body, "application/json")
        else:
            self._send(404, b'{"error":"not found"}', "application/json")

    def do_POST(self):
        if self.path == "/reset":
            n = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(n)
            req_id = self.headers.get("X-Req-Id", "")
            ok = self.engine.caches.drop(req_id) if req_id else False
            self._send(200, json.dumps({"dropped": ok}).encode(), "application/json")
            return
        if self.path != "/forward":
            self._send(404, b'{"error":"not found"}', "application/json")
            return
        try:
            self.handle_forward()
        except Exception:
            tb = traceback.format_exc()
            sys.stderr.write(tb + "\n")
            self._send(500, json.dumps({"error": tb.splitlines()[-1]}).encode(), "application/json")

    def handle_forward(self):
        eng = self.engine
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""

        req_id = self.headers.get("X-Req-Id") or "anon"
        start_pos = int(self.headers.get("X-Start-Pos") or 0)
        up_trace = self.headers.get("X-Trace") or ""
        encoding = self.headers.get("X-Encoding") or "raw"

        t_recv = time.perf_counter()

        # ---- 1. 拆包：只做反序列化，不做任何计算 ----
        if eng.is_head:
            ids = torch.frombuffer(bytearray(body), dtype=torch.int32).reshape(1, -1)
            ids = ids.to(eng.device)
            seq_len = ids.shape[1]
        else:
            raw = base64.b64decode(body) if encoding == "b64" else body
            ids = torch.frombuffer(bytearray(raw), dtype=DTYPE).reshape(1, -1, eng.hidden)
            ids = ids.to(eng.device, dtype=eng.cdt)
            seq_len = ids.shape[1]
        _sync(eng.device)
        t_unpack = time.perf_counter()

        # ---- 2. 计算：embed + 本段前向，末段含 lm_head ----
        with torch.inference_mode():
            h = eng.embed(ids) if eng.is_head else ids
            out = eng.forward(h, start_pos, req_id)
            next_id = None
            if eng.is_tail:
                logits = eng.logits(out)
                next_id = int(torch.argmax(logits, dim=-1).item())
        _sync(eng.device)
        t_fwd = time.perf_counter()

        unpack_us = int((t_unpack - t_recv) * 1e6)
        fwd_us = int((t_fwd - t_unpack) * 1e6)
        t_pack0 = time.perf_counter()

        # ---- 3. 末跳自己收尾 ----
        if eng.is_tail:
            pack_us = int((time.perf_counter() - t_pack0) * 1e6)
            seg = f"{eng.layer_from},{unpack_us},{fwd_us},{pack_us},0"
            trace = f"{up_trace};{seg}" if up_trace else seg
            payload = json.dumps({
                "next_token_id": next_id,
                "seq_len": seq_len,
                "trace": trace,
            }).encode()
            self._send(200, payload, "application/json")
            return

        # ---- 4. 打包并转发下游 ----
        raw_out = out.to(torch.float16).contiguous().cpu().numpy().tobytes()
        if self.args.encoding == "b64":
            payload = base64.b64encode(raw_out)
        else:
            payload = raw_out
        pack_us = int((time.perf_counter() - t_pack0) * 1e6)

        headers = {
            "Content-Type": "application/octet-stream",
            "X-Req-Id": req_id,
            "X-Start-Pos": str(start_pos),
            "X-Encoding": self.args.encoding,
        }
        t_down0 = time.perf_counter()
        r = self._session().post(
            f"{self.args.next_addr}/forward",
            data=payload,
            headers=headers,
            timeout=600,
        )
        down_us = int((time.perf_counter() - t_down0) * 1e6)
        seg = f"{eng.layer_from},{unpack_us},{fwd_us},{pack_us},{down_us}"

        if r.status_code != 200:
            self._send(502, json.dumps({"error": f"downstream {r.status_code}"}).encode(), "application/json")
            return

        # 下游可能是中间跳（二进制）也可能是末跳（JSON）
        ctype = r.headers.get("Content-Type", "")
        if "application/json" in ctype:
            data = r.json()
            trace = data.get("trace", "")
            trace = f"{seg};{trace}" if trace else seg
            out_body = json.dumps({**data, "trace": trace}).encode()
            self._send(200, out_body, "application/json")
        else:
            trace = r.headers.get("X-Trace", "")
            trace = f"{seg};{trace}" if trace else seg
            self._send(200, r.content, "application/octet-stream", {"X-Trace": trace})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="127.0.0.1",
                    help="监听地址。远程节点需设 0.0.0.0 以便上游跨主机访问")
    ap.add_argument("--advertise", default="",
                    help="注册 L2 时宣告的对外地址（host:port）。留空时回退到 --host:--port")
    ap.add_argument("--layer-from", type=int, required=True)
    ap.add_argument("--layer-to", type=int, required=True)
    ap.add_argument("--shard-idx", type=int, required=True)
    ap.add_argument("--next-addr", default="", help="下一跳的 http://host:port，末跳留空")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="auto", choices=["auto", "fp16", "fp32"],
                    help="计算精度。auto=CUDA fp16 / CPU fp32；小内存 CPU 节点用 fp16")
    ap.add_argument("--encoding", default="raw", choices=["raw", "b64"])
    ap.add_argument("--l2", default="", help="L2 控制面地址，留空则不注册")
    ap.add_argument("--pool", default="local-m0")
    ap.add_argument("--model-name", default="tinyllama-1.1b")
    ap.add_argument("--slots", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4,
                    help="CPU 推理线程数。不限会三个 worker 互相抢满所有核，延迟数据失去意义")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[warn] cuda unavailable, falling back to cpu", flush=True)
        args.device = "cpu"
    if not args.device.startswith("cuda"):
        torch.set_num_threads(max(1, args.threads))
        print(f"[worker] cpu threads limited to {args.threads}", flush=True)

    cfg, model, head = build_shard(args.model_dir, args.layer_from, args.layer_to,
                                   args.device, args.dtype)
    engine = ShardEngine(cfg, model, head, args.layer_from, args.layer_to,
                         args.device, args.dtype)

    Handler.engine = engine
    Handler.args = args

    if args.l2:
        # 宣告地址：显式给优先；否则 host=0.0.0.0 时用占位让 L2 走路由推断，
        # 非 0.0.0.0 就回退到实际 host:port
        if args.advertise:
            addr = args.advertise
        elif args.host == "0.0.0.0":
            addr = f"0.0.0.0:{args.port}"
        else:
            addr = f"{args.host}:{args.port}"
        payload = {
            "addr": addr,
            "pool": args.pool,
            "model": args.model_name,
            "nat_type": "full-cone",
            "shard_idx": args.shard_idx,
            "layer_from": args.layer_from,
            "layer_to": args.layer_to,
            "gpu_mem_mb": 12288 if args.device == "cuda" else 0,
            "up_mbps": 1000,
            "total_slots": args.slots,
        }
        L2Reporter(args.l2, payload).start()

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print(f"[worker] listening on {args.host}:{args.port} shard={args.shard_idx} "
          f"layers={args.layer_from}..{args.layer_to} next={args.next_addr or '(tail)'}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("[worker] bye", flush=True)


if __name__ == "__main__":
    main()
