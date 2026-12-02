"""导出一个分片的权重为独立 safetensors，供远程 worker 使用。

M0 Step1 要把末段（layers 16-21 + final_norm + lm_head）放到 101 云服务器上。
完整 model.safetensors 是 2GB，其中 2/3 用不到；切片后只有约 680MB，
既省传输时间，也省 101 的内存（那台机器可用内存只有 1.7GB）。

导出的 key 保持原始命名（model.layers.16.* 而不是 layers.0.*），
这样 shard_worker.load_shard_weights 的过滤逻辑不用改。

  python extract_shard.py --src D:\mddz\models\TinyLlama-1.1B-Chat ^
      --dst D:\mddz\models\TinyLlama-shard2 --from 16 --to 21
"""
import argparse
import json
import os
import shutil

from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="完整模型目录")
    ap.add_argument("--dst", required=True, help="输出目录")
    ap.add_argument("--from", dest="lf", type=int, required=True)
    ap.add_argument("--to", dest="lt", type=int, required=True)
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"],
                    help="导出精度。远程 CPU 节点内存小时务必用 fp16")
    args = ap.parse_args()

    with open(os.path.join(args.src, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    total = cfg["num_hidden_layers"]
    if not (0 <= args.lf <= args.lt < total):
        raise SystemExit(f"bad range {args.lf}..{args.lt}, model has {total} layers")

    want_norm_head = args.lt == total - 1
    want_embed = args.lf == 0

    out = {}
    for name in sorted(os.listdir(args.src)):
        if not name.endswith(".safetensors"):
            continue
        with safe_open(os.path.join(args.src, name), framework="pt", device="cpu") as f:
            for k in f.keys():
                keep = False
                if k.startswith("model.layers."):
                    idx = int(k.split(".")[2])
                    keep = args.lf <= idx <= args.lt
                elif want_embed and k == "model.embed_tokens.weight":
                    keep = True
                elif want_norm_head and k == "model.norm.weight":
                    keep = True
                elif want_norm_head and k in ("lm_head.weight", "model.lm_head.weight"):
                    keep = True
                if keep:
                    t = f.get_tensor(k)
                    out[k] = t.half() if args.dtype == "fp16" else t.float()

    os.makedirs(args.dst, exist_ok=True)
    dst_ckpt = os.path.join(args.dst, "model.safetensors")
    save_file(out, dst_ckpt)
    shutil.copy(os.path.join(args.src, "config.json"), os.path.join(args.dst, "config.json"))

    nbytes = sum(v.numel() * v.element_size() for v in out.values())
    print(f"layers {args.lf}..{args.lt} of {total} | {len(out)} tensors | "
          f"{nbytes / 1e6:.1f} MB ({args.dtype})")
    print(f"-> {dst_ckpt}  ({os.path.getsize(dst_ckpt) / 1e6:.1f} MB on disk)")
    print(f"   embed={want_embed} norm+head={want_norm_head}")


if __name__ == "__main__":
    main()
