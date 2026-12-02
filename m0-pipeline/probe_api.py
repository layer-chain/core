"""探明 transformers 5.x 的 Llama 内部 API，避免按 4.x 的记忆写错。"""
import inspect

import torch
import transformers
from transformers import LlamaConfig
from transformers.models.llama import modeling_llama as m

print("transformers", transformers.__version__, "| torch", torch.__version__)

print("\n=== LlamaModel.__init__ ===")
print(inspect.signature(m.LlamaModel.__init__))

print("\n=== LlamaModel.forward ===")
print(inspect.signature(m.LlamaModel.forward))

print("\n=== LlamaDecoderLayer.forward ===")
print(inspect.signature(m.LlamaDecoderLayer.forward))

print("\n=== outputs ===")
try:
    from transformers.modeling_outputs import BaseModelOutputWithPast as O
    print("BaseModelOutputWithPast:", list(O.__dataclass_fields__.keys()))
except Exception as e:
    print("import failed:", e)

print("\n=== DynamicCache ===")
from transformers import cache_utils
dc = cache_utils.DynamicCache
print("methods:", [x for x in dir(dc) if not x.startswith("_")])
try:
    c = dc()
    print("empty cache ok, len =", len(c))
except Exception as e:
    print("construct failed:", type(e).__name__, e)

print("\n=== config knobs ===")
c = LlamaConfig()
d = c.to_dict()
print("attn-related:", {k: v for k, v in d.items() if "attn" in k or "impl" in k or "cache" in k})

print("\n=== module attrs ===")
print("LlamaModel has embed_tokens:", "embed_tokens" in inspect.getsource(m.LlamaModel.__init__))
