#!/bin/bash
# 补齐 requests 依赖（腾讯云内网源极快），然后校验导入链
set -u
"$HOME/m0/venv/bin/pip" install --quiet "requests" \
  -i http://mirrors.tencentyun.com/pypi/simple --trusted-host mirrors.tencentyun.com
echo "=== import check (worker 的全部顶层依赖) ==="
"$HOME/m0/venv/bin/python" - <<'PY'
import torch, transformers, safetensors, requests, numpy
print("torch       ", torch.__version__)
print("transformers", transformers.__version__)
print("requests    ", requests.__version__)
print("numpy       ", numpy.__version__)
PY
echo "=== disk after install ==="
df -h / | tail -1
