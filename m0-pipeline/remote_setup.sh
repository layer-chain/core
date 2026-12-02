#!/bin/bash
# Install torch (CPU) + transformers on 101 for M0 Step1 worker2.
set -e
cd ~/m0

echo "=== installing torch cpu (aliyun 16MB/s, direct wheel) ==="
# 阿里云 index 页的版本号不带 +cpu 后缀，但该文件确实存在，所以走直链。
./venv/bin/pip install --quiet --no-deps \
  "https://mirrors.aliyun.com/pytorch-wheels/cpu/torch-2.9.1%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"

echo "=== torch deps from tencentyun mirror ==="
./venv/bin/pip install --quiet filelock "typing-extensions>=4.10.0" "sympy>=1.13.3" \
  networkx jinja2 "fsspec>=0.8.5" numpy setuptools \
  -i http://mirrors.tencentyun.com/pypi/simple \
  --trusted-host mirrors.tencentyun.com

echo "=== installing transformers + safetensors ==="
./venv/bin/pip install --quiet "transformers==5.25.0" "safetensors" \
  -i http://mirrors.tencentyun.com/pypi/simple \
  --trusted-host mirrors.tencentyun.com

echo "=== verify ==="
./venv/bin/python - <<'PY'
import torch, transformers, safetensors
print("torch      ", torch.__version__, "cuda:", torch.cuda.is_available())
print("transformers", transformers.__version__)
print("safetensors", safetensors.__version__)
PY
echo "=== disk ==="
df -h / | tail -1
