#!/bin/bash
# 一次性巡检 101 上 M0 Step1 的全部前置条件
echo "=== ~/m0 tree ==="
ls -la "$HOME/m0/"
echo
echo "=== venv ==="
"$HOME/m0/venv/bin/python" -c 'import torch, transformers, safetensors; print("torch", torch.__version__, "cuda", torch.cuda.is_available()); print("transformers", transformers.__version__); print("safetensors", safetensors.__version__)' 2>&1 | tail -6
echo
echo "=== weights ==="
ls -la "$HOME/m0/models/TinyLlama-shard2/" 2>/dev/null || echo "(no model dir)"
du -sh "$HOME/m0/models/TinyLlama-shard2" 2>/dev/null
echo
echo "=== l2d unit ==="
grep -E '^ExecStart' /etc/systemd/system/l2d.service
systemctl is-active l2d
echo -n "healthz: "; curl -s --max-time 3 http://127.0.0.1:9080/healthz; echo
echo
echo "=== listening ==="
sudo ss -lntp 2>/dev/null | grep -E ':(9080|19083) ' || echo "(none)"
echo
echo "=== mem / disk ==="
free -m | head -2
df -h / | tail -1
