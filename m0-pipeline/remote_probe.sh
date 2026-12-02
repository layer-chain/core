#!/bin/bash
# M0 Step1: probe 101 before deploying worker2
echo "=== os ==="
lsb_release -ds 2>/dev/null; uname -r
echo "=== mem (MB) ==="
free -m
echo "=== disk ==="
df -h / | tail -1
echo "=== cpu ==="
nproc; grep -m1 'model name' /proc/cpuinfo
echo "=== python ==="
python3 --version
python3 -c "import torch; print('torch', torch.__version__)" 2>&1 | head -2
python3 -c "import transformers; print('tf', transformers.__version__)" 2>&1 | head -2
echo "=== ufw ==="
sudo ufw status 2>/dev/null | head -25
echo "=== l2d process ==="
pgrep -a l2d | head -3
systemctl list-units --type=service --state=running 2>/dev/null | grep -iE "l2|kcx" | head -10
echo "=== listening (first 30) ==="
sudo ss -lntp 2>/dev/null | head -30
echo "=== who owns 8768/8769 ==="
sudo ss -lntp 2>/dev/null | grep -E ":(8768|8769) "
