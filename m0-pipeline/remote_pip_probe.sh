#!/bin/bash
# Probe pip source speed on 101 (inbound is usually fast on Tencent lightweight)
probe() {
  local name="$1" url="$2"
  local r
  r=$(curl -s -o /dev/null -w "%{speed_download} %{http_code}" --max-time 12 -r 0-20971519 "$url" 2>/dev/null)
  local spd=$(echo "$r" | cut -d' ' -f1)
  local code=$(echo "$r" | cut -d' ' -f2)
  if [ "$code" = "200" ] || [ "$code" = "206" ]; then
    awk -v n="$name" -v s="$spd" -v c="$code" 'BEGIN{printf "%-12s %7.2f MB/s  http=%s\n", n, s/1048576, c}'
  else
    echo "$name       FAILED http=$code"
  fi
}

# CPU-only wheels are only published on download.pytorch.org; mirrors carry both.
probe "tuna-pypi"  "https://pypi.tuna.tsinghua.edu.cn/packages/source/t/torch/"
probe "aliyun-cpu" "https://mirrors.aliyun.com/pytorch-wheels/cpu/torch-2.9.1%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"
probe "aliyun-cu"  "https://mirrors.aliyun.com/pytorch-wheels/cu126/torch-2.9.1%2Bcu126-cp312-cp312-manylinux_2_28_x86_64.whl"
probe "pytorch-cpu" "https://download.pytorch.org/whl/cpu/torch-2.9.1%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"
echo "--- pip config ---"
cat ~/.pip/pip.conf 2>/dev/null || cat ~/.config/pip/pip.conf 2>/dev/null || echo "(no pip mirror configured)"
echo "--- venv ---"
python3 -m venv ~/m0/venv 2>&1 | tail -2 && ~/m0/venv/bin/python -V
