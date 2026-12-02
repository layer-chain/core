#!/bin/bash
# 查 8768/8769/8883 到底谁在监听（含 docker-proxy / 容器网络）
echo "=== listeners 87xx / 8883 ==="
sudo ss -lntp | grep -E ':(8768|8769|8883|8767|8770)\b' || echo "(none in host netns)"
echo
echo "=== docker port maps ==="
sudo docker ps --format '{{.Names}}\t{{.Ports}}' 2>/dev/null | head -20
echo
echo "=== nginx server_name for 8768/8769 ==="
sudo grep -rn "8768\|8769" /etc/nginx/ 2>/dev/null | head -20 || echo "(no nginx ref)"
echo
echo "=== anything holding 8768 ==="
sudo fuser -n tcp 8768 2>&1 ; sudo fuser -n tcp 8769 2>&1
