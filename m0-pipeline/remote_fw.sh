#!/bin/bash
# 判定 19083/9080 从公网不可达的原因：云防火墙(控制台) 还是 系统内 iptables/ufw
echo "=== ufw ==="
sudo ufw status 2>/dev/null || echo "(ufw not installed)"
echo
echo "=== iptables INPUT ==="
sudo iptables -S INPUT 2>/dev/null | head -20
echo
echo "=== iptables FORWARD/DOCKER ==="
sudo iptables -t nat -S 2>/dev/null | head -8
echo
echo "=== sshd / listen all ==="
sudo ss -lntp 2>/dev/null | awk 'NR==1 || /0.0.0.0|\[::\]/'
echo
echo "=== cpu ==="
nproc; grep -m1 'model name' /proc/cpuinfo
