#!/bin/bash
# 101 侧 M0 Step1 部署：校验 worker 哈希 + 改 l2d 为 3 分片 + 归档旧快照
set -u
echo "=== worker hash (expect ac4beb703c992099) ==="
sha256sum "$HOME/m0/shard_worker.py" | cut -c1-16
echo
echo "=== rewrite l2d unit -> 3 shards, layer-ms 1.694 ==="
sudo cp -n /etc/systemd/system/l2d.service /etc/systemd/system/l2d.service.bak
sudo sed -i 's|^ExecStart=.*|ExecStart=/opt/l2d/l2d -listen 127.0.0.1:9080 -shards 3 -layer-ms 1.694 -state /var/lib/l2d/state.json|' \
  /etc/systemd/system/l2d.service
grep '^ExecStart' /etc/systemd/system/l2d.service
# 归档上次冒烟留下的 9 节点快照，M0 从空状态开始
sudo mv /var/lib/l2d/state.json /var/lib/l2d/state.json.prev 2>/dev/null && echo "state archived" || echo "no state to archive"
sudo systemctl daemon-reload
sudo systemctl restart l2d
sleep 1.5
echo -n "active: "; systemctl is-active l2d
echo -n "healthz: "; curl -s --max-time 3 http://127.0.0.1:9080/healthz; echo
echo
echo "=== cpufreq / governor (影响 CPU 计时稳定性) ==="
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo "(no cpufreq)"
