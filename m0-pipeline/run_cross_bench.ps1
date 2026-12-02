# M0 Cross-host: 起 SSH 隧道 + 本地 w0/w1 + 跑 benchmark
# 进程生命周期独立：Start-Process 直接派生，不靠 shell 后台
$ErrorActionPreference = "Stop"

$root = "d:\mddz\projects\mddmx\m0-pipeline"
$python = "C:\Users\yy\AppData\Local\Programs\Python\Python312\python.exe"
$model = "D:\mddz\models\TinyLlama-1.1B-Chat"
$l2 = "http://127.0.0.1:9080"
$logs = Join-Path $root "logs"
$ssh = "C:\Windows\System32\OpenSSH\ssh.exe"

New-Item -ItemType Directory -Force -Path $logs | Out-Null

# ---- 0. 清理残留 ----
Write-Output "=== cleanup stale ==="
Get-CimInstance Win32_Process | Where-Object {
    ($_.Name -match "^(python|ssh)\.exe$" -or $_.Name -match "^(python|ssh)$") -and
    ($_.CommandLine -like "*shard_worker*" -or $_.CommandLine -like "*19083*" -or $_.CommandLine -like "*9080*")
} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 2

# ---- 1. SSH 隧道（两条，独立 Start-Process） ----
Write-Output "=== start SSH tunnels ==="
$tunnels = @(
    @{ name="t9080"; args=@("-o", "StrictHostKeyChecking=no", "-o", "ExitOnForwardFailure=yes",
                           "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
                           "-N", "-L", "9080:127.0.0.1:9080", "101") },
    @{ name="t19083"; args=@("-o", "StrictHostKeyChecking=no", "-o", "ExitOnForwardFailure=yes",
                            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=3",
                            "-N", "-L", "19083:127.0.0.1:19083", "101") }
)
$tPids = @()
foreach ($t in $tunnels) {
    $p = Start-Process -FilePath $ssh -ArgumentList $t.args -PassThru -WindowStyle Hidden
    $tPids += $p.Id
    Write-Output "  $($t.name) pid=$($p.Id)"
}
Write-Output "  (SSH alive pids: $($tPids -join ', '))"

# ---- 等隧道连通 ----
Write-Output ""
Write-Output "=== verify tunnels ==="
$tunnelOk = $false
for ($i = 0; $i -lt 20; $i++) {
    try {
        $h = Invoke-RestMethod -Uri "http://127.0.0.1:9080/healthz" -TimeoutSec 2
        $h2 = Invoke-RestMethod -Uri "http://127.0.0.1:19083/health" -TimeoutSec 2
        Write-Output "  L2 healthz OK, w2 shard=$($h2.shard)"
        $tunnelOk = $true
        break
    } catch { Start-Sleep -Milliseconds 1000 }
}
if (-not $tunnelOk) { Write-Output "  TUNNEL FAIL — exit"; exit 1 }

# ---- 2. 本地 w0 / w1 ----
Write-Output ""
Write-Output "=== start local workers ==="
$w0 = Start-Process -FilePath $python -ArgumentList @(
    (Join-Path $root "shard_worker.py"),
    "--model-dir", $model,
    "--port", "19081", "--layer-from", "0", "--layer-to", "7", "--shard-idx", "0",
    "--device", "cuda", "--threads", "4",
    "--next-addr", "http://127.0.0.1:19082",
    "--l2", $l2, "--pool", "m0-cross", "--slots", "4"
) -PassThru -WindowStyle Minimized `
    -RedirectStandardOutput (Join-Path $logs "w0.out") `
    -RedirectStandardError (Join-Path $logs "w0.err")
Write-Output "  w0 pid=$($w0.Id) :19081 layers 0..7 head"

$w1 = Start-Process -FilePath $python -ArgumentList @(
    (Join-Path $root "shard_worker.py"),
    "--model-dir", $model,
    "--port", "19082", "--layer-from", "8", "--layer-to", "15", "--shard-idx", "1",
    "--device", "cuda", "--threads", "4",
    "--next-addr", "http://127.0.0.1:19083",
    "--l2", $l2, "--pool", "m0-cross", "--slots", "4"
) -PassThru -WindowStyle Minimized `
    -RedirectStandardOutput (Join-Path $logs "w1.out") `
    -RedirectStandardError (Join-Path $logs "w1.err")
Write-Output "  w1 pid=$($w1.Id) :19082 layers 8..15 mid -> tunnel->w2"

# ---- 等健康 ----
Write-Output ""
Write-Output "=== wait health (max 120s) ==="
$deadline = (Get-Date).AddSeconds(120)
while ((Get-Date) -lt $deadline) {
    $ok = $true
    foreach ($pair in @(@{n="w0";p=19081}, @{n="w1";p=19082})) {
        try {
            $r = Invoke-RestMethod -Uri "http://127.0.0.1:$($pair.p)/health" -TimeoutSec 2
        } catch { $ok = $false }
    }
    if ($ok) {
        Write-Output "  w0+w1 both listening"
        break
    }
    Start-Sleep -Milliseconds 1500
}

# ---- 等 L2 心跳（3 个节点全 ready） ----
Write-Output ""
Write-Output "=== wait L2 heartbeats ==="
Start-Sleep -Seconds 15
& "C:\Windows\System32\OpenSSH\ssh.exe" -o StrictHostKeyChecking=no 101 "curl -s --max-time 3 http://127.0.0.1:9080/healthz"
Write-Output ""

# ---- 3. 跑 benchmark ----
Write-Output ""
Write-Output "=== run cross-host benchmark ==="
Set-Location $root
python bench_cross.py

Write-Output ""
Write-Output "=== done (SSH tunnels still alive, pids=$($tPids -join ',')) ==="
