# run_cross_final.ps1 — 单 shell 走完：起进程 → 等就绪 → 跑 benchmark
# 不要用 Shell 工具多次来回调用这个脚本，否则每次 shell 退出杀子进程
$ErrorActionPreference = "Continue"   # 不要 Stop，否则一崩全挂

$root = "d:\mddz\projects\mddmx\m0-pipeline"
$python = "C:\Users\yy\AppData\Local\Programs\Python\Python312\python.exe"
$model = "D:\mddz\models\TinyLlama-1.1B-Chat"
$l2 = "http://127.0.0.1:9080"
$logs = Join-Path $root "logs"
$ssh = "C:\Windows\System32\OpenSSH\ssh.exe"
$bench = Join-Path $root "bench_cross.py"

New-Item -ItemType Directory -Force -Path $logs | Out-Null

# ---- 0. cleanup stale ----
Write-Output "=== 0. cleanup ==="
Get-CimInstance Win32_Process | Where-Object {
    ($_.Name -match "^(python|ssh)\.exe$") -and
    ($_.CommandLine -like "*shard_worker*" -or $_.CommandLine -like "*19083*" -or $_.CommandLine -like "*9080*")
} | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 2

# ---- 1. SSH tunnels ----
Write-Output "=== 1. SSH tunnels ==="
$t9080 = Start-Process -FilePath $ssh -ArgumentList @(
    "-o","StrictHostKeyChecking=no","-o","ExitOnForwardFailure=yes",
    "-o","ServerAliveInterval=30","-o","ServerAliveCountMax=3",
    "-N","-L","9080:127.0.0.1:9080","101"
) -PassThru -WindowStyle Hidden
Write-Output "  t9080 pid=$($t9080.Id)"

$t19083 = Start-Process -FilePath $ssh -ArgumentList @(
    "-o","StrictHostKeyChecking=no","-o","ExitOnForwardFailure=yes",
    "-o","ServerAliveInterval=30","-o","ServerAliveCountMax=3",
    "-N","-L","19083:127.0.0.1:19083","101"
) -PassThru -WindowStyle Hidden
Write-Output "  t19083 pid=$($t19083.Id)"

# ---- 等 tunnel 就绪 ----
Write-Output "  waiting tunnels..."
$tunnelOk = $false
for ($i = 0; $i -lt 30; $i++) {
    try {
        $h = Invoke-RestMethod -Uri "http://127.0.0.1:9080/healthz" -TimeoutSec 2
        $h2 = Invoke-RestMethod -Uri "http://127.0.0.1:19083/health" -TimeoutSec 2
        Write-Output "  L2 nodes=$($h.store.nodes_ready), w2 shard=$($h2.shard)"
        $tunnelOk = $true
        break
    } catch { Start-Sleep -Milliseconds 1000 }
}
if (-not $tunnelOk) { Write-Output "  TUNNEL FAIL"; exit 1 }

# ---- 2. local workers ----
Write-Output ""
Write-Output "=== 2. local workers ==="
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
Write-Output "  w0 pid=$($w0.Id) :19081 head"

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
Write-Output "  w1 pid=$($w1.Id) :19082 mid -> tunnel"

# ---- 等 worker health ----
Write-Output "  waiting workers..."
$deadline = (Get-Date).AddSeconds(120)
$allOk = $false
while ((Get-Date) -lt $deadline) {
    $ok = $true
    try { Invoke-RestMethod -Uri "http://127.0.0.1:19081/health" -TimeoutSec 2 | Out-Null } catch { $ok = $false }
    try { Invoke-RestMethod -Uri "http://127.0.0.1:19082/health" -TimeoutSec 2 | Out-Null } catch { $ok = $false }
    if ($ok) { Write-Output "  both listening"; $allOk = $true; break }
    Start-Sleep -Milliseconds 1500
}
if (-not $allOk) { Write-Output "  WORKER FAIL"; exit 1 }

# ---- 等 L2 心跳 ----
Write-Output ""
Write-Output "=== 3. wait L2 heartbeats (15s) ==="
Start-Sleep -Seconds 15
$l2Status = & "C:\Windows\System32\OpenSSH\ssh.exe" -o StrictHostKeyChecking=no 101 "curl -s --max-time 3 http://127.0.0.1:9080/healthz" 2>&1
Write-Output "  L2 healthz: $l2Status"

# ---- 4. run benchmark ----
Write-Output ""
Write-Output "=== 4. run bench_cross.py ==="
Set-Location $root
& $python -B $bench
$benchExit = $LASTEXITCODE

Write-Output ""
Write-Output "=== 5. SUMMARY ==="
Write-Output "  bench exit code = $benchExit"
Write-Output "  (SSH pid=$($t9080.Id), w0 pid=$($w0.Id), w1 pid=$($w1.Id) — will die when this PS exits)"
