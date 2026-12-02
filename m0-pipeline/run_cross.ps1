# M0 Step1：跨公网三跳链（本地 2 段 GPU + 101 末段 CPU）
#
#   .\run_cross.ps1              # 启动本地 w0/w1（L2 与 w2 都在 101，经 SSH 隧道）
#   .\run_cross.ps1 -Stop        # 只停本机部分
#   .\run_cross.ps1 -Status
#
# 拓扑（隧道端口是跨公网那条腿的唯一入口）：
#
#   本机                        公网 RTT≈15ms            101
#   orchestrator ──► 29080 ──────────────────────────► 127.0.0.1:9080 l2d
#   w0 :19081 (0..7  +embed)  GPU
#   w1 :19082 (8..15)         GPU ──► 29083 ────────► 127.0.0.1:19083 w2 (16..21 +head) CPU
#
# 为什么不用直连：101 的云防火墙白名单只有 22/80/443/8883/8768/8769，
# 且 8768/8769 已被 kcx 的 gateway 占用；实例内 ufw/iptables 全放开，
# 拦截发生在控制台层，无 tccli 凭据则无法从实例内部改。隧道是唯一可行路径。
param(
    [switch]$Stop,
    [switch]$Status,
    [string]$ModelDir = "D:\mddz\models\TinyLlama-1.1B-Chat",
    [string]$Device = "cuda",
    [int]$L2Port = 29080,        # 隧道端口 -> 101:9080
    [int]$W2Port = 29083,        # 隧道端口 -> 101:19083
    [string]$Pool = "m0-cross"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$logs = Join-Path $root "logs"
$pidsFile = Join-Path $root ".pids.cross"

function Stop-Local {
    if (Test-Path $pidsFile) {
        Get-Content $pidsFile | ForEach-Object {
            if ($_ -match '^\d+$') { Stop-Process -Id ([int]$_) -Force -ErrorAction SilentlyContinue }
        }
        Remove-Item $pidsFile -Force -ErrorAction SilentlyContinue
    }
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like "*shard_worker.py*" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Get-Process l2d-windows-amd64 -ErrorAction SilentlyContinue |
        ForEach-Object { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }
}

if ($Stop) { Stop-Local; Write-Output "local m0 (cross) stopped"; exit 0 }

if ($Status) {
    foreach ($p in @($L2Port, $W2Port, 19081, 19082)) {
        # 注意：ssh.exe 的转发监听在 Get-NetTCPConnection 里 State 为空，
        # 用 -State Listen 过滤会把它们全部漏掉，只能按端口裸查。
        $c = @(Get-NetTCPConnection -LocalPort $p -ErrorAction SilentlyContinue)
        if ($c.Count -gt 0) { Write-Output "port $p LISTEN pid=$($c[0].OwningProcess)" }
        else { Write-Output "port $p down" }
    }
    exit 0
}

# 隧道必须先通，否则 w1 的下一跳是死地址，链会在运行期才炸
foreach ($p in @($L2Port, $W2Port)) {
    $c = @(Get-NetTCPConnection -LocalPort $p -ErrorAction SilentlyContinue)
    if ($c.Count -eq 0) {
        throw "tunnel port $p not listening. 先开隧道: ssh -N -L $L2Port`:127.0.0.1:9080 -L $W2Port`:127.0.0.1:19083 101"
    }
}

Stop-Local
New-Item -ItemType Directory -Force -Path $logs | Out-Null
$allPids = @()

# 本地不再起 l2d：控制面在 101，本机通过隧道访问，避免两份状态互相打脸
$L2 = "http://127.0.0.1:$L2Port"

$shards = @(
    @{ idx = 0; port = 19081; from = 0;  to = 7;  next = "http://127.0.0.1:19082" },
    @{ idx = 1; port = 19082; from = 8;  to = 15; next = "http://127.0.0.1:$W2Port" }
)

foreach ($s in $shards) {
    $a = @(
        (Join-Path $root "shard_worker.py"),
        "--model-dir", $ModelDir,
        "--port", "$($s.port)",
        "--layer-from", "$($s.from)",
        "--layer-to", "$($s.to)",
        "--shard-idx", "$($s.idx)",
        "--device", $Device,
        "--encoding", "raw",
        "--l2", $L2,
        "--pool", $Pool
    )
    if ($s.next) { $a += @("--next-addr", $s.next) }
    $p = Start-Process -FilePath "python" -ArgumentList $a -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logs "w$($s.idx).out") `
        -RedirectStandardError (Join-Path $logs "w$($s.idx).err")
    $allPids += $p.Id
    Write-Output "worker$($s.idx) pid=$($p.Id)  :$($s.port)  layers=$($s.from)..$($s.to)  next=$($s.next)"
}

$allPids | Set-Content $pidsFile

Write-Output ""
$deadline = (Get-Date).AddSeconds(180)
foreach ($s in $shards) {
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-RestMethod -Uri "http://127.0.0.1:$($s.port)/health" -TimeoutSec 3
            Write-Output "  worker$($s.idx) ready shard=$($r.shard -join '..') head=$($r.is_head) tail=$($r.is_tail)"
            break
        } catch { Start-Sleep -Milliseconds 800 }
    }
}

Write-Output ""
Write-Output "L2 nodes (via tunnel):"
try {
    $n = Invoke-RestMethod -Uri "$L2/v1/nodes" -TimeoutSec 5
    $n | ConvertTo-Json -Depth 3 -Compress
} catch { Write-Output "  (query failed: $_)" }
