# M0 一键起停：l2d(9080) + 3 个分片 worker(19081/19082/19083)
#
#   .\run_m0.ps1                 # 启动全部
#   .\run_m0.ps1 -Stop           # 全部停掉
#   .\run_m0.ps1 -Status         # 看端口与进程
#
# 分片方案（TinyLlama-1.1B, 22 层）：
#   W0 : layers 0..7   + embed_tokens
#   W1 : layers 8..15
#   W2 : layers 16..21 + final_norm + lm_head
param(
    [switch]$Stop,
    [switch]$Status,
    [string]$ModelDir = "D:\mddz\models\TinyLlama-1.1B-Chat",
    [string]$Device = "cuda",
    [string]$Encoding = "raw",
    [string]$L2 = "http://127.0.0.1:9080"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
$logs = Join-Path $root "logs"
$pidsFile = Join-Path $root ".pids"
$l2d = Join-Path (Split-Path -Parent $root) "l2-control-plane\dist\l2d-windows-amd64.exe"

function Stop-All {
    if (Test-Path $pidsFile) {
        Get-Content $pidsFile | ForEach-Object {
            if ($_ -match '^\d+$') {
                Stop-Process -Id ([int]$_) -Force -ErrorAction SilentlyContinue
            }
        }
        Remove-Item $pidsFile -Force -ErrorAction SilentlyContinue
    }
    # 兜底：按脚本名清理残留
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -like "*shard_worker.py*" } |
        ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }
    Get-Process l2d-windows-amd64 -ErrorAction SilentlyContinue |
        ForEach-Object { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }
}

if ($Stop) { Stop-All; Write-Output "m0 stopped"; exit 0 }

if ($Status) {
    foreach ($p in @(9080, 19081, 19082, 19083)) {
        $c = @(Get-NetTCPConnection -LocalPort $p -State Listen -ErrorAction SilentlyContinue)
        if ($c.Count -gt 0) { Write-Output "port $p LISTEN pid=$($c[0].OwningProcess)" }
        else { Write-Output "port $p down" }
    }
    exit 0
}

Stop-All
New-Item -ItemType Directory -Force -Path $logs | Out-Null

if (-not (Test-Path $ModelDir)) {
    throw "model dir not found: $ModelDir (先用 hf-mirror 下载 TinyLlama-1.1B-Chat)"
}
if (-not (Test-Path $l2d)) {
    throw "l2d exe not found: $l2d (先在 l2-control-plane 里 go build)"
}

$allPids = @()

# 1) L2 控制面：3 个分片。M0 只关心"L2 能不能正确下发行，以及熔断行为"
# -state ""：Windows 上默认的 /var/lib/l2d 会被解析成 \var，权限直接报错。
# M0 不需要持久化，重启重注册即可。
$l2args = @("-listen", "127.0.0.1:9080", "-shards", "3", "-layer-ms", "1.7", "-state", '""')
$p = Start-Process -FilePath $l2d -ArgumentList $l2args -PassThru -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $logs "l2d.out") `
    -RedirectStandardError (Join-Path $logs "l2d.err")
$allPids += $p.Id
Write-Output "l2d      pid=$($p.Id)  :9080  shards=3"

# 2) 三个分片。链式转发：W0 -> W1 -> W2
$shards = @(
    @{ idx = 0; port = 19081; from = 0;  to = 7;  next = "http://127.0.0.1:19082" },
    @{ idx = 1; port = 19082; from = 8;  to = 15; next = "http://127.0.0.1:19083" },
    @{ idx = 2; port = 19083; from = 16; to = 21; next = "" }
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
        "--encoding", $Encoding,
        "--l2", $L2
    )
    if ($s.next) { $a += @("--next-addr", $s.next) }
    $p = Start-Process -FilePath "python" -ArgumentList $a -PassThru -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $logs "w$($s.idx).out") `
        -RedirectStandardError (Join-Path $logs "w$($s.idx).err")
    $allPids += $p.Id
    Write-Output "worker$($s.idx) pid=$($p.Id)  :$($s.port)  layers=$($s.from)..$($s.to)"
}

$allPids | Set-Content $pidsFile

Write-Output ""
Write-Output "等待权重加载（首次约 10-30s，日志在 $logs）..."
$deadline = (Get-Date).AddSeconds(180)
foreach ($s in $shards) {
    $ok = $false
    while ((Get-Date) -lt $deadline) {
        try {
            $r = Invoke-RestMethod -Uri "http://127.0.0.1:$($s.port)/health" -TimeoutSec 3
            Write-Output "  worker$($s.idx) ready shard=$($r.shard -join '..') head=$($r.is_head) tail=$($r.is_tail)"
            $ok = $true
            break
        } catch { Start-Sleep -Milliseconds 800 }
    }
    if (-not $ok) { Write-Output "  worker$($s.idx) NOT READY -- 看 logs\w$($s.idx).err" }
}

Write-Output ""
Write-Output "接下来："
Write-Output "  python orchestrator.py --model-dir `"$ModelDir`" --l2 $L2 --prompt `"The capital of France is`" --max-new 16"
