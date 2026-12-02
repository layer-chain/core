# M0-F: 故障注入 —— kill -9 掉末段 worker，验证 L2 的心跳熔断。
#
# 期望行为（DESIGN.md 7.4）：
#   1. 心跳停止后 hb_ttl(30s) 内节点仍 ready，只是不再更新
#   2. 超过 ttl 后 Reason() 返回 "heartbeat expired"，该分片无候选
#   3. /v1/route 返回 503，且 debug=true 时列出被拒原因
# 不该出现的行为：L2 把链路截短后在缺一段的情况下返回 200。

$ErrorActionPreference = "Continue"
$B = "http://127.0.0.1:9080"
$body = '{"model":"tinyllama-1.1b","prompt_tokens":6,"max_new_tokens":8}'
$bodyDbg = '{"model":"tinyllama-1.1b","prompt_tokens":6,"max_new_tokens":8,"debug":true}'

function Route($json) {
    try {
        $r = Invoke-WebRequest -Uri "$B/v1/route" -Method Post -Body $json `
            -ContentType "application/json" -TimeoutSec 10 -UseBasicParsing
        return @{ code = [int]$r.StatusCode; body = $r.Content }
    } catch {
        $resp = $_.Exception.Response
        if ($resp) {
            $sr = New-Object System.IO.StreamReader($resp.GetResponseStream())
            return @{ code = [int]$resp.StatusCode; body = $sr.ReadToEnd() }
        }
        return @{ code = -1; body = $_.Exception.Message }
    }
}

Write-Output "=== 1. route before fault ==="
$r = Route $body
$j = $r.body | ConvertFrom-Json
Write-Output ("  HTTP {0}  hops={1}  est_token_ms={2}" -f $r.code, $j.chain.Count, $j.est_token_ms)

Write-Output ""
Write-Output "=== 2. kill -9 worker2 (:19083) ==="
$w2 = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -like "*--port 19083*" }
if (-not $w2) { Write-Output "  worker2 not found, abort"; exit 1 }
Write-Output "  pid=$($w2.ProcessId)"
Stop-Process -Id $w2.ProcessId -Force
Write-Output "  killed"

Write-Output ""
Write-Output "=== 3. wait 32s (> hb_ttl=30s) ==="
Start-Sleep -Seconds 32

Write-Output ""
Write-Output "=== 4. route after fault (debug) ==="
$r2 = Route $bodyDbg
Write-Output ("  HTTP {0}" -f $r2.code)
try {
    $j2 = $r2.body | ConvertFrom-Json
    # 注意：PS 5.1 里空数组会被脱成 $null，必须用 Count 判，不能直接 if ($j2.rejected)
    if ($null -ne $j2.rejected -and @($j2.rejected).Count -gt 0) {
        Write-Output "  rejected reasons:"
        @($j2.rejected) | ForEach-Object { Write-Output "    - $_" }
    } else {
        Write-Output "  body: $($r2.body)"
    }
} catch {
    Write-Output "  raw body: $($r2.body)"
}

Write-Output ""
Write-Output "=== 5. healthz ==="
(Invoke-RestMethod -Uri "$B/healthz" -TimeoutSec 5).store | ConvertTo-Json -Compress
