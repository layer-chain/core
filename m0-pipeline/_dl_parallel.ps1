# Parallel ranged download: resume the partial wheel using 8 concurrent connections.
# The mirror throttles ~1 MB/s per connection, so 8 chunks give ~8x throughput.
param(
    [string]$Url = "https://mirror.sjtu.edu.cn/pytorch-wheels/cu126/torch-2.9.1%2Bcu126-cp312-cp312-win_amd64.whl",
    [string]$Out = "D:\mddz\models\wheels\torch-2.9.1+cu126-cp312-cp312-win_amd64.whl",
    [int]$Chunks = 8
)

$ErrorActionPreference = "Continue"

# 1) total size from a 1-byte range request's Content-Range header
# (HEAD gets redirected to a landing page that reports length 0)
$hdr = curl.exe -s -L -r 0-0 -o NUL -D - --max-time 30 --retry 3 $Url 2>$null
$crLine = $hdr | Select-String -Pattern "bytes\s+0-0/(\d+)" | Select-Object -First 1
if (-not $crLine) {
    $lenLine = $hdr | Select-String -Pattern "content-length:\s*(\d+)" -CaseSensitive:$false | Select-Object -First 1
    if (-not $lenLine -or [int64]$lenLine.Matches[0].Groups[1].Value -lt 1000000) { throw "cannot determine total size" }
    $total = [int64]$lenLine.Matches[0].Groups[1].Value
} else {
    $total = [int64]$crLine.Matches[0].Groups[1].Value
}
"total size = {0:N0} bytes ({1:N1} MB)" -f $total, ($total / 1MB)

# 2) what we already have
$have = 0
if (Test-Path $Out) { $have = (Get-Item $Out).Length }
"have {0:N0} bytes ({1:N1} MB), need {2:N1} MB more" -f $have, ($have / 1MB), (($total - $have) / 1MB)
if ($have -ge $total) { "already complete"; exit 0 }

# kill any single-connection curl still writing to this file
Get-CimInstance Win32_Process -Filter "Name='curl.exe'" | Where-Object { $_.CommandLine -like "*mirror.sjtu.edu.cn/pytorch-wheels*" -and $_.CommandLine -notlike "*chunks_dl*" } | ForEach-Object {
    "killing pid $($_.ProcessId)"
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 2
$have = (Get-Item $Out).Length

# 3) split remaining range into chunks
$remaining = $total - $have
$span = [math]::Ceiling($remaining / $Chunks)
$work = Join-Path $env:TEMP ("chunks_dl_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force -Path $work | Out-Null

$jobs = @()
for ($i = 0; $i -lt $Chunks; $i++) {
    $from = $have + $i * $span
    $to = [math]::Min($total - 1, $from + $span - 1)
    if ($from -gt $to) { continue }
    $dst = Join-Path $work ("part_{0:D2}.bin" -f $i)
    $jobs += Start-Job -ScriptBlock {
        param($url, $a, $b, $path)
        curl.exe -s -L --retry 5 --retry-delay 2 -r "$a-$b" -o $path $url
        [pscustomobject]@{ from = $a; to = $b; path = $path; size = (Get-Item $path -ErrorAction SilentlyContinue).Length }
    } -ArgumentList $Url, $from, $to, $dst
}

"downloading {0} chunks in parallel ..." -f $jobs.Count
$t0 = Get-Date
$results = $jobs | Wait-Job | Receive-Job
$jobs | Remove-Job -Force -ErrorAction SilentlyContinue
$dt = ((Get-Date) - $t0).TotalSeconds
"done in {0:N0}s  ({1:N2} MB/s)" -f $dt, (($total - $have) / 1MB / $dt)

# 4) verify each chunk length
$bad = @()
foreach ($r in $results | Sort-Object from) {
    $expect = $r.to - $r.from + 1
    if ($r.size -ne $expect) { $bad += ("chunk from={0} expect={1} got={2}" -f $r.from, $expect, $r.size) }
}
if ($bad.Count -gt 0) {
    "CHUNK MISMATCH:"; $bad | ForEach-Object { "  $_" }
    "parts kept at $work for retry"; exit 1
}

# 5) append in order
$fs = [System.IO.File]::Open($Out, [System.IO.FileMode]::Append, [System.IO.FileAccess]::Write)
try {
    foreach ($r in $results | Sort-Object from) {
        $bytes = [System.IO.File]::ReadAllBytes($r.path)
        $fs.Write($bytes, 0, $bytes.Length)
    }
} finally { $fs.Close() }

$final = (Get-Item $Out).Length
if ($final -eq $total) {
    "OK  final size = {0:N0} bytes" -f $final
    Remove-Item $work -Recurse -Force -ErrorAction SilentlyContinue
} else {
    "SIZE MISMATCH final={0:N0} expected={1:N0}" -f $final, $total
    "original partial kept + parts at $work"; exit 1
}
