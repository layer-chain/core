# cross_bench_watchdog.cmd —— 从 PowerShell 独立派生，SSH+worker 常驻
@echo off
cd /d d:\mddz\projects\mddmx\m0-pipeline

REM ---- 1. SSH tunnels ----
start "" /MIN "C:\Windows\System32\OpenSSH\ssh.exe" -o StrictHostKeyChecking=no -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -N -L 9080:127.0.0.1:9080 101
start "" /MIN "C:\Windows\System32\OpenSSH\ssh.exe" -o StrictHostKeyChecking=no -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 -N -L 19083:127.0.0.1:19083 101

timeout /t 3 /nobreak > nul

REM ---- 2. local CUDA workers ----
start "" /MIN "C:\Users\yy\AppData\Local\Programs\Python\Python312\python.exe" ^
  shard_worker.py --model-dir "D:\mddz\models\TinyLlama-1.1B-Chat" ^
  --port 19081 --layer-from 0 --layer-to 7 --shard-idx 0 ^
  --device cuda --threads 4 ^
  --next-addr http://127.0.0.1:19082 ^
  --l2 http://127.0.0.1:9080 --pool m0-cross --slots 4 ^
  1>logs\w0.out 2>logs\w0.err

start "" /MIN "C:\Users\yy\AppData\Local\Programs\Python\Python312\python.exe" ^
  shard_worker.py --model-dir "D:\mddz\models\TinyLlama-1.1B-Chat" ^
  --port 19082 --layer-from 8 --layer-to 15 --shard-idx 1 ^
  --device cuda --threads 4 ^
  --next-addr http://127.0.0.1:19083 ^
  --l2 http://127.0.0.1:9080 --pool m0-cross --slots 4 ^
  1>logs\w1.out 2>logs\w1.err

echo all started. entering watchdog loop...

REM ---- watchdog: keep alive forever ----
:loop
timeout /t 30 /nobreak > nul
goto loop
