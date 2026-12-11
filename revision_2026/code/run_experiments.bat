@echo off
title FedCTX-IoT experiments - keep this window open
cd /d D:\paper1\exp
set PY=D:\paper1\py311\python.exe
set LOG=D:\paper1\results\run_log.txt
if not exist D:\paper1\results mkdir D:\paper1\results
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*tune.py*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }" >nul 2>&1
rem keep the laptop awake while plugged in (restore_power.bat undoes this)
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
%PY% -c "import torch;print('cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0))" >> %LOG% 2>&1
for %%S in (main_mc_a extras main_mc_b main_bin) do (
  echo %date% %time% starting stage %%S >> %LOG%
  %PY% -u fedctx_exp.py --stage %%S --data D:/paper1/exp/data --out D:/paper1/results/results.jsonl >> %LOG% 2>&1
)
echo %date% %time% ALL_STAGES_DONE >> %LOG%
