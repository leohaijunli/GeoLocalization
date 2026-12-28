@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "configs\rc9e1.json" goto fail
for %%K in (forest water) do (
    for %%L in (A B) do (
        "%PY%" -u -m experiments.rc9e4 %%K %%L
        if errorlevel 1 goto fail
    )
    "%PY%" -m experiments.rc9e4_report %%K
    if errorlevel 1 goto fail
)
echo See runs\rc9e for e4_metrics.csv, e4_segments.csv and e4_frames.csv
pause
exit /b 0
:fail
echo Replay or verification failed. See diagnostics above.
pause
exit /b 1
