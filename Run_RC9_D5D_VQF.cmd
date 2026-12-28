@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto fail
"%PY%" -c "from vqf import PyVQF" 2>nul
if errorlevel 1 (
    "%PY%" -m pip install vqf --timeout 20 --retries 2
    if errorlevel 1 goto fail
)
"%PY%" -m unittest discover -s tests -p test_rc9d5d.py
if errorlevel 1 goto fail
"%PY%" -u -m experiments.rc9d5d --engine vqf --cache-replay
if errorlevel 1 goto fail
echo Results in runs\rc9d3\d5d_vqf_ground
pause
exit /b 0
:fail
echo VQF setup or simulation failed. See output above.
pause
exit /b 1
