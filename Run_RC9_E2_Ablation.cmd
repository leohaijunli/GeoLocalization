@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "configs\rc9e1.json" goto fail
for %%G in (A B D) do (
    "%PY%" -u -m experiments.rc9e2 %%G
    if errorlevel 1 goto fail
)
"%PY%" -m experiments.rc9e2_compare
if errorlevel 1 goto fail
echo Results in runs\rc9e\water_long_31s
pause
exit /b 0
:fail
echo Experiment incomplete. See diagnostics above.
pause
exit /b 1
