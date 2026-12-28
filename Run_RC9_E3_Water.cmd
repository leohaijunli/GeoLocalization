@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "configs\rc9e1.json" goto fail
for %%G in (B C) do (
    "%PY%" -u -m experiments.rc9e3 %%G
    if errorlevel 1 goto fail
)
"%PY%" -u -m experiments.rc9e3a
if errorlevel 1 goto fail
"%PY%" -m experiments.rc9e3_compare
if errorlevel 1 goto fail
echo Results in runs\rc9e\water_long_31s
pause
exit /b 0
:fail
echo Experiment incomplete. See diagnostics above.
pause
exit /b 1
