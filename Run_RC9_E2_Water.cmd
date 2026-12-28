@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto fail
if not exist "configs\rc9e1.json" goto fail
"%PY%" -u -m experiments.rc9e --case water %*
if errorlevel 1 goto fail
"%PY%" -u -m experiments.rc9e_report %*
if errorlevel 1 goto fail
echo Results in runs\rc9e\water_long_31s
pause
exit /b 0
:fail
echo E2 did not complete. See diagnostics above.
pause
exit /b 1
