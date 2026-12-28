@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "configs\rc9e1.json" goto fail
"%PY%" -u -m experiments.rc9e3_forest
if errorlevel 1 goto fail
"%PY%" -u -m experiments.rc9e3_forest_report
if errorlevel 1 goto fail
echo Results in runs\rc9e\forest_winter_65s
pause
exit /b 0
:fail
echo Forest regression incomplete. Check the error above.
pause
exit /b 1
