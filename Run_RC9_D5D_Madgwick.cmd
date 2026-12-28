@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto fail
call Build_RC9_Madgwick.cmd
if errorlevel 1 goto fail
"%PY%" -u -m experiments.rc9d5d --engine johnson --beta 0.005 --cache-replay
if errorlevel 1 goto fail
"%PY%" -u -m experiments.rc9d5c_fixed --engine johnson --beta 0.005
if errorlevel 1 goto fail
"%PY%" -m experiments.rc9d5d_report
if errorlevel 1 goto fail
echo Results in runs\rc9d3\d5d_johnson_0p005_ground and runs\rc9d3\madgwick_navigation.csv
pause
exit /b 0
:fail
echo Build, simulation or report failed. See error above.
pause
exit /b 1
