@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" goto fail
"%PY%" -m experiments.verify_rc9_records
if errorlevel 1 goto fail
"%PY%" -m unittest discover -s tests -p "test_rc9*.py"
if errorlevel 1 goto fail
exit /b 0
:fail
echo Check .venv and the diagnostics above.
exit /b 1
