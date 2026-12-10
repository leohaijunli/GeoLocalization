@echo off
setlocal
set "PYTHON=%LOCALAPPDATA%\TrailFix\desktop-venv\Scripts\python.exe"
if not exist "%PYTHON%" (
  echo TrailFix is not set up. See README.md for one-time setup.
  pause
  exit /b 1
)
"%PYTHON%" -X utf8 -B "%~dp0run.py" --browser
if errorlevel 1 pause
