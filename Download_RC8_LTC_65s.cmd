@echo off
setlocal
cd /d "%~dp0"
title LTC 65s - download only
".venv\Scripts\python.exe" -u -m experiments.rc8_ltc65 --download-only
set "rc=%errorlevel%"
if not "%rc%"=="0" echo Incomplete. Retry this script to reuse verified files.
if "%rc%"=="0" echo Download complete. Run Run_RC8_LTC_65s.cmd when ready.
pause
exit /b %rc%
