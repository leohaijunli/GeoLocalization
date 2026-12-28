@echo off
setlocal
cd /d "%~dp0"
".venv\Scripts\python.exe" -u -m experiments.rc9_reproduce replay %*
exit /b %errorlevel%
