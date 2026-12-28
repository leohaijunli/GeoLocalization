@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ROOT=%~dp0"
if not exist "%ROOT%experiments\ltc_long_download.py" set "ROOT=%USERPROFILE%\Downloads\geolocalization\"
if not exist "%ROOT%experiments\ltc_long_download.py" goto missing
cd /d "%ROOT%" || goto missing
if not exist ".venv\Scripts\python.exe" goto missing
echo LTC 50 Hz - two independent 65 s clips. Output: "%CD%\LTC_Long"
echo Keep this window open. Re-run to resume.
".venv\Scripts\python.exe" -u -m experiments.ltc_long_download %*
set "rc=%errorlevel%"
if not "%rc%"=="0" echo Not complete. See messages above.
if /i not "%~1"=="--check" if /i not "%~1"=="--reuse-only" pause
exit /b %rc%
:missing
echo Missing project files or .venv. Place this launcher in the geolocalization project.
pause
exit /b 1
