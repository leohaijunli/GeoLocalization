@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ROOT=%~dp0"
if not exist "%ROOT%experiments\ltc_long_download.py" set "ROOT=%USERPROFILE%\Downloads\geolocalization\"
cd /d "%ROOT%" || exit /b 1
echo Resuming only the water clip. Existing PNGs and sensor files will be reused.
".venv\Scripts\python.exe" -u -m experiments.ltc_long_download --case water
set "rc=%errorlevel%"
if not "%rc%"=="0" echo Water map incomplete. Please keep the error lines.
pause
exit /b %rc%
