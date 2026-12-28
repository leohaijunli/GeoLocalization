@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "RC9=%USERPROFILE%\Downloads\geolocalization\Download_RC9_LTC_50Hz.cmd"
if exist "%~dp0experiments\rc9a.py" set "RC9=%~dp0Download_RC9_LTC_50Hz.cmd"
if not exist "%RC9%" (
    echo Project launcher missing: "%RC9%"
    pause
    exit /b 1
)
call "%RC9%" %1
exit /b %errorlevel%
