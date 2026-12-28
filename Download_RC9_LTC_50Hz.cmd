@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "ROOT=%~dp0"
if exist "%ROOT%experiments\rc9a.py" goto located
set "ROOT=%USERPROFILE%\Downloads\geolocalization\"
if exist "%ROOT%experiments\rc9a.py" goto located
echo Project not found at "%ROOT%". Run from the geolocalization folder.
goto failed
:located
echo RC9 project: "%ROOT%"
cd /d "%ROOT%" || goto failed
set "PY=%ROOT%.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Python not found at "%PY%"
    goto failed
)
echo Checking Python and LTC files...
"%PY%" -u -c "from experiments.rc9a import prepare, OUT; import sys; print('Python:',sys.executable); print('Verified LTC keyframes:',len(prepare('water_long_31s',1)[0])); print('Data folder:',OUT)"
if errorlevel 1 goto failed
if /i "%~1"=="--check" exit /b 0
echo Downloading original LTC 50 Hz frames. Keep this window open.
"%PY%" -u -m experiments.rc9a --fetch --hz 50 --case water_long_31s
if errorlevel 1 goto failed
if exist "runs\rc9a\water_long_31s.npz" goto replay
"%PY%" -u -m experiments.rc9_capture --case water_long_31s
if errorlevel 1 goto failed
:replay
echo Running 10 Hz tracking on every fifth original frame.
"%PY%" -u -m experiments.rc9a --hz 10 --case water_long_31s
if errorlevel 1 goto failed
echo Completed. Results: "%ROOT%runs\rc9a\water_long_31s_10hz.json"
pause
exit /b 0
:failed
echo Stopped. See the error above. Verified images will be reused.
if /i not "%~1"=="--check" pause
exit /b 1
