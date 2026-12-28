@echo off
setlocal
cd /d "%~dp0"
title RC8 LTC - GPU foreground replay
set "OPENBLAS_NUM_THREADS=1"
if "%~1"=="--check-data" if exist ".venv\Scripts\python.exe" (
 ".venv\Scripts\python.exe" -X utf8 -u -m experiments.rc8_gpu %*
 if errorlevel 1 goto failed
 goto done
)
set "gpuenv="
if not defined RC8_DEVICE if exist "%SystemRoot%\System32\nvcuda.dll" set "RC8_DEVICE=cuda"
if not defined RC8_DEVICE set "RC8_DEVICE=dml"
if "%RC8_DEVICE%"=="dml" set "gpuenv=.venv-dml"
if "%RC8_DEVICE%"=="cuda" set "gpuenv=.venv-gpu"
if not defined gpuenv (
 echo Set RC8_DEVICE to cuda or dml.
 goto failed
)
set "py=%gpuenv%\Scripts\python.exe"
echo RC8 backend %RC8_DEVICE% in %gpuenv%
if "%~1"=="--setup" goto setup
if not exist "%py%" (
 echo First run Setup_RC8_GPU.cmd to install the separate GPU environment.
 goto failed
)
"%py%" -X utf8 -u -m experiments.rc8_gpu --device %RC8_DEVICE% %*
if errorlevel 1 goto failed
goto done

:setup
if exist "%py%" goto install
if exist ".venv\Scripts\python.exe" (
 ".venv\Scripts\python.exe" -m venv "%gpuenv%"
) else (
 python -m venv "%gpuenv%"
)
if errorlevel 1 goto failed
:install
if "%RC8_DEVICE%"=="cuda" (
 "%py%" -m pip install -r requirements-gpu.txt "onnxruntime-gpu[cuda,cudnn]==1.23.2"
) else (
 "%py%" -m pip install -r requirements-directml.txt
)
if errorlevel 1 goto failed
"%py%" -X utf8 -u -m experiments.rc8_gpu --device %RC8_DEVICE% --check
if errorlevel 1 goto failed
echo Ready. Run Run_RC8_GPU.cmd for the 31-second water replay.
:done
if not defined RC8_NO_PAUSE pause
exit /b 0
:failed
echo RC8 GPU step did not complete. The CPU environment is unchanged.
if not defined RC8_NO_PAUSE pause
exit /b 1
