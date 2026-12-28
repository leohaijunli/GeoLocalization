@echo off
setlocal
cd /d "%~dp0"
call "%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b 1
if not exist "runs\rc9d3\native" mkdir "runs\rc9d3\native"
pushd "runs\rc9d3\native"
cl /nologo /std:c11 /O2 /LD /MT /Fe:madgwick_ltc.dll ..\..\..\experiments\rc9_madgwick_bridge.c
set "rc=%errorlevel%"
popd
exit /b %rc%
