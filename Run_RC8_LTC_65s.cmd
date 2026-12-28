@echo off
setlocal
cd /d "%~dp0"
title RC8 LTC 65s - continuous forest replay
set OPENBLAS_NUM_THREADS=1
".venv\Scripts\python.exe" -u -m experiments.rc8_ltc65
if errorlevel 1 (
 echo Run incomplete. Keep the data cache and retry after checking network access.
) else (
 echo Result: runs\real\rc8_long\forest_winter_65s.json
)
pause
