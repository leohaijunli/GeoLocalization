@echo off
call "%~dp0Run_RC8_GPU.cmd" %* --case forest_winter_65s
exit /b %errorlevel%
