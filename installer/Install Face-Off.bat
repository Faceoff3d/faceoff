@echo off
title Install Face-Off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0Setup\install.ps1" %*
set "RESULT=%ERRORLEVEL%"
echo.
if not defined FACEOFF_NO_PAUSE pause
exit /b %RESULT%
