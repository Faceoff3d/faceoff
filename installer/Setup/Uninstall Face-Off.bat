@echo off
title Uninstall Face-Off
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" -Uninstall
set "RESULT=%ERRORLEVEL%"
echo.
if not defined FACEOFF_NO_PAUSE pause
exit /b %RESULT%
