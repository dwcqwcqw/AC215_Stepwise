@echo off
rem Windows equivalent of `make stop`. From the repository root: scripts\stop.cmd
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1" -Stop
exit /b %ERRORLEVEL%
