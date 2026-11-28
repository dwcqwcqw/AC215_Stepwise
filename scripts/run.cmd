@echo off
rem Windows equivalent of `make run`. From the repository root: scripts\run.cmd
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run.ps1"
exit /b %ERRORLEVEL%
