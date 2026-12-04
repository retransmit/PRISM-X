@echo off
rem One-click start on Windows: double-click this file. See start.py.
cd /d "%~dp0"
set "PY=python"
where py >nul 2>nul && set "PY=py -3"
%PY% start.py %*
if errorlevel 1 pause
