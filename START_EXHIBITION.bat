@echo off
setlocal
cd /d "%~dp0"
set TEMP=%CD%\runtime\tmp
set TMP=%TEMP%
set "MODE="
if /i "%~1"=="--headless" set "MODE=--headless"
".venv\Scripts\python.exe" -I -B -u launcher.py %MODE%
if errorlevel 1 pause
