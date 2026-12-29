@echo off
cd /d "%~dp0"
set TEMP=%CD%\runtime\tmp
set TMP=%TEMP%
".venv\Scripts\python.exe" -I -B launcher.py --stop
if errorlevel 1 pause
