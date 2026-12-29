@echo off
cd /d "%~dp0"
set TEMP=%CD%\runtime\tmp
set TMP=%TEMP%
cd App
"..\tools\node\node.exe" node_modules\vite\bin\vite.js build
if errorlevel 1 pause
