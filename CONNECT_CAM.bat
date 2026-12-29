@echo off
setlocal
cd /d "%~dp0"
if /i "%~1"=="--check" (
  "tools\node\node.exe" server\connect-cam.js --check
) else (
  "tools\node\node.exe" server\connect-cam.js
)
set "RESULT=%ERRORLEVEL%"
if /i not "%~1"=="--check" pause
exit /b %RESULT%
