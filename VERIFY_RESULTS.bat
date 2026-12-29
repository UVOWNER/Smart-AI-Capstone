@echo off
setlocal
cd /d "%~dp0"
set "TEMP=%CD%\runtime\tmp"
set "TMP=%TEMP%"
".venv\Scripts\python.exe" -I -B -X utf8 eval\audit_exhibition.py --verify
set "RESULT=%ERRORLEVEL%"
if not "%RESULT%"=="0" echo Check the files before presenting these figures. No saved result was overwritten.
if /i not "%~1"=="--quiet" pause
exit /b %RESULT%
