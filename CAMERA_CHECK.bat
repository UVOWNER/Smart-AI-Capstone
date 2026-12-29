@echo off
setlocal
cd /d "%~dp0"
echo Place a non-personal test page under the mounted camera. No motor will run.
echo 1 Clear   2 Blurry   3 Blank   4 Dark   5 Bright   6 Exit
choice /c 123456 /n /m "Select observed condition: "
if errorlevel 6 exit /b
if errorlevel 5 (set "TEST=bright") else if errorlevel 4 (set "TEST=dark") else if errorlevel 3 (set "TEST=blank") else if errorlevel 2 (set "TEST=blur") else (set "TEST=clear")
".venv\Scripts\python.exe" -I -B eval\field_check.py --condition %TEST%
pause
