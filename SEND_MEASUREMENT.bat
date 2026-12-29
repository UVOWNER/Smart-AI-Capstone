@echo off
cd /d "%~dp0"
echo Optional: only use with a school-approved HTTPS receiver and a test sheet.
".venv\Scripts\python.exe" -I -B eval\field_check.py --send-last
pause
