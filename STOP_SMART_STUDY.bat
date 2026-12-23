@echo off
echo Stopping all Smart Study AI background services...
taskkill /FI "WINDOWTITLE eq SmartStudy-EdgeGPU*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq SmartStudy-FastAPI*" /T /F >nul 2>&1
taskkill /FI "WINDOWTITLE eq SmartStudy-Gateway*" /T /F >nul 2>&1
taskkill /IM ollama.exe /F >nul 2>&1
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":8000 " ^| findstr "LISTENING"') do taskkill /PID %%a /F >nul 2>&1
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":3001 " ^| findstr "LISTENING"') do taskkill /PID %%a /F >nul 2>&1
echo All Smart Study AI services stopped cleanly.
timeout /t 2 /nobreak >nul
