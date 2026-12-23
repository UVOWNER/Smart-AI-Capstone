@echo off
title Smart Study AI — Launcher
cd /d D:\smart-study-ai

echo ========================================================
echo   Smart Study AI — Edge-First STEM Platform Launcher
echo   All tools, models, and caches run strictly on D:
echo ========================================================
echo.

set "OLLAMA_MODELS=D:\smart-study-ai\ollama_models"
set "OLLAMA_HOST=127.0.0.1:11434"
set "OLLAMA_FLASH_ATTENTION=1"
set "OLLAMA_KV_CACHE_TYPE=q8_0"
set "OLLAMA_NUM_PARALLEL=1"
set "OLLAMA_MAX_LOADED_MODELS=1"
set "OLLAMA_KEEP_ALIVE=30m"
set "HF_HOME=D:\smart-study-ai\cache\hf"
set "SENTENCE_TRANSFORMERS_HOME=D:\smart-study-ai\cache\hf\st"

echo [1/3] Starting Local Edge GPU Inference Server (port 11434)...
start "SmartStudy-EdgeGPU" /min cmd /c "D:\smart-study-ai\tools\ollama\ollama.exe serve"
timeout /t 3 /nobreak >nul

echo [2/3] Starting Python AI / RAG / CamScanner Service (port 8000)...
start "SmartStudy-FastAPI" /min cmd /c "cd /d D:\smart-study-ai && D:\smart-study-ai\.venv\Scripts\python.exe -m uvicorn rag.app:app --host 127.0.0.1 --port 8000"

echo [3/3] Starting Node.js Gateway ^& React UI (port 3001)...
start "SmartStudy-Gateway" /min cmd /c "cd /d D:\smart-study-ai\server && D:\smart-study-ai\tools\node\node.exe --env-file=.env ser2.js"

echo.
echo Waiting for RAG index (44,634 passages) to initialize...
timeout /t 10 /nobreak >nul

echo.
echo ========================================================
echo   READY!
echo   Laptop URL : http://localhost:3001
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /C:"IPv4"') do (
    echo   Phone Wi-Fi: http://%%a:3001
)
echo   To stop all services cleanly, run STOP_SMART_STUDY.bat
echo ========================================================
start "" "http://localhost:3001"
pause
