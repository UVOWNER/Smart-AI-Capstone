@echo off
setlocal enabledelayedexpansion
title Smart Study AI — Launcher
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%"

echo ========================================================
echo   Smart Study AI — Edge-First STEM Platform Launcher
echo   Portable Root: %ROOT%
echo ========================================================
echo.

set "OLLAMA_MODELS=%ROOT%\ollama_models"
set "OLLAMA_HOST=127.0.0.1:11434"
set "OLLAMA_FLASH_ATTENTION=1"
set "OLLAMA_KV_CACHE_TYPE=q4_0"
set "OLLAMA_GPU_OVERHEAD=268435456"
set "OLLAMA_NUM_PARALLEL=1"
set "OLLAMA_MAX_LOADED_MODELS=1"
set "OLLAMA_KEEP_ALIVE=30m"
set "HF_HOME=%ROOT%\cache\hf"
set "SENTENCE_TRANSFORMERS_HOME=%ROOT%\cache\hf\st"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"

set "OLLAMA_BIN=%ROOT%\tools\ollama\ollama.exe"
if not exist "%OLLAMA_BIN%" set "OLLAMA_BIN=ollama"

set "PYTHON_BIN=%ROOT%\.venv\Scripts\python.exe"
if not exist "%PYTHON_BIN%" set "PYTHON_BIN=python"

set "NODE_BIN=%ROOT%\tools\node\node.exe"
if not exist "%NODE_BIN%" set "NODE_BIN=node"

echo [1/4] Starting Local Edge GPU Inference Server (port 11434, 100%% GPU q4_0)...
start "SmartStudy-EdgeGPU" /D "%ROOT%" /min "%OLLAMA_BIN%" serve
timeout /t 3 /nobreak >nul

echo [2/4] Starting Python AI / RAG / CamScanner Service (port 8000)...
start "SmartStudy-FastAPI" /D "%ROOT%" /min "%PYTHON_BIN%" -m uvicorn rag.app:app --host 127.0.0.1 --port 8000

echo [3/4] Starting Node.js Gateway ^& Dual-Portal UI (port 3001)...
start "SmartStudy-Gateway" /D "%ROOT%\server" /min "%NODE_BIN%" --env-file=.env ser2.js

echo [4/4] Waiting for 44,634-passage RAG index ^& pre-warming RTX 3050 VRAM...
"%PYTHON_BIN%" "%ROOT%\rag\warmup.py"

echo.
echo ========================================================
echo   READY! (Press Ctrl+K in the app for Quick Jump)
echo   Laptop URL : http://localhost:3001
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /C:"IPv4"') do (
    set "LANIP=%%a"
    set "LANIP=!LANIP: =!"
    echo   Phone Wi-Fi: http://!LANIP!:3001
)
echo   To stop all services cleanly, run STOP_SMART_STUDY.bat
echo ========================================================
start "" "http://localhost:3001"
pause
