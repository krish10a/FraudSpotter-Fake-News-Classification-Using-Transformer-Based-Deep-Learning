@echo off
title FraudSpotter Launcher
echo ========================================================
echo   Starting FraudSpotter Platform (Backend + Frontend)
echo ========================================================
echo.

cd /d "%~dp0"

echo [1/2] Launching FastAPI Backend on http://127.0.0.1:8000 ...
start "FraudSpotter Backend (FastAPI)" cmd /k ".venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000"

timeout /t 3 /nobreak >nul

echo [2/2] Launching React After Hours Frontend on http://127.0.0.1:5173 ...
start "FraudSpotter Frontend (React)" cmd /k "cd frontend && npm run dev"

echo.
echo ========================================================
echo   FraudSpotter is running!
echo   - Web Workbench: http://127.0.0.1:5173
echo   - REST API Docs: http://127.0.0.1:8000/docs
echo   - Health Check:  http://127.0.0.1:8000/health
echo ========================================================
echo Close the respective terminal windows to stop the servers.
pause
