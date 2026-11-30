# FraudSpotter PowerShell Launcher
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Starting FraudSpotter Platform (Backend + Frontend)" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RepoRoot

# 1. Start FastAPI Backend in new window
Write-Host "`n[1/2] Launching FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$RepoRoot'; .venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000"

Start-Sleep -Seconds 3

# 2. Start React/Vite Frontend in new window
Write-Host "[2/2] Launching React After Hours Frontend on http://127.0.0.1:5173 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$RepoRoot\frontend'; npm run dev"

Write-Host "`n========================================================" -ForegroundColor Cyan
Write-Host "  FraudSpotter is running!" -ForegroundColor Cyan
Write-Host "  - Web Workbench: http://127.0.0.1:5173" -ForegroundColor Yellow
Write-Host "  - REST API Docs: http://127.0.0.1:8000/docs" -ForegroundColor Yellow
Write-Host "  - Health Check:  http://127.0.0.1:8000/health" -ForegroundColor Yellow
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "Close the respective terminal windows to stop the servers.`n"
