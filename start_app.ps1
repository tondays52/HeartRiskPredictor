# CardioRisk AI - PowerShell Application Launcher
Write-Host "===============================================================================" -ForegroundColor Cyan
Write-Host "              CARDIORISK AI v3.0.0 - SYSTEM LAUNCHER" -ForegroundColor Green
Write-Host "         Multi-Modal Physiological Deep Learning Decision Platform" -ForegroundColor Cyan
Write-Host "===============================================================================" -ForegroundColor Cyan
Write-Host ""

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

$VenvDir = Join-Path $ScriptDir "venv311"
if (-not (Test-Path (Join-Path $VenvDir "Scripts\python.exe"))) {
    $VenvDir = Join-Path $ScriptDir "venv"
}

$PythonExe = Join-Path $VenvDir "Scripts\python.exe"
$StreamlitExe = Join-Path $VenvDir "Scripts\streamlit.exe"

if (-not (Test-Path $PythonExe)) {
    Write-Host "[ERROR] Virtual environment python.exe not found at $PythonExe" -ForegroundColor Red
    exit 1
}

Write-Host "[1/3] Starting FastAPI Backend HTTP on http://0.0.0.0:8000..." -ForegroundColor Yellow
Start-Process -FilePath $PythonExe -ArgumentList "-m uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000" -WindowStyle Normal

$CertFile = Join-Path $ScriptDir "certs\cert.pem"
$KeyFile = Join-Path $ScriptDir "certs\key.pem"
if ((Test-Path $CertFile) -and (Test-Path $KeyFile)) {
    Write-Host "[2/3] Starting FastAPI Mobile HTTPS on https://0.0.0.0:8443..." -ForegroundColor Yellow
    Start-Process -FilePath $PythonExe -ArgumentList "-m uvicorn backend.app:app --host 0.0.0.0 --port 8443 --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem" -WindowStyle Normal
}

Start-Sleep -Seconds 3

Write-Host "[3/3] Starting Streamlit Frontend on http://localhost:8501..." -ForegroundColor Yellow
Start-Process -FilePath $StreamlitExe -ArgumentList "run frontend/app.py" -WindowStyle Normal

Write-Host ""
Write-Host "===============================================================================" -ForegroundColor Green
Write-Host " [SUCCESS] CardioRisk AI is now running!" -ForegroundColor Green
Write-Host ""
Write-Host " * Web Landing Page:     http://localhost:8000/landing/" -ForegroundColor White
Write-Host " * Streamlit UI:          http://localhost:8501" -ForegroundColor White
Write-Host " * Swagger Documentation: http://localhost:8000/docs" -ForegroundColor White
Write-Host " * Interactive Tools:     http://localhost:8000/tools/ppg_capture.html" -ForegroundColor White

Write-Host ""
Write-Host " Default Credentials:" -ForegroundColor Cyan
Write-Host "  - Doctor:  doctor  / doctor123" -ForegroundColor White
Write-Host "  - Patient: patient / patient123" -ForegroundColor White
Write-Host "===============================================================================" -ForegroundColor Green
Write-Host ""
Write-Host "Press Enter to exit this launcher window..."
Read-Host
