# run_services.ps1
# Launch FastAPI backend and Streamlit dashboard using the project's virtual environment.
# This script avoids the input‑redirection issue of start_app.bat.

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$venvBin = Join-Path $scriptDir "venv311\Scripts"
$uvicorn = Join-Path $venvBin "uvicorn.exe"
$streamlit = Join-Path $venvBin "streamlit.exe"

Write-Host "=== Starting FastAPI backend HTTP (port 8000) ==="
Start-Process -FilePath $uvicorn -ArgumentList "backend.app:app","--reload","--host","0.0.0.0","--port","8000" -NoNewWindow

$certFile = Join-Path $scriptDir "certs\cert.pem"
$keyFile = Join-Path $scriptDir "certs\key.pem"
if ((Test-Path $certFile) -and (Test-Path $keyFile)) {
    Write-Host "=== Starting FastAPI Mobile HTTPS (port 8443) ==="
    Start-Process -FilePath $uvicorn -ArgumentList "backend.app:app","--host","0.0.0.0","--port","8443","--ssl-keyfile",$keyFile,"--ssl-certfile",$certFile -NoNewWindow
}

# Give backend a moment to bind the socket
Start-Sleep -Seconds 3

Write-Host "=== Starting Streamlit dashboard (port 8501) ==="
Start-Process -FilePath $streamlit -ArgumentList "run","frontend/app.py","--server.port","8501","--server.headless","true" -NoNewWindow

Write-Host "=== Services launched ==="
Write-Host "  * FastAPI HTTP  : http://localhost:8000/landing/"
Write-Host "  * Mobile HTTPS  : https://localhost:8443/tools/ppg_capture.html"
Write-Host "  * Streamlit     : http://localhost:8501"
