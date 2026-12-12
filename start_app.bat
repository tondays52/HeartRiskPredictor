@echo off
title CardioRisk AI - Multi-Modal Clinical Decision Platform
color 0A
echo ===============================================================================
echo               CARDIORISK AI v3.0.0 - SYSTEM LAUNCHER
echo          Multi-Modal Physiological Deep Learning Decision Platform
echo ===============================================================================
echo.

cd /d "%~dp0"

set "VENV_DIR=venv311"
if not exist "%VENV_DIR%\Scripts\python.exe" set "VENV_DIR=venv"

if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at .\%VENV_DIR%
    echo Please make sure the venv directory exists.
    pause
    exit /b 1
)

echo [1/3] Launching FastAPI Backend HTTP on 0.0.0.0:8000...
start "CardioRisk AI - Backend Server" cmd /k "title Backend API Port 8000 HTTP && color 0B && .\%VENV_DIR%\Scripts\python.exe -m uvicorn backend.app:app --reload --host 0.0.0.0 --port 8000"

if not exist "certs\cert.pem" goto skip_https
if not exist "certs\key.pem" goto skip_https
echo [2/3] Launching FastAPI Mobile HTTPS on 0.0.0.0:8443...
start "CardioRisk AI - Mobile HTTPS" cmd /k "title Mobile HTTPS API Port 8443 && color 0D && .\%VENV_DIR%\Scripts\python.exe -m uvicorn backend.app:app --host 0.0.0.0 --port 8443 --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem"
:skip_https

echo [WAIT] Giving backend 3 seconds to initialize...
timeout /t 3 /nobreak >nul

echo [3/3] Launching Streamlit Frontend Dashboard on port 8501...
start "CardioRisk AI - Frontend Dashboard" cmd /k "title Streamlit Dashboard (Port 8501) && color 0E && .\%VENV_DIR%\Scripts\streamlit.exe run frontend/app.py"

echo.
echo ===============================================================================
echo  [SUCCESS] CardioRisk AI is now running!
echo  
echo  * Web Landing Page:   http://localhost:8000/landing/
echo  * Frontend Dashboard: http://localhost:8501
echo  * Backend API Docs:   http://localhost:8000/docs
echo  * Interactive Tools:  http://localhost:8000/tools/ppg_capture.html
echo  
echo  Default Doctor Login:  doctor / doctor123
echo  Default Patient Login: patient / patient123
echo ===============================================================================

echo.
echo Leave this launcher window or close it when done.
pause
