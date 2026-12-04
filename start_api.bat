@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY=C:\Users\User\anaconda3\python.exe"
if not exist "%PY%" set "PY=python"

start "" cmd /c "timeout /t 3 >nul & start http://localhost:8000/docs"
"%PY%" -m uvicorn api.main:app --host 0.0.0.0 --port 8000
pause
