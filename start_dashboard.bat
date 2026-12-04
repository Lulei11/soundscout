@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY=C:\Users\User\anaconda3\python.exe"
if not exist "%PY%" set "PY=python"

echo ============================================
echo   SoundScout - dashboard
echo   http://localhost:8501
echo ============================================
start "" cmd /c "timeout /t 4 >nul & start http://localhost:8501"
"%PY%" -m streamlit run app.py --server.port 8501
pause
