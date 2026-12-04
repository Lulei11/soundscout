@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY=C:\Users\User\anaconda3\python.exe"
if not exist "%PY%" set "PY=python"

echo [1/8] Cleaning raw data...
"%PY%" -m src.prepare_data || goto :error

echo [2/8] Running EDA...
"%PY%" -m src.analysis || goto :error

echo [3/8] Training models...
"%PY%" -m src.train_models || goto :error

echo [4/8] Product layer: personas, Free/Premium, ads, years...
"%PY%" -m src.product_analysis || goto :error

echo [5/8] Checking hypotheses...
"%PY%" -m src.hypotheses || goto :error

echo [6/8] Building HTML report...
"%PY%" -m src.make_report || goto :error

echo [7/8] Building landing page...
"%PY%" -m src.landing || goto :error

echo [8/8] Tests...
"%PY%" -m pytest -q || goto :error

echo.
echo Done. Starting dashboard on http://localhost:8501 ...
start "" cmd /c "timeout /t 4 >nul & start http://localhost:8501"
"%PY%" -m streamlit run app.py --server.port 8501
pause
exit /b 0

:error
echo.
echo Something failed. Check the log above.
pause
exit /b 1
