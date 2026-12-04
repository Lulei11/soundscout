@echo off
chcp 65001 >nul
echo Останавливаю дашборд на порту 8501...
for /f "tokens=5" %%p in ('netstat -ano ^| findstr :8501 ^| findstr LISTENING') do (
    taskkill /PID %%p /F >nul 2>&1
)
echo Готово. Сервер остановлен.
timeout /t 2 >nul
