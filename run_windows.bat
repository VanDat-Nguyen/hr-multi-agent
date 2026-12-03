@echo off
chcp 65001 >nul
setlocal
set PYTHONUTF8=1

echo ====================================================================
echo   TalentFlow AI - Dang khoi dong Web App (Streamlit)...
echo ====================================================================

if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)

if not exist ".env" (
    echo [CANH BAO] Chua co file .env! Ung dung se chay o che do Offline Fallback.
    echo            Hay sao chep .env.example thanh .env va dien QWEN_API_KEY.
    echo.
)

echo Mo trinh duyet tai: http://localhost:8501
echo Nhan Ctrl+C trong cua so nay de dung server.
echo.
python -m streamlit run app.py --server.port 8501 --server.headless false
pause
