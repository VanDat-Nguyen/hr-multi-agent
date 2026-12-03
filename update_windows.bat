@echo off
chcp 65001 >nul
setlocal

echo ====================================================================
echo   TalentFlow AI - Cap nhat phien ban moi tu GitHub (Windows)
echo ====================================================================
echo.

where git >nul 2>&1
if errorlevel 1 (
    echo [LOI] Khong tim thay git! Cai dat tai https://git-scm.com/download/win
    pause
    exit /b 1
)

echo [1/3] Dang tai code moi nhat tu origin/main ...
git pull origin main
if errorlevel 1 (
    echo.
    echo [CANH BAO] git pull gap xung dot do may co thay doi cuc bo.
    echo Ban co the chay thu cong 2 lenh sau trong PowerShell/CMD:
    echo     git stash
    echo     git pull origin main
    pause
    exit /b 1
)

echo.
echo [2/3] Dang cap nhat thu vien Python ...
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)
pip install -r requirements.txt --upgrade-strategy only-if-needed

echo.
echo [3/3] Kiem tra cau hinh .env ...
if exist ".env" (
    findstr /C:"qwen-2.5-7b-instruct" .env >nul 2>&1
    if not errorlevel 1 (
        echo [LUU Y QUAN TRONG] File .env cua ban van dang tro toi model cu qwen-2.5-7b-instruct!
        echo OpenRouter da ngung ho tro ban 7B. Hay mo .env va doi thanh:
        echo     QWEN_MODEL=qwen/qwen-2.5-72b-instruct
        echo     OPENROUTER_PROVIDER_SORT=latency
    ) else (
        echo File .env da san sang.
    )
) else (
    copy ".env.example" ".env" >nul
    echo Da tao .env tu .env.example. Hay dien QWEN_API_KEY vao file .env.
)

echo.
echo ====================================================================
echo   CAP NHAT THANH CONG! Chay run_windows.bat de mo Web App.
echo ====================================================================
pause
