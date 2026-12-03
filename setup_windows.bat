@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ====================================================================
echo   TalentFlow AI - Cai dat moi truong tren Windows (Setup Script)
echo ====================================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [LOI] Khong tim thay Python trong PATH!
    echo Vui long cai Python 3.10 - 3.12 tu https://www.python.org/downloads/
    echo Luu y: Tich chon "Add python.exe to PATH" khi cai dat.
    pause
    exit /b 1
)

python --version
echo.

if not exist ".venv" (
    echo [1/4] Dang tao moi truong ao .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [LOI] Khong the tao .venv. Kiem tra lai ban cai Python.
        pause
        exit /b 1
    )
) else (
    echo [1/4] Da co san thu muc .venv, bo qua buoc tao moi.
)

call .venv\Scripts\activate.bat

echo [2/4] Dang cap nhat pip ...
python -m pip install --upgrade pip

echo [3/4] Dang cai dat PyTorch CPU va cac thu vien trong requirements.txt ...
echo       (Lan dau cai dat mat khoang 2-5 phut tuy toc do mang)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
if errorlevel 1 (
    echo [CANH BAO] Mot so goi cai dat that bai, dang thu cai lai khong ep index CPU...
    pip install -r requirements.txt
)

echo [4/4] Kiem tra file cau hinh .env ...
if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo       Da tao file .env tu .env.example!
    echo       ==^> HAY MO FILE .env VA DIEN QWEN_API_KEY (OpenRouter) TRUOC KHI CHAY APP!
) else (
    echo       File .env da ton tai. Hay dam bao QWEN_MODEL=qwen/qwen-2.5-72b-instruct
)

echo.
echo ====================================================================
echo   CAI DAT HOAN TAT!
echo   - Buoc tiep theo: Mo file .env dien API Key, sau do chay run_windows.bat
echo ====================================================================
pause
