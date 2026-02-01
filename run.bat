@echo off
echo ============================================================
echo    🎯 OPPORTUNITY SNIPER ULTRA v5.0 MEGA
echo    Yahoo Finance + CoinGecko + ML Ensemble + Telegram
echo    1200+ actifs | 15 pays | 12 secteurs
echo ============================================================
echo.

REM Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python non trouve! Installer Python 3.10+
    pause
    exit /b 1
)

REM Check/Install dependencies
echo Verification des dependances...
pip show PyQt6 >nul 2>&1
if errorlevel 1 (
    echo Installation des dependances...
    pip install -r requirements.txt
)

echo.
echo Lancement de l'application...
echo.

python main.py

pause
