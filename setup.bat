@echo off
setlocal
cd /d "%~dp0"
echo ==========================================
echo  GeoGreen Revolution - Setup (Windows)
echo ==========================================

:: Find a Python 3 interpreter: prefer the "py" launcher, fall back to "python"
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo [ERROR] Python 3.10+ not found.
    echo Install it from https://www.python.org/downloads/ and tick "Add Python to PATH".
    pause
    exit /b 1
)
echo [INFO] Using: %PY%
%PY% --version

if not exist venv (
    echo [INFO] Creating virtual environment in .\venv ...
    %PY% -m venv venv || goto :fail
)

call venv\Scripts\activate.bat || goto :fail

echo [INFO] Installing requirements...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt || goto :fail

:: data\ is not committed to git - create sample data on a fresh clone
if not exist data\satellite\*.tif (
    echo [INFO] No satellite data found - generating sample data...
    python generate_dummy_data.py || goto :fail
)

echo.
echo ==========================================
echo  Setup complete!
echo.
echo  Run the pipeline:   python src\main.py
echo  Run the dashboard:  streamlit run app.py
echo ==========================================
cmd /k "venv\Scripts\activate.bat"
exit /b 0

:fail
echo [ERROR] Setup failed - see the messages above.
pause
exit /b 1
