@echo off
REM Campus Energy Monitor - double-click to run.
REM First run: makes a private Python environment (.venv) and installs the packages (needs internet, ~5 min).
cd /d "%~dp0"

if exist .venv\Scripts\python.exe goto run

set PY=
for %%V in (3.13 3.12 3.14) do (
    if not defined PY (
        py -%%V -c "import sys" >nul 2>&1 && set PY=py -%%V
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if (3,12) <= sys.version_info[:2] <= (3,14) else 1)" >nul 2>&1 && set PY=python
)
if not defined PY (
    echo.
    echo  Python 3.12, 3.13 or 3.14 is needed. Install Python 3.13 from https://www.python.org/downloads/
    echo  and tick "Add python.exe to PATH" during install. Then run this file again.
    echo.
    pause
    exit /b 1
)
echo Using %PY%
%PY% -m venv .venv || (echo Could not create the environment & pause & exit /b 1)
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt || (echo Package install failed - check the internet connection & pause & exit /b 1)

:run
if not exist data\cem.db .venv\Scripts\python.exe scripts\build_db.py
REM open the browser a few seconds after the server starts
start "" cmd /c "timeout /t 8 >nul & start http://localhost:8501"
.venv\Scripts\python.exe -m streamlit run app.py
pause
