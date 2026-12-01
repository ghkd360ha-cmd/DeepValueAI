@echo off
cd /d "%~dp0"
echo [CycleOS] First run installs packages (3-5 min).
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python not found. Install from https://www.python.org/downloads/ and tick "Add python.exe to PATH".
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
if errorlevel 1 ( echo Failed to create virtual environment. & pause & exit /b 1 )
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip -q
python -m pip install -r requirements.txt -q
if errorlevel 1 ( echo Package install failed. See messages above. & pause & exit /b 1 )
if defined ECOS_API_KEY (
  echo ECOS_API_KEY found: refreshing real data...
  python -m cycleos.sources.build
)
echo Opening http://localhost:8501 . Stop with Ctrl+C in this window.
python -m streamlit run app.py
pause
