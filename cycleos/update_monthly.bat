@echo off
cd /d "%~dp0"
echo [CycleOS] Monthly update: KRX inbox, data refresh, snapshot, one-page summary.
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
python -m pip install -r requirements.txt -q
if errorlevel 1 ( echo Package install failed. See messages above. & pause & exit /b 1 )
python -m cycleos.monthly %*
echo.
echo Results are in the reports folder (summary.md). Open the app with run_windows.bat.
pause
