@echo off
chcp 65001 > nul
cd /d "%~dp0"
echo [CycleOS] 처음 실행 시 설치에 3~5분 걸립니다.
where py >nul 2>nul && (set PY=py -3) || (set PY=python)
%PY% --version >nul 2>nul || (echo Python이 없습니다. https://www.python.org/downloads/ 에서 설치하고 "Add python.exe to PATH"를 체크하세요. & pause & exit /b 1)
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip -q
python -m pip install -r requirements.txt -q || (echo 패키지 설치 실패 & pause & exit /b 1)
if not "%ECOS_API_KEY%"=="" (echo ECOS 키 감지: 실데이터 갱신 중... & python -m cycleos.sources.build)
echo 브라우저에서 http://localhost:8501 이 열립니다. 종료: 이 창에서 Ctrl+C
python -m streamlit run app.py
pause
