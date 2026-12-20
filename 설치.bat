@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo   VLog Maker 설치 (처음 한 번만)
echo ============================================

rem --- 예전 웹 버전 파일이 남아 있으면 지워요 (같은 폴더에 덮어 푼 경우) ---
if exist "시작.bat" del /q "시작.bat"
if exist "app.py" del /q "app.py"
if exist "vlogmaker\gui.py" del /q "vlogmaker\gui.py"

rem --- 실제로 동작하는 파이썬 찾기 (윈도우 스토어 가짜 python 은 건너뜀) ---
set "PY="
python -c "import sys" >nul 2>nul && set "PY=python"
if defined PY goto found
py -3 -c "import sys" >nul 2>nul && set "PY=py -3"
if defined PY goto found
for %%P in ("%USERPROFILE%\anaconda3\python.exe" "%USERPROFILE%\miniconda3\python.exe" "%LOCALAPPDATA%\anaconda3\python.exe" "%LOCALAPPDATA%\miniconda3\python.exe" "%ProgramData%\anaconda3\python.exe" "%ProgramData%\miniconda3\python.exe" "C:\anaconda3\python.exe" "C:\miniconda3\python.exe") do (
  if not defined PY if exist "%%~P" set "PY="%%~P""
)
if defined PY goto found
echo.
echo [!] 파이썬을 찾지 못했어요. https://www.python.org/downloads/ 에서 설치하고
echo     설치 화면에서 "Add python.exe to PATH" 를 꼭 체크한 뒤 다시 실행해 주세요.
pause
exit /b 1

:found
echo 사용할 파이썬: %PY%
%PY% -m pip install -r requirements.txt
if errorlevel 1 (
  echo [!] 설치 중 문제가 생겼어요. 위 메시지를 캡처해서 알려주세요.
  pause
  exit /b 1
)
echo.
echo 바탕화면에 아이콘을 만드는 중...
%PY% make_shortcut.py
echo.
echo 설치 끝! 바탕화면의 "VLog Maker" 아이콘을 더블클릭하세요.
echo (이 폴더의 "VLog Maker 실행.bat" 을 더블클릭해도 같은 창이 열려요)
pause
