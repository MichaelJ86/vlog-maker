@echo off
chcp 65001 >nul
cd /d "%~dp0"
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
echo 말소리 자동 자막 기능을 설치해요 (몇 분 걸려요)... 사용할 파이썬: %PY%
%PY% -m pip install faster-whisper
echo.
echo 끝! 프로그램을 다시 켜면 "말소리 자동 자막" 을 쓸 수 있어요.
echo (프로그램 안의 "자동 자막 설치" 버튼으로도 설치할 수 있어요)
pause
