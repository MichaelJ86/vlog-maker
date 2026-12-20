@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=
where python >nul 2>nul && set PY=python
if "%PY%"=="" (where py >nul 2>nul && set PY=py)
echo 파이썬 없이도 실행되는 exe 프로그램을 만들어요 (5~10분)...
%PY% build_exe.py
echo.
echo dist\VLogMaker 폴더 안의 VLogMaker.exe 를 더블클릭하면 돼요.
echo 이 폴더를 통째로 다른 컴퓨터에 복사해도 써요.
pause
