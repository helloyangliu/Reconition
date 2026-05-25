@echo off
chcp 65001 >nul

set ENV_PATH=.\env
set BIN_PATH=%ENV_PATH%\Library\bin

set PATH=%BIN_PATH%;%PATH%

:: 运行主程序
.\env\python.exe main.py

echo --------------------------------
pause