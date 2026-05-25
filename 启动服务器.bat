@echo off
chcp 65001 > nul

set ENV_PATH=\emptyProject\env
set PYTHON_PATH=%ENV_PATH%\python.exe
set PATH=%ENV_PATH%\Library\bin;%PATH%

cd /d "%~dp0server"

%PYTHON_PATH% app.py

pause
