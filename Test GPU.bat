@echo off
chcp 65001 >nul
echo ========================================
echo TensorFlow GPU 测试脚本
echo ========================================

setlocal

:: 设置Conda环境的路径
set ENV_PATH=\emptyProject\env
set PYTHON_PATH=%ENV_PATH%\python.exe

:: 将Library\bin添加到PATH（临时生效）
set PATH=%ENV_PATH%\Library\bin;%PATH%

echo 使用Python: %PYTHON_PATH%
echo 已添加CUDA路径: %ENV_PATH%\Library\bin
echo --------------------------------

:: 运行测试
%PYTHON_PATH% -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

echo --------------------------------
pause
endlocal