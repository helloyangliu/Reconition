#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
启动脚本 - 启动Flask服务器
"""

import subprocess
import sys
import os

def main():
    """启动服务器"""
    # 切换到server目录
    server_dir = os.path.join(os.path.dirname(__file__), 'server')
    os.chdir(server_dir)

    # 检查虚拟环境
    venv_path = os.path.join(os.path.dirname(__file__), '.venv')

    if os.name == 'nt':  # Windows
        python_exe = os.path.join(venv_path, 'Scripts', 'python.exe')
    else:  # Unix/Linux/Mac
        python_exe = os.path.join(venv_path, 'bin', 'python')

    if not os.path.exists(python_exe):
        print("警告: 未找到虚拟环境，使用系统Python")
        python_exe = sys.executable

    print("=" * 50)
    print("启动陈皮年份预测服务器...")
    print(f"Python路径: {python_exe}")
    print(f"服务器目录: {os.getcwd()}")
    print("=" * 50)

    # 启动服务器
    subprocess.call([python_exe, 'app.py'])

if __name__ == '__main__':
    main()
