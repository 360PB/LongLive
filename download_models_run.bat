@echo off
chcp 65001 >nul
title LongLive 2.0 Model Download
echo ==========================================
echo  LongLive 2.0 Model Downloader (Portable)
echo  Proxy: http://127.0.0.1:7890
echo  Mirror: hf-mirror.com
echo ==========================================
echo.

:: 切换到 bat 所在目录，确保相对路径正确
cd /d "%~dp0"

:: 优先使用父目录下的 venv 虚拟环境
if exist "%~dp0..\venv\Scripts\python.exe" (
    set PYTHON="%~dp0..\venv\Scripts\python.exe"
    echo [INFO] Using venv Python: %~dp0..\venv\Scripts\python.exe
) else if exist "%~dp0..\python\python.exe" (
    set PYTHON="%~dp0..\python\python.exe"
    echo [INFO] Using bundled Python: %~dp0..\python\python.exe
) else (
    set PYTHON=python
    echo [INFO] Using system Python
)

set PYTHONIOENCODING=utf-8
set HF_ENDPOINT=https://hf-mirror.com
set HTTP_PROXY=http://127.0.0.1:7890
set HTTPS_PROXY=http://127.0.0.1:7890
set ALL_PROXY=http://127.0.0.1:7890

set SCRIPT="%~dp0download_models.py"

echo Script dir: %~dp0
echo.
echo Starting download...
echo This window will stay open until all files are downloaded.
echo You can minimize it and check back later.
echo.

%PYTHON% %SCRIPT%

echo.
echo ==========================================
echo  Download finished!
echo  Check the models folder for results.
echo ==========================================
if not defined NO_PAUSE pause
