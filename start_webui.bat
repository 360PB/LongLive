@echo off
chcp 65001 >nul
title LongLive 2.0 Gradio WebUI (Local)
echo ==========================================
echo  LongLive 2.0 Web UI Launcher
echo ==========================================
echo.

:: 切换到 bat 所在目录
cd /d "%~dp0"

setlocal enabledelayedexpansion

:: 模型根目录：可通过环境变量 LONGLIVE_MODEL_DIR 覆盖，本地默认脚本同级 models
set "MODEL_ROOT=%LONGLIVE_MODEL_DIR%"
if not defined MODEL_ROOT set "MODEL_ROOT=%~dp0models"

set "WAN_MODEL_DIR=%MODEL_ROOT%\wan_models\Wan2.2-TI2V-5B"
set "LONG_LIVE_DIR=%MODEL_ROOT%\longlive_weights\LongLive-2.0-5B"

set "NEED_DL=0"
:: /s 表示递归查找任意文件；目录不存在或为空时触发下载
dir /b /s /a-d "%WAN_MODEL_DIR%\*" >nul 2>&1 || set "NEED_DL=1"
dir /b /s /a-d "%LONG_LIVE_DIR%\*" >nul 2>&1 || set "NEED_DL=1"

if "%NEED_DL%"=="1" (
    echo [INFO] Models not found under %MODEL_ROOT%, starting download...
    set NO_PAUSE=1
    call "%~dp0download_models_run.bat"
    if errorlevel 1 (
        echo [ERROR] Download failed. Please run download_models_run.bat manually.
        pause
        exit /b 1
    )
)

endlocal

:: 检查父目录中的 venv 环境是否存在
if not exist "%~dp0..\venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment ^(venv^) not found at parent directory.
    echo Please install dependencies first.
    pause
    exit /b 1
)

set PYTHON="%~dp0..\venv\Scripts\python.exe"
set SCRIPT="%~dp0longlive2_gradio_app.py"

echo [INFO] Starting Gradio server...
echo URL: http://127.0.0.1:7860
echo.
%PYTHON% %SCRIPT%

pause
