#!/bin/bash
# =====================================================================
#  LongLive 2.0 Model Downloader for Linux / AutoDL
# =====================================================================

set -e

cd "$(dirname "$0")"

export PYTHONIOENCODING=utf-8

# 默认使用 hf-mirror 镜像；如需官方源可覆盖：export HF_ENDPOINT=https://huggingface.co
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

# 代理：从环境变量读取，不强制设置
if [ -n "$HTTP_PROXY" ] || [ -n "$HTTPS_PROXY" ]; then
    echo "[INFO] Proxy detected: HTTP_PROXY=$HTTP_PROXY HTTPS_PROXY=$HTTPS_PROXY"
fi

echo "=========================================="
echo " LongLive 2.0 Model Downloader (Linux)"
echo " HF endpoint: $HF_ENDPOINT"
echo "=========================================="
echo ""

# 1. 优先使用 conda base（本机已就绪）
PYTHON=""
if [ -f "/root/miniconda3/etc/profile.d/conda.sh" ]; then
    source /root/miniconda3/etc/profile.d/conda.sh
    PYTHON="/root/miniconda3/bin/python"
fi

# 2. 退避到 venv/python3
if [ -z "$PYTHON" ]; then
    if [ -f "../venv/bin/python" ]; then
        PYTHON="../venv/bin/python"
        echo "[INFO] Using local venv Python: $PYTHON"
    else
        PYTHON="python3"
        echo "[INFO] Using system python3"
    fi
fi

echo "[INFO] Python: $PYTHON"
echo "[INFO] Starting download..."
echo ""

$PYTHON download_models.py

echo ""
echo "=========================================="
echo " Download finished!"
echo " Check the models folder for results."
echo "=========================================="
