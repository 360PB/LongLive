#!/bin/bash
# =====================================================================
#  LongLive 2.0 Web UI Launcher for Linux / AutoDL
#  启动前自动检测模型是否存在，缺失时调用 download_models_run.sh 下载
# =====================================================================

set -e

cd "$(dirname "$0")"

# 模型根目录：可通过 LONGLIVE_MODEL_DIR 覆盖，AutoDL 默认 /root/autodl-tmp
MODEL_ROOT="${LONGLIVE_MODEL_DIR:-/root/autodl-tmp}"
WAN_MODEL_DIR="$MODEL_ROOT/wan_models/Wan2.2-TI2V-5B"
LONG_LIVE_DIR="$MODEL_ROOT/longlive_weights/LongLive-2.0-5B"

_dir_has_files() {
    local dir="$1"
    [ -d "$dir" ] && [ -n "$(find "$dir" -type f -print -quit 2>/dev/null)" ]
}

if ! _dir_has_files "$WAN_MODEL_DIR" || ! _dir_has_files "$LONG_LIVE_DIR"; then
    echo "[INFO] Required models not found under $MODEL_ROOT, starting download..."
    bash download_models_run.sh
fi

# 1. 优先使用本机已就绪的 conda base 环境
if [ -f "/root/miniconda3/etc/profile.d/conda.sh" ]; then
    source /root/miniconda3/etc/profile.d/conda.sh
    echo "[INFO] Running using conda base environment..."
    python longlive2_gradio_app.py
    exit 0
fi

# 2. 退避到本地 Linux venv
if [ -f "../venv/bin/python" ]; then
    echo "[INFO] Running using local venv..."
    ../venv/bin/python longlive2_gradio_app.py
    exit 0
fi

# 3. 退避系统默认 Python3
echo "[INFO] Running using system python3..."
python3 longlive2_gradio_app.py
