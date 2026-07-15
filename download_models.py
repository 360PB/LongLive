#!/usr/bin/env python3
"""
LongLive 2.0 Model Download Script v9 (Portable)
Corrected repos: Wan-AI/Wan2.2-TI2V-5B + Efficient-Large-Model/LongLive-2.0-5B
HTTP Range resume support + proxy + portable path
"""
import os
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# 强制阻止本地回环流量走代理
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"

SCRIPT_DIR = Path(__file__).resolve().parent

# 大文件使用 aria2 多线程下载的阈值（字节）
ARIA2_THRESHOLD_BYTES = 10 * 1024 * 1024  # 10 MB
ARIA2_CONNECTIONS = 16

WAN_MODEL_DIR = None
LONG_LIVE_DIR = None
HF_MIRROR = None
_use_aria2 = False


def aria2_available() -> bool:
    """检查系统是否已安装 aria2"""
    return shutil.which("aria2c") is not None


def check_disk_space(path: Path, required_gb: float = 45.0) -> bool:
    """检查目标路径所在磁盘是否有足够剩余空间（默认预留 45 GB）"""
    try:
        st = os.statvfs(path)
        free_gb = st.f_bavail * st.f_frsize / (1024 ** 3)
        if free_gb < required_gb:
            print(f"[WARN] 磁盘空间不足：{path} 所在分区仅剩 {free_gb:.1f} GB，")
            print(f"[WARN] 建议至少预留 {required_gb:.1f} GB（模型约 41 GB + 运行余量）。")
            print(f"[WARN] AutoDL 默认数据盘为 50 GB，请确认未存放其他大文件。")
            return False
        print(f"[INFO] {path} 所在分区剩余空间 {free_gb:.1f} GB，足够下载模型。")
        return True
    except Exception as e:
        print(f"[WARN] 无法检查磁盘空间: {e}")
        return True


def download_with_aria2(url: str, dest: Path, expected_size: int = 0) -> tuple:
    """使用 aria2 多线程下载文件（支持断点续传）"""
    import signal
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and expected_size > 0 and dest.stat().st_size == expected_size:
        return True, f"SKIP (complete, {expected_size/1024/1024:.1f}MB)"

    cmd = [
        "aria2c",
        "-x", str(ARIA2_CONNECTIONS),
        "-s", str(ARIA2_CONNECTIONS),
        "-j", "4",
        "--continue=true",
        "--max-connection-per-server", str(ARIA2_CONNECTIONS),
        "--min-split-size", "1M",
        "--timeout=60",
        "--max-tries=5",
        "--retry-wait=5",
        "--console-log-level=warn",
        "--header", "User-Agent: Mozilla/5.0",
        "--dir", str(dest.parent),
        "-o", dest.name,
        url,
    ]

    process = None
    try:
        # aria2 在 hf-mirror 上偶发下载完成后不退出，设一个外部超时兜底
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            stdout, stderr = process.communicate(timeout=180)
        except subprocess.TimeoutExpired:
            process.send_signal(signal.SIGTERM)
            try:
                stdout, stderr = process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                stdout, stderr = process.communicate()

        # 如果文件已经完整，即使 aria2 被超时终止也视为成功
        if dest.exists() and expected_size > 0 and dest.stat().st_size == expected_size:
            return True, f"DONE ({dest.stat().st_size/1024/1024:.1f}MB)"

        if process.returncode != 0:
            err = (stderr or stdout or "unknown error").strip()[-120:]
            return False, f"FAIL: aria2 {err}"

        if dest.exists() and expected_size > 0 and dest.stat().st_size != expected_size:
            return False, f"INCOMPLETE: {dest.stat().st_size}/{expected_size}"

        size = dest.stat().st_size if dest.exists() else 0
        return True, f"DONE ({size/1024/1024:.1f}MB)"
    except Exception as e:
        if dest.exists() and expected_size > 0 and dest.stat().st_size == expected_size:
            return True, f"DONE ({dest.stat().st_size/1024/1024:.1f}MB)"
        return False, f"FAIL: {str(e)[:80]}"
    finally:
        if process is not None and process.poll() is None:
            try:
                process.send_signal(signal.SIGTERM)
                process.wait(timeout=5)
            except Exception:
                process.kill()
        # 清理 aria2 控制文件，避免占用数据盘空间
        aria2_ctl = Path(str(dest) + ".aria2")
        if aria2_ctl.exists():
            try:
                aria2_ctl.unlink()
            except OSError:
                pass  # 控制文件可能已被 aria2 自行删除


def get_remote_size(url: str) -> int:
    req = urllib.request.Request(url, method='HEAD')
    req.add_header('User-Agent', 'Mozilla/5.0')
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return int(r.headers.get('content-length', 0))
    except Exception:
        return 0


def list_repo_files(repo_id: str) -> list:
    """List all files in a HuggingFace repo"""
    url = f"{HF_MIRROR}/api/models/{repo_id}/tree/main?recursive=true"
    req = urllib.request.Request(url)
    req.add_header('Accept', 'application/json')
    req.add_header('User-Agent', 'Mozilla/5.0')
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.loads(r.read())
    return [item['path'] for item in data if item['type'] == 'file']


def download_with_resume(url: str, dest: Path, expected_size: int = 0):
    """Download file with HTTP Range resume support"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    start_byte = dest.stat().st_size if dest.exists() else 0

    if start_byte > 0 and expected_size > 0:
        if start_byte == expected_size:
            return True, f"SKIP (complete, {start_byte/1024/1024:.1f}MB)"
        print(f"    Resuming from {start_byte/1024/1024:.1f}MB / {expected_size/1024/1024:.1f}MB")
    elif start_byte > 0 and expected_size == 0:
        return True, f"SKIP (exists, {start_byte/1024/1024:.1f}MB)"

    req = urllib.request.Request(url)
    req.add_header('User-Agent', 'Mozilla/5.0')
    if start_byte > 0:
        req.add_header('Range', f'bytes={start_byte}-')

    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            if start_byte > 0 and response.status != 206:
                print(f"    Server doesn't support resume, restarting...")
                dest.unlink() if dest.exists() else None
                start_byte = 0
                req = urllib.request.Request(url)
                req.add_header('User-Agent', 'Mozilla/5.0')
                response = urllib.request.urlopen(req, timeout=300)

            total = start_byte + int(response.headers.get('content-length', 0))
            if expected_size > 0:
                total = expected_size

            mode = 'ab' if start_byte > 0 else 'wb'
            downloaded = start_byte
            chunk_size = 1024 * 1024

            with open(dest, mode) as f:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = downloaded / total * 100
                        print(f"\r    {downloaded/1024/1024:.1f}MB / {total/1024/1024:.1f}MB ({pct:.1f}%)", end='', flush=True)
            print()

            if expected_size > 0 and downloaded != expected_size:
                return False, f"INCOMPLETE: {downloaded}/{expected_size}"
            return True, f"DONE ({downloaded/1024/1024:.1f}MB)"
    except Exception as e:
        return False, f"FAIL: {str(e)[:80]}"


def download_repo(repo_id: str, dest_dir: Path, repo_name: str) -> bool:
    """Download all files from a HuggingFace repo"""
    print(f"\n{'=' * 60}")
    print(f"Listing files for {repo_name}...")
    print(f"{'=' * 60}")

    try:
        files = list_repo_files(repo_id)
    except Exception as e:
        print(f"[FAIL] Cannot list files: {e}")
        return False

    print(f"Found {len(files)} files")
    all_ok = True
    for i, fname in enumerate(files):
        dest = dest_dir / fname
        url = f"{HF_MIRROR}/{repo_id}/resolve/main/{fname}"
        print(f"  [{i+1}/{len(files)}] {fname} ...")
        expected_size = get_remote_size(url)

        # 大文件优先使用 aria2 多线程下载
        if _use_aria2 and expected_size >= ARIA2_THRESHOLD_BYTES:
            ok, msg = download_with_aria2(url, dest, expected_size)
        else:
            ok, msg = download_with_resume(url, dest, expected_size)
        print(f"  [{i+1}/{len(files)}] {msg}")
        if not ok:
            all_ok = False

    print(f"[OK] {repo_name} done!")
    return all_ok


def main():
    global WAN_MODEL_DIR, LONG_LIVE_DIR, HF_MIRROR, _use_aria2

    # AutoDL / 自定义模型根目录：默认 /root/autodl-tmp，避免根盘 30G 不足
    base_dir_env = os.environ.get("LONGLIVE_MODEL_DIR")
    if base_dir_env:
        BASE_DIR = Path(base_dir_env)
        print(f"[INFO] Using LONGLIVE_MODEL_DIR: {BASE_DIR}")
    elif Path("/root/autodl-tmp").exists():
        BASE_DIR = Path("/root/autodl-tmp")
        print(f"[INFO] AutoDL detected, using {BASE_DIR} for model weights.")
    else:
        BASE_DIR = SCRIPT_DIR / "models"
        print(f"[INFO] Using local path {BASE_DIR} for model weights.")

    WAN_MODEL_DIR = BASE_DIR / "wan_models" / "Wan2.2-TI2V-5B"
    LONG_LIVE_DIR = BASE_DIR / "longlive_weights" / "LongLive-2.0-5B"

    WAN_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LONG_LIVE_DIR.mkdir(parents=True, exist_ok=True)

    # 代理：优先读取环境变量，不再硬编码 Windows Clash 端口
    _http_proxy = os.environ.get("HTTP_PROXY") or os.environ.get("http_proxy")
    _https_proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy")
    if _http_proxy or _https_proxy:
        proxy_handler = urllib.request.ProxyHandler({
            'http': _http_proxy or _https_proxy,
            'https': _https_proxy or _http_proxy,
        })
        opener = urllib.request.build_opener(proxy_handler)
        urllib.request.install_opener(opener)
        print(f"[INFO] Using proxy: http={_http_proxy}, https={_https_proxy}")

    # HuggingFace 镜像：默认 hf-mirror.com，可通过 HF_ENDPOINT 覆盖
    HF_MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
    print(f"[INFO] HF endpoint: {HF_MIRROR}")

    # 全局开关：aria2 是否可用
    _use_aria2 = aria2_available()
    print(f"[INFO] aria2 multi-thread downloader: {'available' if _use_aria2 else 'not available'}")

    # AutoDL 适配：检查数据盘剩余空间（默认 50 GB，模型约 41 GB）
    check_disk_space(BASE_DIR, required_gb=45.0)

    # ========== Download Wan2.2-TI2V-5B ==========
    ok_wan = download_repo("Wan-AI/Wan2.2-TI2V-5B", WAN_MODEL_DIR, "Wan-AI/Wan2.2-TI2V-5B (~32GB)")

    # ========== Download LongLive-2.0-5B ==========
    ok_longlive = download_repo("Efficient-Large-Model/LongLive-2.0-5B", LONG_LIVE_DIR, "Efficient-Large-Model/LongLive-2.0-5B (~9GB)")

    # ========== Summary ==========
    if not (ok_wan and ok_longlive):
        print(f"\n{'=' * 60}")
        print("[ERROR] One or more model downloads failed.")
        print(f"{'=' * 60}")
        sys.exit(1)

    print(f"\n{'=' * 60}")
    print("Download session complete!")
    print(f"{'=' * 60}")

    total_size = 0
    for d in [WAN_MODEL_DIR, LONG_LIVE_DIR]:
        if d.exists():
            size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            total_size += size
            print(f"  {d.name}: {size / 1024**3:.2f} GB")

    print(f"\nTotal: {total_size / 1024**3:.2f} GB")
    print("\nTip: Run again to continue/resume any incomplete downloads.")


if __name__ == "__main__":
    main()
