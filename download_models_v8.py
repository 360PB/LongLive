#!/usr/bin/env python3
"""
LongLive 2.0 Model Download Script v8
Corrected repos: Wan-AI/Wan2.2-TI2V-5B + Efficient-Large-Model/LongLive-2.0-5B
HTTP Range resume support + proxy
"""
import os
import json
import urllib.request
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

# 强制阻止本地回环流量走 Clash 代理，确保局域网/本机逻辑正常
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"

BASE_DIR = None
WAN_MODEL_DIR = None
LONG_LIVE_DIR = None
HF_MIRROR = None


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


def download_repo(repo_id: str, dest_dir: Path, repo_name: str):
    """Download all files from a HuggingFace repo"""
    print(f"\n{'=' * 60}")
    print(f"Listing files for {repo_name}...")
    print(f"{'=' * 60}")

    try:
        files = list_repo_files(repo_id)
    except Exception as e:
        print(f"[FAIL] Cannot list files: {e}")
        return

    print(f"Found {len(files)} files")
    for i, fname in enumerate(files):
        dest = dest_dir / fname
        url = f"{HF_MIRROR}/{repo_id}/resolve/main/{fname}"
        print(f"  [{i+1}/{len(files)}] {fname} ...")
        expected_size = get_remote_size(url)
        ok, msg = download_with_resume(url, dest, expected_size)
        print(f"  [{i+1}/{len(files)}] {msg}")

    print(f"[OK] {repo_name} done!")


def main():
    global BASE_DIR, WAN_MODEL_DIR, LONG_LIVE_DIR, HF_MIRROR

    BASE_DIR = Path(r"D:\LongLive 2.0 skill\models")
    WAN_MODEL_DIR = BASE_DIR / "wan_models" / "Wan2.2-TI2V-5B"
    LONG_LIVE_DIR = BASE_DIR / "longlive_weights" / "LongLive-2.0-5B"

    WAN_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LONG_LIVE_DIR.mkdir(parents=True, exist_ok=True)

    proxy_handler = urllib.request.ProxyHandler({
        'http': 'http://127.0.0.1:7890',
        'https': 'http://127.0.0.1:7890',
    })
    opener = urllib.request.build_opener(proxy_handler)
    urllib.request.install_opener(opener)

    HF_MIRROR = "https://hf-mirror.com"

    # ========== Download Wan2.2-TI2V-5B ==========
    download_repo("Wan-AI/Wan2.2-TI2V-5B", WAN_MODEL_DIR, "Wan-AI/Wan2.2-TI2V-5B (~32GB)")

    # ========== Download LongLive-2.0-5B ==========
    download_repo("Efficient-Large-Model/LongLive-2.0-5B", LONG_LIVE_DIR, "Efficient-Large-Model/LongLive-2.0-5B (~9GB)")

    # ========== Summary ==========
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
