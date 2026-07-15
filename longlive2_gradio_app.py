"""
LongLive 2.0 NVFP4 交互推理界面 (Gradio)
部署环境: AutoDL RTX 5090 / 本地 Blackwell GPU
作者: AutoDL Skill
"""

import os
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
import sys
import json
import time
import shutil
import tempfile
# import torch
import gradio as gr
import subprocess
import imageio.v3 as iio
import numpy as np
from PIL import Image
from pathlib import Path
from datetime import datetime

from omegaconf import OmegaConf

# ==================== 配置区 ====================
SCRIPT_DIR = Path(__file__).resolve().parent

# 自动适配 AutoDL 路径 and 本地路径
if os.path.exists("/root/autodl-tmp"):
    CONFIG = {
        "base_model_path": "/root/autodl-tmp/wan_models/Wan2.2-TI2V-5B",
        "nvfp4_weights_path": "/root/autodl-tmp/longlive_weights/LongLive-2.0-5B/nvfp4_quantized",
        "lora_path": "/root/autodl-tmp/longlive_weights/LongLive-2.0-5B/lora_weights/2step",
        "output_dir": "/root/autodl-tmp/gradio_outputs",
        "default_resolution": [720, 1280],
        "default_fps": 16,
        "max_frames": 1024,  # 约64秒
    }
    LONGLIVE_CWD = "/root/LongLive"
else:
    # 如果当前脚本已经放在 LongLive 子目录中，则根目录是父级目录
    ROOT_DIR = SCRIPT_DIR.parent if SCRIPT_DIR.name.lower() == "longlive" else SCRIPT_DIR
    
    # 动态检测 models 目录（支持在项目目录下或根目录下）
    if (SCRIPT_DIR / "models").exists():
        MODELS_BASE = SCRIPT_DIR / "models"
    else:
        MODELS_BASE = ROOT_DIR / "models"

    CONFIG = {
        "base_model_path": str(MODELS_BASE / "wan_models" / "Wan2.2-TI2V-5B"),
        "nvfp4_weights_path": str(MODELS_BASE / "longlive_weights" / "LongLive-2.0-5B" / "nvfp4_quantized"),
        "lora_path": str(MODELS_BASE / "longlive_weights" / "LongLive-2.0-5B" / "lora_weights" / "2step"),
        "output_dir": str(ROOT_DIR / "gradio_outputs"),
        "default_resolution": [720, 1280],
        "default_fps": 16,
        "max_frames": 1024,  # 约64秒
    }
    # 如果当前脚本在 LongLive 子目录内，cwd 就是脚本所在目录，否则为 SCRIPT_DIR / "LongLive"
    LONGLIVE_CWD = str(SCRIPT_DIR) if SCRIPT_DIR.name.lower() == "longlive" else (str(SCRIPT_DIR / "LongLive") if (SCRIPT_DIR / "LongLive").exists() else str(SCRIPT_DIR))

os.makedirs(CONFIG["output_dir"], exist_ok=True)

# ==================== 推理配置适配 ====================
# Gradio 侧使用高层参数（prompt/width/height/duration/...），而 inference.py
# 只接受 --config_path。下面把高层参数转成临时 YAML + 临时数据目录。

WAN_DEFAULTS = {
    "Wan2.2-TI2V-5B": {
        "spatial_compression_ratio": 16,
        "temporal_compression_ratio": 4,
        "fps": 24,
        "latent_channels": 48,
    }
}

BASE_CONFIG_PATH = SCRIPT_DIR / "configs" / "inference.yaml"


def _load_base_config():
    """加载项目自带的 inference.yaml 作为模板，并用 CONFIG 中的路径填充。"""
    if not BASE_CONFIG_PATH.exists():
        raise FileNotFoundError(f"基础推理配置不存在: {BASE_CONFIG_PATH}")
    cfg = OmegaConf.load(BASE_CONFIG_PATH)
    # 覆盖路径类字段为当前环境
    cfg.checkpoints.generator_ckpt = CONFIG["nvfp4_weights_path"]
    cfg.checkpoints.lora_ckpt = CONFIG["lora_path"]
    cfg.data.data_path = Path(CONFIG["output_dir"]) / "_gradio_prompts"
    # 默认开启 model_quant 以使用 NVFP4；后续可被 --quantization bf16 覆盖
    cfg.model_quant = True
    cfg.model_quant_use_transformer_engine = False
    # 默认启用 LoRA adapter
    if "adapter" not in cfg:
        cfg.adapter = OmegaConf.create()
    cfg.adapter.type = "lora"
    cfg.adapter.rank = 128
    cfg.adapter.alpha = 128
    cfg.adapter.dropout = 0.0
    cfg.adapter.verbose = True
    # 单卡环境默认 VAE 放在 cuda:0，避免 configs/inference.yaml 写死 cuda:2 报错
    cfg.inference.vae_device = "cuda:0"
    return cfg


def _latent_shape(width: int, height: int, num_frames: int, model_name: str = "Wan2.2-TI2V-5B"):
    """根据像素分辨率与帧数计算 latent shape [B, F, C, H, W]。"""
    defaults = WAN_DEFAULTS.get(model_name, WAN_DEFAULTS["Wan2.2-TI2V-5B"])
    spatial_ratio = defaults["spatial_compression_ratio"]
    temporal_ratio = defaults["temporal_compression_ratio"]
    if width % spatial_ratio != 0 or height % spatial_ratio != 0:
        raise ValueError(f"width/height 必须能被 {spatial_ratio} 整除，当前 {width}x{height}")
    num_output_frames = num_frames // temporal_ratio
    if num_output_frames * temporal_ratio != num_frames:
        raise ValueError(f"num_frames 必须能被 {temporal_ratio} 整除，当前 {num_frames}")
    return [1, num_output_frames, defaults["latent_channels"], height // spatial_ratio, width // spatial_ratio]


def _prepare_t2v_data_dir(prompt: str, temp_dir: Path):
    """T2V：在临时目录创建 prompts.txt。"""
    data_dir = temp_dir / "t2v"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "prompts.txt").write_text(prompt.strip() + "\n", encoding="utf-8")
    return str(data_dir / "prompts.txt")


def _prepare_i2v_data_dir(image_path: str, prompt: str, temp_dir: Path, video_size: tuple):
    """I2V：把单张图片包装成 2 秒视频并放入 video/caption 目录结构。"""
    data_dir = temp_dir / "i2v"
    video_dir = data_dir / "video" / "0"
    caption_dir = data_dir / "caption" / "0"
    video_dir.mkdir(parents=True, exist_ok=True)
    caption_dir.mkdir(parents=True, exist_ok=True)

    img = iio.imread(image_path)
    if img.shape[0] != video_size[0] or img.shape[1] != video_size[1]:
        # 简单 resize 到目标尺寸；inference 里的 VAE 还会再处理
        img = np.array(Image.fromarray(img).resize((video_size[1], video_size[0]), Image.LANCZOS))
    # 写一段 8 帧 @ 16fps 的短视频（约 0.5s），让 MultiVideoConcatDataset 能读出首帧
    frames = [img] * 8
    video_path = video_dir / "0.mp4"
    iio.imwrite(str(video_path), np.stack(frames, axis=0), fps=16, codec="libx264")

    (caption_dir / "0.json").write_text(
        json.dumps({"caption": prompt.strip()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return str(data_dir)


def _prepare_multishot_data_dir(shot_prompts: list, temp_dir: Path):
    """Multi-shot：把 JSON 镜头脚本转成 caption/0/{0,1,...}.json + shot_durations.txt。"""
    data_dir = temp_dir / "multishot"
    caption_dir = data_dir / "caption" / "0"
    caption_dir.mkdir(parents=True, exist_ok=True)

    durations = []
    for i, shot in enumerate(shot_prompts):
        prompt_text = shot.get("prompt", "")
        duration = int(shot.get("duration", 128))
        durations.append(duration)
        (caption_dir / f"{i}.json").write_text(
            json.dumps({"caption": prompt_text.strip()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    (caption_dir / "shot_durations.txt").write_text(" ".join(str(d) for d in durations), encoding="utf-8")
    return str(data_dir)


def _build_config(
    prompt: str,
    output_path: str,
    width: int,
    height: int,
    num_frames: int,
    steps: int,
    seed: int,
    mode: str = "t2v",
    image_path: str | None = None,
    shot_prompts: list | None = None,
    use_nvfp4: bool = True,
    use_lora: bool = True,
):
    """生成一份临时推理配置。"""
    cfg = _load_base_config()
    temp_dir = Path(tempfile.mkdtemp(prefix="longlive_gradio_", dir=CONFIG["output_dir"]))

    model_name = cfg.model_kwargs.model_name
    cfg.image_or_video_shape = _latent_shape(width, height, num_frames, model_name)
    cfg.num_output_frames = cfg.image_or_video_shape[1]
    cfg.inference.sampling_steps = steps
    cfg.logging.seed = int(seed)
    cfg.output_folder = str(Path(output_path).parent)
    cfg.save_with_index = True  # 避免文件名包含特殊字符

    if not use_nvfp4:
        cfg.model_quant = False
    if not use_lora:
        if "adapter" in cfg:
            del cfg.adapter
        cfg.merge_lora = False

    if mode == "i2v":
        cfg.i2v = True
        cfg.data.data_path = _prepare_i2v_data_dir(image_path, prompt, temp_dir, (height, width))
    elif mode == "multi_shot":
        cfg.data.data_path = _prepare_multishot_data_dir(shot_prompts or [], temp_dir)
        cfg.chunks_per_shot = 0
    else:  # t2v
        cfg.i2v = False
        cfg.data.data_path = _prepare_t2v_data_dir(prompt, temp_dir)

    config_path = temp_dir / "inference_gradio.yaml"
    OmegaConf.save(cfg, config_path)
    return str(config_path), temp_dir


# ==================== 工具函数 ====================
def get_gpu_info():
    """获取 GPU 状态"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        lines = result.stdout.strip().split("\n")
        info = []
        for i, line in enumerate(lines):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                info.append({
                    "index": i,
                    "name": parts[0],
                    "total_mb": float(parts[1]),
                    "used_mb": float(parts[2]),
                    "free_mb": float(parts[3]),
                    "temp": float(parts[4]),
                    "util": float(parts[5]),
                })
        return info
    except Exception as e:
        return [{"error": str(e)}]

def format_gpu_info(info_list):
    """格式化 GPU 信息为文本"""
    if not info_list or "error" in info_list[0]:
        return f"GPU 信息获取失败: {info_list[0].get('error', '未知错误')}"
    lines = []
    for g in info_list:
        total_gb = g["total_mb"] / 1024
        used_gb = g["used_mb"] / 1024
        free_gb = g["free_mb"] / 1024
        lines.append(
            f"🎮 GPU {g['index']}: {g['name']}\n"
            f"   显存: {used_gb:.1f} / {total_gb:.1f} GB ({used_gb/total_gb*100:.1f}%)\n"
            f"   温度: {g['temp']}°C | 利用率: {g['util']}%"
        )
    return "\n\n".join(lines)

def generate_video_t2v(prompt, width, height, duration_sec, steps, seed, use_nvfp4, use_lora):
    """文本生成视频"""
    num_frames = int(duration_sec * CONFIG["default_fps"])
    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    output_path = os.path.join(CONFIG["output_dir"], f"t2v_{timestamp}.mp4")

    try:
        config_path, temp_dir = _build_config(
            prompt=prompt,
            output_path=output_path,
            width=int(width),
            height=int(height),
            num_frames=num_frames,
            steps=int(steps),
            seed=int(seed),
            mode="t2v",
            use_nvfp4=bool(use_nvfp4),
            use_lora=bool(use_lora),
        )
    except Exception as e:
        return None, f"❌ 参数错误: {str(e)}"

    cmd = [
        sys.executable, "inference.py",
        "--config_path", config_path,
    ]

    # 执行推理
    start_time = time.time()
    try:
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, cwd=LONGLIVE_CWD
        )

        # 实时读取输出
        log_lines = []
        for line in process.stdout:
            log_lines.append(line.strip())

        process.wait()
        elapsed = time.time() - start_time

        # 清理临时目录
        shutil.rmtree(temp_dir, ignore_errors=True)

        if process.returncode == 0 and os.path.exists(output_path):
            file_size = os.path.getsize(output_path) / (1024 * 1024)
            return (
                output_path,
                f"✅ 生成成功！\n"
                f"⏱ 耗时: {elapsed:.1f} 秒\n"
                f"📁 文件: {output_path}\n"
                f"📦 大小: {file_size:.1f} MB\n"
                f"🎬 时长: {duration_sec:.1f} 秒 ({num_frames} 帧)\n"
                f"\n--- 日志 ---\n" + "\n".join(log_lines[-20:])
            )
        else:
            return None, f"❌ 生成失败 (code {process.returncode})\n\n" + "\n".join(log_lines[-30:])

    except Exception as e:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return None, f"❌ 异常: {str(e)}"

def generate_video_i2v(image, prompt, width, height, duration_sec, steps, seed, use_nvfp4, use_lora):
    """图像生成视频"""
    if image is None:
        return None, "❌ 请先上传图片"

    num_frames = int(duration_sec * CONFIG["default_fps"])
    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    image_path = os.path.join(CONFIG["output_dir"], f"input_{timestamp}.jpg")
    output_path = os.path.join(CONFIG["output_dir"], f"i2v_{timestamp}.mp4")

    # 保存上传的图片
    image.save(image_path)

    try:
        config_path, temp_dir = _build_config(
            prompt=prompt,
            output_path=output_path,
            width=int(width),
            height=int(height),
            num_frames=num_frames,
            steps=int(steps),
            seed=int(seed),
            mode="i2v",
            image_path=image_path,
            use_nvfp4=bool(use_nvfp4),
            use_lora=bool(use_lora),
        )
    except Exception as e:
        return None, f"❌ 参数错误: {str(e)}"

    cmd = [
        sys.executable, "inference.py",
        "--config_path", config_path,
    ]

    start_time = time.time()
    try:
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, cwd=LONGLIVE_CWD
        )
        log_lines = []
        for line in process.stdout:
            log_lines.append(line.strip())

        process.wait()
        elapsed = time.time() - start_time

        shutil.rmtree(temp_dir, ignore_errors=True)

        if process.returncode == 0 and os.path.exists(output_path):
            file_size = os.path.getsize(output_path) / (1024 * 1024)
            return (
                output_path,
                f"✅ I2V 生成成功！\n"
                f"⏱ 耗时: {elapsed:.1f} 秒\n"
                f"📁 文件: {output_path}\n"
                f"📦 大小: {file_size:.1f} MB\n"
                f"🎬 时长: {duration_sec:.1f} 秒 ({num_frames} 帧)\n"
            )
        else:
            return None, f"❌ 失败: \n" + "\n".join(log_lines[-30:])

    except Exception as e:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return None, f"❌ 异常: {str(e)}"

def generate_multishot(prompts_json, width, height, duration_sec, steps, seed, use_nvfp4):
    """多镜头生成"""
    num_frames = int(duration_sec * CONFIG["default_fps"])
    timestamp = datetime.now().strftime("%m%d_%H%M%S")
    prompts_path = os.path.join(CONFIG["output_dir"], f"shots_{timestamp}.json")
    output_path = os.path.join(CONFIG["output_dir"], f"multishot_{timestamp}.mp4")

    # 保存镜头脚本
    with open(prompts_path, "w", encoding="utf-8") as f:
        json.dump(prompts_json, f, ensure_ascii=False, indent=2)

    try:
        config_path, temp_dir = _build_config(
            prompt="",
            output_path=output_path,
            width=int(width),
            height=int(height),
            num_frames=num_frames,
            steps=int(steps),
            seed=int(seed),
            mode="multi_shot",
            shot_prompts=prompts_json,
            use_nvfp4=bool(use_nvfp4),
            use_lora=True,  # 多镜头 UI 没有 LoRA 开关，保持默认开启
        )
    except Exception as e:
        return None, f"❌ 参数错误: {str(e)}"

    cmd = [
        sys.executable, "inference.py",
        "--config_path", config_path,
    ]

    start_time = time.time()
    try:
        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, cwd=LONGLIVE_CWD
        )
        log_lines = []
        for line in process.stdout:
            log_lines.append(line.strip())

        process.wait()
        elapsed = time.time() - start_time

        shutil.rmtree(temp_dir, ignore_errors=True)

        if process.returncode == 0 and os.path.exists(output_path):
            return output_path, f"✅ 多镜头生成成功！耗时 {elapsed:.1f} 秒，总时长 {duration_sec:.1f} 秒 ({num_frames} 帧)"
        else:
            return None, f"❌ 失败: \n" + "\n".join(log_lines[-30:])

    except Exception as e:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return None, f"❌ 异常: {str(e)}"

def refresh_gpu():
    """刷新 GPU 状态"""
    return format_gpu_info(get_gpu_info())

# ==================== Gradio 界面 ====================
CSS = """
body {
    background-color: #0b0f19;
}
.header-box {
    text-align: center;
    background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
    padding: 24px;
    border-radius: 12px;
    border: 1px solid #334155;
    margin-bottom: 24px;
    box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3);
}
.header-box h1 {
    margin: 0;
    color: #f8fafc;
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -0.025em;
    background: linear-gradient(90deg, #6366f1 0%, #a855f7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.header-box p {
    margin: 8px 0 0 0;
    color: #94a3b8;
    font-size: 1.1rem;
}
.panel-card {
    background-color: #1e293b !important;
    border: 1px solid #334155 !important;
    border-radius: 12px !important;
    padding: 16px !important;
    margin-bottom: 16px !important;
    box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
}
.panel-card h3 {
    margin-top: 0;
    color: #f8fafc;
    font-size: 1.1rem;
    font-weight: 600;
    border-bottom: 1px solid #475569;
    padding-bottom: 8px;
    margin-bottom: 12px;
}
.generate-btn {
    background: linear-gradient(90deg, #4f46e5 0%, #7c3aed 100%) !important;
    border: none !important;
    color: white !important;
    font-weight: 600 !important;
    font-size: 1.1rem !important;
    margin-top: 10px !important;
    margin-bottom: 15px !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 12px rgba(99, 102, 241, 0.3) !important;
}
.generate-btn:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 16px rgba(99, 102, 241, 0.4) !important;
    opacity: 0.95 !important;
}
"""

if __name__ == "__main__":
    theme = gr.themes.Soft()
    with gr.Blocks(title="LongLive 2.0 推理控制台", css=CSS, theme=theme) as demo:

        # 顶部横幅
        gr.HTML("""
        <div class="header-box">
            <h1>🎬 LongLive 2.0 推理控制台</h1>
            <p>基于 RTX 5090 / Local GPU 部署 | 一键高画质长视频推理界面</p>
        </div>
        """)

        with gr.Row():
            # 左侧边栏 - 控制面板
            with gr.Column(scale=1, min_width=320):
                # GPU 监控卡片
                with gr.Column(elem_classes=["panel-card"]):
                    gr.Markdown("### 🎮 GPU 状态")
                    gpu_info = gr.Textbox(
                        label="",
                        value=format_gpu_info(get_gpu_info()),
                        lines=4,
                        interactive=False,
                        container=False
                    )
                    refresh_btn = gr.Button("🔄 刷新状态", variant="secondary", size="sm")
                    refresh_btn.click(fn=refresh_gpu, outputs=gpu_info)

                # 参数调节卡片
                with gr.Column(elem_classes=["panel-card"]):
                    gr.Markdown("### ⚙️ 推理参数配置")
                    with gr.Row():
                        width = gr.Slider(640, 1280, value=720, step=16, label="宽度")
                        height = gr.Slider(360, 1280, value=1280, step=32, label="高度")
                    duration_sec = gr.Slider(1, 64, value=16, step=1, label="视频时长 (秒)")
                    with gr.Row():
                        steps = gr.Slider(1, 8, value=2, step=1, label="推理步数")
                        seed = gr.Number(value=42, label="随机种子", precision=0)
                    with gr.Row():
                        use_nvfp4 = gr.Checkbox(value=True, label="启用 NVFP4")
                        use_lora = gr.Checkbox(value=True, label="启用 LoRA")

                # 提示说明卡片
                with gr.Column(elem_classes=["panel-card"]):
                    gr.Markdown("""
                    ### 💡 运行提示
                    - **首次生成**会下载/加载模型，需要 30-60 秒冷启动。
                    - **2-step LoRA** 最快，生成质量与 4-step 极其接近。
                    - 显存不足时，请降低分辨率（如 **480p**）或缩短帧数。
                    """)

            # 右侧主面板 - 工作流
            with gr.Column(scale=2):
                with gr.Tabs():
                    # Tab 1: T2V
                    with gr.Tab("📝 文本生成视频 (T2V)"):
                        prompt_t2v = gr.Textbox(
                            label="Prompt 描述词",
                            placeholder="输入英文描述词，如: A robot walking through a futuristic city at sunset...",
                            lines=3,
                            value="A cute robot exploring a garden, discovering a small green plant, cinematic lighting, 4k"
                        )
                        generate_t2v_btn = gr.Button("🚀 启动生成", variant="primary", elem_classes=["generate-btn"])
                        
                        with gr.Row():
                            with gr.Column(scale=1):
                                video_t2v = gr.Video(label="生成视频")
                            with gr.Column(scale=1):
                                log_t2v = gr.Textbox(label="运行日志 (最后20行)", lines=12, interactive=False)
                                
                        generate_t2v_btn.click(
                            fn=generate_video_t2v,
                            inputs=[prompt_t2v, width, height, duration_sec, steps, seed, use_nvfp4, use_lora],
                            outputs=[video_t2v, log_t2v]
                        )

                    # Tab 2: I2V
                    with gr.Tab("🖼️ 图像生成视频 (I2V)"):
                        with gr.Row():
                            with gr.Column():
                                image_input = gr.Image(label="上传参考图片", type="pil")
                            with gr.Column():
                                prompt_i2v = gr.Textbox(
                                    label="运动变化描述",
                                    placeholder="描述图片中物体的运动，如: The character gently moves and looks around...",
                                    lines=3,
                                    value="The character gently moves and looks around, soft natural lighting"
                                )
                                generate_i2v_btn = gr.Button("🚀 启动生成", variant="primary", elem_classes=["generate-btn"])
                        
                        with gr.Row():
                            with gr.Column(scale=1):
                                video_i2v = gr.Video(label="生成视频")
                            with gr.Column(scale=1):
                                log_i2v = gr.Textbox(label="运行日志 (最后20行)", lines=12, interactive=False)
                                
                        generate_i2v_btn.click(
                            fn=generate_video_i2v,
                            inputs=[image_input, prompt_i2v, width, height, duration_sec, steps, seed, use_nvfp4, use_lora],
                            outputs=[video_i2v, log_i2v]
                        )

                    # Tab 3: Multi-shot
                    with gr.Tab("🎞️ 多镜头叙事 (Multi-shot)"):
                        gr.Markdown("输入 JSON 格式镜头脚本，配置每个镜头的提示词和帧数：")
                        shots_input = gr.Code(
                            label="镜头配置脚本 (JSON)",
                            language="json",
                            value=json.dumps([
                                {"prompt": "A robot stands in a dark room, looking at a small plant on the floor", "duration": 128},
                                {"prompt": "Close-up of the robot's eyes reflecting the green plant", "duration": 128},
                                {"prompt": "The robot reaches out its hand toward the plant, sunlight streaming in", "duration": 128}
                            ], indent=2, ensure_ascii=False)
                        )
                        generate_ms_btn = gr.Button("🚀 启动多镜头生成", variant="primary", elem_classes=["generate-btn"])
                        
                        with gr.Row():
                            with gr.Column(scale=1):
                                video_ms = gr.Video(label="生成视频")
                            with gr.Column(scale=1):
                                log_ms = gr.Textbox(label="运行日志 (最后20行)", lines=12, interactive=False)
                                
                        generate_ms_btn.click(
                            fn=generate_multishot,
                            inputs=[shots_input, width, height, duration_sec, steps, seed, use_nvfp4],
                            outputs=[video_ms, log_ms]
                        )

                    # Tab 4: Reference
                    with gr.Tab("📚 官方 Prompt 模板"):
                        gr.Markdown("""
                        **WALL-E 经典片段（来自官方 Demo）**
                        ```
                        Shot 1: A small yellow robot stands in a dark abandoned room, looking at a small green plant on the floor
                        Shot 2: Close-up of the robot's binocular eyes reflecting the green plant
                        Shot 3: The robot reaches out its mechanical hand toward the plant, sunlight streaming through a window
                        Shot 4: The robot gently holds the plant in its hands, looking at it with curiosity
                        Shot 5: The robot walks away carrying the plant, its treads leaving marks on the dusty floor
                        ```

                        **哈士奇室内场景**
                        ```
                        Shot 1: A fluffy Siberian husky lies on a wooden floor in a cozy living room, warm afternoon light
                        Shot 2: The husky lifts its head and looks toward the camera, ears perked up
                        Shot 3: The husky stands up and walks toward the window, tail wagging
                        Shot 4: Close-up of the husky's blue eyes looking out the window
                        ```
                        """)

        # 底部提示
        gr.HTML("""
        <div style="text-align: center; color: #64748b; margin-top: 20px; font-size: 0.9rem;">
            <p>提示：输出文件保存在 <code>gradio_outputs</code> 目录下。</p>
        </div>
        """)

    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "6006")),
        share=False,
        show_error=True
    )
