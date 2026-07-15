# LongLive 2.0 本地部署与运行指南 (Skill)

本指南（部署 Skill）详细介绍了如何在 Windows 本地环境或 AutoDL 云端平台部署 LongLive 2.0 (NVFP4) Gradio Web 推理控制台、配置环境与大模型下载。

---

## 📂 1. 项目目录结构设计
为了保证代码与模型的整洁度及自适应迁移，项目目录结构规定如下：
- **`LongLive/`**：官方推理代码仓库，Web 交互脚本 [longlive2_gradio_app.py](file:///d:/LongLive%202.0%20skill/LongLive/longlive2_gradio_app.py) 存放于此。
  - **`models/`**（已拷入该位置）：所有下载的权重均放置在 `LongLive/models/` 目录下。AutoDL 等平台若存在数据盘 `/root/autodl-tmp`，脚本会优先下载到 `/root/autodl-tmp/` 以避免系统盘空间不足（程序运行时会自动回退查找）。
    - `wan_models/Wan2.2-TI2V-5B/`：基础 5B 视频模型（约 32 GB）。
    - `longlive_weights/LongLive-2.0-5B/`：NVFP4 量化权重与 2-step LoRA（约 9 GB）。
- **`venv/`**：基于系统 Python 3.12 初始化的 Python 虚拟环境，包含运行 Web UI 所需的库。
- **`gradio_outputs/`**：Web 端推理生成的 MP4 视频默认存放位置。
- **[run_webui.bat](file:///d:/LongLive%202.0%20skill/run_webui.bat)**：本地 Windows 双击一键启动 Gradio UI 服务。
- **[download_models_run.bat](file:///d:/LongLive%202.0%20skill/download_models_run.bat)**：Windows 一键调用内置 Python 下载大模型。
- **[download_models_run.sh](file:///d:/LongLive%202.0%20skill/LongLive/download_models_run.sh)**：Linux / AutoDL 一键下载大模型。

---

## ⚙️ 2. 本地部署与设置步骤

### 步骤 A：创建虚拟环境
在工作区根目录下，打开终端运行以下命令，使用系统自带 of Python 3.12 建立独立的虚拟环境（此操作可彻底解决嵌入版 Python 在 Windows 运行 PyTorch 时抛出的 `PermissionError: [WinError 5]` DLL 加载拒绝报错）：
```bash
python -m venv venv
```

### 步骤 B：启用 AutoDL 内置学术加速（推荐）
> **声明**：限于学术用途访问 GitHub 和 HuggingFace 网络速度慢的问题，AutoDL 提供以下加速代理以方便用户学术使用，不承诺稳定性保证。如遭遇恶意攻击等情况，将随时停止该加速服务。

在 AutoDL 云端部署时，**建议默认启用**内置学术加速，以加速后续从 GitHub 克隆仓库、安装 GitHub 依赖以及下载 HuggingFace 模型：

```bash
source /etc/network_turbo
```

可加速访问的学术资源地址：
- `github.com`
- `githubusercontent.com`
- `githubassets.com`
- `huggingface.co`

**Jupyter Notebook 中使用：**
```python
import subprocess
import os

result = subprocess.run(
    'bash -c "source /etc/network_turbo && env | grep proxy"',
    shell=True, capture_output=True, text=True
)
output = result.stdout
for line in output.splitlines():
    if '=' in line:
        var, value = line.split('=', 1)
        os.environ[var] = value
```

**取消学术加速**（完成 GitHub / HuggingFace 相关操作后建议关闭，避免对 pip 清华源等其他网络造成一定影响）：
```bash
unset http_proxy && unset https_proxy
```

### 步骤 C：安装必需依赖
启用学术加速后，激活 `venv` 环境并安装依赖。若 `requirements.txt` 中包含需从 GitHub 拉取的依赖，加速可显著提升安装速度：
```bash
source /etc/network_turbo   # 如尚未启用
.\venv\Scripts\python.exe -m pip install -r LongLive/requirements.txt torchvision -i https://pypi.tuna.tsinghua.edu.cn/simple
```
> 依赖安装完成后，如不再需要访问 GitHub/HuggingFace，可执行 `unset http_proxy && unset https_proxy` 关闭学术加速。

### 步骤 D：克隆官方仓库
保持学术加速开启（`source /etc/network_turbo`），将 NVlabs 官方代码库拉取到名为 `LongLive` 的子目录下：
```bash
git clone --single-branch --branch main --depth 1 https://github.com/NVlabs/LongLive.git
```

### 步骤 E：一键获取模型权重

#### Windows
双击运行根目录下的 **[download_models_run.bat](file:///d:/LongLive%202.0%20skill/download_models_run.bat)** 脚本。它将调用多线程断点续传下载器，通过 HuggingFace 镜像源拉取所需的全部模型与权重文件至 `LongLive/models` 目录。

#### Linux / AutoDL
在项目根目录执行：
```bash
bash download_models_run.sh
```
- **AutoDL 适配**：脚本会自动检测 `/root/autodl-tmp` 数据盘，优先将模型下载到 `/root/autodl-tmp/`，避免占用默认 30 GB 的系统盘。
- **学术加速（镜像源）**：脚本默认使用 HuggingFace 国内镜像 `https://hf-mirror.com` 下载，适合 AutoDL / 校园网 / 国内环境加速访问。如 `hf-mirror.com` 速度仍不理想，可配合 `source /etc/network_turbo` 启用 AutoDL 学术加速后再运行下载脚本。如需切换源，可在执行前设置环境变量：
  ```bash
  export HF_ENDPOINT=https://huggingface.co   # 官方源（需稳定访问）
  # 或
  export HF_ENDPOINT=https://hf-mirror.com    # 国内镜像（默认）
  bash download_models_run.sh
  ```
- **AutoDL 自带学术加速**：下载脚本不强制设置代理，会自动读取系统环境中的 `HTTP_PROXY` / `HTTPS_PROXY`。若已执行 `source /etc/network_turbo`，无需额外配置。
- **空间要求**：AutoDL 默认数据盘为 **50 GB**，两个模型实际总大小约 **41 GB**。下载前脚本会检查剩余空间，若低于 45 GB 会给出警告。建议数据盘不要预先存放其他大文件，并预留少量余量给推理生成的视频缓存。
- 大文件（≥10 MB）会自动使用 `aria2` 多线程加速；未安装 `aria2` 时回退到单线程下载。
- 支持断点续传，失败后可重复运行继续下载。

**注意**：两个模型实际总大小约 **41 GB**（Wan2.2-TI2V-5B 约 32 GB，LongLive-2.0-5B 约 9 GB），请确保目标磁盘剩余空间充足。AutoDL 等平台建议至少预留 50 GB 数据盘。

---

## 🧪 P0 基础验证（推荐首次部署后运行）

项目内置了无需 GPU、无需真实模型权重的冒烟测试，用于验证部署路径、启动脚本、自动下载逻辑与 Gradio 配置生成是否正常：

```bash
cd LongLive
python -m unittest tests.test_p0 -v
```

预期输出 `OK (skipped=2)`。跳过的两项是重型 `inference` / `train` 模块导入，需要在显存充足时单独验证：

```bash
python -m unittest tests.test_p0.TestImports.test_inference_imports tests.test_p0.TestImports.test_train_import -v
```

---

## 🚀 3. 运行 Web 推理服务

### Windows 本地
双击运行子目录下的 **[start_webui.bat](file:///d:/LongLive%202.0%20skill/LongLive/start_webui.bat)**。

脚本会先检测 `models/wan_models/Wan2.2-TI2V-5B` 与 `models/longlive_weights/LongLive-2.0-5B` 是否存在；缺失时会自动调用 `download_models_run.bat` 下载，下载完成后再启动 Gradio。

脚本执行后，在浏览器访问以下地址即可进入可视化操作控制台：
👉 **[http://127.0.0.1:7860](http://127.0.0.1:7860)**

### AutoDL 云端
直接运行启动脚本即可。若 `/root/autodl-tmp` 下缺少模型，脚本会自动调用 `download_models_run.sh` 下载完成后再启动服务：

```bash
bash start_webui.sh
```

服务默认监听端口为 `6006`（由 `longlive2_gradio_app.py` 内的 `GRADIO_SERVER_PORT` 环境变量控制）。如需改为 `6008`：

```bash
GRADIO_SERVER_PORT=6008 bash start_webui.sh
```

启动后，打开 AutoDL 控制台 →「自定义服务」，复制对应的公网 `ip:port` 地址，在浏览器中访问即可进入 Web 控制台。

---

## 💡 4. 模型路径与自动下载机制

- **默认下载位置**：AutoDL 平台为 `/root/autodl-tmp/`，本地 Windows/Linux 为脚本所在目录的 `models/`。
- **目录结构**：
  ```text
  wan_models/Wan2.2-TI2V-5B/
  longlive_weights/LongLive-2.0-5B/nvfp4_quantized/
  longlive_weights/LongLive-2.0-5B/lora_weights/2step/
  ```
- **自动检测**：`start_webui.sh` / `start_webui.bat` 启动前会检查上述目录是否非空，缺失时自动调用下载脚本。
- **自定义路径**：可通过环境变量 `LONGLIVE_MODEL_DIR` 覆盖模型根目录，例如：
  ```bash
  export LONGLIVE_MODEL_DIR=/data/models
  bash start_webui.sh
  ```
