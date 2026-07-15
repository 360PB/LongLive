# LongLive 2.0 本地部署与运行指南 (Skill)

本指南（部署 Skill）详细介绍了如何在 Windows 本地环境或 AutoDL 云端平台部署 LongLive 2.0 (NVFP4) Gradio Web 推理控制台、配置环境与大模型下载。

---

## 📂 1. 项目目录结构设计
为了保证代码与模型的整洁度及自适应迁移，项目目录结构规定如下：
- **`LongLive/`**：官方推理代码仓库，Web 交互脚本 [longlive2_gradio_app.py](file:///d:/LongLive%202.0%20skill/LongLive/longlive2_gradio_app.py) 存放于此。
  - **`models/`**（已拷入该位置）：所有下载的权重均放置在 `LongLive/models/` 目录下。AutoDL 等平台若存在数据盘 `/root/autodl-tmp`，脚本会优先下载到 `/root/autodl-tmp/models/` 以避免系统盘空间不足（程序运行时会自动回退查找）。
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

### 步骤 B：安装必需依赖
激活新创建的 `venv` 环境，并使用国内清华源高速安装依赖（含 `torchvision` 及 `diffusers` 等推理包）：
```bash
.\venv\Scripts\python.exe -m pip install -r LongLive/requirements.txt torchvision -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### （AutoDL 可选）启用内置学术加速
> **声明**：限于学术用途访问 GitHub 和 HuggingFace 网络速度慢的问题，AutoDL 提供以下加速代理以方便用户学术使用，不承诺稳定性保证。如遭遇恶意攻击等情况，将随时停止该加速服务。

可加速访问的学术资源地址：
- `github.com`
- `githubusercontent.com`
- `githubassets.com`
- `huggingface.co`

**终端中使用：**
```bash
source /etc/network_turbo
```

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

**取消学术加速**（不再使用时建议关闭，避免对正常网络造成影响）：
```bash
unset http_proxy && unset https_proxy
```

启用后，再进行步骤 C 的仓库克隆和步骤 D 的模型下载，可获得更快的下载速度。

### 步骤 C：克隆官方仓库
将 NVlabs 官方代码库拉取到名为 `LongLive` 的子目录下。如果本地 GitHub 访问缓慢，请添加 OpenSSL 后端和本地代理配置以提速：
```bash
git -c http.sslBackend=openssl -c http.proxy=http://127.0.0.1:7890 -c https.proxy=http://127.0.0.1:7890 clone https://github.com/NVlabs/LongLive.git
```

### 步骤 D：一键获取模型权重

#### Windows
双击运行根目录下的 **[download_models_run.bat](file:///d:/LongLive%202.0%20skill/download_models_run.bat)** 脚本。它将调用多线程断点续传下载器，通过 HuggingFace 镜像源拉取所需的全部模型与权重文件至 `LongLive/models` 目录。

#### Linux / AutoDL
在项目根目录执行：
```bash
bash download_models_run.sh
```
- **AutoDL 适配**：脚本会自动检测 `/root/autodl-tmp` 数据盘，优先将模型下载到 `/root/autodl-tmp/models/`，避免占用默认 30 GB 的系统盘。
- **学术加速（镜像源）**：脚本默认使用 HuggingFace 国内镜像 `https://hf-mirror.com` 下载，适合 AutoDL / 校园网 / 国内环境加速访问。如需切换源，可在执行前设置环境变量：
  ```bash
  export HF_ENDPOINT=https://huggingface.co   # 官方源（需稳定访问）
  # 或
  export HF_ENDPOINT=https://hf-mirror.com    # 国内镜像（默认）
  bash download_models_run.sh
  ```
- **AutoDL 自带学术加速**：AutoDL 实例通常已启用学术资源网络加速。下载脚本不强制设置代理，会自动读取系统环境中的 `HTTP_PROXY` / `HTTPS_PROXY`。若在 AutoDL 控制台开启了代理/加速，无需额外配置；如未开启或速度仍慢，可优先使用上述 `hf-mirror.com` 镜像。
- **空间要求**：AutoDL 默认数据盘为 **50 GB**，两个模型实际总大小约 **41 GB**。下载前脚本会检查剩余空间，若低于 45 GB 会给出警告。建议数据盘不要预先存放其他大文件，并预留少量余量给推理生成的视频缓存。
- 大文件（≥10 MB）会自动使用 `aria2` 多线程加速；未安装 `aria2` 时回退到单线程下载。
- 支持断点续传，失败后可重复运行继续下载。

**注意**：两个模型实际总大小约 **41 GB**（Wan2.2-TI2V-5B 约 32 GB，LongLive-2.0-5B 约 9 GB），请确保目标磁盘剩余空间充足。AutoDL 等平台建议至少预留 50 GB 数据盘。

---

## 🚀 3. 运行 Web 推理服务

### Windows 本地
双击运行根目录下的 **[run_webui.bat](file:///d:/LongLive%202.0%20skill/run_webui.bat)** 或子目录下的 **[start_webui.bat](file:///d:/LongLive%202.0%20skill/LongLive/start_webui.bat)**。

脚本执行后，在浏览器访问以下地址即可进入可视化操作控制台：
👉 **[http://127.0.0.1:7860](http://127.0.0.1:7860)**

### AutoDL 云端
AutoDL 为每个实例的 **6006** 和 **6008** 端口映射了一个可公网访问的地址（在控制台「自定义服务」入口获取，需实名认证后使用），协议支持 TCP 或 HTTP，可自行选择。

因此，在 AutoDL 上启动 Gradio Web UI 时，需要将服务监听端口改为 **6006** 或 **6008**，例如：
```bash
python longlive2_gradio_app.py --server_port 6006
```

启动后，打开 AutoDL 控制台 →「自定义服务」，复制对应的公网 `ip:port` 地址，在浏览器中访问即可进入 Web 控制台。

---

## 💡 4. Web 控制台自适应路径检测机制
本系统增加了智能检测机制，会按照优先级寻找权重文件：
1. 优先寻找项目子目录内的 **`LongLive/models/`**（当前配置的路径）。
2. 若子目录内没有，会自动退避寻找根目录下的 **`models/`** 目录。
这保证了用户在任意目录挪动、复制 `models` 文件夹时，Gradio 后台均能完美兼容并拉起。
