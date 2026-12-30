# MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM（低显存 6G + 16G 内存运行 H3 无审查版长视频与极速 1080p 稳态超分）

[![English README](https://img.shields.io/badge/Docs-English%20README-blue.svg)](./README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Base Model](https://img.shields.io/badge/Base%20Model-Sulphur--3%20Uncensored%20Ref2VA%20INT4-crimson.svg)](https://huggingface.co/SulphurAI/Sulphur-3)

面向 **6GB 显存 + 16GB 系统内存** 消费级显卡的 **MiniMax H3 无审查微调版（[`SulphurAI/Sulphur-3`](https://huggingface.co/SulphurAI/Sulphur-3) Ref2VA INT4）** 视频生成工具集，提供 **底模 INT4 转换、双锚点锁脸长视频接力、无停顿拼接与极速流式 1080p 稳态保色超分（单段 5s 仅需约 1 分钟）** 一站式命令行工具。

> **合规说明**：本仓库仅提供 MIT 协议的 Python 脚本与配置模板，不包含也不分发 `tela` 可执行文件（BUSL-1.1）或任何 `.safetensors` / `.pth` 模型权重，请从上游官方仓库下载引擎与模型并遵守各自许可协议。

---

## 效果演示（RTX 3060 Laptop 6GB + 16GB RAM 实机生成）

以下两条演示均由 **`Sulphur-3 Ref2VA INT4`**（标准版 2 × 5s 双锚点锁脸接力）+ 流式 **`SPAN 2x + LAB 保色 CodeFormer`** 1080p 稳态超分实机直出（`1080×1866` · `24fps` · `10.29s`）：

| 贴脸近景 → 全身平稳拉远（10.29s · 1080p） | 中近景大幅度热舞与 360° 旋舞（10.29s · 1080p） |
| :---: | :---: |
| <a href="https://github.com/yifu54188-tech/MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM/releases/download/v1.0.0/demo_real_rem_10s_1080p.mp4"><img src="./assets/demo_real_rem_10s_1080p_preview.webp" width="320" alt="10秒贴脸到全身双锚点锁脸 1080p 超分演示" /></a> | <a href="https://github.com/yifu54188-tech/MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM/releases/download/v1.0.0/demo_real_rem_dance_10s_1080p.mp4"><img src="./assets/demo_real_rem_dance_10s_1080p_preview.webp" width="320" alt="10秒中近景大幅度热舞与旋舞锁脸 1080p 超分演示" /></a> |
| [▶ 下载 / 观看 1080p 原画质 MP4（14.2 MB）](https://github.com/yifu54188-tech/MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM/releases/download/v1.0.0/demo_real_rem_10s_1080p.mp4) | [▶ 下载 / 观看 1080p 原画质 MP4（18.0 MB）](https://github.com/yifu54188-tech/MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM/releases/download/v1.0.0/demo_real_rem_dance_10s_1080p.mp4) |

---

## 硬件与环境前提

- **显卡与驱动（GPU）**：**NVIDIA RTX 30 系列及以上**（Ampere `sm_80+` / RTX 40 Ada / RTX 50 Blackwell，**显存 >= 6GB**；不支持 GTX 10/16 系、RTX 20 系及 AMD/Intel 显卡），且 **NVIDIA 显卡驱动需更新至支持 CUDA 12.8+ 的版本**。开始渲染前请确保**空闲显存 >= 4.4 GiB**（6GB 显卡关闭动态壁纸、浏览器硬解视频等后台后的正常启动门槛；下方性能表中的 `5.36～5.60 GiB` 为渲染期间整卡含操作系统与驱动的总峰值占用）。
- **系统内存（RAM）**：**>= 16GB**（16GB 内存主机请保持系统虚拟内存 Pagefile/Swap 开启）。
- **磁盘空间预算**：
  - **常驻模型体积**：5 个必装视频权重共占约 **29.7 GiB**（可选的 4 个 1080p 超分权重共约 **0.6 GiB**）；
  - **运行期溢出目录（`spill_dir`）**：必须置于 **高速 NVMe / SSD** 分区并保持 **>= 15 GiB** 空闲空间；
  - **首次底模转换**：下载约 21 GiB 原始 `Sulphur-3` 权重 + 转换期临时空间约 13～33 GiB（支持 `--temp-dir` 跨盘存放临时文件，或传 `--delete-source` 在转换中途自动删除 21 GiB 原包以节省空间）。
- **系统与 Python**：Windows 10/11 或 Linux（`x86_64`），**Python 3.10+**。

---

## 功能说明

| 模块 / 命令 | 功能用途 |
|---|---|
| `scripts/quantize_sulphur3_ref2va.py` | **无审查底模 INT4 量化转换**：将 `SulphurAI/Sulphur-3` 的 `Ref2VA-hybrid` 权重一键转换为 Tela 原生 `INT4 (w4a4)` 流式格式（约 10.97 GiB，纯 NumPy 实现无需 PyTorch，异常退出自动清理临时文件）。 |
| `python cli.py doctor` | **全项环境与模型自检**：一次校验显卡架构（`sm_80+`）、当前空闲显存（`>= 4.4 GiB`）、`spill_dir` 磁盘空间（`>= 15 GiB`）、`tela` / `ffmpeg` 可执行文件、5 个视频核心权重，以及 4 个超分权重与超分 Python 依赖包（CUDA 版 `torch`、`torchvision`、`spandrel`、`spandrel_extra_arches`、`facexlib`）。 |
| `python cli.py prep` | **参考图预处理**：基于本地 RetinaFace / OpenCV 自动检测人脸位置，无损裁切头饰至脖子上方的大头正脸锚点（`--crop-face`，未检出时自动回退至 `--bottom-ratio` 比例），使脸部参考与全身服装参考彻底解耦；同时支持可选的保边去底噪（`--denoise-out`）。 |
| `python cli.py render` | **6G+16G 双锚点视频生成**：基于 `Sulphur-3 Ref2VA INT4` + 4 步加速 LoRA（自动补全 `:1.0:branch`）与 `--ref` 参考图（`<Picture 1>`、`<Picture 2>`）生成片段；支持竖屏 `704x1216` / 横屏 `1216x704`、**`--mode standard`（默认标准版）** / **`--mode speed`（加速版）**，以及可选 `--audio generate`（默认 `none`）。 |
| `python cli.py extract-tail` | **接力尾帧提取与同步修剪**：提取当前片段尾帧供下一段续接；当使用 `--back-frames N` 回退跳过闭眼/模糊帧时，会**自动同步裁掉原视频末尾多余的 `N` 帧**（若含音轨亦同步裁剪），确保后续 `stitch` 拼接帧级对齐不回跳。 |
| `python cli.py stitch` | **多段无缝拼接**：自动裁去接续段首帧的 1 帧重复接缝（`trim=start_frame=1`），将多段视频合成为连贯长视频。 |
| `python cli.py upscale` | **流式极速 1080p 稳态保色超分（单段 5s 约 1 分钟）**：采用流式逐帧读写（恒定低内存占用，支持任意时长视频不爆 16G 内存），结合 **SPAN 2x**、**零相位高斯五点关键点时序平滑**、**眼距景别自适应融合** 与 **LAB 色彩锁定**（保留瞳色、发色与妆容色彩，并自动无损保留原视频音轨）。 |

---

## 实测性能（RTX 3060 Laptop 6GB · 16GB RAM）

测试规格：`704×1216`、`24fps`、`121 帧 ≈ 5.2 秒`、4 步 Ref2VA Turbo LoRA、双 `--ref` 锁脸：

| 功能 / 档位 | 实测耗时 | 整卡总峰值显存 | 输出规格 |
|---|---:|---:|---|
| **标准版生成（`--mode standard`，默认）** | **`~3 分 33 秒 ～ 3 分 42 秒`** / 5.2s 片段 | `5.36 GiB` | `704×1216` 24fps MP4（画质最干净） |
| **加速版生成（`--mode speed`）** | **`~2 分 35 秒 ～ 2 分 45 秒`** / 5.2s 片段 | `5.37 GiB` | `704×1216` 24fps MP4（每 5s 段快约 1 分钟） |
| **25.6 秒多段接力长视频（5 × 5s）** | **`~18 分 34 秒`** 纯显卡渲染 | `5.60 GiB` | `704×1216` 25.6s 连贯成片 |
| **流式 1080p 稳态保色超分（`upscale`）** | **`~64 秒`** / 5.2s 片段 | `< 4.5 GiB` | `1080×1866` 24fps MP4（恒定低内存，不限时长） |

---

## 快速上手

### 1. 克隆仓库与安装基础依赖
```bash
git clone https://github.com/yifu54188-tech/MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM.git
cd MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM
pip install -r requirements.txt
```
*(可选——仅在使用 `python cli.py upscale` 1080p 超分功能时需额外安装匹配的 CUDA 版 `torch + torchvision` 与修复库)*：
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install spandrel spandrel-extra-arches facexlib
```

### 2. 下载预编译 `tela` 引擎与 FFmpeg（无需自己编译）
1. **下载 Tela 预编译包**：直接前往 **[`sfumato-ai/tela` Releases 页面](https://github.com/sfumato-ai/tela/releases/latest)** 下载对应系统的预编译压缩包（Windows 下载 `tela-windows-x86_64-cu128.zip`，Linux 下载 `tela-linux-x86_64-cu128.tar.gz`），解压后将 `tela` 所在目录加入系统 `PATH`（或在第 4 步 `config.json` 中填写 `tela_bin` 完整路径；第 3b 步转换底模时可通过 `--tela` 指定路径）。
2. **准备 FFmpeg**：确保 `ffmpeg` 与 `ffprobe` 在系统 `PATH` 中（或在 `config.json` 中配置路径）。

### 3. 下载配套权重与目录结构
严格按以下目录树摆放权重（与 `config.example.json` 默认路径一一对应）：

```text
models/
├── tela/
│   ├── diffusion_models/
│   │   └── minimax-h3-sulphur3-ref2va-int4.safetensors          # 由第 3b 步转换生成（~10.97 GiB）
│   ├── text_encoders/
│   │   └── qwen3vl_32b_minimax_h3_int4.safetensors              # ~13.71 GiB
│   ├── vae/
│   │   ├── minimax_h3_video_vae_int8_convrot.safetensors        # ~2.62 GiB
│   │   └── minimax_h3_audio_vae_fp32.safetensors                # ~0.56 GiB
│   └── loras/
│       └── minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors  # ~1.82 GiB
├── upscale_models/                                              # 可选（仅 `upscale` 超分需要）
│   └── 2xNomosUni_span_multijpg_ldl.safetensors                 # ~9 MB（.safetensors 或 .pth 均可自动识别）
└── facerestore_models/                                          # 可选（仅 `upscale` 超分需要）
    ├── codeformer.pth                                           # ~377 MB
    ├── detection_Resnet50_Final.pth                             # ~104 MB
    └── parsing_parsenet.pth                                     # ~81 MB
```

#### 官方权重直链清单
- **视频生成必装权重（转换后常驻共约 29.7 GiB）**：
  - **无审查源底模（约 21 GiB，下载后执行第 3b 步转 INT4）**：[`Sulphur-3_Ref2VA-hybrid_mid_int8_convrot_keepB0-1-49.safetensors`](https://huggingface.co/SulphurAI/Sulphur-3/resolve/main/experimental/Sulphur-3_Ref2VA-hybrid_mid_int8_convrot_keepB0-1-49.safetensors)（`SulphurAI/Sulphur-3`）
  - **文本编码器（放入 `text_encoders/`）**：[`qwen3vl_32b_minimax_h3_int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors)（`sfumato-ai/MiniMax-H3-INT4` —— *仅做纯特征提取，无关键词审查或拒答逻辑*）
  - **视频 VAE（放入 `vae/`）**：[`minimax_h3_video_vae_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors)（`Comfy-Org/MiniMax-H3`）
  - **音频 VAE（放入 `vae/`）**：[`minimax_h3_audio_vae_fp32.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors)（`Comfy-Org/MiniMax-H3`）
  - **4 步 Ref2V 加速 LoRA（放入 `loras/`）**：[`minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`](https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors)（`lightx2v/Minimax-h3-Turbo` —— *纯步数蒸馏加速，完整保留 `Sulphur-3` 底模的无审查生成能力*）
- **1080p 稳态超分权重（可选，共约 0.6 GiB）**：
  - **SPAN 2x（放入 `upscale_models/`）**：[`2xNomosUni_span_multijpg_ldl.safetensors`](https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl/resolve/main/2xNomosUni_span_multijpg_ldl.safetensors)（`Phips/2xNomosUni_span_multijpg_ldl`）
  - **CodeFormer（放入 `facerestore_models/`）**：[`codeformer.pth`](https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth)（`sczhou/CodeFormer`）
  - **RetinaFace 检测（放入 `facerestore_models/`）**：[`detection_Resnet50_Final.pth`](https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth)（`xinntao/facexlib`）
  - **ParseNet 解析（放入 `facerestore_models/`）**：[`parsing_parsenet.pth`](https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth)（`xinntao/facexlib`）

> **大文件断点续传下载技巧**：10GB+ 权重建议用官方 CLI 断点续传下载（国内网络可先设环境变量 `HF_ENDPOINT=https://hf-mirror.com`）。注意不同源仓库的目录层级不同（如 `qwen3vl` 在源仓库自带 `text_encoders/` 子目录，而 `lightx2v/Minimax-h3-Turbo` 的 LoRA 位于仓库根目录，下载时需传 `--local-dir ./models/tela/loras`），下载后请按上方 `models/` 目录树核对最终子目录：
> ```bash
> pip install -U huggingface_hub
> hf download sfumato-ai/MiniMax-H3-INT4 text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors --local-dir ./models/tela
> hf download lightx2v/Minimax-h3-Turbo minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors --local-dir ./models/tela/loras
> ```

#### 3b. 一键转换无审查底模为 Tela INT4
*(无需安装 PyTorch，耗时约 100 秒；若未将 `tela` 加入系统 `PATH`，请追加 `--tela /你的路径/tela.exe`；磁盘空间紧张可加 `--temp-dir 另一盘目录` 或 `--delete-source`)*：
```bash
python scripts/quantize_sulphur3_ref2va.py \
  --input Sulphur-3_Ref2VA-hybrid_mid_int8_convrot_keepB0-1-49.safetensors \
  --output ./models/tela/diffusion_models/minimax-h3-sulphur3-ref2va-int4.safetensors
```

### 4. 配置与全项自检
```bash
cp config.example.json config.json
# 编辑 config.json，将 spill_dir 指向剩余 >= 15 GiB 的高速 NVMe/SSD 目录
python cli.py doctor
# 确认输出中 "ready_for_render": true（装齐超分依赖包与权重后 "ready_for_upscale" 也为 true）
```

### 5. 常用命令示例与工作流说明

> **Windows 终端提示**：下方带 `\` 的多行命令适用于 **Git Bash** / Linux / macOS；若在 Windows PowerShell 中直接粘贴，请将行尾 `\` 换为反引号 `` ` `` 或合并为单行运行。

#### 参考图与 `<Picture 1>` / `<Picture 2>` 对应规则
- **推荐双图模式**（手头有同一角色的近景正脸图 `portrait.png` + 全身场景图 `fullbody.png`）：
  - 对 `portrait.png` 执行 `prep --crop-face`（优先通过本地 RetinaFace / OpenCV 自动识别人脸框，保留头饰至脖子上方；若当前环境未装人脸检测模块则自动回退按 `--bottom-ratio 0.5625` 半身比例裁切，无检测模块下若直接输入全身图请传 `--bottom-ratio 0.28`）生成 `face_anchor.png`，作为第 1 个 `--ref`（即 **`<Picture 1>`**，专锁五官与肤色）；
  - 将 `fullbody.png` 作为第 2 个 `--ref`（即 **`<Picture 2>`**，专锁整套服装与身材）以及第 1 段的 `--first-frame`。
- **单图模式**（手头只有 1 张清晰角色图 `photo.png`）：
  - 直接传 `--first-frame photo.png --ref photo.png`，并在 `--prompt` 中只引用 `<Picture 1>` 即可。
- **提示词规则**：
  - 推荐使用**英文自然语言长句**，且**必须在 `--prompt` 中显式写出 `<Picture 1>`（及双图时的 `<Picture 2>`）**，让 Qwen3-VL 编码器准确绑定参考槽位。

```bash
# 1) 自动定位人脸并无损裁切大头锁脸主参考图（<Picture 1>）
python cli.py prep --input portrait.png --crop-face face_anchor.png

# 2) 生成第 1 段（0~5s，标准版；如需加速版追加 --mode speed）
python cli.py render \
  --first-frame fullbody.png \
  --ref face_anchor.png \
  --ref fullbody.png \
  --seed 20260001 \
  --prompt "Smooth continuous handheld smartphone video continuing seamlessly from the exact first frame. The exact woman from <Picture 1> and <Picture 2>, strictly keeping her identical facial features and fair porcelain skin tone from <Picture 1> and her full outfit from <Picture 2>, turns gracefully and walks two steps closer toward the camera with a warm natural smile. Bright even natural indoor daylight evenly illuminating her face, zero skin darkening, smooth fluid motion." \
  --out outputs/c1.mp4 \
  --tail-out outputs/c1_tail.png

# （可选）若 c1 最后一帧恰好闭眼，可回退 4 帧重抽尾帧：
# 该命令会同时更新 c1_tail.png 并自动裁掉 outputs/c1.mp4 末尾那 4 帧，后续 stitch 不会出现动作重复回跳
# python cli.py extract-tail outputs/c1.mp4 outputs/c1_tail.png --back-frames 4

# 3) 查看 c1_tail.png 确认真实站位后，续接第 2 段（5~10s）：
#    仅把 --first-frame 更新为 c1_tail.png 并递增 --seed，两张 --ref 全程保持不变！
python cli.py render \
  --first-frame outputs/c1_tail.png \
  --ref face_anchor.png \
  --ref fullbody.png \
  --seed 20260002 \
  --prompt "Smooth continuous handheld smartphone camera movement continuing seamlessly from the exact first frame. The exact woman from <Picture 1> and <Picture 2> sits gently on the edge of the bed while the camera orbits smoothly around her into a clean close-up as she looks into the lens and smiles. Bright even natural indoor daylight evenly illuminating her face, clean fair porcelain skin tone strictly matching <Picture 1>, zero skin darkening, smooth fluid motion." \
  --out outputs/c2.mp4 \
  --tail-out outputs/c2_tail.png

# 4) 多段去接缝无缝拼接（自动裁掉第 2 段起首帧的 1 帧重复接缝）
python cli.py stitch --clips outputs/c1.mp4 outputs/c2.mp4 --out outputs/final_10s.mp4

# 5) 按需执行流式极速 1080p 稳态保色超分（单段 5s 约 1 分钟，不限总时长）
python cli.py upscale outputs/final_10s.mp4 outputs/final_10s_1080p.mp4
```

#### 其他参数说明
- **逐段接力与 `--seed`**：多段长视频（如 5 段 25 秒）请逐段查看 `cN_tail.png` 的实际机位与人物位置后再编写下一段 `--prompt`（避免盲写多段引发位置冲突），并建议每段递增/更换 `--seed`。
- **横竖屏分辨率**：默认 `--size 704x1216` 为竖屏 720p（`9:16`）；横屏 720p（`16:9`）直接传 `--size 1216x704`（宽高保持 `32` 的倍数即可）。
- **音频说明**：默认输出纯视频（`--audio none`）以压低 6G+16G 峰值占用并配合 `stitch` 多段无缝拼接（`stitch` 输出纯视频流）；若单段生成传入 `--audio generate`，生成的原生立体声音轨在执行 `extract-tail` 或 `upscale` 超分时均会自动保留。
- **INT4 底模挂载 LoRA**：INT4 底模要求 LoRA 使用 `:branch` 模式（如 `xxx.safetensors:1.0:branch`）；若通过 `--lora` 仅传入裸文件名，`cli.py render` 会自动补全 `:1.0:branch`。

---

## 致谢与协议
- 本仓库脚本代码：**MIT License**。
- 推理引擎：[`sfumato-ai/tela`](https://github.com/sfumato-ai/tela)（BUSL-1.1）。
- 无审查视频底模：[`SulphurAI/Sulphur-3`](https://huggingface.co/SulphurAI/Sulphur-3)（遵循上游模型许可协议）。
- 超分与人脸修复模型：SPAN、CodeFormer、facexlib、spandrel。
