# MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM

**Uncensored MiniMax H3 (`Sulphur-3` Ref2VA INT4) Long-Video Face-Locking & Fast 1080p Stable Upscaling (~1 min / 5s clip) on 6GB VRAM + 16GB RAM GPUs**

[![中文文档](https://img.shields.io/badge/文档-中文说明%20(README__ZH)-orange.svg)](./README_ZH.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Base Model](https://img.shields.io/badge/Base%20Model-Sulphur--3%20Uncensored%20Ref2VA%20INT4-crimson.svg)](https://huggingface.co/SulphurAI/Sulphur-3)
[![Hardware](https://img.shields.io/badge/GPU-NVIDIA%20RTX%2030%2B%20(6GB%20VRAM%20%2F%2016GB%20RAM)-brightgreen.svg)](#system-requirements)
[![Engine](https://img.shields.io/badge/Engine-sfumato--ai%2Ftela-purple.svg)](https://github.com/sfumato-ai/tela)

Built specifically around the **uncensored community fine-tune [`SulphurAI/Sulphur-3` Ref2VA](https://huggingface.co/SulphurAI/Sulphur-3)** (`minimax-h3-sulphur3-ref2va-int4.safetensors`), combining uncensored video generation with native multi-reference character locking and streaming 1080p upscaling on budget **6GB VRAM / 16GB RAM** consumer hardware.

> **Compliance Notice:** This repository provides MIT-licensed Python CLI scripts, quantization utilities, and upscaling tools only. It does **not** redistribute `tela` binaries (`BUSL-1.1`) or model weights (`.safetensors` / `.pth`). Download the upstream engine and weights from their official sources under their respective licenses.

---

## Demos (Generated on RTX 3060 Laptop 6GB + 16GB RAM)

All demos below were rendered with **`Sulphur-3 Ref2VA INT4`** (Standard mode, 2 × 5s seamless chain) and upscaled with the streaming **`SPAN 2x + LAB-locked CodeFormer`** 1080p pipeline (`1080×1866`, `24fps`, `10.29s`):

| Close-Up → Full-Body Pull-Back (10.29s · 1080p) | High-Energy Dance & 360° Spin (10.29s · 1080p) |
| :---: | :---: |
| <a href="https://github.com/yifu54188-tech/MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM/releases/download/v1.0.0/demo_real_rem_10s_1080p.mp4"><img src="./assets/demo_real_rem_10s_1080p_preview.webp" width="320" alt="10s Close-Up to Full-Body Face-Locked 1080p Demo" /></a> | <a href="https://github.com/yifu54188-tech/MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM/releases/download/v1.0.0/demo_real_rem_dance_10s_1080p.mp4"><img src="./assets/demo_real_rem_dance_10s_1080p_preview.webp" width="320" alt="10s High-Energy Dance and 360 Spin Face-Locked 1080p Demo" /></a> |
| [▶ Full-Quality 1080p MP4 (14.2 MB)](https://github.com/yifu54188-tech/MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM/releases/download/v1.0.0/demo_real_rem_10s_1080p.mp4) | [▶ Full-Quality 1080p MP4 (18.0 MB)](https://github.com/yifu54188-tech/MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM/releases/download/v1.0.0/demo_real_rem_dance_10s_1080p.mp4) |

---

## System Requirements

- **GPU & Driver**: **NVIDIA RTX 30-series or newer** (Ampere `sm_80+`, Ada `sm_89+`, or Blackwell; **6GB+ VRAM** — required for `w4a8` / `mma_int8` kernels; GTX 10/16-series, RTX 20-series Turing, and AMD/Intel GPUs are not supported) with a **recent NVIDIA driver supporting CUDA 12.8+**. Keep **`>= 4.4 GiB` free VRAM** before starting renders (startup threshold on a 6GB GPU after closing heavy desktop apps such as animated wallpapers; the `5.36–5.60 GiB` figure in the table below reflects whole-GPU peak usage including OS/driver overhead).
- **System RAM**: **16GB+ RAM** (keep OS pagefile / swap enabled on 16GB hosts).
- **Disk Space**:
  - **Installed weights**: **~29.7 GiB** permanent disk space for the 5 required video weights (+ ~0.6 GiB if installing optional 1080p upscaler weights).
  - **NVMe / SSD `spill_dir`**: Fast **NVMe / SSD** directory with **`>= 15 GiB` free space** during inference.
  - **One-time base model conversion**: ~21 GiB raw `Sulphur-3` download + ~13–33 GiB temporary working space during initial INT4 quantization (supports `--temp-dir` on another drive and `--delete-source` to remove the 21 GiB source package automatically after conversion).
- **OS & Python**: Windows 10/11 or Linux (`x86_64`), **Python 3.10+**.

---

## Core Functions

| Module / Command | Purpose |
|---|---|
| `scripts/quantize_sulphur3_ref2va.py` | **INT4 Base Model Converter**: Converts `SulphurAI/Sulphur-3` Ref2VA-hybrid weights into Tela's native `INT4 (w4a4)` streaming format (~10.97 GiB) in ~100 seconds (pure NumPy, zero PyTorch dependency, automatic temp cleanup). |
| `python cli.py doctor` | **Full Environment Diagnostics**: Checks GPU architecture (`sm_80+`), free VRAM (`>= 4.4 GiB`), `spill_dir` SSD free space (`>= 15 GiB`), `tela` / `ffmpeg` binaries, all 5 video weights, all 4 upscaler weights, and optional upscaler Python packages (`torch` CUDA, `torchvision`, `spandrel`, `spandrel_extra_arches`, `facexlib`). |
| `python cli.py prep` | **Reference Image Preparation**: Automatically detects the face via offline RetinaFace / OpenCV to crop a clean head-and-neck anchor (`--crop-face`, falling back to `--bottom-ratio` if needed) so facial identity stays decoupled from full-body outfits, plus optional edge-preserving denoising (`--denoise-out`). |
| `python cli.py render` | **6GB/16GB Dual-Anchor Video Generation**: Renders 720p clips (`704x1216` portrait or `1216x704` landscape) with `Sulphur-3 Ref2VA INT4` + 4-step Ref2VA Turbo LoRA (`:1.0:branch` auto-attached) using `--ref` anchors (`<Picture 1>`, `<Picture 2>`). Supports **`--mode standard`** (cleanest) and **`--mode speed`** (`--spectral speed`), plus optional `--audio generate` (defaults to `--audio none`). |
| `python cli.py extract-tail` | **Clean Handoff Frame Extraction**: Extracts the tail frame for chaining; when `--back-frames N` is used to skip a closed-eye/blur frame, it automatically trims those trailing `N` frames from the source MP4 (preserving audio if present) so `stitch` stays frame-exact. |
| `python cli.py stitch` | **Seamless Multi-Clip Stitching**: Concatenates chained video clips via FFmpeg while automatically trimming duplicate seam frames (`trim=start_frame=1`). |
| `python cli.py upscale` | **Fast Streaming 1080p Stable Upscaler (~1 min per 5s clip)**: Constant-memory streaming upscaler combining **SPAN 2x**, **zero-phase Gaussian 5-point landmark smoothing**, **eye-distance adaptive face blending**, and **LAB color locking** (preserving iris, hair, and makeup colors, while losslessly copying source audio tracks if present). |

---

## Performance (RTX 3060 Laptop 6GB · 16GB RAM)

Measured at `704×1216` (`24fps`, `121 frames ≈ 5.2s`), 4-step Ref2VA Turbo LoRA, dual `--ref` anchors:

| Mode / Function | Execution Time | Whole-GPU Peak VRAM | Output |
|---|---:|---:|---|
| **Standard Render (`--mode standard`, default)** | **`~3m 33s – 3m 42s`** / 5.2s clip | `5.36 GiB` | `704×1216` 24fps MP4 (cleanest detail) |
| **Speed Render (`--mode speed`)** | **`~2m 35s – 2m 45s`** / 5.2s clip | `5.37 GiB` | `704×1216` 24fps MP4 (~1 min faster per clip) |
| **25.6s Chained Long Video (5 × 5s clips)** | **`~18m 34s`** GPU total | `5.60 GiB` | `704×1216` 25.6s seamless MP4 |
| **Streaming 1080p Stable Upscale (`upscale`)** | **`~64 s`** / 5.2s clip | `< 4.5 GiB` | `1080×1866` 24fps MP4 (O(1) RAM, arbitrary length) |

---

## Quick Start

### 1. Clone Repository & Install Python Dependencies
```bash
git clone https://github.com/yifu54188-tech/MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM.git
cd MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM
pip install -r requirements.txt
```
*(Optional — only required if you want to run `python cli.py upscale` for 1080p upscaling)*:
```bash
# Install matching CUDA PyTorch + torchvision first (e.g. CUDA 12.8), then upscaler packages:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install spandrel spandrel-extra-arches facexlib
```

### 2. Download Prebuilt `tela` Runtime & FFmpeg
1. **Tela (no compiling needed)**: Download the latest prebuilt archive (`tela-windows-x86_64-cu128.zip` or `tela-linux-x86_64-cu128.tar.gz`) directly from **[`sfumato-ai/tela` Releases](https://github.com/sfumato-ai/tela/releases/latest)**, extract it, and either add `tela` to `PATH` or set `tela_bin` in `config.json` in Step 4 (pass `--tela /path/to/tela` during Step 3b conversion if not on `PATH`).
2. **FFmpeg**: Ensure `ffmpeg` and `ffprobe` are on `PATH` (or configure paths in `config.json`).

### 3. Download Weights & Directory Layout
Place the weights matching the default `config.example.json` layout below:

```text
models/
├── tela/
│   ├── diffusion_models/
│   │   └── minimax-h3-sulphur3-ref2va-int4.safetensors          # Converted in Step 3b (~10.97 GiB)
│   ├── text_encoders/
│   │   └── qwen3vl_32b_minimax_h3_int4.safetensors              # ~13.71 GiB
│   ├── vae/
│   │   ├── minimax_h3_video_vae_int8_convrot.safetensors        # ~2.62 GiB
│   │   └── minimax_h3_audio_vae_fp32.safetensors                # ~0.56 GiB
│   └── loras/
│       └── minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors  # ~1.82 GiB
├── upscale_models/                                              # Optional (for `upscale`)
│   └── 2xNomosUni_span_multijpg_ldl.safetensors                 # ~9 MB (.safetensors or .pth)
└── facerestore_models/                                          # Optional (for `upscale`)
    ├── codeformer.pth                                           # ~377 MB
    ├── detection_Resnet50_Final.pth                             # ~104 MB
    └── parsing_parsenet.pth                                     # ~81 MB
```

#### Direct Official Download Links
- **Core Video Generation Weights (Required, ~29.7 GiB after conversion)**:
  - **Uncensored Base Source (`~21 GiB`, convert in Step 3b)**: [`Sulphur-3_Ref2VA-hybrid_mid_int8_convrot_keepB0-1-49.safetensors`](https://huggingface.co/SulphurAI/Sulphur-3/resolve/main/experimental/Sulphur-3_Ref2VA-hybrid_mid_int8_convrot_keepB0-1-49.safetensors) (`SulphurAI/Sulphur-3`)
  - **Text Encoder (`text_encoders/`)**: [`qwen3vl_32b_minimax_h3_int4.safetensors`](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4/resolve/main/text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors) (`sfumato-ai/MiniMax-H3-INT4` — *pure feature extractor with no keyword refusal filtering*)
  - **Video VAE (`vae/`)**: [`minimax_h3_video_vae_int8_convrot.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_int8_convrot.safetensors) (`Comfy-Org/MiniMax-H3`)
  - **Audio VAE (`vae/`)**: [`minimax_h3_audio_vae_fp32.safetensors`](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors) (`Comfy-Org/MiniMax-H3`)
  - **4-Step Ref2V Turbo LoRA (`loras/`)**: [`minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors`](https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors) (`lightx2v/Minimax-h3-Turbo` — *step-distillation LoRA; preserves `Sulphur-3`'s full uncensored generation capability*)
- **1080p Stable Upscaler Weights (Optional, ~0.6 GiB)**:
  - **SPAN 2x (`upscale_models/`)**: [`2xNomosUni_span_multijpg_ldl.safetensors`](https://huggingface.co/Phips/2xNomosUni_span_multijpg_ldl/resolve/main/2xNomosUni_span_multijpg_ldl.safetensors) (`Phips/2xNomosUni_span_multijpg_ldl`)
  - **CodeFormer (`facerestore_models/`)**: [`codeformer.pth`](https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth) (`sczhou/CodeFormer`)
  - **RetinaFace (`facerestore_models/`)**: [`detection_Resnet50_Final.pth`](https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_Resnet50_Final.pth) (`xinntao/facexlib`)
  - **ParseNet (`facerestore_models/`)**: [`parsing_parsenet.pth`](https://github.com/xinntao/facexlib/releases/download/v0.2.2/parsing_parsenet.pth) (`xinntao/facexlib`)

> **Resumable Download Tip:** For multi-GB weights, use `pip install -U huggingface_hub` and `hf download`. Because upstream repositories use different folder structures (e.g. `MiniMax-H3-INT4` includes the `text_encoders/` subfolder while `Minimax-h3-Turbo` stores the LoRA at the repo root, requiring `--local-dir ./models/tela/loras`), always verify final file paths against the `models/` tree above:
> ```bash
> hf download sfumato-ai/MiniMax-H3-INT4 text_encoders/qwen3vl_32b_minimax_h3_int4.safetensors --local-dir ./models/tela
> hf download lightx2v/Minimax-h3-Turbo minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors --local-dir ./models/tela/loras
> ```

#### 3b. Convert Uncensored Sulphur-3 Base Model to Tela INT4
*(No PyTorch required; if `tela` is not on `PATH`, pass `--tela /path/to/tela`. Pass `--temp-dir <other_drive>` or `--delete-source` if disk space is tight)*:
```bash
python scripts/quantize_sulphur3_ref2va.py \
  --input Sulphur-3_Ref2VA-hybrid_mid_int8_convrot_keepB0-1-49.safetensors \
  --output ./models/tela/diffusion_models/minimax-h3-sulphur3-ref2va-int4.safetensors
```

### 4. Configure & Verify Setup
```bash
cp config.example.json config.json
# Point spill_dir in config.json to a fast NVMe/SSD directory with >= 15 GiB free
python cli.py doctor
# Confirm "ready_for_render": true (and "ready_for_upscale": true if upscaler packages & weights are installed)
```

### 5. Usage Examples & Workflow Guide

> **Shell Note for Windows Users:** Multi-line commands using `\` below are formatted for **Git Bash** / Linux / macOS. In Windows PowerShell, either replace trailing `\` with backtick `` ` `` or join each command onto a single line.

#### Input Reference Setup (`<Picture 1>` & `<Picture 2>`)
- **Recommended Dual-Image Setup** (close-up portrait `portrait.png` + full-body scene photo `fullbody.png` of the same character):
  - Run `prep --crop-face` on `portrait.png` (auto-detects the face via offline RetinaFace / OpenCV to crop from above the headwear down to the neck; on minimal headless OpenCV builds without face weights, it falls back to `--bottom-ratio 0.5625` for bust portraits — pass `--bottom-ratio 0.28` if cropping a full-body photo without face weights) to create `face_anchor.png` (`--ref` #1 = **`<Picture 1>`**, locks facial features & skin tone).
  - Pass `fullbody.png` as `--ref` #2 (**`<Picture 2>`**, locks full-body outfit & proportions) and as Clip 1's `--first-frame`.
- **Single-Image Setup** (when you only have one image `photo.png`):
  - Pass `--first-frame photo.png --ref photo.png` and reference only `<Picture 1>` in `--prompt`.
- **Prompt Rules**:
  - Write **English natural-language sentences** and **explicitly write `<Picture 1>` (and `<Picture 2>` when two `--ref` flags are passed)** inside `--prompt` so Qwen3-VL binds each reference slot accurately.

```bash
# 1) Auto-detect face & crop head-and-neck anchor (<Picture 1>)
python cli.py prep --input portrait.png --crop-face face_anchor.png

# 2) Render Clip 1 (0-5s; Standard mode; add --mode speed for Speed Edition)
python cli.py render \
  --first-frame fullbody.png \
  --ref face_anchor.png \
  --ref fullbody.png \
  --seed 20260001 \
  --prompt "Smooth continuous handheld smartphone video continuing seamlessly from the exact first frame. The exact woman from <Picture 1> and <Picture 2>, strictly keeping her identical facial features and fair porcelain skin tone from <Picture 1> and her full outfit from <Picture 2>, turns gracefully and walks two steps closer toward the camera with a warm natural smile. Bright even natural indoor daylight evenly illuminating her face, zero skin darkening, smooth fluid motion." \
  --out outputs/c1.mp4 \
  --tail-out outputs/c1_tail.png

# (Optional) If c1's very last frame caught a blink, step back 4 frames:
# This both updates c1_tail.png AND trims the trailing 4 frames off outputs/c1.mp4 automatically.
# python cli.py extract-tail outputs/c1.mp4 outputs/c1_tail.png --back-frames 4

# 3) Inspect c1_tail.png, then Chain Clip 2 (5-10s):
#    ONLY update --first-frame to c1_tail.png and increment --seed; keep both --ref anchors fixed!
python cli.py render \
  --first-frame outputs/c1_tail.png \
  --ref face_anchor.png \
  --ref fullbody.png \
  --seed 20260002 \
  --prompt "Smooth continuous handheld smartphone camera movement continuing seamlessly from the exact first frame. The exact woman from <Picture 1> and <Picture 2> sits gently on the edge of the bed while the camera orbits smoothly around her into a clean close-up as she looks into the lens and smiles. Bright even natural indoor daylight evenly illuminating her face, clean fair porcelain skin tone strictly matching <Picture 1>, zero skin darkening, smooth fluid motion." \
  --out outputs/c2.mp4 \
  --tail-out outputs/c2_tail.png

# 4) Seamlessly stitch clips (trims duplicate 1-frame seam on clips 2..N)
python cli.py stitch --clips outputs/c1.mp4 outputs/c2.mp4 --out outputs/final_10s.mp4

# 5) Optional: Fast streaming 1080p temporally stable & LAB color-locked upscale (~1 min per 5s)
python cli.py upscale outputs/final_10s.mp4 outputs/final_10s_1080p.mp4
```

#### Additional Parameter Notes
- **Why Clip-by-Clip Chaining**: Always check `cN_tail.png` before writing Clip `N+1`'s prompt so your next camera/motion description matches where the subject actually ended up, and increment `--seed` on each segment.
- **Aspect Ratio & Resolution**: Default `--size 704x1216` is vertical 720p (`9:16`). For landscape 720p (`16:9`), pass `--size 1216x704` (keep width and height multiples of `32`).
- **Audio**: Outputs are silent (`--audio none`) by default to minimize 6GB/16GB peak memory and support multi-clip `stitch` concatenation (`stitch` outputs video-only streams). Single clips rendered with `--audio generate` retain their audio track through both `extract-tail` and `upscale`.
- **Custom LoRAs on INT4**: INT4 checkpoints require `:branch` mode (e.g. `my_lora.safetensors:1.0:branch`); `cli.py render` automatically appends `:1.0:branch` if you pass a bare filename.

---

## Credits & Licenses
- Toolkit scripts: **MIT License**.
- Inference runtime: [`sfumato-ai/tela`](https://github.com/sfumato-ai/tela) (**BUSL-1.1**).
- Uncensored video model: [`SulphurAI/Sulphur-3`](https://huggingface.co/SulphurAI/Sulphur-3) (subject to upstream model license terms).
- Upscaling & restoration models: **SPAN**, **CodeFormer**, **facexlib**, **spandrel**.
