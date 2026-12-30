"""Portable configuration loader and hardware diagnostics."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class KitConfig:
    tela_bin: str = "tela"
    tela_models_dir: str = "./models/tela"
    tela_cache_dir: str = "./cache/tela"
    spill_dir: str = "./spill"
    output_dir: str = "./outputs"
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    default_checkpoint: str = "minimax-h3-sulphur3-ref2va-int4.safetensors"
    default_lora: str = "minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors:1.0:branch"
    vram_budget: str = "5gb"
    ram_budget: str = "8gb"
    default_size: str = "704x1216"
    default_frames: int = 121
    upscaler_span_path: str = "./models/upscale_models/2xNomosUni_span_multijpg_ldl.safetensors"
    facerestore_dir: str = "./models/facerestore_models"
    codeformer_weight: float = 0.78
    landmark_sigma: float = 1.6

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def build_tela_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        Path(self.spill_dir).mkdir(parents=True, exist_ok=True)
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        env.update(
            {
                "TELA_MODELS": str(Path(self.tela_models_dir)),
                "TELA_CACHE": str(Path(self.tela_cache_dir)),
                "TELA_SPILL_DIR": str(Path(self.spill_dir)),
                "TELA_OUTPUT_DIR": str(Path(self.output_dir)),
                "TELA_FFMPEG": self.ffmpeg_bin,
                "TELA_FFPROBE": self.ffprobe_bin,
                "TELA_OVERWRITE": "1",
                "TELA_OFFLINE": "1",
            }
        )
        return env


def _resolve_bin(name_or_path: str) -> Optional[str]:
    p = Path(name_or_path)
    if p.is_file():
        return str(p)
    return shutil.which(name_or_path)


def resolve_span_upscaler_path(configured_path: str | Path) -> Path:
    """Resolve SPAN 2x weight supporting either .safetensors or .pth transparently."""
    p = Path(configured_path)
    if p.is_file():
        return p
    alt_ext = ".pth" if p.suffix.lower() == ".safetensors" else ".safetensors"
    alt = p.with_suffix(alt_ext)
    if alt.is_file():
        return alt
    return p


def load_config(config_path: Optional[str | Path] = None) -> KitConfig:
    cfg = KitConfig()
    candidates = []
    if config_path:
        candidates.append(Path(config_path))
    else:
        candidates.append(REPO_ROOT / "config.json")
        candidates.append(REPO_ROOT / "config.example.json")

    for path in candidates:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            for k, v in data.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
            break

    env_map = {
        "H3KIT_TELA_BIN": "tela_bin",
        "TELA_MODELS": "tela_models_dir",
        "TELA_CACHE": "tela_cache_dir",
        "TELA_SPILL_DIR": "spill_dir",
        "TELA_OUTPUT_DIR": "output_dir",
        "H3KIT_FFMPEG": "ffmpeg_bin",
        "H3KIT_FFPROBE": "ffprobe_bin",
        "H3KIT_UPSCALER_SPAN": "upscaler_span_path",
        "H3KIT_FACERESTORE_DIR": "facerestore_dir",
        "H3KIT_VRAM_BUDGET": "vram_budget",
        "H3KIT_RAM_BUDGET": "ram_budget",
    }
    for env_key, field_name in env_map.items():
        if os.environ.get(env_key):
            setattr(cfg, field_name, os.environ[env_key])

    return cfg


def save_config(cfg: KitConfig, config_path: Optional[str | Path] = None) -> Path:
    dst = Path(config_path) if config_path else (REPO_ROOT / "config.json")
    dst.write_text(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return dst


def query_gpu_info() -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,compute_cap,memory.total,memory.used,memory.free",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            timeout=5,
            text=True,
        ).strip()
        if not out:
            return {"available": False}
        name, cap, total, used, free = [x.strip() for x in out.splitlines()[0].split(",")]
        major_minor = [int(x) for x in cap.split(".")] if "." in cap else [0, 0]
        ampere_or_newer = (major_minor[0] > 8) or (major_minor[0] == 8 and major_minor[1] >= 0)
        free_mib = int(float(free))
        return {
            "available": True,
            "name": name,
            "compute_capability": cap,
            "ampere_sm80_or_newer": ampere_or_newer,
            "vram_total_mib": int(float(total)),
            "vram_used_mib": int(float(used)),
            "vram_free_mib": free_mib,
            "vram_free_ok_for_5gb_budget": free_mib >= 4400,
        }
    except Exception:
        return {"available": False}


def check_upscale_python_packages() -> Dict[str, bool]:
    """Fast zero-import spec check for optional 1080p upscaler Python dependencies."""
    pkg_names = ("torch", "torchvision", "spandrel", "spandrel_extra_arches", "facexlib")
    result: Dict[str, bool] = {}
    torch_spec = None
    for name in pkg_names:
        try:
            spec = importlib.util.find_spec(name)
        except (ModuleNotFoundError, ValueError):
            spec = None
        result[name] = spec is not None
        if name == "torch":
            torch_spec = spec

    torch_cuda_build = False
    if torch_spec is not None and torch_spec.origin:
        ver_file = Path(torch_spec.origin).parent / "version.py"
        if ver_file.is_file():
            try:
                ns: Dict[str, Any] = {}
                exec(ver_file.read_text(encoding="utf-8", errors="ignore"), ns)
                torch_cuda_build = bool(ns.get("cuda"))
            except Exception:
                torch_cuda_build = True
        else:
            torch_cuda_build = True
    result["torch_cuda_build"] = torch_cuda_build
    return result


def doctor_report(cfg: KitConfig) -> Dict[str, Any]:
    models_root = Path(cfg.tela_models_dir)
    ckpt_name = cfg.default_checkpoint
    lora_file = cfg.default_lora.split(":")[0] if cfg.default_lora else ""

    ckpt_path = models_root / "diffusion_models" / ckpt_name
    te_path = models_root / "text_encoders" / "qwen3vl_32b_minimax_h3_int4.safetensors"
    vvae_path = models_root / "vae" / "minimax_h3_video_vae_int8_convrot.safetensors"
    avae_path = models_root / "vae" / "minimax_h3_audio_vae_fp32.safetensors"
    lora_path = (models_root / "loras" / lora_file) if lora_file else Path("")

    span_path = resolve_span_upscaler_path(cfg.upscaler_span_path)
    fr_dir = Path(cfg.facerestore_dir)
    cf_path = fr_dir / "codeformer.pth"
    det_path = fr_dir / "detection_Resnet50_Final.pth"
    parse_path = fr_dir / "parsing_parsenet.pth"

    spill_target = Path(cfg.spill_dir)
    probe_dir = spill_target if spill_target.exists() else Path(".")
    try:
        spill_free_gib = round(shutil.disk_usage(probe_dir).free / (1024 ** 3), 2)
    except Exception:
        spill_free_gib = 0.0

    gpu = query_gpu_info()
    tela_bin = _resolve_bin(cfg.tela_bin)
    ffmpeg_bin = _resolve_bin(cfg.ffmpeg_bin)
    ffprobe_bin = _resolve_bin(cfg.ffprobe_bin)

    video_weights = {
        "checkpoint": {"path": str(ckpt_path), "exists": ckpt_path.is_file()},
        "text_encoder": {"path": str(te_path), "exists": te_path.is_file()},
        "video_vae": {"path": str(vvae_path), "exists": vvae_path.is_file()},
        "audio_vae": {"path": str(avae_path), "exists": avae_path.is_file()},
        "turbo_lora": {"path": str(lora_path), "exists": bool(lora_file) and lora_path.is_file()},
    }
    upscale_weights = {
        "span_2x": {"path": str(span_path), "exists": span_path.is_file()},
        "codeformer": {"path": str(cf_path), "exists": cf_path.is_file()},
        "retinaface_det": {"path": str(det_path), "exists": det_path.is_file()},
        "parsenet": {"path": str(parse_path), "exists": parse_path.is_file()},
    }
    upscale_packages = check_upscale_python_packages()

    ready_for_render = bool(
        gpu.get("available")
        and gpu.get("ampere_sm80_or_newer")
        and gpu.get("vram_free_ok_for_5gb_budget")
        and tela_bin
        and ffmpeg_bin
        and spill_free_gib >= 15.0
        and all(v["exists"] for v in video_weights.values())
    )
    ready_for_upscale = bool(
        gpu.get("available")
        and ffmpeg_bin
        and all(v["exists"] for v in upscale_weights.values())
        and all(upscale_packages.values())
    )

    return {
        "ready_for_render": ready_for_render,
        "ready_for_upscale": ready_for_upscale,
        "gpu": gpu,
        "binaries": {
            "tela": tela_bin,
            "ffmpeg": ffmpeg_bin,
            "ffprobe": ffprobe_bin,
        },
        "spill_dir": {
            "path": str(spill_target),
            "free_gib": spill_free_gib,
            "space_ok_15gib": spill_free_gib >= 15.0,
        },
        "video_weights": video_weights,
        "upscale_weights": upscale_weights,
        "upscale_python_packages": upscale_packages,
        "budgets": {
            "vram_budget": cfg.vram_budget,
            "ram_budget": cfg.ram_budget,
        },
    }
