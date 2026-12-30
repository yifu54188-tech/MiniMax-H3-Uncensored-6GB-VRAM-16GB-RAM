"""Single-clip Uncensored MiniMax H3 (Sulphur-3 Ref2VA) renderer backed by sfumato-ai/tela."""
from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from .config import KitConfig


@dataclass
class RenderRequest:
    first_frame: str
    prompt: str
    output: str
    refs: List[str] = field(default_factory=list)
    checkpoint: Optional[str] = None
    lora: Optional[str] = None
    speed_mode: str = "standard"  # "standard" | "speed" (--spectral speed)
    steps: int = 4
    cfg_scale: float = 1.0
    shift: str = "6/3"
    sampler: str = "euler"
    frames: int = 121
    size: str = "704x1216"
    seed: int = 20260001
    audio: str = "none"
    vram_budget: Optional[str] = None
    ram_budget: Optional[str] = None


def normalize_lora_spec(lora_spec: Optional[str], checkpoint: str) -> str:
    """Auto-append `:1.0:branch` (or `:branch`) when mounting LoRAs onto INT4 checkpoints."""
    if not lora_spec or lora_spec.strip().lower() == "none":
        return "none"
    spec = lora_spec.strip()
    is_int4 = "int4" in checkpoint.lower() or "nvfp4" in checkpoint.lower()
    if not is_int4:
        return spec

    # Avoid splitting Windows drive letters like C:\path\lora.safetensors
    tail = spec[2:] if (len(spec) > 2 and spec[1] == ":" and spec[0].isalpha()) else spec
    parts = tail.split(":")
    if len(parts) == 1:
        return f"{spec}:1.0:branch"
    if len(parts) == 2:
        last = parts[1].lower()
        if last in ("branch", "fold", "ref"):
            return f"{spec[:-len(parts[1])-1]}:1.0:{last}"
        return f"{spec}:branch"
    return spec


def build_render_command(cfg: KitConfig, req: RenderRequest) -> List[str]:
    ckpt = req.checkpoint or cfg.default_checkpoint
    raw_lora = req.lora if req.lora is not None else cfg.default_lora
    lora = normalize_lora_spec(raw_lora, ckpt)
    vram = req.vram_budget or cfg.vram_budget
    ram = req.ram_budget or cfg.ram_budget

    cmd = [
        cfg.tela_bin,
        "render",
        "--checkpoint",
        ckpt,
        "--quant",
        "dit=w4a8",
        "--quant",
        "text=w4a8",
        "--quant",
        "vae-video-dec=int4",
        "--spark",
        "on",
    ]
    if req.speed_mode == "speed":
        cmd.extend(["--spectral", "speed"])

    cmd.extend(["--lora", "none"])
    if lora != "none":
        cmd.extend(["--lora", lora])

    cmd.extend(
        [
            "--sampler",
            req.sampler,
            "--cfg",
            str(req.cfg_scale),
            "--shift",
            req.shift,
            "--steps",
            str(req.steps),
            "--first-frame",
            str(req.first_frame),
        ]
    )

    for ref_path in req.refs:
        if ref_path:
            cmd.extend(["--ref", str(ref_path)])

    cmd.extend(
        [
            "--frames",
            str(req.frames),
            "--size",
            req.size,
            "--audio",
            req.audio,
            "--seed",
            str(req.seed),
            "--vram-budget",
            vram,
            "--ram-budget",
            ram,
            "--spill-dir",
            str(cfg.spill_dir),
            "--preview",
            "off",
            "--offline",
            "--prompt",
            req.prompt,
            "-o",
            str(req.output),
        ]
    )
    return cmd


def run_render(
    cfg: KitConfig,
    req: RenderRequest,
    on_log: Optional[Callable[[str], None]] = None,
) -> dict:
    out_path = Path(req.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_render_command(cfg, req)
    env = cfg.build_tela_env()

    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    lines: List[str] = []
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip("\r\n")
        lines.append(line)
        if on_log:
            on_log(line)
    rc = proc.wait()
    elapsed = time.time() - t0
    return {
        "rc": rc,
        "elapsed_sec": round(elapsed, 2),
        "output": str(out_path),
        "exists": out_path.is_file(),
        "command": cmd,
        "log_tail": lines[-25:],
    }
