#!/usr/bin/env python3
"""
Convert SulphurAI/Sulphur-3 Ref2VA-hybrid INT8 ConvRot weights into Tela native INT4 (w4a4) format.

Zero PyTorch dependency: uses pure NumPy IEEE-754 round-to-nearest-even conversion to normalize
small non-ConvRot adaln_proj tensors to BF16 while streaming main blocks directly, then invokes
`tela quantize --format int4` to produce `minimax-h3-sulphur3-ref2va-int4.safetensors` (~10.97 GiB).

Usage:
  python scripts/quantize_sulphur3_ref2va.py \
    --input Sulphur-3_Ref2VA-hybrid_mid_int8_convrot_keepB0-1-49.safetensors \
    --output ./models/tela/diffusion_models/minimax-h3-sulphur3-ref2va-int4.safetensors \
    [--tela /path/to/tela] [--temp-dir /other_drive/tmp] [--delete-source]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def float32_to_bf16_bytes(arr_f32: np.ndarray) -> bytes:
    """Bit-exact IEEE-754 round-to-nearest-even float32 -> bfloat16 conversion using pure NumPy."""
    u32 = np.ascontiguousarray(arr_f32, dtype=np.float32).view(np.uint32)
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16 = np.where(
        nan_mask,
        (u32 >> np.uint32(16)) | np.uint32(0x0040),
        rounded >> np.uint32(16),
    ).astype(np.uint16)
    return bf16.tobytes()


def resolve_tela_binary(cli_arg: str) -> Optional[str]:
    """Resolve tela binary from --tela argument, H3KIT_TELA_BIN env, config.json, or system PATH."""
    candidates = [cli_arg]
    if os.environ.get("H3KIT_TELA_BIN"):
        candidates.append(os.environ["H3KIT_TELA_BIN"])
    cfg_file = REPO_ROOT / "config.json"
    if cfg_file.is_file():
        try:
            cfg_data = json.loads(cfg_file.read_text(encoding="utf-8"))
            if cfg_data.get("tela_bin"):
                candidates.append(str(cfg_data["tela_bin"]))
        except Exception:
            pass

    for cand in candidates:
        p = Path(cand)
        if p.is_file():
            return str(p)
        found = shutil.which(cand)
        if found:
            return found
    return None


def _same_filesystem(p1: Path, p2: Path) -> bool:
    try:
        return os.stat(p1).st_dev == os.stat(p2).st_dev
    except Exception:
        return p1.resolve().drive.lower() == p2.resolve().drive.lower()


def patch_non_convrot_i8_to_bf16(src: Path, dst: Path) -> int:
    with open(src, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    data_base = 8 + hdr_len

    meta = dict(hdr.pop("__metadata__", {}))
    qmeta = json.loads(meta.get("_quantization_metadata", "{}")) if "_quantization_metadata" in meta else {}
    qlayers = qmeta.get("layers", {})

    fix_weights = set()
    skip_keys = set()
    for k in list(hdr.keys()):
        if k.endswith(".weight_scale"):
            wk = k[:-6]
            sh = hdr[wk]["shape"]
            ln = wk[:-7] if wk.endswith(".weight") else wk
            lm = qlayers.get(ln, {})
            if len(sh) < 2 or sh[1] == 0 or sh[1] % 256 != 0 or not lm.get("convrot", False):
                fix_weights.add(wk)
                skip_keys.add(k)
                qlayers.pop(ln, None)

    if qmeta:
        qmeta["layers"] = qlayers
        meta["_quantization_metadata"] = json.dumps(qmeta)

    patched_bytes = {}
    with open(src, "rb") as f:
        for wk in sorted(fix_weights):
            sk = wk + "_scale"
            wi, si = hdr[wk], hdr[sk]
            f.seek(data_base + wi["data_offsets"][0])
            w_raw = f.read(wi["data_offsets"][1] - wi["data_offsets"][0])
            f.seek(data_base + si["data_offsets"][0])
            s_raw = f.read(si["data_offsets"][1] - si["data_offsets"][0])
            w_np = np.frombuffer(w_raw, dtype=np.int8).reshape(wi["shape"]).astype(np.float32)
            s_np = np.frombuffer(s_raw, dtype=np.float32).reshape(si["shape"])
            patched_bytes[wk] = float32_to_bf16_bytes(w_np * s_np)

    new_hdr = {"__metadata__": meta}
    ordered_keys = [k for k in hdr.keys() if k not in skip_keys]
    offset = 0
    for k in ordered_keys:
        if k in patched_bytes:
            sz = len(patched_bytes[k])
            new_hdr[k] = {"dtype": "BF16", "shape": hdr[k]["shape"], "data_offsets": [offset, offset + sz]}
            offset += sz
        else:
            info = hdr[k]
            sz = info["data_offsets"][1] - info["data_offsets"][0]
            new_hdr[k] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [offset, offset + sz]}
            offset += sz

    new_hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    pad = (-len(new_hdr_bytes)) % 8
    if pad:
        new_hdr_bytes += b" " * pad

    dst.parent.mkdir(parents=True, exist_ok=True)
    chunk = 16 * 1024 * 1024
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        fout.write(struct.pack("<Q", len(new_hdr_bytes)))
        fout.write(new_hdr_bytes)
        for k in ordered_keys:
            if k in patched_bytes:
                fout.write(patched_bytes[k])
            else:
                s0, s1 = hdr[k]["data_offsets"]
                rem = s1 - s0
                fin.seek(data_base + s0)
                while rem > 0:
                    buf = fin.read(min(chunk, rem))
                    if not buf:
                        raise EOFError(f"Unexpected EOF reading {k}")
                    fout.write(buf)
                    rem -= len(buf)
    return len(fix_weights)


def main() -> int:
    ap = argparse.ArgumentParser(description="Patch & quantize Sulphur-3 Ref2VA-hybrid into Tela INT4 (zero PyTorch needed)")
    ap.add_argument("--input", required=True, help="Path to Sulphur-3_Ref2VA-hybrid_mid_int8_convrot_keepB0-1-49.safetensors")
    ap.add_argument("--output", required=True, help="Destination path for minimax-h3-sulphur3-ref2va-int4.safetensors")
    ap.add_argument("--temp-dir", default=None, help="Directory for ~21 GiB temporary patched file (defaults to output directory)")
    ap.add_argument("--delete-source", action="store_true", help="Delete raw --input file right after Step 1 patching to save ~21 GiB disk space")
    ap.add_argument("--tela", default="tela", help="Path to tela binary (also checks config.json tela_bin and PATH)")
    ap.add_argument("--models-dir", default=None, help="Optional TELA_MODELS directory")
    ap.add_argument("--keep-temp", action="store_true", help="Do not delete temporary patched file after quantization")
    args = ap.parse_args()

    src = Path(args.input)
    if not src.is_file():
        print(f"Error: input file not found: {src}", file=sys.stderr)
        return 1

    tela_exe = resolve_tela_binary(args.tela)
    if not tela_exe:
        print(
            f"Error: tela executable not found (checked '{args.tela}', config.json, and PATH). "
            "Add tela to PATH or pass --tela /path/to/tela(.exe) before running conversion.",
            file=sys.stderr,
        )
        return 1

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(args.temp_dir) if args.temp_dir else out.parent
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_fixed = tmp_dir / f"_tmp_patched_{src.name}"

    free_tmp_gib = shutil.disk_usage(tmp_dir).free / (1024 ** 3)
    free_out_gib = shutil.disk_usage(out.parent).free / (1024 ** 3)
    needed_same_fs = 13.0 if args.delete_source else 33.0
    if _same_filesystem(tmp_dir, out.parent) and free_out_gib < needed_same_fs:
        print(
            f"[WARN] Low disk space on {out.parent}: {free_out_gib:.1f} GiB free "
            f"(~{needed_same_fs:.0f} GiB recommended; pass --temp-dir on another drive or --delete-source).",
            file=sys.stderr,
        )
    elif free_tmp_gib < 22.0:
        print(f"[WARN] Low disk space on temp dir {tmp_dir}: {free_tmp_gib:.1f} GiB free (~22 GiB needed).", file=sys.stderr)

    rc = 1
    try:
        t0 = time.time()
        print(f"[1/2] Patching non-ConvRot INT8 layers -> BF16: {src.name}", flush=True)
        n_patched = patch_non_convrot_i8_to_bf16(src, tmp_fixed)
        print(f"      Patched {n_patched} tensors in {time.time() - t0:.1f}s -> {tmp_fixed}", flush=True)

        if args.delete_source and tmp_fixed.is_file() and tmp_fixed.stat().st_size > 15_000_000_000:
            src.unlink(missing_ok=True)
            print(f"      Deleted raw input {src.name} (--delete-source) to reclaim disk space.", flush=True)

        cmd = [tela_exe, "quantize", "--in", str(tmp_fixed), "-o", str(out), "--format", "int4"]
        if args.models_dir:
            cmd.extend(["--models", args.models_dir])

        print(f"[2/2] Running: {' '.join(cmd)}", flush=True)
        t1 = time.time()
        rc = subprocess.call(cmd)
        print(f"      tela quantize finished in {time.time() - t1:.1f}s (exit={rc})", flush=True)
    finally:
        if not args.keep_temp and tmp_fixed.exists():
            tmp_fixed.unlink(missing_ok=True)

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
