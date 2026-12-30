#!/usr/bin/env python3
"""Unified CLI for MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM."""
from __future__ import annotations

import argparse
import json
import sys

from h3kit.chain import extract_tail_frame, stitch_clips_seamless
from h3kit.config import doctor_report, load_config
from h3kit.prep import crop_face_anchor, denoise_reference_image
from h3kit.renderer import RenderRequest, run_render
from h3kit.upscaler import upscale_video_stable


def main() -> int:
    ap = argparse.ArgumentParser(
        prog="h3kit",
        description="MiniMax-H3-Uncensored-6GB-VRAM-16GB-RAM: Uncensored Sulphur-3 H3 on 6GB VRAM & 16GB RAM CLI",
    )
    ap.add_argument("--config", default=None, help="Path to config.json (defaults to ./config.json)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # doctor
    sub.add_parser("doctor", help="Check GPU architecture, free VRAM, spill disk, binaries, and all weights")

    # prep
    p_prep = sub.add_parser("prep", help="Prepare reference images (auto face-detected neck-up crop & optional denoise)")
    p_prep.add_argument("--input", required=True, help="Source portrait or full-body image")
    p_prep.add_argument("--crop-face", default=None, help="Output path for neck-up face anchor PNG (<Picture 1>)")
    p_prep.add_argument("--bottom-ratio", type=float, default=0.5625, help="Fallback vertical crop ratio when --no-auto-detect is set or face detection misses")
    p_prep.add_argument("--no-auto-detect", action="store_true", help="Disable automatic OpenCV face detection and use --bottom-ratio directly")
    p_prep.add_argument("--denoise-out", default=None, help="Output path for edge-preserving denoised PNG")
    p_prep.add_argument("--nlm-h", type=float, default=6.0, help="NLM denoise strength (default 6.0)")

    # render
    p_ren = sub.add_parser("render", help="Render a single Uncensored Sulphur-3 Ref2VA clip")
    p_ren.add_argument("--first-frame", required=True, help="First frame image (scene start or previous clip tail)")
    p_ren.add_argument("--ref", action="append", default=[], help="Reference anchor image (repeatable: 1st = <Picture 1>, 2nd = <Picture 2>)")
    p_ren.add_argument("--prompt", required=True, help="English prompt text (reference <Picture 1> / <Picture 2> explicitly)")
    p_ren.add_argument("--out", required=True, help="Output MP4 path")
    p_ren.add_argument("--tail-out", default=None, help="Optional PNG path to auto-extract clean tail frame")
    p_ren.add_argument("--back-frames", type=int, default=0, help="Step back N frames when extracting tail (also trims those trailing N frames from --out)")
    p_ren.add_argument("--no-trim-video", action="store_true", help="Do not trim trailing --back-frames from --out MP4")
    p_ren.add_argument("--mode", choices=["standard", "speed"], default="standard", help="standard (cleanest) or speed (--spectral speed)")
    p_ren.add_argument("--audio", choices=["none", "generate", "forced"], default="none", help="Audio generation mode (default: none for lowest memory & seamless stitching)")
    p_ren.add_argument("--checkpoint", default=None)
    p_ren.add_argument("--lora", default=None, help="Turbo LoRA filename (`:1.0:branch` is auto-appended on INT4 checkpoints if omitted)")
    p_ren.add_argument("--frames", type=int, default=121)
    p_ren.add_argument("--size", default="704x1216", help="WxH (multiples of 32; 704x1216 portrait or 1216x704 landscape)")
    p_ren.add_argument("--seed", type=int, default=20260001)
    p_ren.add_argument("--steps", type=int, default=4)

    # extract-tail
    p_tail = sub.add_parser("extract-tail", help="Extract last (or N-frames-earlier open-eye) frame and align clip tail")
    p_tail.add_argument("video", help="Input MP4 path")
    p_tail.add_argument("output", help="Output PNG path")
    p_tail.add_argument("--back-frames", type=int, default=0, help="Step back N frames from end (trims trailing N frames from video unless --no-trim-video)")
    p_tail.add_argument("--no-trim-video", action="store_true", help="Extract PNG only without trimming trailing frames from the MP4")

    # stitch
    p_st = sub.add_parser("stitch", help="Seamlessly stitch chained clips (trims 1-frame duplicate seams)")
    p_st.add_argument("--clips", nargs="+", required=True, help="Ordered list of clip MP4 paths")
    p_st.add_argument("--out", required=True, help="Stitched output MP4 path")
    p_st.add_argument("--crf", type=int, default=16)

    # upscale
    p_up = sub.add_parser("upscale", help="Run 1-minute 1080p temporally stable LAB color-locked upscaler")
    p_up.add_argument("input", help="Input 720p MP4 path")
    p_up.add_argument("output", nargs="?", default=None, help="Output 1080p MP4 path")
    p_up.add_argument("--short-edge", type=int, default=1080)
    p_up.add_argument("--w", type=float, default=None, help="CodeFormer fidelity weight (default 0.78)")
    p_up.add_argument("--sigma", type=float, default=None, help="Landmark Gaussian smoothing sigma (default 1.6)")
    p_up.add_argument("--no-face", action="store_true", help="SPAN 2x only (skip CodeFormer)")

    args = ap.parse_args()
    cfg = load_config(args.config)

    if args.cmd == "doctor":
        print(json.dumps(doctor_report(cfg), indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "prep":
        res = {}
        if args.crop_face:
            res["face_crop"] = crop_face_anchor(
                args.input,
                args.crop_face,
                bottom_ratio=args.bottom_ratio,
                auto_detect=not args.no_auto_detect,
                facerestore_dir=cfg.facerestore_dir,
            )
        if args.denoise_out:
            res["denoise"] = denoise_reference_image(args.input, args.denoise_out, nlm_h=args.nlm_h)
        if not res:
            print("Specify --crop-face and/or --denoise-out.", file=sys.stderr)
            return 2
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "render":
        req = RenderRequest(
            first_frame=args.first_frame,
            refs=args.ref,
            prompt=args.prompt,
            output=args.out,
            checkpoint=args.checkpoint,
            lora=args.lora,
            speed_mode=args.mode,
            steps=args.steps,
            frames=args.frames,
            size=args.size,
            seed=args.seed,
            audio=args.audio,
        )
        res = run_render(cfg, req, on_log=lambda line: print(line, flush=True))
        if res["rc"] == 0 and args.tail_out:
            res["tail"] = extract_tail_frame(
                args.out,
                args.tail_out,
                back_frames=args.back_frames,
                trim_source_video=not args.no_trim_video,
                ffmpeg_bin=cfg.ffmpeg_bin,
            )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return int(res["rc"])

    if args.cmd == "extract-tail":
        res = extract_tail_frame(
            args.video,
            args.output,
            back_frames=args.back_frames,
            trim_source_video=not args.no_trim_video,
            ffmpeg_bin=cfg.ffmpeg_bin,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "stitch":
        res = stitch_clips_seamless(cfg, args.clips, args.out, crf=args.crf)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "upscale":
        res = upscale_video_stable(
            cfg,
            args.input,
            args.output,
            short_edge=args.short_edge,
            w_fidelity=args.w,
            sigma=args.sigma,
            no_face=args.no_face,
            on_progress=lambda cur, tot, msg: print(f"[{cur}/{tot}] {msg}", flush=True),
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
