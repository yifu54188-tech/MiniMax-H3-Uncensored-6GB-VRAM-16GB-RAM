"""Multi-clip long-video chaining utilities (clean tail extraction + seamless stitching)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import List

import cv2

from .config import KitConfig


def extract_tail_frame(
    video_path: str | Path,
    out_png: str | Path,
    back_frames: int = 0,
    trim_source_video: bool = True,
    ffmpeg_bin: str = "ffmpeg",
) -> dict:
    """
    Extract the last frame (or N frames earlier to skip a closed-eye/motion-blur frame).

    When back_frames > 0 and trim_source_video=True, the source MP4 is also trimmed in-place
    to end at `selected_frame` so subsequent `stitch` concatenation never rewinds/repeats frames.
    """
    src = Path(video_path)
    dst = Path(out_png)
    dst.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(src))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    if total <= 0:
        cap.release()
        raise RuntimeError(f"Unable to read frames from {src}")

    back = max(0, back_frames)
    target_idx = max(0, total - 1 - back)
    cap.set(cv2.CAP_PROP_POS_FRAMES, target_idx)
    ok, frame = cap.read()
    if not ok:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        last_good = None
        idx = 0
        while True:
            ret, f = cap.read()
            if not ret:
                break
            last_good = f
            if idx == target_idx:
                break
            idx += 1
        frame = last_good
    cap.release()

    if frame is None:
        raise RuntimeError(f"Failed to decode frame {target_idx} from {src}")

    ok_enc, buf = cv2.imencode(".png", frame)
    if not ok_enc:
        raise RuntimeError("PNG encode failed")
    dst.write_bytes(buf.tobytes())

    trimmed = False
    if back > 0 and trim_source_video and target_idx + 1 < total:
        tmp_mp4 = src.with_name(f"._tmp_trim_{src.name}")
        # FFmpeg trim end_frame is exclusive (0-indexed), so target_idx + 1 keeps frames 0..target_idx
        # Trim video to frames 0..target_idx and trim optional audio track cleanly to matching duration
        trim_dur = (target_idx + 1) / float(fps)
        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-vf",
            f"trim=start_frame=0:end_frame={target_idx + 1},setpts=N/({fps:.6f}*TB)",
            "-af",
            f"atrim=start=0:end={trim_dur:.6f},asetpts=PTS-STARTPTS",
            "-map",
            "0:v:0",
            "-map",
            "0:a?",
            "-r",
            f"{fps:.6f}",
            "-c:v",
            "libx264",
            "-crf",
            "15",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(tmp_mp4),
        ]
        rc = subprocess.call(cmd)
        if rc != 0 or not tmp_mp4.is_file():
            tmp_mp4.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to trim trailing {back} frames from {src} (ffmpeg rc={rc})")
        os.replace(tmp_mp4, src)
        trimmed = True

    return {
        "video": str(src),
        "output": str(dst),
        "orig_total_frames": total,
        "selected_frame": target_idx,
        "source_video_trimmed": trimmed,
        "new_total_frames": (target_idx + 1) if trimmed else total,
        "fps": fps,
    }


def stitch_clips_seamless(
    cfg: KitConfig,
    clips: List[str | Path],
    output_mp4: str | Path,
    crf: int = 16,
    trim_duplicate_first_frame: bool = True,
) -> dict:
    """Concatenate chained clips while trimming the 1-frame duplicate seam on clips 2..N."""
    if len(clips) < 2:
        raise ValueError("Provide at least 2 clips to stitch.")

    out_path = Path(output_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    first_info = probe_video(cfg, clips[0])
    fps = first_info["fps"] or 24.0

    cmd = [cfg.ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
    for c in clips:
        cmd.extend(["-i", str(c)])

    filters = []
    labels = []
    for i in range(len(clips)):
        if i == 0 or not trim_duplicate_first_frame:
            filters.append(f"[{i}:v]setpts=N/({fps:.6f}*TB)[v{i}]")
        else:
            filters.append(f"[{i}:v]trim=start_frame=1,setpts=N/({fps:.6f}*TB)[v{i}]")
        labels.append(f"[v{i}]")
    filter_complex = ";".join(filters) + ";" + "".join(labels) + f"concat=n={len(clips)}:v=1:a=0[v]"

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-r",
            f"{fps:.6f}",
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
    )
    rc = subprocess.call(cmd)
    if rc != 0:
        raise RuntimeError(f"ffmpeg stitch failed with exit code {rc}")

    return {
        "rc": rc,
        "clips": [str(c) for c in clips],
        "output": str(out_path),
        "size_bytes": out_path.stat().st_size,
    }


def probe_video(cfg: KitConfig, video_path: str | Path) -> dict:
    p = Path(video_path)
    cap = cv2.VideoCapture(str(p))
    info = {
        "path": str(p),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": round(cap.get(cv2.CAP_PROP_FPS) or 0.0, 3),
        "frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if p.is_file() else 0.0,
    }
    cap.release()
    info["duration_sec"] = round(info["frames"] / info["fps"], 2) if info["fps"] > 0 else 0.0
    return info
