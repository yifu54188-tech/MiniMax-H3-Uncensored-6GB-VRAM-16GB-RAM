"""Reference image preparation helpers for dual-anchor face locking."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def measure_image_noise(img_rgb: np.ndarray) -> dict:
    """Measure flat-area sensor noise (p50) and high-frequency sharpness (Laplacian variance)."""
    h, w = img_rgb.shape[:2]
    if w != 704:
        im704 = cv2.resize(img_rgb, (704, max(1, int(h * 704 / w))), interpolation=cv2.INTER_AREA)
    else:
        im704 = img_rgb
    gray = cv2.cvtColor(im704, cv2.COLOR_RGB2GRAY).astype(np.float32)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    diff = np.abs(gray - cv2.GaussianBlur(gray, (3, 3), 0.8))
    return {
        "laplacian_var": round(lap_var, 1),
        "flat_noise_p50": round(float(np.percentile(diff, 50)), 3),
        "detail_p90": round(float(np.percentile(diff, 90)), 3),
    }


def _detect_primary_face(
    rgb: np.ndarray,
    facerestore_dir: Optional[str | Path] = None,
) -> Tuple[Optional[Tuple[int, int, int, int]], str]:
    """
    Detect primary face bounding box (x, y, w, h).
    1) Uses local offline RetinaFace (`detection_Resnet50_Final.pth`) if installed;
    2) Otherwise uses OpenCV `CascadeClassifier` if present in the local `cv2` build;
    3) Returns (None, "ratio_fallback") cleanly if neither is available or no face is detected.
    """
    h, w = rgb.shape[:2]

    # Tier 1: Local offline RetinaFace (facexlib) if weight already exists on disk (never triggers downloads)
    if facerestore_dir:
        det_pth = Path(facerestore_dir) / "detection_Resnet50_Final.pth"
        if det_pth.is_file():
            try:
                import torch
                from facexlib.detection import init_detection_model

                device = "cuda" if torch.cuda.is_available() else "cpu"
                det_net = init_detection_model("retinaface_resnet50", half=False, device=device, model_rootpath=str(facerestore_dir))
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                with torch.no_grad():
                    bboxes = det_net.detect_faces(bgr, 0.7)
                del det_net
                if bboxes is not None and len(bboxes) > 0:
                    valid = [b for b in bboxes if ((b[1] + b[3]) * 0.5) <= h * 0.75]
                    pick = max(valid if valid else bboxes, key=lambda b: float((b[2] - b[0]) * (b[3] - b[1])))
                    x0, y0, x1, y1 = [int(round(v)) for v in pick[:4]]
                    return (max(0, x0), max(0, y0), max(1, x1 - x0), max(1, y1 - y0)), "auto_retinaface"
            except Exception:
                pass

    # Tier 2: Standard OpenCV Haar CascadeClassifier (zero PyTorch needed)
    cascade_cls = getattr(cv2, "CascadeClassifier", None)
    cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", "")
    if cascade_cls is not None and cascade_dir:
        scale = min(1.0, 1024.0 / float(max(h, w)))
        small = cv2.resize(rgb, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1.0 else rgb
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
        for xml_name in ("haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml"):
            xml_path = Path(cascade_dir) / xml_name
            if not xml_path.is_file():
                continue
            try:
                det = cascade_cls(str(xml_path))
                min_sz = max(24, int(min(small.shape[:2]) * 0.06))
                boxes = det.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=5, minSize=(min_sz, min_sz))
                if len(boxes) > 0:
                    valid = [b for b in boxes if (b[1] + b[3] * 0.5) <= small.shape[0] * 0.75]
                    pick = max(valid if valid else boxes, key=lambda b: int(b[2]) * int(b[3]))
                    inv = 1.0 / scale
                    return (
                        int(round(pick[0] * inv)),
                        int(round(pick[1] * inv)),
                        int(round(pick[2] * inv)),
                        int(round(pick[3] * inv)),
                    ), "auto_opencv"
            except Exception:
                pass

    return None, "ratio_fallback"


def crop_face_anchor(
    src_path: str | Path,
    dst_path: str | Path,
    bottom_ratio: float = 0.5625,
    auto_detect: bool = True,
    facerestore_dir: Optional[str | Path] = None,
) -> dict:
    """
    Losslessly crop head, hair accessories, and neck as <Picture 1> while excluding chest/outfit.

    Automatically detects the face box (via offline RetinaFace or OpenCV Haar cascades) so both
    close-up portraits and full-body photos cut cleanly at the neck; falls back to `bottom_ratio`
    (default 0.5625 for bust portraits; use ~0.28 for full-body images when auto-detection is unavailable).
    """
    im = Image.open(src_path).convert("RGB")
    w, h = im.size
    rgb = np.array(im)

    method = "ratio_fallback"
    box = (0, 0, w, max(64, min(h, int(round(h * bottom_ratio)))))

    if auto_detect:
        face, det_method = _detect_primary_face(rgb, facerestore_dir=facerestore_dir)
        if face is not None:
            fx, fy, fw, fh = face
            # Leave generous headroom for tall headwear/halos and cut right at the neck above the chest
            y0 = max(0, int(round(fy - 1.35 * fh)))
            y1 = min(h, int(round(fy + 1.28 * fh)))
            crop_h = max(64, y1 - y0)
            if fw >= w * 0.25:
                x0, x1 = 0, w
            else:
                target_w = min(w, max(int(round(fw * 3.1)), crop_h))
                cx = fx + fw // 2
                x0 = max(0, min(w - target_w, cx - target_w // 2))
                x1 = min(w, x0 + target_w)
            box = (x0, y0, x1, y1)
            method = det_method

    cropped = im.crop(box)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cropped.save(dst, compress_level=1)
    return {
        "src": str(src_path),
        "dst": str(dst),
        "method": method,
        "orig_size": [w, h],
        "crop_box": list(box),
        "crop_size": [cropped.width, cropped.height],
    }


def denoise_reference_image(
    src_path: str | Path,
    dst_path: str | Path,
    nlm_h: float = 6.0,
    bilateral_sigma: float = 18.0,
) -> dict:
    """Gentle edge-preserving denoise to suppress synthetic CMOS grain in AI-generated 2K source photos."""
    rgb = np.array(Image.open(src_path).convert("RGB"))
    before = measure_image_noise(rgb)

    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    den = cv2.fastNlMeansDenoisingColored(
        bgr,
        None,
        h=nlm_h,
        hColor=nlm_h,
        templateWindowSize=7,
        searchWindowSize=21,
    )
    den = cv2.bilateralFilter(den, d=5, sigmaColor=bilateral_sigma, sigmaSpace=bilateral_sigma)
    out_rgb = cv2.cvtColor(den, cv2.COLOR_BGR2RGB)

    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out_rgb).save(dst, compress_level=1)
    after = measure_image_noise(out_rgb)
    return {
        "src": str(src_path),
        "dst": str(dst),
        "before": before,
        "after": after,
    }
