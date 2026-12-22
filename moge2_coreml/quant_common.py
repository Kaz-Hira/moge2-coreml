"""Common utilities for model compression, calibration, and depth evaluation."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hf_model: str
    height: int   # Portrait input height
    width: int
    tokens: int
    description: str


# Token counts and grids match the encoder grid formula:
#   base_w = round(sqrt(tokens*aspect)), base_h = round(sqrt(tokens/aspect))
# M1: 392x518 uses tokens=1200 (internal 30x40 grid). M3: 434x322 uses 713 = 31x23.
# M2: Same aspect ratio as M1 (518/392) with tokens=400 -> 23x17 grid -> portrait input 322x238 (long side 322 px).
MODELS = {
    "M1": ModelSpec("M1", "Ruicheng/moge-2-vitl", 518, 392, 1200, "ViT-L 392x518"),
    "M2": ModelSpec("M2", "Ruicheng/moge-2-vitl", 322, 238, 400, "ViT-L 400 tokens (long side 322 px)"),
    "M3": ModelSpec("M3", "Ruicheng/moge-2-vits-normal", 434, 322, 713, "ViT-S 434x322"),
}


def preprocess(rgb, height, width):
    """Resize image (uint8 HWC) with bicubic to (height, width) and convert to [1,3,H,W] float32 (0..1)."""
    pixels = np.asarray(Image.fromarray(rgb).resize((width, height), Image.Resampling.BICUBIC))
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32) / 255


def portrait_samples(dataset):
    """Indices of samples in ARKitScenes (upright=True) that are portrait (odd turns)."""
    from moge2_coreml.eval.arkitscenes_upright import ROTATIONS
    return [i for i, (vid, _) in enumerate(dataset.samples)
            if ROTATIONS[dataset.directions.get(vid, "Up")] % 2 == 1]


def pick_evenly(items, count):
    if len(items) < count:
        raise ValueError(f"{len(items)} < {count}")
    return [items[i] for i in np.linspace(0, len(items) - 1, count).round().astype(int)]


def calibration_inputs(root, exclude_videos, height, width, count=64):
    """Take `count` wide images from ARKitScenes Validation videos not used in evaluation (portrait Left).

    Does not overlap at the video level with the 50 evaluation images (8 videos in selection.json).
    """
    import csv
    root = Path(root)
    with (root / "upsampling/metadata.csv").open() as stream:
        directions = {row["video_id"]: row["sky_direction"] for row in csv.DictReader(stream)}
    videos = sorted(v.name for v in (root / "upsampling/Validation").iterdir()
                    if v.is_dir() and v.name not in exclude_videos and directions.get(v.name) == "Left")
    if not videos:
        raise ValueError("No portrait videos available for calibration")
    per_video = -(-count // len(videos))
    files = []
    for video in videos:
        names = sorted((root / "upsampling/Validation" / video / "wide").glob("*.png"))
        files += [names[i] for i in np.linspace(0, len(names) - 1, min(per_video, len(names))).round().astype(int)]
    files = pick_evenly(files, count) if len(files) > count else files
    if len(files) < count:
        raise ValueError(f"Only {len(files)} calibration images available")
    samples = []
    for path in files:
        rgb = np.rot90(np.asarray(Image.open(path).convert("RGB")), 3).copy()  # Left = 3 rotations (ROTATIONS)
        samples.append({"image": preprocess(rgb, height, width)})
    return samples, [str(p.relative_to(root)) for p in files]


def absrel_aligned(pred, gt, valid):
    """Scale-aligned (median ratio) AbsRel and unaligned AbsRel. Returns None if valid is empty."""
    ok = valid & np.isfinite(pred) & (pred > 0)
    if not ok.any():
        return None, None
    scale = float(np.median(gt[ok] / pred[ok]))
    aligned = float(np.mean(np.abs(scale * pred[ok] - gt[ok]) / gt[ok]))
    raw = float(np.mean(np.abs(pred[ok] - gt[ok]) / gt[ok]))
    return aligned, raw
