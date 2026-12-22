"""MoGe Core ML benchmark. Outputs JSON (no unmeasured values)."""
import argparse
import json
from pathlib import Path
import sys
import time

import coremltools as ct
import numpy as np
from PIL import Image
import torch

# Run with -I and explicitly add only the target project to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from moge2_coreml.eval.arkitscenes_upright import ARKitScenes, resize_depth
from moge2_coreml.moge_post import depth_from_outputs, fov_x_from_intrinsics


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--models", type=Path, default=Path("runs/moge-coreml-final"))
    p.add_argument("--out", type=Path, default=Path("runs/moge-coreml/parity.json"))
    p.add_argument("--frames", type=int, default=20)
    p.add_argument("--height", type=int, default=392)
    p.add_argument("--width", type=int, default=518)
    # A separate portrait model (swapped W, H) can be passed to avoid squashing portrait upright images into a landscape fixed shape.
    p.add_argument("--portrait-models", type=Path)
    p.add_argument("--tokens", type=int, default=1200)
    p.add_argument("--torch-only", action="store_true")
    p.add_argument("--precisions", nargs="+", choices=("fp16", "fp32"), default=["fp32", "fp16"])
    p.add_argument("--units", nargs="+", choices=("ALL", "CPU_AND_GPU", "CPU_AND_NE"), default=["ALL", "CPU_AND_GPU"])
    # When a baseline model is passed, also record Core ML output differences (relative depth diff, max mask diff) on the same images.
    p.add_argument("--baseline-models", type=Path)
    p.add_argument("--baseline-portrait-models", type=Path)
    args = p.parse_args()
    from moge.model.v2 import MoGeModel
    torch.set_num_threads(4)
    model = MoGeModel.from_pretrained("Ruicheng/moge-2-vits-normal",
        revision="26b477f41595707c5db6770294c0d1721e8ed4ed", local_files_only=True).eval()
    data = ARKitScenes(args.data, upright=True)
    # Sample round-robin per video. Missing videos are not backfilled.
    buckets = {vid: [] for vid in data.video_ids}
    for i, (vid, _) in enumerate(data.samples):
        buckets[vid].append(i)
    indices = []
    for offset in range(25):
        for vid in data.video_ids:
            if offset < len(buckets[vid]):
                indices.append(buckets[vid][offset])
    indices = indices[:args.frames]
    units = {name: getattr(ct.ComputeUnit, name) for name in args.units}
    def load(folder):
        if args.torch_only:
            return {}
        return {(precision, unit): ct.models.MLModel(str(folder/f"moge_{precision}.mlpackage"), compute_units=value)
                for precision in args.precisions for unit, value in units.items()}
    landscape_models = load(args.models)
    portrait_models = load(args.portrait_models) if args.portrait_models else None
    baseline_landscape = load(args.baseline_models) if args.baseline_models else None
    baseline_portrait = load(args.baseline_portrait_models) if args.baseline_portrait_models else None
    mlmodels = landscape_models
    records = []
    timings = {f"{precision}_{unit}": [] for precision, unit in mlmodels}
    for idx in indices:
        frame = data[idx]
        portrait = portrait_models is not None and frame.rgb.shape[0] > frame.rgb.shape[1]
        mlmodels = portrait_models if portrait else landscape_models
        baselines = (baseline_portrait if portrait else baseline_landscape) or {}
        size = (args.height, args.width) if portrait else (args.width, args.height)
        # Fixed input contract: bicubic-resize upright image to fixed (W, H). Swap (W, H) for portrait images if a portrait model is given.
        rgb = np.asarray(Image.fromarray(frame.rgb).resize(size, Image.Resampling.BICUBIC))
        image = np.ascontiguousarray(rgb.transpose(2,0,1)[None], dtype=np.float32)/255
        fov = float(fov_x_from_intrinsics(frame.K, frame.rgb.shape[1]))
        with torch.inference_mode():
            expected = model.infer(torch.from_numpy(image), fov_x=fov, num_tokens=args.tokens,
                        use_fp16=False, apply_mask=False)["depth"].numpy()[0]
            raw = model.forward(torch.from_numpy(image), num_tokens=args.tokens)
        post = depth_from_outputs(raw["points"].numpy(), raw["metric_scale"].numpy(), raw["mask"].numpy(), fov)[0]
        valid_reference = np.isfinite(expected) & (expected > 0)
        relative = np.abs(post[valid_reference]-expected[valid_reference])/expected[valid_reference]
        row = {"video": frame.video_id, "name": frame.name, "turns": frame.turns, "portrait_model": portrait,
               "numpy_relative": float(np.mean(relative)),
               "numpy_relative_max": float(np.max(relative))}
        predictions = {"torch": expected}
        for (precision, unit), ml in mlmodels.items():
            # Exclude initial compilation and warmup from timing.
            output = ml.predict({"image": image})
            durations = []
            for _ in range(3):
                start = time.perf_counter()
                output = ml.predict({"image": image})
                durations.append(time.perf_counter()-start)
            depth = depth_from_outputs(output["points"], output["metric_scale"], output["mask"], fov)[0]
            key = f"{precision}_{unit}"
            predictions[key] = depth
            row[key+"_relative"] = float(np.mean(np.abs(depth[valid_reference]-expected[valid_reference])/expected[valid_reference]))
            row[key+"_seconds"] = float(np.median(durations))
            timings[key].extend(durations)
            if (precision, unit) in baselines:
                base = baselines[(precision, unit)].predict({"image": image})
                base_depth = depth_from_outputs(base["points"], base["metric_scale"], base["mask"], fov)[0]
                difference = np.abs(depth[valid_reference]-base_depth[valid_reference])/expected[valid_reference]
                row[key+"_vs_baseline_relative"] = float(np.mean(difference))
                row[key+"_vs_baseline_relative_max"] = float(np.max(difference))
                row[key+"_vs_baseline_mask_maxabs"] = float(np.max(np.abs(output["mask"]-base["mask"])))
                row[key+"_vs_baseline_scale_relative"] = float(abs(output["metric_scale"]-base["metric_scale"]).max()/abs(base["metric_scale"]).max())
        for key, depth in predictions.items():
            pred = resize_depth(depth, frame.faro.shape)
            valid = frame.mask & np.isfinite(pred)
            row[key+"_invalid_count"] = int(np.sum(frame.mask & ~np.isfinite(pred)))
            row[key+"_absrel"] = float(np.mean(np.abs(pred[valid]-frame.faro[valid])/frame.faro[valid]))
        records.append(row)
        report = {"frames": len(records), "unique_videos": len({r["video"] for r in records}),
                  "shape": list(image.shape), "tokens": args.tokens, "records": records,
                  "orientation_mean": {orientation: {
                      k: float(np.mean([r[k] for r in records if r["portrait_model"] == is_portrait]))
                      for k in row if k.endswith(("_absrel", "_relative"))}
                      for orientation, is_portrait in (("landscape", False), ("portrait", True))
                      if any(r["portrait_model"] == is_portrait for r in records)},
                  "timings_seconds": timings,
                  "median_seconds": {k: float(np.median(v)) for k,v in timings.items()},
                  "torch": torch.__version__, "coremltools": ct.__version__,
                  "mean": {k: float(np.mean([r[k] for r in records])) for k in row if k not in ("video", "name", "turns", "portrait_model")}}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
