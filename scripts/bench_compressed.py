#!/usr/bin/env python3
"""Benchmark compressed MoGe-2 Core ML models (size, latency, ANE ratio, accuracy).

Latency and ANE ratio are measured on Mac (M4) and do not substitute for iPhone measurements.
Accuracy is measured against PyTorch FP32 (same input size and token count) and scale-aligned AbsRel against LiDAR/Faro ground truth.
  - ARKitScenes Validation: 50 portrait frames (8 videos in selection.json; 64 calibration frames use separate videos). Ground truth: Faro.
Run with `uv run moge2-coreml bench --model M3`.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

LOAD_THRESHOLD = 5.0  # 1-min load average above this indicates other heavy workloads (M4 has 10 cores)


def load_average():
    text = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
    values = [float(v.strip(",")) for v in text.split("load averages:")[-1].replace(",", " ").split()[:3]]
    return {"uptime": text, "load1": values[0], "load5": values[1], "load15": values[2]}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("M1", "M2", "M3"))
    parser.add_argument("--checkpoint", type=Path, help="state_dict for PyTorch FP32 reference (same as export)")
    parser.add_argument("--models-dir", type=Path, default=Path("runs/models"))
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--data", type=Path, default=Path("data/arkitscenes"))
    parser.add_argument("--cache", type=Path, default=Path("runs/cache"))
    parser.add_argument("--out", type=Path, help="Default: runs/bench/<model>.json")
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--wait-quiet", type=int, default=240,
                        help="Max seconds to wait for 1-min load average to drop below threshold; marks busy if exceeded")
    parser.add_argument("--retime-busy", action="store_true", help="Re-time only entries marked busy in existing JSON")
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--skip-timing", action="store_true")
    parser.add_argument("--skip-plan", action="store_true")
    parser.add_argument("--overwrite", action="store_true", help="Re-run completed entries in existing JSON")
    return parser.parse_args(argv)


# ---------- Inputs and PyTorch FP32 Reference ----------

def eval_inputs(args, spec):
    """Inputs, FoV, and ground truth (nearest-resized to input size) for 50 ARKitScenes portrait frames. Cached."""
    from moge2_coreml.eval.arkitscenes_upright import ARKitScenes, resize_depth, valid_mask
    from moge2_coreml.moge_post import fov_x_from_intrinsics
    from moge2_coreml.quant_common import pick_evenly, portrait_samples, preprocess
    path = args.cache / f"inputs_{spec.name}_{args.frames}.npz"
    if path.exists():
        return dict(np.load(path, allow_pickle=False))
    h, w = spec.height, spec.width
    dataset = ARKitScenes(args.data, upright=True)
    chosen = pick_evenly(portrait_samples(dataset), args.frames)
    arkit = {"image": [], "fov": [], "gt": [], "name": []}
    for index in chosen:
        frame = dataset[index]
        arkit["image"].append(preprocess(frame.rgb, h, w)[0])
        arkit["fov"].append(float(fov_x_from_intrinsics(frame.K, frame.rgb.shape[1])))
        gt = resize_depth(frame.faro, (h, w))
        arkit["gt"].append(np.where(valid_mask(gt), gt, np.nan).astype(np.float32))
        arkit["name"].append(f"{frame.video_id}/{frame.name}")
    data = {f"arkit_{k}": np.array(v, dtype=str) if k == "name" else np.array(v) for k, v in arkit.items()}
    args.cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    return data


def torch_reference(args, spec, data):
    """PyTorch FP32 (CPU) with same input size and token count. Saves depth and scale."""
    path = args.cache / f"torch_{spec.name}_{args.frames}.npz"
    if path.exists():
        return dict(np.load(path, allow_pickle=False))
    import torch
    from moge.model.v2 import MoGeModel
    from moge2_coreml.moge_post import depth_from_outputs
    revisions = {"Ruicheng/moge-2-vits-normal": "26b477f41595707c5db6770294c0d1721e8ed4ed",
                 "Ruicheng/moge-2-vitl": "39c4d5e957afe587e04eec59dc2bcc3be5ecd968"}
    model = MoGeModel.from_pretrained(spec.hf_model, revision=revisions[spec.hf_model], local_files_only=True).eval()
    checkpoint = getattr(args, "checkpoint", None)
    if checkpoint:
        from export_moge_coreml import load_checkpoint
        load_checkpoint(model, checkpoint)
    out = {}
    depths, scales = [], []
    for image, fov in zip(data["arkit_image"], data["arkit_fov"]):
        with torch.inference_mode():
            raw = model.forward(torch.from_numpy(image[None]), num_tokens=spec.tokens)
        depths.append(depth_from_outputs(raw["points"].numpy(), raw["metric_scale"].numpy(), raw["mask"].numpy(), fov)[0])
        scales.append(float(raw["metric_scale"].numpy().reshape(-1)[0]))
    out["arkit_depth"] = np.array(depths)
    out["arkit_scale"] = np.array(scales)
    np.savez_compressed(path, **out)
    return out


# ---------- Measurement ----------

def predict_all(mlmodel, images, fovs):
    from moge2_coreml.moge_post import depth_from_outputs
    depths, scales = [], []
    for image, fov in zip(images, fovs):
        out = mlmodel.predict({"image": image[None]})
        depths.append(depth_from_outputs(out["points"], out["metric_scale"], out["mask"], float(fov))[0])
        scales.append(float(np.asarray(out["metric_scale"]).reshape(-1)[0]))
    return np.array(depths), np.array(scales)


def accuracy(mlmodel, data, reference):
    from moge2_coreml.quant_common import absrel_aligned
    depth, scale = predict_all(mlmodel, data["arkit_image"], data["arkit_fov"])
    gt = data["arkit_gt"]
    valid = np.isfinite(gt)
    aligned, raw = zip(*[absrel_aligned(d, g, v) for d, g, v in zip(depth, gt, valid)])
    entry = {"frames": len(depth), "absrel_aligned": float(np.nanmean(aligned)), "absrel_raw": float(np.nanmean(raw))}
    if reference is not None:
        ref = reference["arkit_depth"]
        rel = [float(np.median(np.abs(d - r)[np.isfinite(r) & (r > 0)] / r[np.isfinite(r) & (r > 0)]))
               for d, r in zip(depth, ref)]
        entry["depth_rel_vs_fp32_median"] = float(np.median(rel))
        entry["scale_rel_vs_fp32_median"] = float(np.median(np.abs(scale / reference["arkit_scale"] - 1)))
    return {"arkit": entry}


def reference_accuracy(data, reference):
    from moge2_coreml.quant_common import absrel_aligned
    gt = data["arkit_gt"]
    aligned, raw = zip(*[absrel_aligned(d, g, np.isfinite(g)) for d, g in zip(reference["arkit_depth"], gt)])
    return {"arkit": {"frames": len(gt), "absrel_aligned": float(np.nanmean(aligned)), "absrel_raw": float(np.nanmean(raw))}}


def timing(path, image, units, args):
    import coremltools as ct
    wait_start = time.perf_counter()
    load = load_average()
    while load["load1"] > LOAD_THRESHOLD and time.perf_counter() - wait_start < args.wait_quiet:
        time.sleep(20)
        load = load_average()
    model = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, units))
    for _ in range(args.warmup):
        model.predict({"image": image[None]})
    load = load_average()  # right before measurement
    values = []
    for _ in range(args.runs):
        start = time.perf_counter()
        model.predict({"image": image[None]})
        values.append((time.perf_counter() - start) * 1000)
    return {"median_ms": float(np.median(values)), "p90_ms": float(np.percentile(values, 90)),
            "min_ms": float(np.min(values)), "runs": args.runs, "warmup": args.warmup,
            "load_before": load, "busy": load["load1"] > LOAD_THRESHOLD, "after_load": load_average()["load1"]}


def ane_share(path):
    """Fraction of non-const ops preferring ANE in MLComputePlan(CPU_AND_NE), by op count and estimated cost."""
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan
    compiled = ct.models.utils.compile_model(str(path))
    plan = MLComputePlan.load_from_path(compiled, compute_units=ct.ComputeUnit.CPU_AND_NE)
    counts, cost = {}, {}
    for op in plan.model_structure.program.functions["main"].block.operations:
        if op.operator_name == "const":
            continue
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is None:
            continue
        device = type(usage.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "")
        estimate = plan.get_estimated_cost_for_mlprogram_operation(op)
        weight = float(estimate.weight) if estimate is not None else 0.0
        counts[device] = counts.get(device, 0) + 1
        cost[device] = cost.get(device, 0.0) + weight
    total, total_cost = sum(counts.values()), sum(cost.values())
    return {"ops": total, "ane_op_share": counts.get("NeuralEngine", 0) / total if total else None,
            "ane_cost_share": cost.get("NeuralEngine", 0) / total_cost if total_cost else None,
            "ops_by_device": counts, "cost_by_device": cost}


def step_already_done(entry, key, args):
    value = entry.get(key)
    if not isinstance(value, dict) or value.get("status") == "failed":
        return False
    if key == "accuracy":
        return value.get("arkit", {}).get("frames") == args.frames
    if key == "timing":
        return all(u in value and value[u].get("runs", 0) >= args.runs for u in ("CPU_AND_NE", "ALL"))
    if key == "ane":
        return value.get("ane_op_share") is not None
    return False


def main(argv=None):
    args = parse_args(argv)
    from moge2_coreml.quant_common import MODELS
    import coremltools as ct
    spec = MODELS[args.model]
    folder = args.models_dir / spec.name
    compress = json.loads((folder / "compress.json").read_text())
    methods = args.methods or [m for m, e in compress["methods"].items() if e["status"] == "ok"]
    methods = [m for m in methods if (folder / f"{spec.name}_{m}.mlpackage").exists()]
    out = args.out or Path("runs/bench") / f"{spec.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    initial_load = load_average()
    print(f"[uptime] {spec.name}: {initial_load['uptime']}", flush=True)
    report = json.loads(out.read_text()) if out.exists() else {}
    report.update(model=spec.name, description=spec.description, input_hw=[spec.height, spec.width], tokens=spec.tokens,
                  coremltools=ct.__version__, machine=platform.platform(), chip="Apple M4",
                  last_run_uptime=initial_load,
                  note="Latency and ANE ratio are from Mac (M4), not a substitute for iPhone")
    results = report.setdefault("methods", {})
    need_accuracy = (not args.skip_accuracy and not args.retime_busy and (
        args.overwrite
        or report.get("pytorch_fp32", {}).get("arkit", {}).get("frames") != args.frames
        or any(not step_already_done(results.get(m, {}), "accuracy", args) for m in methods)
    ))
    need_timing_input = (not args.skip_timing and (
        args.overwrite
        or args.retime_busy
        or any(not step_already_done(results.get(m, {}), "timing", args) for m in methods)
    ))
    data = reference = None
    if need_accuracy:
        data = eval_inputs(args, spec)
        reference = torch_reference(args, spec, data)
        report["pytorch_fp32"] = reference_accuracy(data, reference)
        report["arkit_frames"] = [str(n) for n in data["arkit_name"]]
    elif need_timing_input:
        data = eval_inputs(args, spec)
    for method in methods:
        path = folder / f"{spec.name}_{method}.mlpackage"
        desc = compress["methods"].get(method, {}).get("description", method)
        entry = results.setdefault(method, {"description": desc})
        entry["description"] = desc
        entry["bytes"] = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
        entry["mb"] = entry["bytes"] / 1e6
        entry["package"] = str(path)
        for key, step in (("accuracy", not args.skip_accuracy), ("timing", not args.skip_timing),
                          ("ane", not args.skip_plan)):
            if args.retime_busy and key != "timing":
                continue
            if not step:
                continue
            if args.retime_busy and not any(u.get("busy") for u in entry.get("timing", {}).values()):
                continue
            if not args.overwrite and not args.retime_busy and step_already_done(entry, key, args):
                continue
            try:
                if key == "accuracy":
                    entry[key] = accuracy(ct.models.MLModel(str(path), compute_units=ct.ComputeUnit.CPU_AND_NE), data, reference)
                elif key == "timing":
                    image = data["arkit_image"][0]
                    if not isinstance(entry.get(key), dict) or "status" in entry[key]:
                        entry[key] = {}
                    for units in ("CPU_AND_NE", "ALL"):
                        if args.retime_busy and not entry.get("timing", {}).get(units, {}).get("busy"):
                            continue
                        entry[key][units] = timing(path, image, units, args)
                elif key == "ane":
                    entry[key] = ane_share(path)
            except Exception as exc:
                entry[key] = {"status": "failed", "error": f"{type(exc).__name__}: {str(exc)[:500]}"}
                print(method, key, entry[key]["error"], flush=True)
            out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(spec.name, method, json.dumps({k: entry.get(k) for k in ("mb",)}), flush=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
