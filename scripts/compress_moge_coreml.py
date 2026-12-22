#!/usr/bin/env python3
"""MoGe-2 Core ML compression and quantization (coremltools 9.0, iOS 18+).

Create a baseline FP16 model with export_moge_coreml.py (--static-bicubic --static-uv, FP16),
then apply Core ML compression via coremltools.optimize.coreml APIs. --checkpoint is passed to export as-is.
Palettization passes a deterministic 1D Lloyd's method (moge2_coreml.lut) without scikit-learn as custom LUT.

Methods:
  C0 FP16 / C1 pal6 / C2a,C2b pal4 group (16, 32) / C3 weight int8 (per-channel) / C4 weight int4 (block 32)
  C5 W8A8 / C5x W8A8 keeping accuracy-sensitive layers in FP16 / C6a pal6 + act int8 / C6b pal4(g32) + act int8
  C7 50% unstructured sparse + pal6 / C8 FP16 + encoder Linear -> 1x1 Conv2d (B,C,1,S) rewrite

coremltools.optimize.torch is for training/QAT and is not used here (post-export comparison without training).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

METHODS = ["C0", "C1", "C2a", "C2b", "C3", "C4", "C5", "C5x", "C6a", "C6b", "C7", "C8"]
DESCRIPTIONS = {
    "C0": "FP16 (baseline)",
    "C1": "6-bit palettization",
    "C2a": "4-bit palettization group_size=16",
    "C2b": "4-bit palettization group_size=32",
    "C3": "weight int8 (per-channel linear)",
    "C4": "weight int4 (block_size=32)",
    "C5": "W8A8 (weight int8 + activation int8)",
    "C5x": "W8A8 + keep patch embed, head tails, scale MLP in FP16",
    "C6a": "6-bit palettization + activation int8",
    "C6b": "4-bit palettization (group 32) + activation int8",
    "C7": "50% unstructured sparsity + 6-bit palettization",
    "C8": "FP16 + encoder Linear -> 1x1 Conv2d (B,C,1,S) rewrite",
}


def parse_args(argv=None):
    from moge2_coreml.quant_common import MODELS
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--checkpoint", type=Path, help="Optional PyTorch state_dict checkpoint passed to export.")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--out", type=Path, default=Path("runs/models"))
    parser.add_argument("--base", type=Path, help="Existing FP16 .mlpackage (exported if missing)")
    parser.add_argument("--data", type=Path, default=Path("data/arkitscenes"))
    parser.add_argument("--calibration-frames", type=int, default=64)
    parser.add_argument("--calibration-group-size", type=int, default=-1,
                        help="calibration_op_group_size (reduce if loading hangs on large models)")
    parser.add_argument("--kmeans-workers", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true", help="Rebuild existing completed .mlpackage files")
    parser.add_argument("--allow-method-failure", action="store_true",
                        help="Record errors and return exit code 0 even if some methods fail (for batch runs)")
    return parser.parse_args(argv)


def directory_bytes(path):
    return sum(p.stat().st_size for p in Path(path).rglob("*") if p.is_file())


def mil_block(mlmodel):
    function = mlmodel.get_spec().mlProgram.functions["main"]
    return function.block_specializations[function.opset]


def precision_sensitive_ops(mlmodel):
    """Op names excluded from activation int8: patch embed (first conv), conv/linear nearest each output (head tails), scale MLP (last 3 linears)."""
    block = mil_block(mlmodel)
    producers = {out.name: op for op in block.operations for out in op.outputs}
    heavy = [op for op in block.operations if op.type in ("conv", "linear")]
    names = {"patch_embed": [heavy[0].outputs[0].name]}
    tail, seen = [], set()
    stack = [producers[name] for name in (o.name for o in mlmodel.get_spec().description.output) if name in producers]
    while stack:
        op = stack.pop()
        key = op.outputs[0].name
        if key in seen:
            continue
        seen.add(key)
        if op.type in ("conv", "linear"):
            tail.append(key)
            continue
        for argument in op.inputs.values():
            stack += [producers[a.name] for a in argument.arguments if a.name in producers]
    names["head_tail"] = tail
    names["scale_mlp"] = [op.outputs[0].name for op in heavy if op.type == "linear"][-3:]
    return names


def apply_method(method, base, samples, args, spec=None, target=None, a8_cache_dir=None):
    import coremltools as ct
    import coremltools.optimize.coreml as cto
    from moge2_coreml.lut import make_lut_function

    def palettize(model, nbits, joint_compression=False, **kwargs):
        return cto.palettize_weights(
            model,
            cto.OptimizationConfig(
                global_config=cto.OpPalettizerConfig(mode="custom", lut_function=make_lut_function(nbits), **kwargs)
            ),
            joint_compression=joint_compression,
        )

    def linear(model, dtype, keep=(), **kwargs):
        return cto.linear_quantize_weights(
            model,
            cto.OptimizationConfig(
                global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype=dtype, **kwargs),
                op_name_configs={name: None for name in keep},
            ),
        )

    def activations(model, keep=()):
        config = cto.OptimizationConfig(
            global_config=cto.OpLinearQuantizerConfig(mode="linear_symmetric"),
            op_name_configs={name: None for name in keep},
        )
        return cto.linear_quantize_activations(
            model, config, samples, calibration_op_group_size=args.calibration_group_size
        )

    def cached_a8_base():
        if a8_cache_dir is not None and not args.checkpoint:
            cache_pkg = a8_cache_dir / f"{spec.name}_a8_fp16w_f{args.calibration_frames}.mlpackage"
            if cache_pkg.exists() and not args.overwrite:
                return ct.models.MLModel(str(cache_pkg), compute_units=ct.ComputeUnit.CPU_ONLY)
            a8 = activations(base)
            a8_cache_dir.mkdir(parents=True, exist_ok=True)
            if cache_pkg.exists():
                shutil.rmtree(cache_pkg)
            a8.save(str(cache_pkg))
            return ct.models.MLModel(str(cache_pkg), compute_units=ct.ComputeUnit.CPU_ONLY)
        return activations(base)

    extra = {}
    if method == "C0":
        return base, extra
    if method == "C1":
        return palettize(base, 6), extra
    if method == "C2a":
        return palettize(base, 4, granularity="per_grouped_channel", group_size=16), extra
    if method == "C2b":
        return palettize(base, 4, granularity="per_grouped_channel", group_size=32), extra
    if method == "C3":
        return linear(base, "int8", granularity="per_channel"), extra
    if method == "C4":
        return linear(base, "int4", granularity="per_block", block_size=32), extra
    if method == "C5":
        return linear(cached_a8_base(), "int8", granularity="per_channel"), extra
    if method == "C5x":
        groups = precision_sensitive_ops(base)
        keep = sorted({name for names in groups.values() for name in names})
        extra["fp16_ops"] = {k: v for k, v in groups.items()}
        return linear(activations(base, keep), "int8", keep=keep, granularity="per_channel"), extra
    if method == "C6a":
        return palettize(cached_a8_base(), 6), extra
    if method == "C6b":
        return palettize(cached_a8_base(), 4, granularity="per_grouped_channel", group_size=32), extra
    if method == "C7":
        pruned = cto.prune_weights(
            base, cto.OptimizationConfig(global_config=cto.OpMagnitudePrunerConfig(target_sparsity=0.5))
        )
        return palettize(pruned, 6, joint_compression=True), extra
    if method == "C8":
        import export_moge_coreml
        c8_dir = target.parent / "_c8_export"
        c8_dir.mkdir(parents=True, exist_ok=True)
        argv = ["--model", spec.hf_model, "--static-bicubic", "--static-uv", "--ane-encoder",
                "--deployment-target", "iOS18", "--precisions", "fp16",
                "--height", str(spec.height), "--width", str(spec.width), "--tokens", str(spec.tokens),
                "--package-name", target.name, "--out", str(c8_dir)]
        if args.checkpoint:
            argv += ["--checkpoint", str(args.checkpoint)]
        if export_moge_coreml.main(argv):
            conv = json.loads((c8_dir / "conversion.json").read_text())
            err = conv["attempts"][-1].get("error", "C8 export failed")
            raise RuntimeError(err.strip().splitlines()[-1] if err else "C8 export failed")
        conv = json.loads((c8_dir / "conversion.json").read_text())
        extra["ane_replaced_linears"] = conv.get("ane_replaced_linears", 0)
        return c8_dir / target.name, extra
    raise ValueError(method)


def build_base(spec, args, folder):
    import coremltools as ct
    default_base = Path("runs/base") / spec.name / f"{spec.name}_portrait.mlpackage"
    package = args.base or (default_base if default_base.exists() and not args.checkpoint else folder / f"{spec.name}_fp16.mlpackage")
    if not package.exists():
        import export_moge_coreml
        argv = ["--model", spec.hf_model, "--static-bicubic", "--static-uv", "--deployment-target", "iOS18",
                "--precisions", "fp16", "--height", str(spec.height), "--width", str(spec.width),
                "--tokens", str(spec.tokens), "--package-name", package.name, "--out", str(package.parent)]
        if args.checkpoint:
            argv += ["--checkpoint", str(args.checkpoint)]
        if export_moge_coreml.main(argv):
            raise RuntimeError("FP16 export failed")
    return package, ct.models.MLModel(str(package), compute_units=ct.ComputeUnit.CPU_ONLY)


def main(argv=None):
    args = parse_args(argv)
    from moge2_coreml.quant_common import MODELS, calibration_inputs
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    spec = MODELS[args.model]
    folder = args.out / spec.name
    folder.mkdir(parents=True, exist_ok=True)
    report_path = folder / "compress.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    results = report.setdefault("methods", {})

    pending = [
        m for m in args.methods
        if args.overwrite
        or results.get(m, {}).get("status") != "ok"
        or not (folder / f"{spec.name}_{m}.mlpackage").exists()
    ]
    if not pending:
        print(f"{spec.name}: requested methods {args.methods} already ok, skipping", flush=True)
        return 0

    package, base = None, None
    if any(m != "C8" for m in pending):
        package, base = build_base(spec, args, folder)
    else:
        default_base = args.base or Path("runs/base") / spec.name / f"{spec.name}_portrait.mlpackage"
        package = default_base if default_base.exists() else Path(report.get("base", str(folder / f"{spec.name}_fp16.mlpackage")))

    samples, calibration_files = None, None
    if any(m in ("C5", "C5x", "C6a", "C6b") for m in pending):
        eval_videos = set(json.loads((args.data / "selection.json").read_text())["video_ids"])
        samples, calibration_files = calibration_inputs(args.data, eval_videos, spec.height, spec.width,
                                                        args.calibration_frames)

    report.update(model=spec.name, hf_model=spec.hf_model, checkpoint=str(args.checkpoint) if args.checkpoint else None,
                  input_hw=[spec.height, spec.width], tokens=spec.tokens, base=str(package),
                  calibration_files=calibration_files or report.get("calibration_files"))

    a8_cache_dir = args.out.parent / "cache"
    for method in args.methods:
        target = folder / f"{spec.name}_{method}.mlpackage"
        if method not in pending:
            print(spec.name, method, "skip(existing)", results[method].get("bytes"), flush=True)
            continue
        start = time.perf_counter()
        entry = {"description": DESCRIPTIONS[method]}
        try:
            model_or_path, extra = apply_method(
                method, base, samples, args, spec=spec, target=target, a8_cache_dir=a8_cache_dir
            )
            if target.exists():
                shutil.rmtree(target)
            if method == "C0":
                shutil.copytree(package, target)
            elif method == "C8":
                shutil.move(str(model_or_path), str(target))
                shutil.rmtree(target.parent / "_c8_export", ignore_errors=True)
            else:
                model_or_path.save(str(target))
            entry.update(extra, status="ok", package=str(target), bytes=directory_bytes(target))
        except Exception as exc:  # Record key error details for failing methods and continue
            entry.update(status="failed", error=f"{type(exc).__name__}: {str(exc)[:600]}",
                         traceback=traceback.format_exc()[-1500:])
            print(entry["error"], flush=True)
        entry["seconds"] = time.perf_counter() - start
        results[method] = entry
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(spec.name, method, entry["status"], entry.get("bytes"), f"{entry['seconds']:.1f}s", flush=True)
    if args.allow_method_failure:
        return 0
    return int(any(results.get(m, {}).get("status") != "ok" for m in args.methods))


if __name__ == "__main__":
    raise SystemExit(main())
