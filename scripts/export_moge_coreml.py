"""Fixed-shape MoGe-2 export experiment. Saves logs and models under runs/.

Interpolation rewrites (all numerically equivalent to the original ops, moge2_coreml/moge_ops.py):
- --static-bicubic   Replace DINO positional-embedding bicubic with fixed matmul (upsample_bicubic2d unsupported in torch 2.7)
- --static-bilinear  Replace size-based bilinear (encoder input, final output resize) with fixed matmul
- --rewrite-upsample Replace bilinear x2 at the end of each ConvStack with convtranspose (depthwise transposed conv)
                     or fused (fused with the following 3x3 conv + pixel_shuffle)
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--moge-site", type=Path)
    parser.add_argument("--model", default="Ruicheng/moge-2-vits-normal")
    parser.add_argument("--revision")
    parser.add_argument("--checkpoint", type=Path,
                        help="Optional PyTorch state_dict checkpoint to load after from_pretrained.")
    parser.add_argument("--deployment-target", choices=("iOS17", "iOS18"), default="iOS17",
                        help="iOS18 is required for group palette, block quantization, W8A8, etc.")
    parser.add_argument("--palettize-bits", type=int, choices=(6,))
    parser.add_argument("--package-name", default="moge_{precision}.mlpackage")
    parser.add_argument("--static-bicubic", action="store_true")
    parser.add_argument("--static-uv", action="store_true")
    parser.add_argument("--static-bilinear", action="store_true",
                        help="Replace size-based bilinear interpolate with fixed matmul (excludes scale_factor)")
    parser.add_argument("--rewrite-upsample", choices=("convtranspose", "fused"),
                        help="Rewrite mode for bilinear x2 Resampler at the end of ConvStack")
    parser.add_argument("--ane-encoder", action="store_true",
                        help="Replace DINOv2 encoder Linear layers with (B,C,1,S) + 1x1 Conv2d")
    parser.add_argument("--height", type=int, default=392)
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--tokens", type=int, default=1200)
    parser.add_argument("--precisions", nargs="+", choices=("fp32", "fp16"), default=["fp32", "fp16"])
    parser.add_argument("--out", type=Path, default=Path("runs/moge-coreml"))
    return parser.parse_args(argv)


def load_checkpoint(model, path):
    """Load state_dict (or nested {"model"/"state_dict"/"model_state_dict": ...}), stripping DDP 'module.' prefix."""
    import torch
    state = torch.load(str(path), map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "state_dict", "model"):
        if isinstance(state, dict) and key in state and isinstance(state[key], dict):
            state = state[key]
            break
    state = {(k[len("module."):] if k.startswith("module.") else k): v for k, v in state.items()}
    result = model.load_state_dict(state, strict=False)
    if result.missing_keys or result.unexpected_keys:
        raise ValueError(f"checkpoint mismatch: missing={result.missing_keys[:5]} "
                         f"unexpected={result.unexpected_keys[:5]}")
    return model


def main(argv=None):
    args = parse_args(argv)
    import numpy as np
    import torch
    import coremltools as ct
    if args.moge_site:
        sys.path.append(str(args.moge_site))
    from moge2_coreml.coreml_compat import patch_coremltools_cast
    patch_coremltools_cast()
    from moge.model.v2 import MoGeModel
    from moge2_coreml.moge_ops import linear_resize, resize_matrices, rewrite_bilinear_resamplers
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    revisions = {
        "Ruicheng/moge-2-vits-normal": "26b477f41595707c5db6770294c0d1721e8ed4ed",
        "Ruicheng/moge-2-vitb-normal": "ca5f0e07ff01d3e5a364c1d954ed12ee1814b368",
        "Ruicheng/moge-2-vitl": "39c4d5e957afe587e04eec59dc2bcc3be5ecd968",
    }
    args.revision = args.revision or revisions.get(args.model)
    model = MoGeModel.from_pretrained(
        args.model,
        revision=args.revision,
        local_files_only=True,
    ).eval()
    if args.checkpoint:
        load_checkpoint(model, args.checkpoint)
    rewritten = rewrite_bilinear_resamplers(model, args.rewrite_upsample) if args.rewrite_upsample else 0
    ane_replaced_linears = 0
    if args.ane_encoder:
        from moge2_coreml.ane_encoder import rewrite_encoder_bc1s
        ane_replaced_linears = rewrite_encoder_bc1s(model)

    class Network(torch.nn.Module):
        def __init__(self, network):
            super().__init__()
            self.network = network

        def forward(self, image):
            out = self.network(image, num_tokens=args.tokens)
            return out["points"], out["metric_scale"], out["mask"]

    x = torch.rand(1, 3, args.height, args.width)
    if args.static_uv:
        import moge.model.v2 as model_module
        original_uv = model_module.normalized_view_plane_uv
        grids = {}

        def static_uv(width, height, aspect_ratio=None, dtype=None, device=None):
            key = (int(width), int(height), float(aspect_ratio), dtype, device)
            if key not in grids:
                grids[key] = original_uv(int(width), int(height), float(aspect_ratio), dtype, device)
            return grids[key]

        model_module.normalized_view_plane_uv = static_uv
    static_modes = {"bicubic"} if args.static_bicubic else set()
    if args.static_bilinear:
        static_modes.add("bilinear")
    if static_modes:
        import torch.nn.functional as functional
        original_interpolate = functional.interpolate
        matrices = {}

        def static_interpolate(input, size=None, scale_factor=None, mode="nearest",
                               align_corners=None, recompute_scale_factor=None, antialias=False):
            # Only convert size-based bilinear (encoder input, final output) to matmul; leave scale_factor x2
            # to --rewrite-upsample (dense matmul is more expensive for x2).
            if mode not in static_modes or (mode == "bilinear" and size is None):
                return original_interpolate(input, size, scale_factor, mode, align_corners,
                                            recompute_scale_factor, antialias)
            h, w = map(int, input.shape[-2:])
            if size is None:
                factors = (scale_factor, scale_factor) if isinstance(scale_factor, (int, float)) else scale_factor
                oh, ow = int(h*factors[0]), int(w*factors[1])
            else:
                oh, ow = map(int, size)
            original_factors = tuple(map(float, factors)) if size is None else None
            # Shape scalars become float32 during tracing, so round only the cache key.
            # Matrix computation uses the original coefficients captured during warmup.
            factor_key = None if original_factors is None else tuple(round(v, 6) for v in original_factors)
            key = (mode, h, w, oh, ow, align_corners, antialias, factor_key, recompute_scale_factor)
            if key not in matrices:
                mh, mw = resize_matrices(h, w, oh, ow, mode, align_corners,
                                         antialias, original_interpolate,
                                         original_factors, recompute_scale_factor)
                matrices[key] = (mh, mw, mw.T.contiguous())
            mh, mw, mw_t = matrices[key]
            if mode == "bilinear":
                # Use linear form because sub immediately after matmul(const, x) falls back from ANE to CPU.
                return linear_resize(input, mh, mw_t)
            return torch.matmul(torch.matmul(mh, input), mw)

        functional.interpolate = static_interpolate
    if static_modes or args.static_uv:
        with torch.no_grad():
            Network(model)(x)  # Finalize coefficients and coordinates before tracing.
    report = {"torch": torch.__version__, "coremltools": ct.__version__,
              "model": args.model, "revision": args.revision, "checkpoint": str(args.checkpoint) if args.checkpoint else None,
              "deployment_target": args.deployment_target, "palettize_bits": args.palettize_bits,
              "shape": list(x.shape), "tokens": args.tokens,
              "static_bicubic": args.static_bicubic, "static_uv": args.static_uv,
              "static_bilinear": args.static_bilinear, "rewrite_upsample": args.rewrite_upsample,
              "rewritten_resamplers": rewritten,
              "ane_encoder": args.ane_encoder, "ane_replaced_linears": ane_replaced_linears,
              "static_matrices": sorted(str(k) for k in matrices) if static_modes else [],
              "attempts": []}
    for mode in args.precisions:
        start = time.perf_counter()
        entry = {"precision": mode}
        try:
            with torch.no_grad():
                traced = torch.jit.trace(Network(model).eval(), x, check_trace=False)
            ml = ct.convert(
                traced, convert_to="mlprogram", minimum_deployment_target=getattr(ct.target, args.deployment_target),
                inputs=[ct.TensorType(name="image", shape=x.shape, dtype=np.float32)],
                outputs=[ct.TensorType(name=n, dtype=np.float32) for n in ("points", "metric_scale", "mask")],
                compute_precision=ct.precision.FLOAT32 if mode == "fp32" else ct.precision.FLOAT16,
            )
            if args.palettize_bits:
                from coremltools.optimize.coreml import (OptimizationConfig, OpPalettizerConfig,
                                                         palettize_weights)
                from moge2_coreml.lut import make_lut_function
                ml = palettize_weights(ml, OptimizationConfig(global_config=OpPalettizerConfig(
                    mode="custom", lut_function=make_lut_function(args.palettize_bits))))
            package = args.out / args.package_name.format(precision=mode)
            ml.save(str(package))
            entry["package"] = str(package)
            entry["bytes"] = sum(p.stat().st_size for p in package.rglob("*") if p.is_file())
            entry["status"] = "converted"
        except Exception:
            entry.update(status="failed", error=traceback.format_exc())
            print(entry["error"], flush=True)
        entry["seconds"] = time.perf_counter() - start
        report["attempts"].append(entry)
        (args.out / "conversion.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(entry), flush=True)
    if static_modes:
        functional.interpolate = original_interpolate
    if args.static_uv:
        model_module.normalized_view_plane_uv = original_uv
    return int(any(entry["status"] != "converted" for entry in report["attempts"]))


if __name__ == "__main__":
    raise SystemExit(main())
