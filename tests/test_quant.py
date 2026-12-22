"""Unit tests for quantization and compression pipeline (LUT k-means, C8 ANE encoder equivalence, resume/aggregation)."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from moge2_coreml.ane_encoder import ANEBlock, LayerNormBC1S, linear_to_conv2d, rewrite_encoder_bc1s
from moge2_coreml.lut import kmeans_1d_lut
import compress_moge_coreml
import bench_compressed


def test_kmeans_1d_lut_shapes_and_reconstruction():
    rng = np.random.default_rng(42)
    weight = rng.normal(size=(32, 64)).astype(np.float16)
    lut, indices = kmeans_1d_lut(weight, nbits=4)
    assert lut.shape == (16,)
    assert lut.dtype == np.float16
    assert indices.shape == (weight.size,)
    assert indices.dtype == np.uint8
    assert indices.max() < 16
    reconstructed = lut[indices].reshape(weight.shape)
    rel_err = np.linalg.norm(reconstructed.astype(np.float32) - weight.astype(np.float32)) / np.linalg.norm(weight.astype(np.float32))
    assert rel_err < 0.12


def test_ane_block_matches_dinov2_block_fp32():
    from moge.model.dinov2.layers.block import Block
    from moge.model.dinov2.layers.attention import Attention

    torch.manual_seed(0)
    blk = Block(dim=64, num_heads=4, mlp_ratio=4.0, qkv_bias=True, init_values=1e-5, attn_class=Attention).eval()
    ane_blk = ANEBlock(blk).eval()

    x_bsc = torch.randn(2, 17, 64)
    x_bc1s = x_bsc.transpose(1, 2).unsqueeze(2).contiguous()
    with torch.no_grad():
        ref = blk(x_bsc)
        got = ane_blk(x_bc1s).squeeze(2).transpose(1, 2)
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5), f"max diff={(got - ref).abs().max().item()}"


def test_rewrite_encoder_bc1s_end_to_end_toy():
    from moge.model.dinov2.models.vision_transformer import DinoVisionTransformer

    class ToyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = DinoVisionTransformer(img_size=56, patch_size=14, embed_dim=64, depth=2, num_heads=4)
            self.intermediate_layers = 2
            self.dim_features = 64
            self.onnx_compatible_mode = False
            self.output_projections = nn.ModuleList([nn.Conv2d(64, 32, 1) for _ in range(2)])
            self.register_buffer("image_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
            self.register_buffer("image_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        def forward(self, image, token_rows, token_cols, return_class_token=False):
            image_14 = nn.functional.interpolate(image, (token_rows * 14, token_cols * 14), mode="bilinear", align_corners=False, antialias=True)
            image_14 = (image_14 - self.image_mean) / self.image_std
            features = self.backbone.get_intermediate_layers(image_14, n=self.intermediate_layers, return_class_token=True)
            x = torch.stack([
                proj(feat.permute(0, 2, 1).unflatten(2, (token_rows, token_cols)).contiguous())
                for proj, (feat, _) in zip(self.output_projections, features)
            ], dim=1).sum(dim=1)
            return (x, features[-1][1]) if return_class_token else x

    class ToyMoGe(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = ToyEncoder()

    torch.manual_seed(1)
    m_ref = ToyMoGe().eval()
    import copy
    m_ane = copy.deepcopy(m_ref).eval()
    replaced = rewrite_encoder_bc1s(m_ane)
    assert replaced == 8  # 2 blocks * 4 linears

    img = torch.rand(1, 3, 42, 56)
    with torch.no_grad():
        feat_ref, cls_ref = m_ref.encoder(img, 3, 4, return_class_token=True)
        feat_ane, cls_ane = m_ane.encoder(img, 3, 4, return_class_token=True)
    assert torch.allclose(feat_ane, feat_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(cls_ane, cls_ref, atol=1e-5, rtol=1e-5)


def test_step_already_done_and_summarize(tmp_path: Path):
    args = bench_compressed.parse_args(["--model", "M3", "--frames", "5", "--runs", "3"])
    entry = {
        "accuracy": {"arkit": {"frames": 5, "absrel_aligned": 0.08}, "capture": {"frames": 10, "absrel_aligned": 0.07}},
        "timing": {"CPU_AND_NE": {"runs": 3, "median_ms": 25.0, "p90_ms": 26.0}, "ALL": {"runs": 3, "median_ms": 25.5, "p90_ms": 27.0}},
        "ane": {"ane_op_share": 0.95, "ane_cost_share": 0.98},
    }
    assert bench_compressed.step_already_done(entry, "accuracy", args)
    assert bench_compressed.step_already_done(entry, "timing", args)
    assert bench_compressed.step_already_done(entry, "ane", args)
    assert not bench_compressed.step_already_done(entry, "mesh", args)


def test_apply_method_all_cto_modes_on_tiny_mlprogram(tmp_path: Path):
    import coremltools as ct
    from moge2_coreml.coreml_compat import patch_coremltools_cast
    from moge2_coreml.quant_common import ModelSpec

    patch_coremltools_cast()

    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            # Exceed weight_threshold (2048) and make the shape divisible by 32
            self.conv1 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(64, 64, kernel_size=1)
            self.head = nn.Linear(64, 64)

        def forward(self, image):
            h = torch.relu(self.conv1(image))
            h = torch.relu(self.conv2(h))
            pooled = h.mean(dim=(-2, -1))
            scale = self.head(pooled)
            return h, scale

    torch.manual_seed(7)
    net = TinyNet().eval()
    x = torch.rand(1, 32, 8, 8)
    with torch.no_grad():
        if hasattr(torch.jit, "trace"):
            traced = torch.jit.trace(net, x)
        else:
            traced = torch.export.export(net, (x,)).run_decompositions({})
    base_pkg = tmp_path / "tiny_fp16.mlpackage"
    ml = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        inputs=[ct.TensorType(name="image", shape=x.shape, dtype=np.float32)],
        outputs=[ct.TensorType(name="points", dtype=np.float32), ct.TensorType(name="metric_scale", dtype=np.float32)],
        compute_precision=ct.precision.FLOAT16,
    )
    ml.save(str(base_pkg))
    base = ct.models.MLModel(str(base_pkg), compute_units=ct.ComputeUnit.CPU_ONLY)
    samples = [{"image": np.random.default_rng(i).random((1, 32, 8, 8), dtype=np.float32)} for i in range(2)]
    args = compress_moge_coreml.parse_args(["--model", "M3", "--calibration-frames", "2"])
    spec = ModelSpec("TINY", "dummy", 8, 8, 16, "tiny")
    cache_dir = tmp_path / "cache"

    for method in ("C1", "C2a", "C2b", "C3", "C4", "C5", "C5x", "C6a", "C6b", "C7"):
        compressed, extra = compress_moge_coreml.apply_method(
            method, base, samples, args, spec=spec, target=tmp_path / f"{method}.mlpackage", a8_cache_dir=cache_dir
        )
        out = compressed.predict(samples[0])
        assert np.isfinite(out["points"]).all(), f"{method} produced non-finite output"
        if method == "C5x":
            assert "fp16_ops" in extra and extra["fp16_ops"]["patch_embed"]
