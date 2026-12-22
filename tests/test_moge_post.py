"""Reference parity for known-FoV post-processing. Skips reference tests if MoGe is unavailable."""
from pathlib import Path

import numpy as np
import pytest

from moge2_coreml.moge_post import depth_from_outputs, recover_shift, fov_x_from_intrinsics


def scene(h=96, w=128):
    a = w / h
    sx, sy = a / np.sqrt(1+a*a), 1/np.sqrt(1+a*a)
    u, v = np.meshgrid(np.linspace(-sx*(w-1)/w, sx*(w-1)/w, w),
                       np.linspace(-sy*(h-1)/h, sy*(h-1)/h, h))
    z = 2 + .2*u + .1*v
    return np.stack([u*z/1.1, v*z/1.1, z-.3], -1).astype(np.float32)


@pytest.mark.parametrize("antialias", [False, True])
@pytest.mark.parametrize("size", [(17, 23), (29, 41)])
def test_bicubic_matrix_parity(antialias, size):
    torch = pytest.importorskip("torch")
    from moge2_coreml.moge_ops import bicubic_matrices
    torch.manual_seed(42)
    x = torch.rand(1, 3, 20, 30)
    mh, mw = bicubic_matrices(20, 30, *size, antialias=antialias)
    actual = mh @ x @ mw
    expected = torch.nn.functional.interpolate(x, size, mode="bicubic", align_corners=False,
                                               antialias=antialias)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("antialias", [False, True])
def test_bicubic_scale_factor_parity(antialias):
    torch = pytest.importorskip("torch")
    from moge2_coreml.moge_ops import bicubic_matrices
    torch.manual_seed(42)
    x = torch.rand(1, 3, 37, 37)
    factors = (30.1/37, 40.1/37)
    mh, mw = bicubic_matrices(37, 37, 30, 40, antialias=antialias, scale_factor=factors)
    expected = torch.nn.functional.interpolate(x, scale_factor=factors, mode="bicubic",
                                               align_corners=False, antialias=antialias)
    torch.testing.assert_close(mh @ x @ mw, expected, atol=1e-6, rtol=1e-6)


def test_intrinsics_fov():
    width = 518
    k = np.eye(3, dtype=np.float32)
    k[0, 0] = width / (2*np.tan(np.deg2rad(30)))
    np.testing.assert_allclose(fov_x_from_intrinsics(k, width), 60., atol=1e-5)


def test_numpy_shift():
    assert abs(recover_shift(scene(), None, 1.1) - .3) < 1e-5


def test_empty_mask_and_scaling():
    p = scene()
    mask = np.zeros(p.shape[:2], dtype=np.float32)
    assert recover_shift(p, mask > .5, 1.1) == 0
    d = depth_from_outputs(p, 2, mask, 60)
    np.testing.assert_allclose(d, p[..., 2]*2)
    assert np.isinf(depth_from_outputs(p, 2, mask, 60, apply_mask=True)).all()


def test_torch_shift_parity():
    torch = pytest.importorskip("torch")
    geom = pytest.importorskip("moge.utils.geometry_torch")
    p = scene()
    rng = np.random.default_rng(3)
    p += rng.normal(0, .01, p.shape).astype(np.float32)
    mask = rng.random(p.shape[:2]) > .15
    _, expected = geom.recover_focal_shift(torch.from_numpy(p[None]),
                                         torch.from_numpy(mask[None]),
                                         focal=torch.tensor([1.1]))
    actual = recover_shift(p, mask, 1.1)
    np.testing.assert_allclose(actual, expected.numpy()[0], atol=1e-4)


@pytest.mark.parametrize("apply_mask", [False, True])
def test_infer_postprocessing_parity(apply_mask):
    torch = pytest.importorskip("torch")
    model_module = pytest.importorskip("moge.model.v2")
    p = scene()
    p += np.random.default_rng(5).normal(0, .005, p.shape).astype(np.float32)
    mask = np.ones(p.shape[:2], dtype=np.float32)
    mask[:10] = 0

    class FixedNetwork:
        dtype = torch.float32
        device = torch.device("cpu")

        def forward(self, image, num_tokens):
            return {"points": torch.from_numpy(p[None].copy()),
                    "mask": torch.from_numpy(mask[None]),
                    "metric_scale": torch.tensor([1.7])}

    image = torch.zeros(1, 3, *p.shape[:2])
    expected = model_module.MoGeModel.infer(FixedNetwork(), image, fov_x=65.,
                    num_tokens=1200, use_fp16=False, apply_mask=apply_mask)["depth"].numpy()[0]
    actual = depth_from_outputs(p, 1.7, mask, 65., apply_mask=apply_mask)
    valid = np.isfinite(expected)
    relative = np.abs(actual[valid] - expected[valid]) / np.abs(expected[valid])
    assert relative.max() < 1e-4
    assert np.array_equal(np.isinf(actual), np.isinf(expected))


def test_cached_model_infer_parity():
    torch = pytest.importorskip("torch")
    model_module = pytest.importorskip("moge.model.v2")
    try:
        model = model_module.MoGeModel.from_pretrained(
            "Ruicheng/moge-2-vits-normal",
            revision="26b477f41595707c5db6770294c0d1721e8ed4ed",
            local_files_only=True, cache_dir=Path.home()/".cache/huggingface/hub").eval()
    except OSError:
        pytest.skip("Pinned revision weights not found in local cache")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(4)
        generator = torch.Generator().manual_seed(19)
        image = torch.rand(1, 3, 168, 224, generator=generator)
        with torch.inference_mode():
            expected = model.infer(image, fov_x=65., num_tokens=1200,
                         use_fp16=False, apply_mask=False)["depth"].numpy()
            out = model.forward(image, num_tokens=1200)
        actual = depth_from_outputs(out["points"].numpy(), out["metric_scale"].numpy(),
                                    out["mask"].numpy(), 65.)
        valid = np.isfinite(expected) & (expected > 0)
        assert valid.any()
        assert np.mean(np.abs(actual[valid]-expected[valid])/expected[valid]) < 1e-4
    finally:
        torch.set_num_threads(threads)
