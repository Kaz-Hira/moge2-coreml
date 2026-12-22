"""Show that bilinear interpolation rewrites (matmul, transposed conv, fused conv) match the original op numerically."""
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn
F = torch.nn.functional

from moge2_coreml.moge_ops import (ConvTransposeUpsample2x, FusedUpsample2xConv, bilinear_matrices,
                                      is_bilinear_up2_resampler, linear_resize, rewrite_bilinear_resamplers)

TOL = dict(atol=1e-5, rtol=1e-5)


def up2(x):
    return F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)


def max_error(actual, expected):
    return float((actual - expected).abs().max())


@pytest.mark.parametrize("antialias", [False, True])
@pytest.mark.parametrize("shape,size", [
    ((392, 518), (420, 560)),   # encoder input resize (upscale, called with antialias=True)
    ((480, 640), (392, 518)),   # final output resize (downscale, antialias=False)
    ((20, 30), (17, 23)),
])
def test_bilinear_matrix_parity(antialias, shape, size):
    torch.manual_seed(0)
    x = torch.rand(1, 3, *shape)
    mh, mw = bilinear_matrices(*shape, *size, antialias=antialias)
    assert mh.shape == (size[0], shape[0]) and mw.shape == (shape[1], size[1])
    expected = F.interpolate(x, size, mode="bilinear", align_corners=False, antialias=antialias)
    actual = mh @ x @ mw
    assert max_error(actual, expected) < 1e-5
    torch.testing.assert_close(actual, expected, **TOL)
    # The linear form used by export produces the same values.
    via_linear = linear_resize(x, mh, mw.T.contiguous())
    assert max_error(via_linear, expected) < 1e-5
    torch.testing.assert_close(via_linear, expected, **TOL)


def test_bilinear_upsample_antialias_is_identity_for_upscaling():
    """For upscaling, antialias=True and False are mathematically identical (basis for rewriting encoder input).

    In float32, weight calculation order can differ by ~1e-5 on some rows, so verify in float64.
    """
    torch.manual_seed(1)
    x = torch.rand(1, 3, 392, 518, dtype=torch.float64)
    a = F.interpolate(x, (420, 560), mode="bilinear", align_corners=False, antialias=True)
    b = F.interpolate(x, (420, 560), mode="bilinear", align_corners=False, antialias=False)
    assert max_error(a, b) < 1e-12
    assert max_error(*(F.interpolate(x.float(), (420, 560), mode="bilinear", align_corners=False, antialias=aa)
                       for aa in (True, False))) < 1e-4


@pytest.mark.parametrize("shape", [(1, 64, 240, 320), (2, 5, 7, 9), (1, 1, 1, 1), (1, 3, 2, 3)])
def test_conv_transpose_upsample_parity(shape):
    torch.manual_seed(2)
    x = torch.randn(*shape)
    module = ConvTransposeUpsample2x(shape[1])
    actual = module(x)
    expected = up2(x)
    assert actual.shape == expected.shape
    assert max_error(actual, expected) < 1e-5
    torch.testing.assert_close(actual, expected, **TOL)


def test_conv_transpose_upsample_exact_at_borders():
    """Matches up to boundary values up[0] = x[0], up[2N-1] = x[N-1]."""
    x = torch.arange(1., 7.).reshape(1, 1, 1, 6)
    actual = ConvTransposeUpsample2x(1)(x)
    assert torch.equal(actual[..., 0, 0], x[..., 0, 0]) and torch.equal(actual[..., 1, -1], x[..., 0, -1])
    torch.testing.assert_close(actual, up2(x), atol=1e-6, rtol=0)


@pytest.mark.parametrize("in_channels,out_channels,shape", [(64, 32, (240, 320)), (5, 3, (7, 9)), (2, 2, (1, 2))])
@pytest.mark.parametrize("bias", [True, False])
def test_fused_upsample_conv_parity(in_channels, out_channels, shape, bias):
    torch.manual_seed(3)
    conv = nn.Conv2d(in_channels, out_channels, 3, padding=1, padding_mode="replicate", bias=bias)
    x = torch.randn(1, in_channels, *shape)
    fused = FusedUpsample2xConv(conv)
    with torch.no_grad():
        expected = conv(up2(x))
        actual = fused(x)
    assert actual.shape == expected.shape == (1, out_channels, 2 * shape[0], 2 * shape[1])
    assert max_error(actual, expected) < 1e-5
    torch.testing.assert_close(actual, expected, **TOL)


def test_fused_upsample_conv_rejects_other_convs():
    with pytest.raises(ValueError):
        FusedUpsample2xConv(nn.Conv2d(4, 4, 3, padding=1))  # zero padding
    with pytest.raises(ValueError):
        FusedUpsample2xConv(nn.Conv2d(4, 4, 1))


class Stack(nn.Module):
    """Minimal module with resamplers shaped like MoGe's ConvStack."""

    def __init__(self):
        super().__init__()
        self.resamplers = nn.ModuleList([
            nn.Sequential(nn.ConvTranspose2d(8, 8, 2, stride=2), nn.Conv2d(8, 8, 3, padding=1, padding_mode="replicate")),
            nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                          nn.Conv2d(8, 4, 3, padding=1, padding_mode="replicate")),
        ])

    def forward(self, x):
        for resampler in self.resamplers:
            x = resampler(x)
        return x


@pytest.mark.parametrize("mode", ["convtranspose", "fused"])
def test_rewrite_bilinear_resamplers(mode):
    torch.manual_seed(4)
    model = nn.ModuleDict({"neck": Stack(), "head": Stack()})
    x = torch.randn(1, 8, 6, 7)
    with torch.no_grad():
        expected = {k: m(x) for k, m in model.items()}
    assert is_bilinear_up2_resampler(model["neck"].resamplers[1])
    assert not is_bilinear_up2_resampler(model["neck"].resamplers[0])
    assert rewrite_bilinear_resamplers(model, mode) == 2
    assert not any(isinstance(m, nn.Upsample) for m in model.modules())
    with torch.no_grad():
        for k, m in model.items():
            torch.testing.assert_close(m(x), expected[k], **TOL)
    assert rewrite_bilinear_resamplers(model, mode) == 0


def test_rewrite_rejects_unknown_mode():
    with pytest.raises(ValueError):
        rewrite_bilinear_resamplers(Stack(), "nearest")
