"""Numerically equivalent interpolation matrices and bilinear x2 conv rewrites for fixed-resolution export.

To avoid `upsample_bilinear` on Core ML (ANE), MoGe-2's interpolation is replaced with three forms:
- Arbitrary-size bicubic / bilinear: fixed separable matmul `mh @ x @ mw`
- bilinear x2 (align_corners=False): replicate pad 1 -> depthwise ConvTranspose2d(k4, s2, p3)
- bilinear x2 -> 3x3 conv (replicate): 3x3 conv at low resolution (4x channels) -> pixel_shuffle
All are mathematically equivalent to the original ops up to floating-point rounding (tests/test_upsample_rewrite.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# 1D taps for bilinear x2 (align_corners=False). Output 2i mixes x[i-1], x[i] at 0.25:0.75,
# output 2i+1 mixes x[i], x[i+1] at 0.75:0.25. Boundary matches replicate (up[0]=x[0]).
UP2_TAPS = (0.25, 0.75)


def resize_matrices(h, w, oh, ow, mode="bicubic", align_corners=False, antialias=False,
                    interpolate=None, scale_factor=None, recompute_scale_factor=None):
    """Return separable matrices (mh[oh,h], mw[w,ow]) equivalent to `interpolate(x, mode)`.

    Takes the original interpolate function as an argument to avoid recursive patching.
    """
    interpolate = F.interpolate if interpolate is None else interpolate
    # Width-1 images with antialias do not reproduce vertical weights, so generate both axes horizontally.
    ih = torch.eye(h).reshape(h, 1, 1, h)
    iw = torch.eye(w).reshape(w, 1, 1, w)
    if scale_factor is None:
        kh, kw = {"size": (1, oh)}, {"size": (1, ow)}
    else:
        # Keep the original scale_factor without dropping DINO's +0.1 offset.
        kh = {"scale_factor": (1., float(scale_factor[0])), "recompute_scale_factor": recompute_scale_factor}
        kw = {"scale_factor": (1., float(scale_factor[1])), "recompute_scale_factor": recompute_scale_factor}
    mh = interpolate(ih, mode=mode, align_corners=align_corners,
                     antialias=antialias, **kh)[:, 0, 0, :].T.contiguous()
    mw = interpolate(iw, mode=mode, align_corners=align_corners,
                     antialias=antialias, **kw)[:, 0, 0, :].contiguous()
    return mh, mw


def bicubic_matrices(h, w, oh, ow, align_corners=False, antialias=False, interpolate=None,
                     scale_factor=None, recompute_scale_factor=None):
    return resize_matrices(h, w, oh, ow, "bicubic", align_corners, antialias, interpolate,
                           scale_factor, recompute_scale_factor)


def bilinear_matrices(h, w, oh, ow, align_corners=False, antialias=False, interpolate=None):
    return resize_matrices(h, w, oh, ow, "bilinear", align_corners, antialias, interpolate)


def linear_resize(x, mh, mw_t):
    """Compute `mh @ x @ mw` via transpose -> linear(mh) -> transpose -> linear(mw^T).

    The output of `matmul(const, x)` becomes a matrix layout on ANE, causing subsequent channelwise
    broadcasts (encoder input normalization sub) or convs to fall back to CPU (verified via MLComputePlan).
    The linear form keeps NCHW so subsequent ops stay on ANE. mw_t is the transpose of mw [ow, w].
    """
    y = F.linear(x.transpose(-1, -2), mh).transpose(-1, -2)
    return F.linear(y, mw_t)


class ConvTransposeUpsample2x(nn.Module):
    """Depthwise transposed convolution equivalent to bilinear x2 (align_corners=False).

    Applying kernel 4 / stride 2 transposed conv to replicate-pad-1 input (N+2) yields length 2N+6,
    and PyTorch padding=3 trims 3 elements from each end to return 2N. Weights are outer([.25,.75,.75,.25]).
    """

    def __init__(self, channels):
        super().__init__()
        self.conv = nn.ConvTranspose2d(channels, channels, kernel_size=4, stride=2, padding=3,
                                       groups=channels, bias=False)
        taps = torch.tensor([UP2_TAPS[0], UP2_TAPS[1], UP2_TAPS[1], UP2_TAPS[0]])
        with torch.no_grad():
            self.conv.weight.copy_(torch.outer(taps, taps).expand(channels, 1, 4, 4))
        self.conv.weight.requires_grad_(False)

    def forward(self, x):
        return self.conv(F.pad(x, (1, 1, 1, 1), mode="replicate"))


def _phase_matrices():
    """U[p, s, a]: how low-res 3-tap a(i-1, i, i+1) contributes to output 3-tap s(m-1, m, m+1) at phase p."""
    lo, hi = UP2_TAPS
    return torch.tensor([
        [[hi, lo, 0.], [lo, hi, 0.], [0., hi, lo]],   # m = 2i
        [[lo, hi, 0.], [0., hi, lo], [0., lo, hi]],   # m = 2i + 1
    ])


class FusedUpsample2xConv(nn.Module):
    """Fuse Upsample(bilinear x2) -> Conv2d(3x3, replicate pad 1) into a single 3x3 conv + pixel_shuffle.

    Fused weights per phase (p, q) are U_p^T K U_q. Since bilinear boundary up[0] = x[0] matches
    replicate pad on the low-res side, this is exact up to the image edges.
    Avoiding the intermediate high-res tensor (Cx2Hx2W) reduces ANE memory round-trips.
    """

    def __init__(self, conv):
        super().__init__()
        if (conv.kernel_size != (3, 3) or conv.stride != (1, 1) or conv.padding != (1, 1)
                or conv.padding_mode != "replicate" or conv.groups != 1 or conv.dilation != (1, 1)):
            raise ValueError(f"Only 3x3 / stride 1 / replicate pad 1 conv can be fused: {conv}")
        out_channels, in_channels = conv.weight.shape[:2]
        u = _phase_matrices().to(conv.weight.dtype)
        with torch.no_grad():
            fused = torch.einsum("psa,oist,qtb->opqiab", u, conv.weight.detach(), u)
        self.conv = nn.Conv2d(in_channels, out_channels * 4, kernel_size=3, bias=conv.bias is not None)
        with torch.no_grad():
            self.conv.weight.copy_(fused.reshape(out_channels * 4, in_channels, 3, 3))
            if conv.bias is not None:
                self.conv.bias.copy_(conv.bias.detach().repeat_interleave(4))
        for parameter in self.conv.parameters():
            parameter.requires_grad_(False)

    def forward(self, x):
        return F.pixel_shuffle(self.conv(F.pad(x, (1, 1, 1, 1), mode="replicate")), 2)


def is_bilinear_up2_resampler(module):
    """MoGe Resampler('bilinear'): Sequential(Upsample(x2, bilinear), Conv2d)."""
    if not isinstance(module, nn.Sequential) or len(module) != 2:
        return False
    up, conv = module
    return (isinstance(up, nn.Upsample) and up.mode == "bilinear"
            and up.scale_factor is not None and float(up.scale_factor) == 2.0
            and isinstance(conv, nn.Conv2d))


def rewrite_bilinear_resamplers(model, mode):
    """Replace bilinear x2 Resamplers in all modules with `resamplers` ModuleList, returning replacement count.

    mode: "convtranspose" (replace Upsample only, keep conv) / "fused" (fuse Upsample and conv).
    """
    if mode not in ("convtranspose", "fused"):
        raise ValueError(f"unknown mode: {mode}")
    count = 0
    for module in model.modules():
        resamplers = getattr(module, "resamplers", None)
        if not isinstance(resamplers, nn.ModuleList):
            continue
        for index, resampler in enumerate(resamplers):
            if not is_bilinear_up2_resampler(resampler):
                continue
            conv = resampler[1]
            if mode == "convtranspose":
                resamplers[index] = nn.Sequential(ConvTransposeUpsample2x(conv.in_channels), conv)
            else:
                resamplers[index] = FusedUpsample2xConv(conv)
            count += 1
    return count
