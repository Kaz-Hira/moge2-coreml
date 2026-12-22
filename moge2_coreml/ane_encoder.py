"""Rewrite DINOv2 encoder Transformer blocks to ANE-friendly (B, C, 1, S) + 1x1 Conv2d.

Adapted from facebookresearch/dinov2 (Apache-2.0) and microsoft/MoGe (MIT).
Like Apple ml-ane-transformers, this keeps token sequences as 4D NCHW tensors (B, C, 1, S)
and replaces all nn.Linear layers in blocks (qkv, proj, MLP fc1/fc2 or SwiGLU w12/w3) with 1x1 Conv2d.
Weights and biases are copied directly from the pretrained parameters, so it is mathematically equivalent (up to float rounding).
"""
import types
import torch
import torch.nn as nn
import torch.nn.functional as F


def linear_to_conv2d(linear: nn.Linear) -> nn.Conv2d:
    """Create a 1x1 nn.Conv2d(in, out, 1) equivalent to nn.Linear(in, out) by copying weights."""
    conv = nn.Conv2d(linear.in_features, linear.out_features, kernel_size=1, bias=linear.bias is not None)
    with torch.no_grad():
        conv.weight.copy_(linear.weight.detach().to(conv.weight.dtype).unsqueeze(-1).unsqueeze(-1))
        if linear.bias is not None:
            conv.bias.copy_(linear.bias.detach().to(conv.bias.dtype))
    for param in conv.parameters():
        param.requires_grad_(False)
    return conv


class LayerNormBC1S(nn.Module):
    """LayerNorm over the channel axis (dim=1) for (B, C, 1, S). Normalizes each token independently."""

    def __init__(self, norm: nn.LayerNorm):
        super().__init__()
        dim = norm.normalized_shape[0]
        self.eps = float(norm.eps)
        self.register_buffer("weight", norm.weight.detach().clone().view(1, dim, 1, 1))
        if norm.bias is not None:
            self.register_buffer("bias", norm.bias.detach().clone().view(1, dim, 1, 1))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        diff = x - mean
        var = (diff * diff).mean(dim=1, keepdim=True)
        y = diff * torch.rsqrt(var + self.eps) * self.weight
        return y + self.bias if self.bias is not None else y


class LayerScaleBC1S(nn.Module):
    """LayerScale for (B, C, 1, S)."""

    def __init__(self, layer_scale: nn.Module):
        super().__init__()
        gamma = layer_scale.gamma.detach().clone()
        self.register_buffer("gamma", gamma.view(1, gamma.numel(), 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class ANEAttention(nn.Module):
    """(B, C, 1, S) + 1x1 Conv2d version of DINOv2 Attention."""

    def __init__(self, attn: nn.Module):
        super().__init__()
        self.num_heads = int(attn.num_heads)
        self.qkv = linear_to_conv2d(attn.qkv)
        self.proj = linear_to_conv2d(attn.proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, s = x.shape
        head_dim = c // self.num_heads
        # (B, 3*C, 1, S) -> (3, B, H, S, head_dim)
        qkv = self.qkv(x).reshape(b, 3, self.num_heads, head_dim, s).permute(1, 0, 2, 4, 3)
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.permute(0, 1, 3, 2).reshape(b, c, 1, s)
        return self.proj(out)


class ANEMlp(nn.Module):
    """(B, C, 1, S) + 1x1 Conv2d version of DINOv2 Mlp."""

    def __init__(self, mlp: nn.Module):
        super().__init__()
        self.fc1 = linear_to_conv2d(mlp.fc1)
        self.act = mlp.act
        self.fc2 = linear_to_conv2d(mlp.fc2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class ANESwiGLU(nn.Module):
    """(B, C, 1, S) + 1x1 Conv2d version of DINOv2 SwiGLUFFN."""

    def __init__(self, ffn: nn.Module):
        super().__init__()
        self.w12 = linear_to_conv2d(ffn.w12)
        self.w3 = linear_to_conv2d(ffn.w3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=1)
        return self.w3(F.silu(x1) * x2)


class ANEBlock(nn.Module):
    """(B, C, 1, S) version of DINOv2 Transformer Block. Inference only (drop_path is identity)."""

    def __init__(self, block: nn.Module):
        super().__init__()
        self.norm1 = LayerNormBC1S(block.norm1)
        self.attn = ANEAttention(block.attn)
        self.ls1 = LayerScaleBC1S(block.ls1) if hasattr(block.ls1, "gamma") else nn.Identity()
        self.norm2 = LayerNormBC1S(block.norm2)
        if hasattr(block.mlp, "fc1"):
            self.mlp = ANEMlp(block.mlp)
        elif hasattr(block.mlp, "w12"):
            self.mlp = ANESwiGLU(block.mlp)
        else:
            raise TypeError(f"Unsupported FFN module: {type(block.mlp)}")
        self.ls2 = LayerScaleBC1S(block.ls2) if hasattr(block.ls2, "gamma") else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


def rewrite_encoder_bc1s(model: nn.Module) -> int:
    """Rewrite MoGeModel.encoder to (B, C, 1, S) + 1x1 Conv2d form and return the number of replaced Linear layers."""
    encoder = model.encoder
    backbone = encoder.backbone
    replaced_linears = 0

    def convert_block(blk: nn.Module) -> nn.Module:
        nonlocal replaced_linears
        if isinstance(blk, nn.Identity) or isinstance(blk, ANEBlock):
            return blk
        if hasattr(blk, "attn") and hasattr(blk, "mlp"):
            replaced_linears += 4  # qkv, proj, fc1/w12, fc2/w3
            return ANEBlock(blk)
        raise TypeError(f"Unexpected block module: {type(blk)}")

    if getattr(backbone, "chunked_blocks", False):
        for chunk in backbone.blocks:
            for idx, blk in enumerate(chunk):
                chunk[idx] = convert_block(blk)
    else:
        for idx, blk in enumerate(backbone.blocks):
            backbone.blocks[idx] = convert_block(blk)

    backbone.norm_bc1s = LayerNormBC1S(backbone.norm)

    def get_intermediate_layers_bc1s(self_backbone, x: torch.Tensor, n=1):
        tokens = self_backbone.prepare_tokens_with_masks(x)  # (B, S, C)
        hidden = tokens.transpose(1, 2).unsqueeze(2).contiguous()  # (B, C, 1, S)
        outputs = []
        if getattr(self_backbone, "chunked_blocks", False):
            total_block_len = len(self_backbone.blocks[-1])
            blocks_to_take = set(range(total_block_len - n, total_block_len) if isinstance(n, int) else n)
            i = 0
            for block_chunk in self_backbone.blocks:
                for blk in block_chunk[i:]:
                    hidden = blk(hidden)
                    if i in blocks_to_take:
                        outputs.append(hidden)
                    i += 1
        else:
            total_block_len = len(self_backbone.blocks)
            blocks_to_take = set(range(total_block_len - n, total_block_len) if isinstance(n, int) else n)
            for i, blk in enumerate(self_backbone.blocks):
                hidden = blk(hidden)
                if i in blocks_to_take:
                    outputs.append(hidden)
        normed = [self_backbone.norm_bc1s(out) for out in outputs]
        reg = self_backbone.num_register_tokens
        return [(out[:, :, 0, 1 + reg:], out[:, :, 0, 0]) for out in normed]

    backbone.get_intermediate_layers_bc1s = types.MethodType(get_intermediate_layers_bc1s, backbone)

    def encoder_forward_bc1s(self_enc, image: torch.Tensor, token_rows, token_cols, return_class_token: bool = False):
        image_14 = F.interpolate(
            image,
            (token_rows * 14, token_cols * 14),
            mode="bilinear",
            align_corners=False,
            antialias=not self_enc.onnx_compatible_mode,
        )
        image_14 = (image_14 - self_enc.image_mean) / self_enc.image_std
        features = self_enc.backbone.get_intermediate_layers_bc1s(image_14, n=self_enc.intermediate_layers)
        b = image.shape[0]
        x = torch.stack(
            [
                proj(patch_bc.reshape(b, self_enc.dim_features, int(token_rows), int(token_cols)))
                for proj, (patch_bc, _) in zip(self_enc.output_projections, features)
            ],
            dim=1,
        ).sum(dim=1)
        if return_class_token:
            return x, features[-1][1]
        return x

    encoder.forward = types.MethodType(encoder_forward_bc1s, encoder)
    return replaced_linears
