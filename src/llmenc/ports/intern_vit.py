"""InternViT-300M, the vision encoder of InternVL 2.5 to 3.5, as a standalone module.

Adapted from ``modeling_intern_vit.py`` in OpenGVLab/InternVL3_5-1B (commit
2f71cf5; Copyright (c) 2024 OpenGVLab, MIT license). The arithmetic is
unchanged. What differs from the original:

* only the vision transformer is kept (``vision_model.*``); the model's
  connector (a 2x2 pixel shuffle, a LayerNorm over the 4,096 merged channels
  and an MLP, ``mlp1``) is not part of it;
* PyTorch's scaled-dot-product attention in place of FlashAttention;
* it returns a (B, H, W, C) grid of the last block's patch tokens, without
  the class token.

Architecture: a plain pre-norm ViT. A convolutional patch embedding (14-pixel
patches), a class token, a learned 32x32 table of positions (448 pixels;
resized bicubically for another grid, as the original does), then 24 blocks of
width 1024 (16 heads, GELU MLP of 4096, LayerNorm, a learned scale on each
branch). There is no normalization after the last block. The language model
reads the last block.

The checkpoints name the tensors ``vision_model.embeddings.*`` and
``vision_model.encoder.layers.N.*`` (the standalone InternViT repository has no
``vision_model.`` prefix); this module keeps the names below that prefix.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG = dict(depth=24, width=1024, heads=16, mlp=4096, patch=14, image=448, eps=1e-6)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class MLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Layer(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int, eps: float):
        super().__init__()
        self.attn = Attention(width, heads)
        self.mlp = MLP(width, hidden)
        self.norm1 = nn.LayerNorm(width, eps=eps)
        self.norm2 = nn.LayerNorm(width, eps=eps)
        self.ls1 = nn.Parameter(torch.ones(width))
        self.ls2 = nn.Parameter(torch.ones(width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x)) * self.ls1
        return x + self.mlp(self.norm2(x)) * self.ls2


class InternViT(nn.Module):
    num_prefix_tokens = 1

    def __init__(self, config: dict = CONFIG):
        super().__init__()
        c = self.cfg = dict(config)
        side = c["image"] // c["patch"]
        self.side = side
        self.embeddings = nn.Module()
        self.embeddings.class_embedding = nn.Parameter(torch.zeros(1, 1, c["width"]))
        self.embeddings.patch_embedding = nn.Conv2d(3, c["width"], c["patch"], c["patch"])
        self.embeddings.position_embedding = nn.Parameter(torch.zeros(1, side * side + 1, c["width"]))
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(Layer(c["width"], c["heads"], c["mlp"], c["eps"]) for _ in range(c["depth"]))

    def _positions(self, rows: int, cols: int) -> torch.Tensor:
        table = self.embeddings.position_embedding
        grid = table[:, 1:].float().reshape(1, self.side, self.side, -1).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(rows, cols), mode="bicubic", align_corners=False)
        grid = grid.reshape(1, -1, rows * cols).permute(0, 2, 1).to(table.dtype)
        return torch.cat([table[:, :1], grid], dim=1)

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: (B, 3, H, W), ImageNet-normalized, H and W multiples of 14. Returns (B, H/14, W/14, C)."""
        x = self.embeddings.patch_embedding(pixels.to(self.embeddings.patch_embedding.weight.dtype))
        b, _, rows, cols = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = torch.cat([self.embeddings.class_embedding.expand(b, 1, -1).to(x.dtype), x], dim=1)
        x = x + self._positions(rows, cols).to(x.dtype)
        for layer in self.encoder.layers:
            x = layer(x)
        return x[:, 1:].reshape(b, rows, cols, -1)


def load(path, device: str = "cuda", dtype: torch.dtype = torch.float32) -> InternViT:
    from safetensors.torch import load_file

    state = {k.removeprefix("vision_model."): v for k, v in load_file(str(path)).items() if not k.startswith("mlp1.")}
    model = InternViT()
    model.load_state_dict(state, strict=True)
    return model.to(device=device, dtype=dtype).eval()
