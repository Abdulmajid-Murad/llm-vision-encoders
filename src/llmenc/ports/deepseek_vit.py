"""DeepSeek-ViT, the vision encoder of DeepSeek-V4.1-Flash, as a standalone module.

Adapted from ``inference/vision.py`` in deepseek-ai/DeepSeek-V4.1-Flash-1017
(commit 08c8657, MIT license, Copyright (c) 2023 DeepSeek). The arithmetic is
unchanged. What differs from the original:

* only the vision transformer and its aligner are kept, so it loads without
  the language model;
* a batch of equally sized images is processed as a batch (the original takes
  the patches of one image);
* it returns a (B, H, W, C) grid: the patch tokens after the final RMSNorm
  (``patches``, one per 14x14 pixels), the same before that norm (``raw``), or
  the tokens the language model receives (``merged``, one per 3x3 patches,
  after the aligner; the grid is padded with zeros to a multiple of three, as
  in the original).

Architecture: 32 pre-norm blocks of width 1024 with RMSNorm, 16 heads with a
2-D rotary embedding (half of each head's channels turn with the row, half
with the column) and a SwiGLU MLP of inner width 2816 without biases. The
patch embedding is a linear layer over the 3x14x14 pixels of a patch. There is
no absolute position embedding, no class token and no register tokens. The
aligner concatenates each 3x3 block of patch tokens (9,216 channels) and maps
it to the language model's width with two linear layers and a GELU.

The checkpoint names the tensors ``vision.*`` and ``aligner.*``; this module
keeps the names below those prefixes.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG = dict(depth=32, width=1024, heads=16, inter=2816, patch=14, theta=10000.0, ratio=3, text_width=5120)


def rope_cos_sin(rows: int, cols: int, dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(rows*cols, 1, dim) cosines and sines: the first half of the angles from the row, the second from the column."""
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    hpos = torch.arange(rows).unsqueeze(1).expand(rows, cols)
    wpos = torch.arange(cols).unsqueeze(0).expand(rows, cols)
    freqs = torch.stack([hpos, wpos], dim=-1).reshape(-1, 2, 1).float() * inv_freq
    freqs = freqs.flatten(1)
    return freqs.cos().unsqueeze(1), freqs.sin().unsqueeze(1)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    dtype = x.dtype
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight * x).to(dtype)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads, self.head_dim = heads, width // heads
        self.wqkv = nn.Linear(width, 3 * width)
        self.wo = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q, k, v = (t.view(b, n, self.heads, self.head_dim) for t in self.wqkv(x).chunk(3, dim=-1))
        q, k = apply_rotary(q, cos, sin), apply_rotary(k, cos, sin)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.wo(out.transpose(1, 2).reshape(b, n, -1))


class MLP(nn.Module):
    def __init__(self, width: int, inter: int):
        super().__init__()
        self.w1 = nn.Linear(width, 2 * inter, bias=False)
        self.w2 = nn.Linear(inter, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w1(x).chunk(2, dim=-1)
        return self.w2(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, width: int, heads: int, inter: int):
        super().__init__()
        self.norm1 = RMSNorm(width)
        self.attn = Attention(width, heads)
        self.norm2 = RMSNorm(width)
        self.mlp = MLP(width, inter)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class Aligner(nn.Module):
    def __init__(self, width: int, ratio: int, text_width: int):
        super().__init__()
        self.ratio = ratio
        self.w1 = nn.Linear(width * ratio * ratio, text_width)
        self.w2 = nn.Linear(text_width, text_width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, rows, cols, C) -> (B, ceil(rows / 3), ceil(cols / 3), text_width)."""
        r = self.ratio
        b, rows, cols, _ = x.shape
        x = F.pad(x.permute(0, 3, 1, 2), (0, -cols % r, 0, -rows % r))
        out_rows, out_cols = x.shape[-2] // r, x.shape[-1] // r
        x = F.unfold(x, r, stride=r).transpose(1, 2)
        return self.w2(F.gelu(self.w1(x))).reshape(b, out_rows, out_cols, -1)


class DeepSeekViT(nn.Module):
    def __init__(self, config: dict = CONFIG):
        super().__init__()
        c = self.cfg = dict(config)
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Linear(3 * c["patch"] ** 2, c["width"])
        self.blocks = nn.ModuleList(Block(c["width"], c["heads"], c["inter"]) for _ in range(c["depth"]))
        self.norm = RMSNorm(c["width"])
        self.aligner = Aligner(c["width"], c["ratio"], c["text_width"])

    def forward(self, pixels: torch.Tensor, output: str = "patches") -> torch.Tensor:
        """pixels: (B, 3, H, W) normalized to [-1, 1], H and W multiples of 14."""
        c = self.cfg
        p = c["patch"]
        b, _, h, w = pixels.shape
        rows, cols = h // p, w // p
        patches = pixels.reshape(b, 3, rows, p, cols, p).permute(0, 2, 4, 1, 3, 5).reshape(b, rows * cols, 3 * p * p)
        x = self.patch_embed.proj(patches.to(self.patch_embed.proj.weight.dtype))
        cos, sin = rope_cos_sin(rows, cols, c["width"] // c["heads"] // 2, c["theta"])
        cos, sin = cos.to(x.device), sin.to(x.device)
        for block in self.blocks:
            x = block(x, cos, sin)
        if output == "raw":
            return x.reshape(b, rows, cols, -1)
        x = self.norm(x).reshape(b, rows, cols, -1)
        if output == "patches":
            return x
        return self.aligner(x)


def load(path, device: str = "cuda", dtype: torch.dtype = torch.float32) -> DeepSeekViT:
    from safetensors.torch import load_file

    state = {}
    for key, value in load_file(str(path)).items():
        if key.startswith("vision."):
            state[key.removeprefix("vision.")] = value
        elif key.startswith("aligner."):
            state[key] = value
    model = DeepSeekViT()
    missing, unexpected = model.load_state_dict(state, strict=True)
    assert not missing and not unexpected
    return model.to(device=device, dtype=dtype).eval()


# --------------------------------------------------------------------------
# Notice of the code this module is adapted from.
#
# deepseek-ai/DeepSeek-V4.1-Flash-1017, LICENSE:
#   MIT License
#
#   Copyright (c) 2023 DeepSeek
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
