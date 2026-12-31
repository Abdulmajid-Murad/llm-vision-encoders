"""The RICE ViT inside LLaVA-OneVision-1.5, as a standalone module.

Adapted from ``modeling_llavaonevision1_5.py`` in lmms-lab/LLaVA-OneVision-1.5-8B-Instruct (commit
e137910, Apache-2.0), classes ``RiceTransformerPretrainedModel``, ``RiceBlock``, ``RiceSdpaAttention``,
``RiceMlp``, ``RicePatchEmbed`` and ``RicePatchMerger``. The arithmetic is unchanged. What differs from
the original:

* a batch of equally sized images is processed as a batch (the original packs every image into one
  sequence and masks the attention between images);
* the original takes its patches in 2x2 blocks (the order of its merger). Attention is global and the
  positions are rotary, so the order changes nothing and the tokens stay in raster order here;
* it returns a (B, H, W, C) grid: the patch tokens after the merger's LayerNorm (``patches``), the same
  before it (``raw``), or the merged tokens the language model receives (``merged``, one per 2x2 patches).

Architecture: a CLIP-style pre-norm ViT-L/14 with rotary positions only. A convolutional patch embedding
without bias, a class token in front (its rotary angles are 32 learned numbers, ``class_pos_emb``), a
LayerNorm, then 24 blocks of width 1024 (16 heads, GELU MLP of 4096, LayerNorm with eps 1e-5) whose
queries and keys are rotated by the row and the column of the patch. No norm after the last block inside
the transformer: the merger starts with a LayerNorm, then concatenates 2x2 patches and applies an MLP.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG = dict(depth=24, width=1024, heads=16, mlp=4096, patch=14, eps=1e-5, theta=10000.0, merge=2, text_width=4096)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, N, heads, head_dim); cos, sin: (N, head_dim)."""
    dtype = x.dtype
    x = x.float()
    return (x * cos.unsqueeze(-2).float() + _rotate_half(x) * sin.unsqueeze(-2).float()).to(dtype)


class Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, -1).unbind(2)
        q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class MLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int, eps: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=eps)
        self.norm2 = nn.LayerNorm(width, eps=eps)
        self.attn = Attention(width, heads)
        self.mlp = MLP(width, hidden)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class RiceViT(nn.Module):
    num_prefix_tokens = 1

    def __init__(self, config: dict = CONFIG):
        super().__init__()
        c = self.cfg = dict(config)
        head_dim = c["width"] // c["heads"]
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, c["width"], c["patch"], c["patch"], bias=False)
        self.class_embedding = nn.Parameter(torch.zeros(c["width"]))
        self.class_pos_emb = nn.Parameter(torch.zeros(1, head_dim // 2))
        self.pre_layernorm = nn.LayerNorm(c["width"], eps=c["eps"])
        self.blocks = nn.ModuleList(Block(c["width"], c["heads"], c["mlp"], c["eps"]) for _ in range(c["depth"]))
        merged = c["width"] * c["merge"] ** 2
        self.merger = nn.Module()
        self.merger.ln_q = nn.LayerNorm(c["width"], eps=c["eps"])
        self.merger.mlp = nn.Sequential(nn.Linear(merged, merged), nn.GELU(), nn.Linear(merged, c["text_width"]))

    def _angles(self, rows: int, cols: int) -> torch.Tensor:
        """(1 + rows*cols, head_dim / 2): the class token's learned angles, then (row, column) angles per patch."""
        c = self.cfg
        dim = c["width"] // c["heads"] // 2
        inv_freq = 1.0 / (c["theta"] ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        freqs = torch.outer(torch.arange(max(rows, cols), dtype=torch.float), inv_freq)
        hpos = torch.arange(rows).unsqueeze(1).expand(-1, cols).flatten()
        wpos = torch.arange(cols).unsqueeze(0).expand(rows, -1).flatten()
        patches = torch.cat([freqs[hpos], freqs[wpos]], dim=-1).to(self.class_pos_emb.device)
        return torch.cat([self.class_pos_emb.float(), patches], dim=0)

    def forward(self, pixels: torch.Tensor, output: str = "patches") -> torch.Tensor:
        """pixels: (B, 3, H, W), CLIP-normalized, H and W multiples of 14 (of 28 for ``merged``)."""
        x = self.patch_embed.proj(pixels.to(self.patch_embed.proj.weight.dtype))
        b, _, rows, cols = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = torch.cat([self.class_embedding.to(x.dtype).expand(b, 1, -1), x], dim=1)
        angles = self._angles(rows, cols)
        emb = torch.cat((angles, angles), dim=-1)
        cos, sin = emb.cos(), emb.sin()
        x = self.pre_layernorm(x)
        for block in self.blocks:
            x = block(x, cos, sin)
        x = x[:, 1:]
        if output == "raw":
            return x.reshape(b, rows, cols, -1)
        x = self.merger.ln_q(x).reshape(b, rows, cols, -1)
        if output == "patches":
            return x
        m = self.cfg["merge"]
        x = x.reshape(b, rows // m, m, cols // m, m, -1).permute(0, 1, 3, 2, 4, 5).reshape(b, rows // m, cols // m, -1)
        return self.merger.mlp(x)


def load(path, device: str = "cuda", dtype: torch.dtype = torch.float32) -> RiceViT:
    from safetensors.torch import load_file

    state = {k.removeprefix("visual."): v for k, v in load_file(str(path)).items() if k.startswith("visual.")}
    model = RiceViT(dict(CONFIG, text_width=state["merger.mlp.2.weight"].shape[0]))
    model.load_state_dict(state, strict=True)
    return model.to(device=device, dtype=dtype).eval()
