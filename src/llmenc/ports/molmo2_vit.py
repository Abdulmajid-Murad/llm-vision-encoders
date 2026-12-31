"""The vision transformer of Molmo2 (Ai2), as a standalone module.

Adapted from ``modeling_molmo2.py`` in allenai/Molmo2-O-7B (commit 7844106,
Apache-2.0), classes ``Molmo2VisionTransformer``, ``Molmo2VisionBlock``,
``ViTMultiHeadDotProductAttention`` and ``ViTMLP``. The arithmetic is
unchanged. What differs from the original:

* only the vision transformer is kept (``model.vision_backbone.image_vit.*``),
  without the attention pooling and the projector that follow it;
* it takes a batch of whole images, normalized to [-1, 1], and cuts the
  patches itself, each flattened (14, 14, channels) as Molmo2's processor does;
* it returns a (B, H, W, C) grid of the last block's patch tokens.

Architecture: SigLIP 2 So400m/14 as Molmo2 keeps it. A linear patch embedding,
a learned 27x27 table of positions (378 pixels; resized with bicubic
interpolation and antialiasing for any other grid, as ``add_pos_emb`` of the
original does), and 25 pre-norm blocks of width 1152 (16 heads, GELU-tanh MLP
of 4304, LayerNorm). SigLIP 2 has 27 blocks and a LayerNorm after them: Molmo2
reads blocks 25 and 19 (``vit_layers`` of -3 and -9 out of 27), builds only
the first 25 and stores only those. There is no norm after the last block.
The language model receives the two blocks' tokens side by side, pooled over
2x2 patches by one attention layer and passed through an MLP.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIG = dict(depth=25, width=1152, heads=16, mlp=4304, patch=14, positions=729, eps=1e-6, read=(24, 18))


class Attention(nn.Module):
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(width, width) for _ in range(4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = (w(x).reshape(b, n, self.heads, -1).transpose(1, 2) for w in (self.wq, self.wk, self.wv))
        out = F.scaled_dot_product_attention(q.float(), k.float(), v.float()).to(x.dtype)
        return self.wo(out.transpose(1, 2).reshape(b, n, c))


class MLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.w1 = nn.Linear(width, hidden)
        self.w2 = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.gelu(self.w1(x), approximate="tanh"))


class Block(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int, eps: float):
        super().__init__()
        self.attention = Attention(width, heads)
        self.feed_forward = MLP(width, hidden)
        self.attention_norm = nn.LayerNorm(width, eps=eps)
        self.ffn_norm = nn.LayerNorm(width, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.feed_forward(self.ffn_norm(x))


class Molmo2ViT(nn.Module):
    def __init__(self, config: dict = CONFIG):
        super().__init__()
        c = self.cfg = dict(config)
        self.positional_embedding = nn.Parameter(torch.zeros(c["positions"], c["width"]))
        self.patch_embedding = nn.Linear(c["patch"] * c["patch"] * 3, c["width"])
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.ModuleList(
            Block(c["width"], c["heads"], c["mlp"], c["eps"]) for _ in range(c["depth"])
        )

    @property
    def blocks(self):
        return self.transformer.resblocks

    def positions(self, rows: int, cols: int) -> torch.Tensor:
        side = int(math.sqrt(self.positional_embedding.shape[0]))
        pos = self.positional_embedding.reshape(side, side, -1)
        if (rows, cols) != (side, side):
            pos = F.interpolate(
                pos.unsqueeze(0).permute(0, 3, 1, 2).float(), size=(rows, cols), mode="bicubic", align_corners=False,
                antialias=True,
            )
            pos = pos.permute(0, 2, 3, 1).squeeze(0)
        return pos.reshape(-1, pos.shape[-1])

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """pixels: (B, 3, H, W) in [-1, 1], H and W multiples of 14. Returns the last block's tokens, (B, H/14, W/14, C)."""
        p = self.cfg["patch"]
        b, c, h, w = pixels.shape
        rows, cols = h // p, w // p
        patches = pixels.reshape(b, c, rows, p, cols, p).permute(0, 2, 4, 3, 5, 1).reshape(b, rows * cols, p * p * c)
        x = self.patch_embedding(patches.to(self.patch_embedding.weight.dtype))
        x = x + self.positions(rows, cols)[None].to(x.dtype)
        for block in self.transformer.resblocks:
            x = block(x)
        return x.reshape(b, rows, cols, -1)


def load(path, device: str = "cuda", dtype: torch.dtype = torch.float32) -> Molmo2ViT:
    from safetensors.torch import load_file

    prefix = "model.vision_backbone.image_vit."
    state = {k.removeprefix(prefix): v for k, v in load_file(str(path)).items() if k.startswith(prefix)}
    depth = 1 + max(int(k.split(".")[2]) for k in state if k.startswith("transformer.resblocks."))
    model = Molmo2ViT(dict(CONFIG, depth=depth, positions=state["positional_embedding"].shape[0]))
    model.load_state_dict(state, strict=True)
    return model.to(device=device, dtype=dtype).eval()
