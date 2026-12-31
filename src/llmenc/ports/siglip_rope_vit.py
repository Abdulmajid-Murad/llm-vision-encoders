"""SigLIP So400m as multimodal language models rebuild it for native resolution: Ovis2.5 (AIDC-AI)
and Keye-VL 1.5 (Kuaishou), which add rotary positions, and MiniCPM-V 4.5 (OpenBMB), which does not.

Adapted from ``modeling_ovis2_5.py`` in ATH-MaaS/Ovis2.5-9B (commit d73b228, Apache-2.0; classes
``Siglip2VisionTransformer``, ``Siglip2Encoder``, ``Siglip2EncoderLayer``, ``Siglip2Attention``,
``Siglip2VisionEmbeddings``) and from ``modeling_keye_vl_1_5.py`` in Kling-Keye-Official/Keye-VL-1_5-8B
(commit b4d413e, Apache-2.0; classes ``KeyeVL1_5VisionTransformer``, ``KeyeVL1_5VisionEncoder``,
``KeyeVL1_5VisionEncoderLayer``, ``KeyeVL1_5VisionAttention``, ``KeyeVL1_5VisionEmbeddings``) and
from ``modeling_navit_siglip.py`` in openbmb/MiniCPM-V-4_5 (commit 14a2004, Apache-2.0; classes
``SiglipVisionTransformer``, ``SiglipEncoder``, ``SiglipEncoderLayer``, ``SiglipAttention``,
``SiglipVisionEmbeddings``; itself "copied from HuggingFaceM4/siglip-so400m-14-980-flash-attn2-navit").
The arithmetic is unchanged. What differs from the originals:

* only the vision transformer is kept, without the heads and projectors that follow it;
* a batch of equally sized images is processed as a batch with PyTorch's scaled-dot-product
  attention instead of packed FlashAttention;
* Ovis2.5 carries its tokens in 2x2 blocks (the order of its head) and puts them back afterwards.
  Every block attends over the whole image (``fullatt_block_indexes`` is unset in the released
  config), so the order changes nothing and the tokens stay in raster order here;
* it returns a (B, H, W, C) grid of patch tokens.

All are SigLIP So400m: a convolutional patch embedding, a learned table of positions, then 27
pre-norm blocks of width 1152 (16 heads, GELU-tanh MLP of 4304, LayerNorm). In Ovis2.5 and Keye the
table is the one of the checkpoint they start from, resized to the grid, and the queries and keys
are rotated by the row and the column of the patch (half of a head's channel pairs each, theta
10000). MiniCPM-V has a 70x70 table (980 pixels) and no rotary positions: a patch takes the entry
of the bucket its relative position falls in, so a small grid reads a subsample of the table.

=========  =====  =========================  ==================  ==============================
           patch  position table             resized             what the model reads
=========  =====  =========================  ==================  ==============================
Ovis2.5    16     32x32 (SigLIP 2, 512 px)   bicubic             the last block as it is; the
                                                                 checkpoint's post_layernorm is
                                                                 not used (``hidden_states[-1]``)
Keye 1.5   14     27x27 (SigLIP, 384 px)     bilinear            the last block after
                                                                 post_layernorm
MiniCPM-V  14     70x70 (980 px)             by bucket           the last block after
4.5                                                              post_layernorm
=========  =====  =========================  ==================  ==============================
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

CONFIGS = {
    "ovis25": dict(
        depth=27, width=1152, heads=16, mlp=4304, patch=16, side=32, eps=1e-6, theta=10000.0, interp="bicubic",
        final_norm=False, prefix="visual_tokenizer.vit.vision_model.",
    ),
    "keye15": dict(
        depth=27, width=1152, heads=16, mlp=4304, patch=14, side=27, eps=1e-6, theta=10000.0, interp="bilinear",
        final_norm=True, prefix="visual.vision_model.",
    ),
    "minicpmv45": dict(
        depth=27, width=1152, heads=16, mlp=4304, patch=14, side=70, eps=1e-6, theta=None, interp="bucket",
        final_norm=True, prefix="vpm.",
    ),
}


def rope_cos_sin(rows: int, cols: int, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(rows*cols, head_dim): the angles of (row, column), repeated over the two halves of a head."""
    dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    freqs = torch.outer(torch.arange(max(rows, cols), dtype=torch.float), inv_freq)
    hpos = torch.arange(rows).unsqueeze(1).expand(-1, cols).flatten()
    wpos = torch.arange(cols).unsqueeze(0).expand(rows, -1).flatten()
    rotary = torch.cat([freqs[hpos], freqs[wpos]], dim=-1)
    emb = torch.cat((rotary, rotary), dim=-1)
    return emb.cos(), emb.sin()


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
        self.k_proj, self.v_proj, self.q_proj, self.out_proj = (nn.Linear(width, width) for _ in range(4))

    def forward(self, x: torch.Tensor, cos: torch.Tensor | None, sin: torch.Tensor | None) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = (p(x).view(b, n, self.heads, -1) for p in (self.q_proj, self.k_proj, self.v_proj))
        if cos is not None:
            q, k = _apply_rope(q, cos, sin), _apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.out_proj(out.transpose(1, 2).reshape(b, n, c))


class MLP(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(width, hidden)
        self.fc2 = nn.Linear(hidden, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class Layer(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int, eps: float):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(width, eps=eps)
        self.self_attn = Attention(width, heads)
        self.layer_norm2 = nn.LayerNorm(width, eps=eps)
        self.mlp = MLP(width, hidden)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.layer_norm1(x), cos, sin)
        return x + self.mlp(self.layer_norm2(x))


class SiglipRopeViT(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        c = self.cfg = dict(config)
        self.embeddings = nn.Module()
        self.embeddings.patch_embedding = nn.Conv2d(3, c["width"], c["patch"], c["patch"])
        self.embeddings.position_embedding = nn.Embedding(c["side"] * c["side"], c["width"])
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList(Layer(c["width"], c["heads"], c["mlp"], c["eps"]) for _ in range(c["depth"]))
        self.post_layernorm = nn.LayerNorm(c["width"], eps=c["eps"])

    def forward(self, pixels: torch.Tensor, output: str = "patches") -> torch.Tensor:
        """pixels: (B, 3, H, W) in [-1, 1], H and W multiples of the patch size.

        ``patches``: what the model reads (see the table above). ``raw``: the last block. ``normed``: the
        last block through post_layernorm."""
        c = self.cfg
        x = self.embeddings.patch_embedding(pixels.to(self.embeddings.patch_embedding.weight.dtype))
        b, _, rows, cols = x.shape
        x = x.flatten(2).transpose(1, 2)
        if c["interp"] == "bucket":  # MiniCPM-V: the table entry of the bucket a patch's relative position falls in
            boundaries = torch.arange(1 / c["side"], 1.0, 1 / c["side"])
            bucket_h = torch.bucketize(torch.arange(0, 1 - 1e-6, 1 / rows), boundaries, right=True)
            bucket_w = torch.bucketize(torch.arange(0, 1 - 1e-6, 1 / cols), boundaries, right=True)
            ids = (bucket_h[:, None] * c["side"] + bucket_w).flatten().to(x.device)
            x = x + self.embeddings.position_embedding(ids)[None]
        else:
            table = self.embeddings.position_embedding.weight.reshape(1, c["side"], c["side"], -1).permute(0, 3, 1, 2)
            pos = F.interpolate(table, size=(rows, cols), mode=c["interp"], align_corners=False)
            x = x + pos.permute(0, 2, 3, 1).reshape(1, rows * cols, -1)
        cos = sin = None
        if c["theta"]:
            cos, sin = rope_cos_sin(rows, cols, c["width"] // c["heads"], c["theta"])
            cos, sin = cos.to(x.device), sin.to(x.device)
        for layer in self.encoder.layers:
            x = layer(x, cos, sin)
        if output == "normed" or (output == "patches" and c["final_norm"]):
            x = self.post_layernorm(x)
        return x.reshape(b, rows, cols, -1)


def load(kind: str, path, device: str = "cuda", dtype: torch.dtype = torch.float32) -> SiglipRopeViT:
    from safetensors.torch import load_file

    config = CONFIGS[kind]
    prefix = config["prefix"]
    state = {k.removeprefix(prefix): v for k, v in load_file(str(path)).items() if k.startswith(prefix)}
    # Left out: Keye keeps SigLIP's attention-pooling head and a table for packed positions it does not use
    state = {k: v for k, v in state.items() if not k.startswith(("head.", "embeddings.packing_position_embedding."))}
    model = SiglipRopeViT(config)
    model.load_state_dict(state, strict=True)
    return model.to(device=device, dtype=dtype).eval()
