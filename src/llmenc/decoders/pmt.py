"""A Plain Mask Transformer (PMT) on any frozen encoder.

PMT (Cavagnero et al., CVPR 2026 workshops, arXiv:2603.25398) keeps a vision
encoder frozen and trains only a small decoder on top of it: patch tokens from
four evenly spaced blocks go through the encoder's final norm, a BatchNorm and
a residual MLP each, are summed, and are processed together with 100 learned
queries by six transformer blocks. Each query predicts a class and a mask.

The decoder below is adapted from tue-mps/pmt (MIT license), commit e1b3828,
``image/models/pmd.py``, ``pmt.py`` and ``layers.py``. Parameter names are
kept, so the released DINOv3 ADE20K decoder loads into it unchanged
(``load_released``). What differs:

* the encoder is any key of ``vfm.layers.tap``, run in eval mode under no_grad, and
  only the four tapped blocks are kept;
* the decoder always has width 1024 and 16 heads. An encoder of another width
  gets one linear map per tap, after its BatchNorm, so every encoder is read by
  a decoder of the same size;
* every encoder sees the same 32x32 token grid per crop (512 pixels for
  16-pixel patches, 448 for 14, 640 for 20), and the masks are always predicted
  at four times that grid. The original sets the number of upsampling steps
  from the patch size, which gives 14-pixel patches half the mask resolution.
* the decoder's rotary embedding is the one PMT builds for non-DINOv3
  encoders, with its training-time rescaling, for every encoder. PMT passes
  DINOv3's own rotary embedding instead, which has the same formula.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from vfm.layers import tap as layers

WIDTH = 1024
HEADS = 16
QUERIES = 100
BLOCKS = 6
MLP_HIDDEN = 1024
GRID = 32  # tokens per side of a training crop


def tap_indices(depth: int, n: int = 4) -> list[int]:
    """Evenly spaced 0-based block indices ending at the last block: 24 -> [5, 11, 17, 23]."""
    return [round(depth * (k + 1) / n) - 1 for k in range(n)]


# --------------------------------------------------------------------------
# The frozen encoder


class FrozenTaps(nn.Module):
    """Patch tokens of four blocks of a frozen encoder, each through its final norm
    (``final_norm=False``: the raw block outputs, an ablation; PMT always applies it).

    Returns a list of (B, H*W, C) float tensors with no autograd history.
    """

    def __init__(self, key: str, device: str = "cuda", indices: list[int] | None = None,
                 final_norm: bool = True):
        super().__init__()
        self.final_norm = final_norm
        tapped = layers.load(key, device)
        self.key = key
        self.patch = tapped.encoder.patch
        self.amp = tapped.encoder.amp
        self.depth = tapped.depth
        self.indices = indices or tap_indices(tapped.depth)
        self._tapped = tapped
        self._outputs: dict[int, torch.Tensor] = {}
        model = tapped.model
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        blocks = layers._blocks(model, layers._SPEC[key][0])
        for index, block in enumerate(blocks):
            block._forward_hooks.clear()  # layers.load keeps every block; we keep four
            if index in self.indices:
                block.register_forward_hook(self._hook(index))

    def _hook(self, index: int):
        def hook(module, args, output):
            self._outputs[index] = output[0] if isinstance(output, (tuple, list)) else output

        return hook

    def train(self, mode: bool = True):
        # The encoder stays in eval mode whatever the decoder does.
        super().train(mode)
        self._tapped.model.eval()
        return self

    @torch.no_grad()
    def forward(self, frames: torch.Tensor) -> list[torch.Tensor]:
        """frames: (B, 3, H, W) in [0, 1]."""
        self._outputs.clear()
        rows, cols = frames.shape[-2] // self.patch, frames.shape[-1] // self.patch
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            self._tapped._run(frames)
        taps = []
        for index in self.indices:
            grid = self._tapped._grid(self._outputs[index], index, rows, cols)
            normed = self._tapped.norm(grid.float()) if self.final_norm else grid.float()
            taps.append(normed.reshape(grid.shape[0], rows * cols, -1))
        self._outputs.clear()
        return taps


# --------------------------------------------------------------------------
# Rotary embedding of the decoder (DINOv3's formula)


class Rope(nn.Module):
    def __init__(self, head_dim: int = WIDTH // HEADS, theta: float = 100.0, rescale: float = 2.0):
        super().__init__()
        inv_freq = 1 / theta ** torch.arange(0, 1, 4 / head_dim, dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.rescale = rescale

    def forward(self, rows: int, cols: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        h = (torch.arange(0.5, rows, device=device) / rows) * 2 - 1
        w = (torch.arange(0.5, cols, device=device) / cols) * 2 - 1
        coords = torch.stack(torch.meshgrid(h, w, indexing="ij"), dim=-1).flatten(0, 1)
        if self.training and self.rescale:
            r = math.log(self.rescale)
            coords = coords * torch.empty(1, device=device).uniform_(-r, r).exp()
        angles = 2 * math.pi * coords[:, :, None] * self.inv_freq[None, None, :]
        angles = angles.flatten(1, 2).tile(2)
        return torch.cos(angles), torch.sin(angles)


def _rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _apply_rope(q, k, cos, sin):
    """Rotate only the patch tokens, the last cos.shape[0] of the sequence."""
    n = cos.shape[-2]
    cos, sin = cos.to(q.dtype), sin.to(q.dtype)
    qp, qx = q[..., :-n, :], q[..., -n:, :]
    kp, kx = k[..., :-n, :], k[..., -n:, :]
    qx = qx * cos + _rotate_half(qx) * sin
    kx = kx * cos + _rotate_half(kx) * sin
    return torch.cat((qp, qx), dim=-2), torch.cat((kp, kx), dim=-2)


# --------------------------------------------------------------------------
# Decoder (names as in tue-mps/pmt)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.num_heads, self.head_dim = heads, dim // heads
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim)
        self.q_proj = nn.Linear(dim, dim)
        self.o_proj = nn.Linear(dim, dim)

    def forward(self, x, mask, pe):
        b, n, _ = x.shape
        q = self.q_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        if pe is not None:
            q, k = _apply_rope(q, k, *pe)
        out = F.scaled_dot_product_attention(q, k, v, mask)
        return self.o_proj(out.transpose(1, 2).reshape(b, n, -1))


class LayerScale(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lambda1 = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * self.lambda1


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.up_proj, self.down_proj = nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.down_proj(F.gelu(self.up_proj(x)))


class Block(nn.Module):
    def __init__(self, dim: int, hidden: int, heads: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attention = Attention(dim, heads)
        self.layer_scale1, self.layer_scale2 = LayerScale(dim), LayerScale(dim)
        self.mlp = Mlp(dim, hidden)

    def forward(self, x, mask, pe):
        if mask is not None:
            mask = mask[:, None].expand(-1, self.attention.num_heads, -1, -1)
        x = x + self.layer_scale1(self.attention(self.norm1(x), mask, pe))
        return x + self.layer_scale2(self.mlp(self.norm2(x)))


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return F.layer_norm(x.permute(0, 2, 3, 1), self.normalized_shape, self.weight, self.bias, self.eps).permute(
            0, 3, 1, 2
        )


class ScaleBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv1 = nn.ConvTranspose2d(dim, dim, kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.norm = LayerNorm2d(dim)

    def forward(self, x):
        return self.norm(self.conv2(F.gelu(self.conv1(x))))


class PlainMaskDecoder(nn.Module):
    def __init__(self, num_classes: int, levels: int = 4, dim: int = WIDTH):
        super().__init__()
        self.num_q = QUERIES
        self.register_buffer("attn_mask_probs", torch.ones(BLOCKS))
        self.lateral_projections = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, dim)) for _ in range(levels)
        )
        self.scalers = nn.ParameterList(nn.Parameter(torch.ones(dim)) for _ in range(levels))
        self.q = nn.Embedding(QUERIES, dim)
        self.blocks = nn.ModuleList(Block(dim, MLP_HIDDEN, HEADS) for _ in range(BLOCKS))
        self.decoder_norm = nn.LayerNorm(dim)
        self.upscale = nn.Sequential(ScaleBlock(dim), ScaleBlock(dim))
        self.mask_head = nn.Sequential(
            nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )
        self.class_head = nn.Linear(dim, num_classes + 1)
        self._compiled = None  # set by compile_masks() for training

    def compile_masks(self) -> None:
        """Compile the upscale and mask product for training (fixed shapes; about 1.5 times faster on an RTX 2070 SUPER)."""
        self._compiled = torch.compile(self._mask_logits, dynamic=False)

    def _mask_logits(self, query_embed, tokens):
        return torch.einsum("bqc,bchw->bqhw", query_embed, self.upscale(tokens))

    def _predict(self, x, rows, cols):
        q = x[:, : self.num_q]
        tokens = x[:, self.num_q :].transpose(1, 2).reshape(x.shape[0], -1, rows, cols)
        if torch.is_grad_enabled():
            # The upscaled features (1024 channels at 4x the token grid) dominate memory on an 8 GB
            # card; recompute them in the backward pass instead of keeping them for every block.
            fn = self._compiled or self._mask_logits
            masks = checkpoint(fn, self.mask_head(q), tokens, use_reentrant=False)
        else:
            masks = self._mask_logits(self.mask_head(q), tokens)
        return masks, self.class_head(q)

    def _attn_mask(self, x, mask_logits, i, rows, cols):
        b, n = x.shape[:2]
        attn = torch.ones(b, n, n, dtype=torch.bool, device=x.device)
        small = F.interpolate(mask_logits, (rows, cols), mode="bilinear").flatten(2)
        attn[:, : self.num_q, self.num_q :] = small > 0
        prob = self.attn_mask_probs[i]
        if prob < 1:
            free = torch.rand(b, self.num_q, device=x.device) > prob
            view = attn[:, : self.num_q, self.num_q :]
            view[free] = True
        return attn

    def forward(self, taps, pe, rows, cols, masked: bool):
        for i, t in enumerate(taps):
            taps[i] = (t + self.lateral_projections[i](t)) * self.scalers[i]
        x = torch.stack(taps).sum(0)
        x = torch.cat((self.q.weight[None].expand(x.shape[0], -1, -1), x), dim=1)
        masks, classes, attn = [], [], None
        for i, block in enumerate(self.blocks):
            if masked:
                m, c = self._predict(self.decoder_norm(x), rows, cols)
                masks.append(m)
                classes.append(c)
                attn = self._attn_mask(x, m, i, rows, cols)
            x = block(x, attn, pe)
        m, c = self._predict(self.decoder_norm(x), rows, cols)
        return masks + [m], classes + [c]


class PMT(nn.Module):
    """Frozen encoder + trainable lateral norms and plain mask decoder."""

    def __init__(self, key: str, num_classes: int = 150, device: str = "cuda", final_norm: bool = True,
                 indices: list[int] | None = None):
        super().__init__()
        self.encoder = FrozenTaps(key, device, indices, final_norm)
        self.decoder = PlainMaskDecoder(num_classes)
        self.rope = Rope()
        width = self._probe_width(device)
        self.bn = nn.ModuleList(nn.BatchNorm1d(width) for _ in self.encoder.indices)
        self.inproj = (
            nn.ModuleList(nn.Linear(width, WIDTH) for _ in self.encoder.indices) if width != WIDTH else None
        )
        self.masked = True  # masked attention and a prediction after every block (training)

    @property
    def crop(self) -> int:
        return GRID * self.encoder.patch

    def _probe_width(self, device) -> int:
        frames = torch.rand(1, 3, 2 * self.encoder.patch * 2, 2 * self.encoder.patch * 2, device=device)
        return self.encoder(frames)[0].shape[-1]

    def trainable(self):
        return [p for n, p in self.named_parameters() if not n.startswith("encoder.")]

    def forward(self, frames: torch.Tensor):
        """frames: (B, 3, H, W) in [0, 1], H and W multiples of the patch size."""
        rows, cols = frames.shape[-2] // self.encoder.patch, frames.shape[-1] // self.encoder.patch
        taps = self.encoder(frames)
        feats = []
        for i, t in enumerate(taps):
            t = self.bn[i](t.transpose(1, 2)).transpose(1, 2)
            if self.inproj is not None:
                t = self.inproj[i](t)
            feats.append(t)
        pe = self.rope(rows, cols, frames.device)
        return self.decoder(feats, pe, rows, cols, masked=self.masked)

    def decoder_state(self) -> dict:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("encoder.")}


def load_released(model: PMT, path) -> None:
    """Load a decoder released with tue-mps/pmt (``network.bn.*``, ``network.decoder.*``)."""
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    mine = {}
    for k, v in state.items():
        if k.startswith("network.bn.") or k.startswith("network.decoder."):
            mine[k.removeprefix("network.")] = v
    missing, unexpected = model.load_state_dict(mine, strict=False)
    missing = [k for k in missing if not k.startswith("encoder.")]
    if missing or unexpected:
        raise RuntimeError(f"missing {missing}, unexpected {unexpected}")


def per_pixel_logits(mask_logits: torch.Tensor, class_logits: torch.Tensor) -> torch.Tensor:
    """(B, Q, h, w), (B, Q, K+1) -> (B, K, h, w) class scores, as in PMT's semantic inference."""
    return torch.einsum("bqhw,bqc->bchw", mask_logits.sigmoid(), class_logits.softmax(-1)[..., :-1])

