"""The vision towers of Kimi K2.5 (MoonViT-3D) and Kimi K3 (MoonViT-V2), as
standalone modules.

Adapted from ``modeling_kimi_k25.py`` in moonshotai/Kimi-K2.5 (commit 4d01dfe,
Modified MIT license) and ``modeling_kimi_k3.py`` in moonshotai/Kimi-K3
(commit f831ab6), Copyright Moonshot AI. The arithmetic is unchanged. What
differs from the originals:

* only the vision tower and its projector are kept;
* still images only (one frame, so no temporal embedding or pooling);
* a batch of equally sized images is processed as a batch with PyTorch's
  scaled-dot-product attention instead of packed FlashAttention;
* it returns a (B, H, W, C) grid: the patch tokens after the final norm
  (one per 14x14 pixels), or the merged tokens the language model receives
  (one per 2x2 patches, after the projector).

K2.5: 27 pre-norm blocks of width 1152 with LayerNorm, GELU (tanh) MLPs and
biases, 16 heads, initialized from SigLIP so400m by Moonshot. K3: 27 blocks
of width 1024 with RMSNorm and no biases, 12 heads of width 128 (so the
attention is wider than the residual stream), trained from scratch. Both add a
learned 64x64 table of absolute positions, interpolated to the grid, and 2-D
rotary embeddings in every block.
"""

from __future__ import annotations


import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

CONFIGS = {
    "kimi-k25": dict(
        width=1152, heads=16, qkv_width=1152, mlp=4304, depth=27, patch=14, pos=64, norm="layernorm",
        bias=True, patch_bias=True, interp="bicubic", projector="patchmerger", text_width=7168,
    ),
    "kimi-k3": dict(
        width=1024, heads=12, qkv_width=1536, mlp=4096, depth=27, patch=14, pos=64, norm="rmsnorm",
        bias=False, patch_bias=False, interp="bilinear", projector="patchmergerv2", text_width=7168,
    ),
}


def _norm(kind: str, width: int) -> nn.Module:
    # Moonshot's code builds nn.RMSNorm(width) without an eps, which torch resolves at run time to the
    # machine epsilon of the input's dtype. The towers run in float32, so that value is spelled out here:
    # the same numbers, and vfm.layers.extract.norm_state can record it (it fails on eps=None).
    if kind == "layernorm":
        return nn.LayerNorm(width)
    return nn.RMSNorm(width, eps=torch.finfo(torch.float32).eps)


def _rope_table(head_dim: int, side: int = 512, theta: float = 10000.0) -> torch.Tensor:
    """(side, side, head_dim / 2) complex: x and y frequencies interleaved, as in Rope2DPosEmbRepeated."""
    n = side * side
    flat = torch.arange(n).float()
    x_pos, y_pos = flat % side, flat // side
    dims = torch.arange(0, head_dim, 4)[: head_dim // 4].float()
    freqs = 1.0 / (theta ** (dims / head_dim))
    x_cis = torch.polar(torch.ones(n, len(freqs)), torch.outer(x_pos, freqs))
    y_cis = torch.polar(torch.ones(n, len(freqs)), torch.outer(y_pos, freqs))
    return torch.cat([x_cis.unsqueeze(-1), y_cis.unsqueeze(-1)], dim=-1).reshape(side, side, -1)


def _apply_rope(x: torch.Tensor, cis: torch.Tensor) -> torch.Tensor:
    """x: (B, N, heads, head_dim), cis: (N, head_dim / 2) complex."""
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    return torch.view_as_real(xc * cis[None, :, None]).flatten(-2).type_as(x)


class Block(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        self.heads, self.head_dim = c["heads"], c["qkv_width"] // c["heads"]
        self.norm0, self.norm1 = _norm(c["norm"], c["width"]), _norm(c["norm"], c["width"])
        self.wqkv = nn.Linear(c["width"], 3 * c["qkv_width"], bias=c["bias"])
        self.wo = nn.Linear(c["qkv_width"], c["width"], bias=c["bias"])
        self.mlp = nn.Module()
        self.mlp.fc0 = nn.Linear(c["width"], c["mlp"], bias=c["bias"])
        self.mlp.fc1 = nn.Linear(c["mlp"], c["width"], bias=c["bias"])

    def forward(self, x: torch.Tensor, cis: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        qkv = self.wqkv(self.norm0(x)).view(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(2)
        q, k = _apply_rope(q, cis), _apply_rope(k, cis)
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x + self.wo(out.transpose(1, 2).reshape(b, n, -1))
        h = self.mlp.fc1(F.gelu(self.mlp.fc0(self.norm1(x)), approximate="tanh"))
        return x + h


class MoonViT(nn.Module):
    def __init__(self, key: str):
        super().__init__()
        c = self.cfg = CONFIGS[key]
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, c["width"], c["patch"], c["patch"], bias=c["patch_bias"])
        self.patch_embed.pos_emb = nn.Module()
        self.patch_embed.pos_emb.weight = nn.Parameter(torch.zeros(c["pos"], c["pos"], c["width"]))
        self.encoder = nn.Module()
        self.encoder.blocks = nn.ModuleList(Block(c) for _ in range(c["depth"]))
        self.encoder.final_layernorm = _norm(c["norm"], c["width"])
        # complex, so kept out of the buffers: Module.to(float32) would drop its imaginary part
        self._rope = _rope_table(c["qkv_width"] // c["heads"])
        merged = 4 * c["width"]
        self.mm_projector = nn.Module()
        if c["projector"] == "patchmerger":
            self.mm_projector.pre_norm = nn.LayerNorm(c["width"], eps=1e-5)
            self.mm_projector.proj = nn.Sequential(
                nn.Linear(merged, merged), nn.GELU(), nn.Linear(merged, c["text_width"])
            )
        else:
            self.mm_projector.proj = nn.Sequential(
                nn.Linear(merged, merged, bias=False), nn.GELU(), nn.Linear(merged, c["text_width"], bias=False)
            )
            self.mm_projector.post_norm = nn.RMSNorm(c["text_width"], eps=1e-5)

    @property
    def blocks(self):
        return self.encoder.blocks

    def _positions(self, rows: int, cols: int) -> torch.Tensor:
        w = self.patch_embed.pos_emb.weight
        if (rows, cols) == tuple(w.shape[:2]):
            return w.flatten(0, 1)
        grid = F.interpolate(w.permute(2, 0, 1)[None], size=(rows, cols), mode=self.cfg["interp"])
        return grid[0].permute(1, 2, 0).flatten(0, 1)

    def forward(self, pixels: torch.Tensor, output: str = "patches") -> torch.Tensor:
        """pixels: (B, 3, H, W), already normalized to [-1, 1]; H, W multiples of 14 (28 for "merged")."""
        b, _, h, w = pixels.shape
        rows, cols = h // self.cfg["patch"], w // self.cfg["patch"]
        x = self.patch_embed.proj(pixels).flatten(2).transpose(1, 2)
        x = x + self._positions(rows, cols).to(x.dtype)
        cis = self._rope[:rows, :cols].reshape(rows * cols, -1).to(x.device)
        for block in self.encoder.blocks:
            x = block(x, cis)
        x = self.encoder.final_layernorm(x)
        if output == "patches":
            return x.reshape(b, rows, cols, -1)
        # 2x2 merge, as tpool_patch_merger with one frame
        m = x.reshape(b, rows // 2, 2, cols // 2, 2, -1).permute(0, 1, 3, 2, 4, 5).reshape(b, -1, 4, x.shape[-1])
        p = self.mm_projector
        if self.cfg["projector"] == "patchmerger":
            out = p.proj(p.pre_norm(m).flatten(2))
        else:
            out = p.post_norm(p.proj(m.flatten(2)))
        return out.reshape(b, rows // 2, cols // 2, -1)


def load(key: str, path, device: str = "cuda", dtype=torch.float32) -> MoonViT:
    model = MoonViT(key)
    state = load_file(path)
    mine = {}
    for k, v in state.items():
        if k.startswith("vision_tower."):
            mine[k.removeprefix("vision_tower.")] = v
        elif k.startswith("mm_projector."):
            mine[k] = v
    missing, unexpected = model.load_state_dict(mine, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{key}: missing {missing[:8]}, unexpected {unexpected[:8]}")
    return model.to(device=device, dtype=dtype).eval()


# --------------------------------------------------------------------------
# Notices of the code this module is adapted from, as both licenses require.
#
# moonshotai/Kimi-K2.5, LICENSE:
#   Modified MIT License
#
#   Copyright (c) 2026 Moonshot AI
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the “Software”), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.
#
#   Our only modification part is that, if the Software (or any derivative works
#   thereof) is used for any of your commercial products or services that have
#   more than 100 million monthly active users, or more than 20 million US dollars
#   (or equivalent in other currencies) in monthly revenue, you shall prominently
#   display "Kimi K2.5" on the user interface of such product or service.
#
# moonshotai/Kimi-K3, LICENSE:
#   Kimi K3 License
#
#   Copyright (c) 2026 Moonshot AI
#
#   Permission is hereby granted, free of charge, to any person (the "Licensee")
#   obtaining a copy of this software — including the model weights, parameters,
#   configuration files, inference and training code, and associated documentation
#   (collectively, the "Software") — to deal in the Software without restriction.
#   This includes, without limitation, the rights to use, copy, modify, merge,
#   publish, distribute, sublicense, and/or sell copies of the Software; to run,
#   deploy, fine-tune, or otherwise modify the Software and create derivative works
#   from it; and to permit persons to whom the Software is furnished to do so, in
#   each case subject to the following conditions:
#
#   1. The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software. Licensee's use of the
#   Software must comply with applicable laws and regulations.
#
#   2. "Model as a Service" means giving a third party access to language model
#   inference or fine-tuning (e.g., via API) in a manner that allows such third
#   party to exercise meaningful control over the inputs, parameters, or training
#   data. This does not include (a) end-user products with model capabilities solely
#   embedded within specific features or harnesses, or (b) mere relaying of requests
#   to models hosted by others.
#
#   If the Licensee or any of its affiliates operates a Model as a Service business,
#   and the aggregate revenue of the Licensee and its affiliates exceeds 20 million
#   US dollars (or the equivalent in other currencies) in total over any consecutive
#   12 months, the Licensee must enter into a separate agreement with Moonshot AI
#   before using the Software or its derivative works for any commercial purpose.
#
#   3. If the Software (or any derivative works thereof) is used for any of the
#   Licensee's commercial products or services that have more than 100 million
#   monthly active users, or more than 20 million US dollars (or equivalent in other
#   currencies) in monthly revenue, "Kimi K3" must be prominently displayed on the
#   user interface of such product or service.
#
#   4. The requirements set forth in Sections 2 and 3 do not apply to: (a) internal
#   use of the Software, defined as any use that does not make the Software, its
#   outputs, or its underlying capabilities available to third parties; or (b) any
#   use of the Software accessed through Moonshot AI's official products or
#   certified inference partners.
#
#   5. THE SOFTWARE AND ANY OUTPUT AND RESULTS THEREFROM ARE PROVIDED ON AN “AS IS”
#   BASIS, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
#   LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE
#   AND NONINFRINGEMENT. IN NO EVENT SHALL MOONSHOT AI OR ITS AFFILIATES OR
#   COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
#   IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
#   CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
#   For any questions regarding this license, please contact <license@moonshot.ai>.
