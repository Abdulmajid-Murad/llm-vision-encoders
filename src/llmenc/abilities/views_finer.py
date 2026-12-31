"""Matching under another viewpoint at every second block, with the tokens as they are and with rescaled channels.

    python -m llmenc.abilities.views_finer KEY
    python -m llmenc.abilities.views_finer show

llmenc.abilities.views_repaired reads six depths, and with rescaled channels SigLIP 2 and others are best at the shallowest, a quarter. This
reads blocks from an eighth of the depth to three quarters, on the same 59 scenes, and writes lab/mllm/views-depths/<key>.npz
(share: scenes x blocks x (centered, scaled); blocks: counted from 1).
"""

from __future__ import annotations

import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from llmenc.abilities import views as V
from llmenc.abilities.common import Feats, fit_frames, to_frames
from vfm.common import LAB

OUT = LAB / "mllm" / "views-depths"
WAYS = ("centered", "scaled")


@torch.inference_mode()
def run(key: str) -> None:
    began, feats = time.time(), Feats(key, "cuda")
    blocks = list(range(max(1, round(feats.depth / 8)) - 1, round(feats.depth * 0.75), 2))
    feats.tap(blocks)
    listed = [s for s in V.scenes(None) if s.startswith("v_")]
    correct = np.zeros((len(listed), 5, len(blocks), 2))
    for number, scene in enumerate(listed):
        tokens, sizes, grids = [], [], []
        for k in range(1, 7):
            image = np.asarray(Image.open(V.ROOT / scene / f"{k}.ppm").convert("RGB"))
            rows, cols = V.grid_of(*image.shape[:2])
            tokens.append(feats.blocks(fit_frames(to_frames(image[None], feats.device), feats, rows, cols))[0])
            sizes.append(image.shape[:2])
            grids.append((rows, cols))
        (h1, w1), (r1, c1) = sizes[0], grids[0]
        source = V.centers(r1, c1, feats.device)
        pixels = torch.stack([source[:, 0] / c1 * w1 - 0.5, source[:, 1] / r1 * h1 - 0.5, torch.ones(len(source), device=feats.device)], 1)
        for k in range(2, 7):
            mapped = pixels @ torch.from_numpy(np.loadtxt(V.ROOT / scene / f"H_1_{k}")).float().to(feats.device).T
            mapped = mapped[:, :2] / mapped[:, 2:3]
            (hk, wk), (rk, ck) = sizes[k - 1], grids[k - 1]
            truth = torch.stack([(mapped[:, 0] + 0.5) / wk * ck, (mapped[:, 1] + 0.5) / hk * rk], 1)
            inside = (truth[:, 0] >= 0) & (truth[:, 0] < ck) & (truth[:, 1] >= 0) & (truth[:, 1] < rk)
            if not inside.any():
                continue
            target = V.centers(rk, ck, feats.device)
            for d in range(len(blocks)):
                a, b = tokens[0][d][0].flatten(0, 1).float(), tokens[k - 1][d][0].flatten(0, 1).float()
                mean = (a.mean(0) + b.mean(0)) / 2
                spread = torch.cat([a - mean, b - mean]).std(0).clamp_min(1e-6)
                for v, by in enumerate((1.0, spread)):
                    best = (F.normalize((a - mean) / by, dim=-1) @ F.normalize((b - mean) / by, dim=-1).T).argmax(1)
                    correct[number, k - 2, d, v] = float(((target[best] - truth).norm(dim=1)[inside] <= 1.0).float().mean())
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{key}.npz", share=correct.mean(1), blocks=np.array(blocks) + 1, depth=feats.depth)
    print(line(key) + f"  ({(time.time() - began) / 60:.1f} min)", flush=True)


def line(key: str) -> str:
    with np.load(OUT / f"{key}.npz") as z:
        share, blocks, depth = z["share"].mean(0), z["blocks"], int(z["depth"])
    text = f"{key:18s}"
    for v, way in enumerate(WAYS):
        text += f"{way} {share[:, v].max():.3f} at {blocks[share[:, v].argmax()]:2d} of {depth}   "
    return text + "scaled: " + " ".join(f"{b}:{s:.3f}" for b, s in zip(blocks, share[:, 1]))


if __name__ == "__main__":
    if sys.argv[1:] == ["show"]:
        for path in sorted(OUT.glob("*.npz")):
            print(line(path.stem))
    else:
        run(sys.argv[1])
