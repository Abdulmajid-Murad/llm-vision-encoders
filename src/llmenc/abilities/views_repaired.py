"""Can matching at the last block be repaired without training? The viewpoint test of llmenc.abilities.views with simpler tokens.

    python -m llmenc.abilities.views_repaired KEY [KEY ...]     HPatches viewpoint scenes, six depths
    python -m llmenc.abilities.views_repaired show              the table

In thirteen of the multimodal encoders one direction holds most of the variance of the last block's tokens, so the cosine
similarity between two tokens is mostly that direction. The same matching as in llmenc.abilities.views, after changing the tokens of the
pair of images (nothing is trained, nothing comes from other images):

    centered   less the mean token of the pair, as in llmenc.abilities.views; has to repeat its value
    less1      also less its component along the pair's first principal direction
    less4      the same for the first four
    scaled     every channel divided by its standard deviation over the pair

Writes lab/mllm/views-fix/<key>.json and .npz (share correct per scene, depth and variant).
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from llmenc.abilities import views as V
from llmenc.abilities.common import ABILITIES, Feats, fit_frames, to_frames
from vfm.common import LAB

OUT = LAB / "mllm" / "views-fix"
VARIANTS = ("centered", "less1", "less4", "scaled")


def changed(a: torch.Tensor, b: torch.Tensor) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    mean = (a.mean(0, keepdim=True) + b.mean(0, keepdim=True)) / 2
    a, b = a - mean, b - mean
    both = torch.cat([a, b])
    directions = torch.pca_lowrank(both, q=12, center=False, niter=8)[2]
    out = {"centered": (a, b)}
    for count in (1, 4):
        top = directions[:, :count]
        out[f"less{count}"] = (a - (a @ top) @ top.T, b - (b @ top) @ top.T)
    spread = both.std(0).float().clamp_min(1e-6)
    out["scaled"] = (a / spread, b / spread)
    return out


@torch.inference_mode()
def run(key: str, device: str = "cuda") -> None:
    began, feats = time.time(), Feats(key, device)
    device, names = feats.device, feats.names
    listed = [s for s in V.scenes(None) if s.startswith("v_")]
    correct = np.zeros((len(listed), 5, len(names), len(VARIANTS)))
    for number, scene in enumerate(listed):
        tokens, sizes, grids = [], [], []
        for k in range(1, 7):
            image = np.asarray(Image.open(V.ROOT / scene / f"{k}.ppm").convert("RGB"))
            rows, cols = V.grid_of(*image.shape[:2])
            tokens.append(feats(fit_frames(to_frames(image[None], device), feats, rows, cols)))
            sizes.append(image.shape[:2])
            grids.append((rows, cols))
        (h1, w1), (r1, c1) = sizes[0], grids[0]
        source = V.centers(r1, c1, device)
        pixels = torch.stack([source[:, 0] / c1 * w1 - 0.5, source[:, 1] / r1 * h1 - 0.5, torch.ones(len(source), device=device)], dim=1)
        for k in range(2, 7):
            homography = torch.from_numpy(np.loadtxt(V.ROOT / scene / f"H_1_{k}")).float().to(device)
            mapped = pixels @ homography.T
            mapped = mapped[:, :2] / mapped[:, 2:3]
            (hk, wk), (rk, ck) = sizes[k - 1], grids[k - 1]
            truth = torch.stack([(mapped[:, 0] + 0.5) / wk * ck, (mapped[:, 1] + 0.5) / hk * rk], dim=1)
            inside = (truth[:, 0] >= 0) & (truth[:, 0] < ck) & (truth[:, 1] >= 0) & (truth[:, 1] < rk)
            if not inside.any():
                continue
            target = V.centers(rk, ck, device)
            for d, name in enumerate(names):
                pair = changed(tokens[0][name][0].reshape(r1 * c1, -1).float(), tokens[k - 1][name][0].reshape(rk * ck, -1).float())
                for v, variant in enumerate(VARIANTS):
                    a, b = pair[variant]
                    best = (F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T).argmax(1)
                    correct[number, k - 2, d, v] = float(((target[best] - truth).norm(dim=1)[inside] <= 1.0).float().mean())
    share = correct.mean(1)  # scenes x depths x variants
    test = ABILITIES / key / "views.json"  # missing for the encoders that had the short set of tests
    stored = json.loads(test.read_text())["scores"]["view"] if test.exists() else {}
    result = {"key": key, "scenes": len(listed), "stored": {n: stored[n] for n in names if n in stored},
              "scores": {n: {v: float(share[:, d, i].mean()) for i, v in enumerate(VARIANTS)} for d, n in enumerate(names)}}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{key}.npz", share=share, depths=np.array(names), variants=np.array(VARIANTS))
    (OUT / f"{key}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(line(result) + f"  ({(time.time() - began) / 60:.1f} min)", flush=True)


def line(d: dict) -> str:
    parts = [f"{n} {d['stored'].get(n, float('nan')):.3f}: " + "/".join(f"{s[v]:.3f}" for v in VARIANTS) for n, s in d["scores"].items()]
    return f"{d['key']:18s} " + "  ".join(parts)


if __name__ == "__main__":
    if sys.argv[1:] == ["show"]:
        print("depth stored: " + "/".join(VARIANTS))
        for path in sorted(OUT.glob("*.json")):
            print(line(json.loads(path.read_text())))
    else:
        for name in sys.argv[1:]:
            if (OUT / f"{name}.json").exists():
                continue
            try:
                run(name)
            except Exception as error:  # noqa: BLE001  one encoder must not stop the others
                print(f"FAILED {name}: {error!r}"[:300], flush=True)
            torch.cuda.empty_cache()
