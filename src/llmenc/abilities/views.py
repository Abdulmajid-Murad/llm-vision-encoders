"""The same point from another viewpoint: nearest-neighbor matching across the image pairs of HPatches.

    python -m llmenc.abilities.views MODEL [--force] [--limit N] [--device cpu]

Data. HPatches sequences (Balntas et al. 2017): 116 scenes of 6 images each,
with the exact homography from image 1 to each of the others. In the 59
viewpoint scenes (``v_``) the camera moves around a mostly planar scene, more
from pair 1-2 to pair 1-6. In the 57 illumination scenes (``i_``) the camera
stands still and the light changes: the control.

Inputs. Every image is resized on its own to 32 tokens on its shorter side and
the nearest even number of tokens that keeps its aspect ratio on the longer side
(at most 64).

Matching, nothing trained. For every token of image 1 whose center maps inside
image k: the token of image k with the highest cosine similarity, after
subtracting the mean token of the two images (as in the keypoint transfer of
vfm.probes.bank; ``raw`` in the result is the same without the subtraction). The
match is correct if the center of that token is within one token of the true
location (Euclidean distance on the token grid of image k), which accepts the
token that contains the point and, near a cell border, its neighbor.
``acc2`` allows two tokens.

Scores. ``view``: the share of correct matches per scene, averaged over its five
pairs and then over the viewpoint scenes; ``view_k2`` ... ``view_k6`` by pair, in
the order of difficulty. ``illum``: the same on the illumination scenes.
Baseline without a network: the token at the same relative position in image
k (column ``position``). It is perfect on the illumination scenes by
construction, so a high ``illum`` does not show that an encoder ignores light:
its tokens may simply carry their position. The viewpoint scenes are the test.

Position as a confound. A token that carries its own position is drawn to the
token at the same place in the other image, which is right when nothing moved
and wrong when the camera did. Two more scores, on the viewpoint scenes and only
on the points whose true location is more than two tokens away from their own
place ("moved" points): ``view_moved``, the share matched correctly, and
``view_stay``, the share matched to within one token of their own place
instead. An encoder that gains on ``view`` while ``view_stay`` falls has
lost position more than it has gained appearance.

Units for resampling: scenes.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from llmenc.abilities.common import ABILITIES, GRID, Clock, Feats, by_depth, cli, done, even, fit_frames, to_frames, write
from vfm.common import DATASETS

TEST = "views"
ROOT = DATASETS / "hpatches" / "hpatches-sequences-release"
MAX_SIDE = 64
VARIANTS = ("centered", "raw")
TOLERANCES = (1.0, 2.0)
MOVED = 2.0  # tokens: a point has "moved" if its true location is farther than this from its own place


def grid_of(height: int, width: int) -> tuple[int, int]:
    if height <= width:
        return GRID, min(MAX_SIDE, even(GRID * width / height))
    return min(MAX_SIDE, even(GRID * height / width)), GRID


def scenes(limit: int | None = None) -> list[str]:
    names = sorted(p.name for p in ROOT.iterdir() if p.is_dir() and p.name[:2] in ("v_", "i_"))
    if limit:  # a smoke test: some of each kind
        names = [n for n in names if n.startswith("v_")][:limit] + [n for n in names if n.startswith("i_")][:limit]
    return names


def centers(rows: int, cols: int, device) -> torch.Tensor:
    """Token centers in token units, (rows*cols, 2) as (x, y)."""
    ys, xs = torch.meshgrid(torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij")
    return torch.stack([xs.flatten() + 0.5, ys.flatten() + 0.5], dim=1).float()


def run(key: str, feats: Feats | None = None, force: bool = False, limit: int | None = None, device: str = "cuda") -> None:
    root = ABILITIES / "_smoke" if limit else ABILITIES
    if done(root, key, TEST) and not force:
        print(f"[{key}] {TEST}: done already")
        return
    feats = feats or Feats(key, device)
    device = feats.device
    clock = Clock(f"{key} {TEST}")
    names = feats.names
    columns = [(name, variant) for variant in VARIANTS for name in names]
    listed = scenes(limit)
    # (scene, pair, column incl. the position baseline, tolerance)
    correct = np.zeros((len(listed), 5, len(columns) + 1, len(TOLERANCES)))
    moved_hit = np.zeros((len(listed), len(columns) + 1))  # moved points matched correctly
    moved_stay = np.zeros((len(listed), len(columns) + 1))  # moved points matched to their own place
    moved_count = np.zeros(len(listed))
    for number, scene in enumerate(listed):
        tokens, sizes, grids = [], [], []
        for k in range(1, 7):
            image = np.asarray(Image.open(ROOT / scene / f"{k}.ppm").convert("RGB"))
            rows, cols = grid_of(*image.shape[:2])
            tokens.append(feats(fit_frames(to_frames(image[None], device), feats, rows, cols)))
            sizes.append(image.shape[:2])
            grids.append((rows, cols))
        (h1, w1), (r1, c1) = sizes[0], grids[0]
        source = centers(r1, c1, device)
        # token centers of image 1 in the pixel coordinates the homographies use (pixel centers at whole numbers)
        pixels = torch.stack([source[:, 0] / c1 * w1 - 0.5, source[:, 1] / r1 * h1 - 0.5, torch.ones(len(source), device=device)], dim=1)
        for k in range(2, 7):
            homography = torch.from_numpy(np.loadtxt(ROOT / scene / f"H_1_{k}")).float().to(device)
            mapped = pixels @ homography.T
            mapped = mapped[:, :2] / mapped[:, 2:3]
            (hk, wk), (rk, ck) = sizes[k - 1], grids[k - 1]
            truth = torch.stack([(mapped[:, 0] + 0.5) / wk * ck, (mapped[:, 1] + 0.5) / hk * rk], dim=1)  # token units of image k
            inside = (truth[:, 0] >= 0) & (truth[:, 0] < ck) & (truth[:, 1] >= 0) & (truth[:, 1] < rk)
            if not inside.any():
                continue
            target = centers(rk, ck, device)
            same_place = torch.stack([source[:, 0] / c1 * ck, source[:, 1] / r1 * rk], dim=1)
            moved = inside & ((truth - same_place).norm(dim=1) > MOVED)
            moved_count[number] += float(moved.sum())

            def score(guess: torch.Tensor, index: int) -> list[float]:
                error = (guess - truth).norm(dim=1)
                moved_hit[number, index] += float((error[moved] <= 1.0).sum())
                moved_stay[number, index] += float(((guess - same_place).norm(dim=1)[moved] <= 1.0).sum())
                return [float((error[inside] <= t).float().mean()) for t in TOLERANCES]

            for index, (name, variant) in enumerate(columns):
                a = tokens[0][name][0].reshape(r1 * c1, -1)
                b = tokens[k - 1][name][0].reshape(rk * ck, -1)
                if variant == "centered":
                    mean = (a.mean(0, keepdim=True) + b.mean(0, keepdim=True)) / 2
                    a, b = a - mean, b - mean
                best = (F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T).argmax(1)
                correct[number, k - 2, index] = score(target[best], index)
            correct[number, k - 2, -1] = score(same_place, len(columns))
        clock.tick(number + 1, len(listed), every=120)

    view = np.array([s.startswith("v_") for s in listed], dtype=np.float64)
    illum = 1.0 - view
    arrays, metrics, scores = {"is_view": view, "is_illum": illum, "moved": moved_count * view}, {}, {}
    for v, variant in enumerate(VARIANTS):
        part = list(range(v * len(names), (v + 1) * len(names))) + [len(columns)]
        shown = names + ["position"]
        suffix = "" if variant == "centered" else "_raw"
        for label, counts, higher in (("view_moved", moved_hit, True), ("view_stay", moved_stay, False)):
            arrays[f"{label}{suffix}"] = counts[:, part] * view[:, None]
            metrics[f"{label}{suffix}"] = {"kind": "ratio", "higher_is_better": higher, "num": f"{label}{suffix}", "den": "moved",
                                           "units": "scenes"}
            scores[f"{label}{suffix}"] = by_depth(shown, arrays[f"{label}{suffix}"].sum(0) / arrays["moved"].sum())
        for kind, weight in (("view", view), ("illum", illum)):
            for t, tolerance in enumerate(TOLERANCES):
                label = f"{kind}{'' if tolerance == 1 else '_acc2'}{suffix}"
                values = correct[:, :, part, t].mean(1) * weight[:, None]
                arrays[label] = values
                metrics[label] = {"kind": "ratio", "higher_is_better": True, "num": label, "den": f"is_{kind}", "units": "scenes"}
                scores[label] = by_depth(shown, values.sum(0) / weight.sum())
            for pair in range(5):
                label = f"{kind}_k{pair + 2}{suffix}"
                values = correct[:, pair, part, 0] * weight[:, None]
                arrays[label] = values
                scores[label] = by_depth(shown, values.sum(0) / weight.sum())
    result = {
        "test": TEST, **feats.meta(), "columns": names + ["position"],
        "protocol": {
            "data": "HPatches sequences", "viewpoint_scenes": int(view.sum()), "illumination_scenes": int(illum.sum()),
            "grid": f"{GRID} tokens on the shorter side, at most {MAX_SIDE} on the longer", "tolerances_tokens": TOLERANCES,
            "moved_tokens": MOVED, "moved_points": int((moved_count * view).sum()),
            "similarity": "cosine after subtracting the mean token of the pair (`_raw`: without)",
        },
        "metrics": metrics, "primary": "view", "scores": scores, "units": {"scenes": listed}, "seconds": clock.seconds,
    }
    write(root, key, TEST, result, arrays, force)
    print(f"[{key}] {TEST}: viewpoint " + ", ".join(f"{n} {v:.3f}" for n, v in scores["view"].items())
          + f" ({clock.seconds / 60:.1f} min)", flush=True)


def main() -> None:
    args = cli(__doc__).parse_args()
    run(args.model, force=args.force, limit=args.limit, device=args.device)


if __name__ == "__main__":
    main()
