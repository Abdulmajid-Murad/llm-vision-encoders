"""Defects: training-free anomaly detection by nearest neighbors over frozen tokens.

    python -m llmenc.abilities.anomaly MODEL [--data mvtec visa] [--categories NAME ...] [--force] [--device cpu]

The method is PatchCore (Roth et al., CVPR 2022) without its extras: no
neighborhood pooling, no coreset selection, one depth at a time.

Data. MVTec AD (15 categories) and VisA (12 categories, the one-class split of
its ``split_csv/1cls.csv``). A category has defect-free training images and
test images with and without defects, the defects marked by a mask. Every
image is resized to a square of 32x32 tokens (512 pixels for 16-pixel
patches), without cropping.

Memory bank. Up to 50 training images of a category (a seeded random draw
where there are more), 1,024 tokens each; 16,384 of these tokens are drawn at
random with a fixed seed, the same positions for every encoder and depth, and
scaled to unit length.

Scores. The score of a test token is its Euclidean distance to the nearest
token of the bank (both of unit length). The 32x32 map of scores is smoothed
with a 3x3 binomial kernel. The image score is the largest value of the map;
the pixel map is the map upsampled bilinearly to 256x256, the resolution at
which the masks (resized with nearest neighbor) are scored.

    image_auroc   defect-free against defective test images
    pixel_auroc   all pixels of all test images of the category
    aupro         area under the per-region-overlap curve up to a false-positive rate
                  of 0.3, divided by 0.3 (Bergmann et al. 2021): every connected defect
                  region counts the same, whatever its size

Each is computed per category and averaged over the categories of a data set.
Every number comes twice: on the raw tokens, and ``_centered``, with the mean
token of the bank subtracted before scaling to unit length.

There is no baseline without a network here; the untrained network
(``untrained``) is the floor: its tokens are close to the pixels of a patch,
and many defects differ from the normal images in color or texture alone.

``--subset`` runs 5 categories of MVTec AD (cable, grid, metal_nut, screw,
transistor) and 4 of VisA (capsules, fryum, pcb1, pcb4): the encoders with the
short set of tests. llmenc.abilities.table compares two encoders on the categories both have.

Results: ``anomaly/<key>/mvtec.json`` and ``visa.json`` (with ``--categories``, a
pilot on a few categories: ``anomaly/_pilot/<key>/``). Units for resampling: categories.
"""

from __future__ import annotations

import csv

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from llmenc.abilities.common import ANOMALY, GRID, SEED, Clock, Feats, MissingData, by_depth, cli, done, fit_frames, write
from vfm.common import DATASETS

TRAIN_IMAGES = 50
# The categories of the short set of tests (every third in alphabetical order, from the second).
SUBSET = {"mvtec": ["cable", "grid", "metal_nut", "screw", "transistor"], "visa": ["capsules", "fryum", "pcb1", "pcb4"]}
BANK = 16384
MAP = 256
FPR_LIMIT = 0.3
VARIANTS = ("raw", "centered")
MVTEC = DATASETS / "mvtec"
VISA = DATASETS / "visa"
Image.MAX_IMAGE_PIXELS = None


def mvtec_category(name: str) -> tuple[list, list]:
    """(training image paths, [(test image path, mask path or None)])."""
    root = MVTEC / name
    train = sorted((root / "train" / "good").glob("*.png"))
    test = []
    for folder in sorted((root / "test").iterdir()):
        for path in sorted(folder.glob("*.png")):
            mask = None if folder.name == "good" else root / "ground_truth" / folder.name / f"{path.stem}_mask.png"
            test.append((path, mask))
    return train, test


def visa_categories() -> dict[str, tuple[list, list]]:
    out: dict[str, tuple[list, list]] = {}
    with open(VISA / "split_csv" / "1cls.csv", newline="") as handle:
        for row in csv.DictReader(handle):
            train, test = out.setdefault(row["object"], ([], []))
            if row["split"] == "train":
                train.append(VISA / row["image"])
            else:
                test.append((VISA / row["image"], VISA / row["mask"] if row["label"] != "normal" and row["mask"] else None))
    return out


def categories(data: str) -> dict[str, tuple[list, list]]:
    if data == "mvtec":
        return {p.name: mvtec_category(p.name) for p in sorted(MVTEC.iterdir()) if (p / "train").is_dir()}
    return dict(sorted(visa_categories().items()))


def load(path, device: str) -> torch.Tensor:
    image = torch.from_numpy(np.asarray(Image.open(path).convert("RGB"))).to(device)
    return image.permute(2, 0, 1).float()[None] / 255.0


def load_mask(path, device: str) -> torch.Tensor:
    """(MAP, MAP) bool."""
    if path is None:
        return torch.zeros(MAP, MAP, dtype=torch.bool, device=device)
    mask = Image.open(path).convert("L").resize((MAP, MAP), Image.NEAREST)
    return torch.from_numpy(np.asarray(mask) > 0).to(device)


def smooth(maps: torch.Tensor) -> torch.Tensor:
    """(N, H, W) -> the same after a 3x3 binomial kernel, edges repeated."""
    kernel = torch.tensor([1.0, 2.0, 1.0], device=maps.device)
    kernel = (kernel[:, None] * kernel[None, :] / 16.0)[None, None]
    return F.conv2d(F.pad(maps[:, None], (1, 1, 1, 1), mode="replicate"), kernel)[:, 0]


def auroc(scores: torch.Tensor, positive: torch.Tensor) -> float:
    """Probability that a positive scores above a negative (ties count half), from ranks."""
    order = scores.argsort()
    ranks = torch.empty_like(scores, dtype=torch.float64)
    ranks[order] = torch.arange(1, len(scores) + 1, dtype=torch.float64, device=scores.device)
    n_pos, n_neg = positive.sum().double(), (~positive).sum().double()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def region_weights(masks: torch.Tensor) -> torch.Tensor:
    """(N, H, W) bool -> per pixel, 1 / (area of its connected region x number of regions); 0 outside regions."""
    import cv2

    weights = np.zeros(masks.shape, dtype=np.float64)
    regions = 0
    for index, mask in enumerate(masks.cpu().numpy().astype(np.uint8)):
        count, labels = cv2.connectedComponents(mask, connectivity=8)
        for region in range(1, count):
            inside = labels == region
            weights[index][inside] = 1.0 / inside.sum()
            regions += 1
    return torch.from_numpy(weights / max(regions, 1)).to(masks.device)


def pixel_scores(maps: torch.Tensor, masks: torch.Tensor, weights: torch.Tensor) -> tuple[float, float]:
    """(pixel AUROC, AUPRO up to FPR_LIMIT) from one sort of all pixels."""
    scores, positive, weights = maps.flatten(), masks.flatten(), weights.flatten()
    if not positive.any():
        return float("nan"), float("nan")
    order = scores.argsort(descending=True)
    scores, positive, weights = scores[order], positive[order], weights[order]
    fpr = torch.cumsum((~positive).double(), 0) / (~positive).sum().double()
    tpr = torch.cumsum(positive.double(), 0) / positive.sum().double()
    pro = torch.cumsum(weights, 0)
    # one point per distinct score: the last pixel of each run of equal scores
    last = torch.ones_like(positive)
    last[:-1] = scores[1:] != scores[:-1]
    zero = torch.zeros(1, dtype=torch.float64, device=scores.device)
    fpr, tpr, pro = torch.cat([zero, fpr[last]]), torch.cat([zero, tpr[last]]), torch.cat([zero, pro[last]])
    area = torch.trapezoid(tpr, fpr)
    # the PRO curve up to the limit, with its last segment cut at the limit
    below = fpr <= FPR_LIMIT
    x, y = fpr[below], pro[below]
    if (~below).any():
        nxt = int(below.sum())
        slope = (pro[nxt] - pro[nxt - 1]) / (fpr[nxt] - fpr[nxt - 1])
        x = torch.cat([x, torch.full((1,), FPR_LIMIT, dtype=torch.float64, device=x.device)])
        y = torch.cat([y, (pro[nxt - 1] + slope * (FPR_LIMIT - fpr[nxt - 1]))[None]])
    return float(area), float(torch.trapezoid(y, x) / FPR_LIMIT)


def category_scores(feats: Feats, train: list, test: list, name: str) -> np.ndarray:
    """One category -> (columns, 3): image AUROC, pixel AUROC, AUPRO for every depth and variant."""
    device = feats.device
    names = feats.names
    rng = np.random.default_rng([SEED, len(train)])
    if len(train) > TRAIN_IMAGES:
        train = [train[i] for i in np.sort(rng.choice(len(train), TRAIN_IMAGES, replace=False))]
    per_image = GRID * GRID
    drawn = np.sort(rng.choice(len(train) * per_image, min(BANK, len(train) * per_image), replace=False))
    batch = feats.batch()
    bank = {n: [] for n in names}
    for at in range(0, len(train), batch):
        frames = torch.cat([fit_frames(load(p, device), feats) for p in train[at : at + batch]])
        tokens = feats(frames)
        rows = torch.from_numpy(drawn[(drawn >= at * per_image) & (drawn < (at + len(frames)) * per_image)] - at * per_image).to(device)
        for n in names:
            bank[n].append(tokens[n].reshape(-1, tokens[n].shape[-1])[rows])
    bank = {n: torch.cat(parts) for n, parts in bank.items()}
    means = {n: bank[n].mean(0, keepdim=True) for n in names}
    units = {(n, v): F.normalize(bank[n] - means[n] if v == "centered" else bank[n], dim=-1) for n in names for v in VARIANTS}
    del bank

    columns = [(n, v) for v in VARIANTS for n in names]
    maps = {column: [] for column in columns}
    masks = []
    for at in range(0, len(test), batch):
        chunk = test[at : at + batch]
        frames = torch.cat([fit_frames(load(p, device), feats) for p, _ in chunk])
        tokens = feats(frames)
        masks += [load_mask(m, device) for _, m in chunk]
        for n, v in columns:
            flat = tokens[n].reshape(-1, tokens[n].shape[-1])
            unit = F.normalize(flat - means[n] if v == "centered" else flat, dim=-1)
            nearest = (unit @ units[(n, v)].T).max(1).values
            distance = (2 - 2 * nearest).clamp_min(0).sqrt()
            maps[(n, v)].append(smooth(distance.reshape(len(chunk), GRID, GRID)))
    masks = torch.stack(masks)
    defective = masks.flatten(1).any(1) | torch.tensor([m is not None for _, m in test], device=device)
    weights = region_weights(masks)
    out = np.zeros((len(columns), 3))
    for index, column in enumerate(columns):
        token_maps = torch.cat(maps[column])
        full = F.interpolate(token_maps[:, None], size=(MAP, MAP), mode="bilinear", align_corners=False)[:, 0]
        out[index, 0] = auroc(token_maps.flatten(1).max(1).values.double(), defective)
        out[index, 1], out[index, 2] = pixel_scores(full, masks, weights)
    return out


def run(key: str, feats: Feats | None = None, force: bool = False, device: str = "cuda", data=("mvtec", "visa"),
        only: list[str] | None = None, subset: bool = False) -> None:
    root = ANOMALY / "_pilot" if only else ANOMALY
    wanted = [d for d in data if force or not done(root, key, d)]
    if not wanted:
        print(f"[{key}] anomaly: done already")
        return
    feats = feats or Feats(key, device)
    names = feats.names
    missing = []
    for dataset in wanted:
        clock = Clock(f"{key} anomaly {dataset}")
        if not only and not ({"mvtec": MVTEC, "visa": VISA}[dataset] / ".complete").exists():
            # scripts/fetch_datasets.sh writes the marker once the whole archive is unpacked
            missing.append(dataset)
            continue
        listed = categories(dataset)
        if subset:
            listed = {name: listed[name] for name in SUBSET[dataset]}
        if only:
            listed = {name: value for name, value in listed.items() if name in only}
            if not listed:
                continue
        rows = []
        for number, (name, (train, test)) in enumerate(listed.items()):
            rows.append(category_scores(feats, train, test, name))
            clock.tick(number + 1, len(listed), every=0)
        values = np.stack(rows)  # (categories, columns, 3)
        arrays, metrics, scores = {"ones": np.ones(len(listed))}, {}, {}
        for v, variant in enumerate(VARIANTS):
            part = slice(v * len(names), (v + 1) * len(names))
            suffix = "" if variant == "raw" else "_centered"
            for m, metric in enumerate(("image_auroc", "pixel_auroc", "aupro")):
                label = f"{metric}{suffix}"
                arrays[label] = values[:, part, m]
                metrics[label] = {"kind": "ratio", "higher_is_better": True, "num": label, "den": "ones", "units": "categories"}
                scores[label] = by_depth(names, values[:, part, m].mean(0))
        result = {
            "test": f"anomaly_{dataset}", **feats.meta(), "columns": names,
            "protocol": {
                "data": {"mvtec": "MVTec AD", "visa": "VisA, split_csv/1cls.csv"}[dataset], "grid": [GRID, GRID],
                "categories": "the fixed subset" if subset else ("named" if only else "all"),
                "train_images_per_category": TRAIN_IMAGES, "bank_tokens": BANK, "map": MAP, "fpr_limit": FPR_LIMIT,
                "smoothing": "3x3 binomial", "distance": "Euclidean between unit tokens",
                "test_images": {name: len(test) for name, (_, test) in listed.items()},
            },
            "metrics": metrics, "primary": "aupro", "scores": scores,
            "units": {"categories": list(listed)}, "seconds": clock.seconds,
        }
        write(root, key, dataset, result, arrays, force)
        print(f"[{key}] anomaly {dataset}: AUPRO " + ", ".join(f"{n} {v:.3f}" for n, v in scores["aupro"].items())
              + " | image AUROC " + ", ".join(f"{n} {v:.3f}" for n, v in scores["image_auroc"].items())
              + f" ({clock.seconds / 60:.1f} min)", flush=True)
    if missing:
        raise MissingData(f"not fully unpacked: {', '.join(missing)}")


def main() -> None:
    parser = cli(__doc__)
    parser.add_argument("--data", nargs="+", default=["mvtec", "visa"], choices=["mvtec", "visa"])
    parser.add_argument("--categories", nargs="+", default=None, help="a pilot on these categories only")
    parser.add_argument("--subset", action="store_true", help="the fixed subset of categories (5 of MVTec AD, 4 of VisA)")
    args = parser.parse_args()
    run(args.model, force=args.force, device=args.device, data=args.data, only=args.categories, subset=args.subset)


if __name__ == "__main__":
    main()
