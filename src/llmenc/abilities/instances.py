"""Separate objects: are tokens of one object more alike than tokens of another object of the same class?

    python -m llmenc.abilities.instances prepare      # once, on the CPU: token labels and sampled pairs (about 2 minutes)
    python -m llmenc.abilities.instances MODEL [--force] [--limit N] [--device cpu]

Data. COCO val2017 with its panoptic annotation. An image is resized to 512
pixels on its shorter side and center-cropped to a square (32x32 tokens for
every patch size), the panoptic map likewise with nearest-neighbor resampling.
A token belongs to the segment that covers at least half of its cell; other
tokens are left out. An instance counts if it is a "thing", not a crowd, and
owns at least 4 tokens. An image is used if some class has two such instances
in it and the image yields at least 16 pairs of each kind below. Of the 5,000
images, the first 2,000 that qualify (by image id) are used.

Pairs, drawn once with a fixed seed and shared by every encoder (up to 256 of
each kind per image):

    same       two tokens of one instance
    different  two tokens of two instances of the same class
    matched    an anchor token, a token of its own instance and a token of another
               instance of its class, both at exactly the same distance from the
               anchor (equal squared distance on the token grid)

Scores. The similarity of two tokens is the cosine after subtracting the mean
token of the image.

    auroc           per image, the probability that a same pair is more similar than a
                    different pair; the mean over images. 0.5 is chance.
    auroc_matched   per image, the share of matched triples in which the token of the
                    anchor's own instance is the more similar one. Distance cannot
                    explain this one: 0.5 is chance at equal distance.
    auroc_distance  the first score with "closer in the image" in place of the cosine:
                    what position alone gives. It needs no network and is the same in
                    every result file (column ``distance``).

Same pairs are closer in space than different pairs, and every encoder's
features vary smoothly over the image, so ``auroc`` is read against
``auroc_distance`` and the claim rests on ``auroc_matched``.

Units for resampling: images.
"""

from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from llmenc.abilities.common import MissingData, ABILITIES, DATA, GRID, SEED, Clock, Feats, by_depth, cli, done, fit_frames, to_frames, write
from vfm.common import DATASETS

TEST = "instances"
SIDE, CELL = 512, 16
MIN_TOKENS = 4
PER_IMAGE = 256
MIN_PAIRS = 16
IMAGES = 2000
ATTEMPTS = 16  # anchors drawn per image, as a multiple of PER_IMAGE
SAMPLES = DATA / "coco_objects.npz"
COCO = DATASETS / "coco"


def square(image: Image.Image, side: int, resample) -> Image.Image:
    """Shorter side to `side`, then a center crop (vfm.probes.data._square)."""
    width, height = image.size
    scale = side / min(width, height)
    size = (max(side, round(width * scale)), max(side, round(height * scale)))
    image = image.resize(size, resample)
    left, top = (size[0] - side) // 2, (size[1] - side) // 2
    return image.crop((left, top, left + side, top + side))


def token_majority(labels: np.ndarray, cell: int) -> np.ndarray:
    """(H, W) non-negative integer label per pixel -> (H/cell, W/cell) label per token, -1 where no label has half the cell."""
    rows, cols = labels.shape[0] // cell, labels.shape[1] // cell
    values, inverse = np.unique(labels, return_inverse=True)
    blocks = inverse.reshape(rows, cell, cols, cell).transpose(0, 2, 1, 3).reshape(rows * cols, cell * cell)
    out = np.full(rows * cols, -1, dtype=np.int64)
    pure = blocks.min(1) == blocks.max(1)
    out[pure] = values[blocks[pure, 0]]
    for index in np.flatnonzero(~pure):
        counts = np.bincount(blocks[index], minlength=len(values))
        best = int(counts.argmax())
        if counts[best] * 2 >= cell * cell:
            out[index] = values[best]
    return out.reshape(rows, cols)


def read_square_rgb(path) -> np.ndarray:
    return np.asarray(square(Image.open(path).convert("RGB"), SIDE, Image.BICUBIC))


def _auroc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Probability that a positive value exceeds a negative one (ties count half)."""
    from scipy.stats import rankdata

    ranks = rankdata(np.concatenate([positive, negative]))
    return float((ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative)))


def prepare(redo: bool = False) -> None:
    """Token segments of the chosen images and their pairs, written once to abilities/data/coco_objects.npz."""
    DATA.mkdir(parents=True, exist_ok=True)
    if SAMPLES.exists() and not redo:
        print(f"{SAMPLES} exists")
        return
    panoptic = json.loads((COCO / "annotations" / "panoptic_val2017.json").read_text())
    thing = {c["id"]: bool(c["isthing"]) for c in panoptic["categories"]}
    ys, xs = np.divmod(np.arange(GRID * GRID), GRID)
    kept = {name: [] for name in ("image_id", "segment", "category", "crowd", "same", "different", "matched", "distance_auroc")}
    seen = 0
    for annotation in sorted(panoptic["annotations"], key=lambda a: a["image_id"]):
        if len(kept["image_id"]) == IMAGES:
            break
        seen += 1
        path = COCO / "annotations" / "panoptic_val2017" / annotation["file_name"]
        png = np.asarray(square(Image.open(path).convert("RGB"), SIDE, Image.NEAREST)).astype(np.int64)
        ids = png[..., 0] + 256 * png[..., 1] + 65536 * png[..., 2]
        segment = token_majority(ids, CELL).reshape(-1)
        segment[segment == 0] = -1  # 0 is unlabeled
        info = {s["id"]: s for s in annotation["segments_info"]}
        category = np.array([info[s]["category_id"] if s in info else -1 for s in segment])
        crowd = np.array([bool(info[s]["iscrowd"]) if s in info else False for s in segment])
        # instances that count, grouped by class
        by_class: dict[int, list[np.ndarray]] = {}
        for seg_id, s in info.items():
            if thing[s["category_id"]] and not s["iscrowd"]:
                tokens = np.flatnonzero(segment == seg_id)
                if len(tokens) >= MIN_TOKENS:
                    by_class.setdefault(s["category_id"], []).append(tokens)
        groups = [instances for instances in by_class.values() if len(instances) >= 2]
        if not groups:
            continue
        rng = np.random.default_rng([SEED, annotation["image_id"]])
        # every token of a counted instance, with its class group and instance
        anchors = [(g, i, t) for g, instances in enumerate(groups) for i, tokens in enumerate(instances) for t in tokens]
        same, different, matched = set(), set(), set()
        for g, i, a in (anchors[j] for j in rng.integers(0, len(anchors), ATTEMPTS * PER_IMAGE)):
            own = groups[g][i]
            others = np.concatenate([tokens for j, tokens in enumerate(groups[g]) if j != i])
            if len(same) < PER_IMAGE:
                b = int(rng.choice(own))
                if b != a:
                    same.add((min(a, b), max(a, b)))
            if len(different) < PER_IMAGE:
                b = int(rng.choice(others))
                different.add((min(a, b), max(a, b)))
            if len(matched) < PER_IMAGE:
                n = int(rng.choice(others))
                far = (ys[a] - ys[n]) ** 2 + (xs[a] - xs[n]) ** 2
                near = (ys[a] - ys[own]) ** 2 + (xs[a] - xs[own]) ** 2
                candidates = own[near == far]  # whole numbers, so the two distances are equal exactly
                if len(candidates):
                    matched.add((int(a), int(rng.choice(candidates)), n))
        if len(same) < MIN_PAIRS or len(different) < MIN_PAIRS:
            continue
        same, different = np.array(sorted(same)), np.array(sorted(different))
        matched = np.array(sorted(matched)).reshape(-1, 3)

        def apart(pairs):
            return np.hypot(ys[pairs[:, 0]] - ys[pairs[:, 1]], xs[pairs[:, 0]] - xs[pairs[:, 1]])

        kept["image_id"].append(annotation["image_id"])
        kept["segment"].append(segment)
        kept["category"].append(category)
        kept["crowd"].append(crowd)
        kept["same"].append(same)
        kept["different"].append(different)
        kept["matched"].append(matched)
        kept["distance_auroc"].append(_auroc(-apart(same), -apart(different)))
        if len(kept["image_id"]) % 200 == 0:
            print(f"coco {len(kept['image_id'])} images kept of {seen} read", flush=True)

    def ragged(parts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        return np.concatenate(parts).astype(np.int16), np.cumsum([0] + [len(p) for p in parts])

    arrays = {"image_id": np.array(kept["image_id"]), "segment": np.stack(kept["segment"]).astype(np.int32),
              "category": np.stack(kept["category"]).astype(np.int16), "crowd": np.stack(kept["crowd"]),
              "distance_auroc": np.array(kept["distance_auroc"])}
    for name in ("same", "different", "matched"):
        arrays[name], arrays[f"{name}_offsets"] = ragged(kept[name])
    tmp = SAMPLES.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(SAMPLES)
    triples = np.diff(arrays["matched_offsets"])
    print(f"kept {len(kept['image_id'])} of {seen} images read; pairs per image: same {np.diff(arrays['same_offsets']).mean():.0f}, "
          f"different {np.diff(arrays['different_offsets']).mean():.0f}, matched {triples.mean():.0f} "
          f"({(triples >= MIN_PAIRS).sum()} images with at least {MIN_PAIRS}); distance alone: AUROC {arrays['distance_auroc'].mean():.3f}")


class Samples:
    """The prepared images and pairs."""

    def __init__(self, limit: int | None = None):
        if not SAMPLES.exists():
            raise MissingData("run `python -m llmenc.abilities.instances prepare` first")
        stored = np.load(SAMPLES)
        self.image_id = stored["image_id"][:limit]
        self.segment = stored["segment"][:limit]
        self.category = stored["category"][:limit]
        self.crowd = stored["crowd"][:limit]
        self.distance_auroc = stored["distance_auroc"][:limit]
        self._pairs = {name: (stored[name], stored[f"{name}_offsets"]) for name in ("same", "different", "matched")}

    def __len__(self) -> int:
        return len(self.image_id)

    def pairs(self, name: str, index: int) -> np.ndarray:
        flat, offsets = self._pairs[name]
        return flat[offsets[index] : offsets[index + 1]].astype(np.int64)

    def image(self, index: int) -> np.ndarray:
        return read_square_rgb(COCO / "val2017" / f"{int(self.image_id[index]):012d}.jpg")


class Scorer:
    """Collects the scores of one encoder, an image at a time."""

    def __init__(self, samples: Samples, names: list[str]):
        self.samples, self.names = samples, names
        count = len(samples)
        self.auroc = np.zeros((count, len(names)))
        self.matched = np.zeros((count, len(names)))
        self.has_matched = np.zeros(count)

    def add(self, index: int, tokens: dict[str, torch.Tensor]) -> None:
        """tokens: name -> (H, W, C) of image `index`."""
        samples = self.samples
        device = next(iter(tokens.values())).device
        same = torch.from_numpy(samples.pairs("same", index)).to(device)
        different = torch.from_numpy(samples.pairs("different", index)).to(device)
        matched = torch.from_numpy(samples.pairs("matched", index)).to(device)
        self.has_matched[index] = float(len(matched) >= MIN_PAIRS)
        for column, name in enumerate(self.names):
            flat = tokens[name].reshape(-1, tokens[name].shape[-1])
            flat = F.normalize(flat - flat.mean(0, keepdim=True), dim=-1)

            def cosine(a, b):
                return (flat[a] * flat[b]).sum(-1)

            self.auroc[index, column] = _auroc(cosine(same[:, 0], same[:, 1]).cpu().numpy(),
                                               cosine(different[:, 0], different[:, 1]).cpu().numpy())
            if self.has_matched[index]:
                own, other = cosine(matched[:, 0], matched[:, 1]), cosine(matched[:, 0], matched[:, 2])
                self.matched[index, column] = float(((own > other).float() + 0.5 * (own == other).float()).mean())

    def result(self, feats: Feats, seconds: float) -> tuple[dict, dict]:
        columns = self.names + ["distance"]
        auroc = np.concatenate([self.auroc, self.samples.distance_auroc[:, None]], axis=1)
        # position alone is at chance on matched triples by construction
        matched = np.concatenate([self.matched, 0.5 * self.has_matched[:, None]], axis=1)
        ones = np.ones(len(self.samples))
        scores = {
            "auroc": by_depth(columns, auroc.mean(0)),
            "auroc_matched": by_depth(columns, matched.sum(0) / self.has_matched.sum()),
        }
        result = {
            "test": TEST, **feats.meta(), "columns": columns,
            "protocol": {
                "data": "COCO val2017 panoptic", "grid": [GRID, GRID], "images": len(self.samples),
                "images_with_matched_triples": int(self.has_matched.sum()), "min_tokens": MIN_TOKENS,
                "pairs_per_image": PER_IMAGE, "min_pairs": MIN_PAIRS, "matched": "equal squared distance",
                "similarity": "cosine after subtracting the image's mean token",
            },
            "metrics": {
                "auroc": {"kind": "ratio", "higher_is_better": True, "num": "auroc", "den": "ones", "units": "images"},
                "auroc_matched": {"kind": "ratio", "higher_is_better": True, "num": "matched", "den": "has_matched", "units": "images"},
            },
            "primary": "auroc_matched",
            "scores": scores, "units": {"images": [int(i) for i in self.samples.image_id]}, "seconds": seconds,
        }
        return result, {"auroc": auroc, "ones": ones, "matched": matched, "has_matched": self.has_matched}


def run(key: str, feats: Feats | None = None, force: bool = False, limit: int | None = None, device: str = "cuda") -> None:
    root = ABILITIES / "_smoke" if limit else ABILITIES
    if done(root, key, TEST) and not force:
        print(f"[{key}] {TEST}: done already")
        return
    samples = Samples(limit)
    feats = feats or Feats(key, device)
    clock = Clock(f"{key} {TEST}")
    scorer = Scorer(samples, feats.names)
    batch = feats.batch()
    for at in range(0, len(samples), batch):
        indices = range(at, min(at + batch, len(samples)))
        frames = fit_frames(to_frames(np.stack([samples.image(i) for i in indices]), feats.device), feats)
        tokens = feats(frames)
        for position, index in enumerate(indices):
            scorer.add(index, {name: grid[position] for name, grid in tokens.items()})
        clock.tick(indices[-1] + 1, len(samples))
    result, arrays = scorer.result(feats, clock.seconds)
    write(root, key, TEST, result, arrays, force)
    print(f"[{key}] {TEST}: matched " + ", ".join(f"{n} {v:.3f}" for n, v in result["scores"]["auroc_matched"].items())
          + f" ({clock.seconds / 60:.1f} min)", flush=True)


def main() -> None:
    import sys

    if sys.argv[1:2] == ["prepare"]:
        prepare(redo="--redo" in sys.argv)
        return
    args = cli(__doc__).parse_args()
    run(args.model, force=args.force, limit=args.limit, device=args.device)


if __name__ == "__main__":
    main()
