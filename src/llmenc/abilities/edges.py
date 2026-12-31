"""Edge contrast: are neighboring tokens more alike inside a segment than across its boundary? Every block.

    python -m llmenc.abilities.edges prepare          # once, on the CPU: token labels of the ADE20K images
    python -m llmenc.abilities.edges MODEL [--with-instances] [--force] [--limit N] [--device cpu]

Data. Two sets of images at 32x32 tokens (512 pixels on the shorter side, then
a center crop; the label map likewise with nearest-neighbor resampling):

    coco   the 2,000 COCO val2017 images of llmenc.abilities.instances, with their panoptic
           segments (things and stuff; tokens of crowd segments are left out)
    ade    every second ADE20K validation image (1,000), where a segment is a
           region of one class

A token belongs to the segment that covers at least half of its cell; a token
without such a segment, or without a label, is left out.

Measure. For every pair of 4-neighbors (left-right and up-down) in which both
tokens have a segment, the cosine of the two tokens. ``inside`` is the mean
over the pairs within one segment, ``across`` the mean over the pairs that
straddle two segments, per image, then averaged over images. ``gap`` is
inside minus across: the edge contrast. ``auroc`` is the probability that an
inside pair is more similar than an across pair of the same image; unlike the
gap it does not change when all cosines are squeezed or shifted. An image
counts if it has at least 8 pairs of each kind.

Every number comes in two versions: ``raw`` tokens, and ``centered`` tokens
(the mean token of the image at that block subtracted first). Some of these
encoders carry a large vector that all tokens share (the raw last block of
DINOv3 has a neighbor cosine of 0.98 inside and 0.93 across), which squeezes
every raw cosine toward 1 and with it the gap. The centered gap is therefore
the headline number (``primary``), with the raw gap and the two AUROCs beside it.

Depths. Every block (raw residual stream), and the output after the final norm:
columns ``b1`` ... ``bL``, ``out``. ``depth_columns`` in the result maps the five
depths of the other tests to these columns.

No network is trained and nothing is fitted. The untrained baseline
(``untrained``) shows what the architecture alone gives: neighboring patches
of an image look alike in pixels already.

``--with-instances`` also writes the result of llmenc.abilities.instances from the same
pass over the COCO images (llmenc.abilities.run uses it to save one pass).

Units for resampling: images, per data set.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from llmenc.abilities import instances
from llmenc.abilities.common import MissingData, ABILITIES, DATA, GRID, Clock, Feats, by_depth, cli, done, fit_frames, to_frames, write
from vfm.common import DATASETS, PROBES

TEST = "edges"
ADE_IMAGES = 1000
MIN_PAIRS = 8
ADE_TOKENS = DATA / "ade_val_tokens.npz"
STATS = ("inside", "across", "gap", "auroc")
VARIANTS = ("raw", "centered")


def prepare() -> None:
    """Token classes of every second ADE20K validation image, written once to abilities/data/ade_val_tokens.npz."""
    DATA.mkdir(parents=True, exist_ok=True)
    if ADE_TOKENS.exists():
        print(f"{ADE_TOKENS} exists")
        return
    root = DATASETS / "ade20k" / "ADEChallengeData2016"
    paths = sorted((root / "annotations" / "validation").glob("*.png"))
    index = np.arange(0, len(paths), 2)[:ADE_IMAGES]
    labels = []
    for i in index:
        label = np.asarray(instances.square(Image.open(paths[i]), instances.SIDE, Image.NEAREST)).astype(np.int64)
        tokens = instances.token_majority(label, instances.CELL)
        tokens[tokens == 0] = -1  # 0 is "other"
        labels.append(tokens.reshape(-1))
    labels = np.stack(labels).astype(np.int16)
    np.savez_compressed(ADE_TOKENS, index=index, label=labels, name=np.array([paths[i].stem for i in index]))
    print(f"ade: {len(index)} images, labeled tokens {(labels >= 0).mean():.3f}")


def neighbor_masks(segment: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """segment (N, 1024), -1 unlabeled -> (inside, across), each (N, 1984): 992 left-right pairs, then 992 up-down."""
    grid = segment.reshape(len(segment), GRID, GRID)
    labeled = grid >= 0
    both_h, same_h = labeled[:, :, :-1] & labeled[:, :, 1:], grid[:, :, :-1] == grid[:, :, 1:]
    both_v, same_v = labeled[:, :-1] & labeled[:, 1:], grid[:, :-1] == grid[:, 1:]
    both = np.concatenate([both_h.reshape(len(grid), -1), both_v.reshape(len(grid), -1)], axis=1)
    same = np.concatenate([same_h.reshape(len(grid), -1), same_v.reshape(len(grid), -1)], axis=1)
    return both & same, both & ~same


def neighbor_cosines(stack: torch.Tensor) -> torch.Tensor:
    """stack (L, B, H, W, C) -> (L, B, 1984) cosines of the neighbor pairs, ordered as in neighbor_masks."""
    unit = F.normalize(stack, dim=-1)
    horizontal = (unit[:, :, :, :-1] * unit[:, :, :, 1:]).sum(-1).flatten(2)
    vertical = (unit[:, :, :-1] * unit[:, :, 1:]).sum(-1).flatten(2)
    return torch.cat([horizontal, vertical], dim=2)


def image_stats(cosines: torch.Tensor, inside: torch.Tensor, across: torch.Tensor) -> torch.Tensor:
    """cosines (L, P), masks (P,) -> (L, 4): inside mean, across mean, gap, AUROC."""
    n_in, n_ac = inside.sum(), across.sum()
    mean_in = (cosines * inside).sum(1) / n_in
    mean_ac = (cosines * across).sum(1) / n_ac
    # ranks among the labeled pairs only: the others are pushed to the end
    labeled = inside | across
    ranks = cosines.masked_fill(~labeled, float("inf")).argsort(1).argsort(1).float() + 1
    auroc = ((ranks * inside).sum(1) - n_in * (n_in + 1) / 2) / (n_in * n_ac)
    return torch.stack([mean_in, mean_ac, mean_in - mean_ac, auroc], dim=1)


def run(key: str, feats: Feats | None = None, force: bool = False, limit: int | None = None, device: str = "cuda",
        with_instances: bool = False) -> None:
    root = ABILITIES / "_smoke" if limit else ABILITIES
    need_instances = with_instances and (force or not done(root, key, instances.TEST))
    if done(root, key, TEST) and not force and not need_instances:
        print(f"[{key}] {TEST}: done already")
        return
    need_edges = force or not done(root, key, TEST)
    if not ADE_TOKENS.exists():
        raise MissingData("run `python -m llmenc.abilities.edges prepare` first")
    samples = instances.Samples(limit)
    feats = feats or Feats(key, device)
    device = feats.device
    clock = Clock(f"{key} {TEST}")
    planned = feats.indices
    feats.tap(range(feats.depth))
    columns = [f"b{i + 1}" for i in range(feats.depth)] + ["out"]
    batch = feats.batch(every_block=True)
    scorer = instances.Scorer(samples, feats.names) if need_instances else None

    ade = np.load(ADE_TOKENS)
    ade_index, ade_label = ade["index"][:limit], ade["label"][:limit]
    ade_images = np.load(PROBES / "ade" / "val.images.npy", mmap_mode="r")
    coco_segment = np.where(samples.crowd, -1, samples.segment)
    sets = {
        "coco": (len(samples), lambda i: samples.image(i), neighbor_masks(coco_segment)),
        "ade": (len(ade_index), lambda i: ade_images[ade_index[i]], neighbor_masks(ade_label.astype(np.int64))),
    }
    arrays: dict[str, np.ndarray] = {}
    try:
        for name, (count, image, (inside_all, across_all)) in sets.items():
            if not need_edges and name != "coco":
                continue
            stats = {variant: np.zeros((count, len(columns), len(STATS))) for variant in VARIANTS}
            has = ((inside_all.sum(1) >= MIN_PAIRS) & (across_all.sum(1) >= MIN_PAIRS)).astype(np.float64)
            for at in range(0, count, batch):
                indices = list(range(at, min(at + batch, count)))
                frames = fit_frames(to_frames(np.stack([image(i) for i in indices]), device), feats)
                grids, final = feats.blocks(frames)
                if scorer is not None and name == "coco":
                    for position, index in enumerate(indices):
                        scorer.add(index, {n: (final if b < 0 else grids[b])[position] for n, b in feats.plan.items()})
                if need_edges:
                    stack = torch.stack(grids + [final])  # (L + 1, B, H, W, C)
                    del grids
                    for variant in VARIANTS:
                        if variant == "centered":
                            stack = stack - stack.mean(dim=(2, 3), keepdim=True)
                        cosines = neighbor_cosines(stack)
                        for position, index in enumerate(indices):
                            if has[index]:
                                inside = torch.from_numpy(inside_all[index]).to(device)
                                across = torch.from_numpy(across_all[index]).to(device)
                                stats[variant][index] = image_stats(cosines[:, position], inside, across).cpu().numpy()
                    del stack, cosines
                clock.tick(at + len(indices), count)
            arrays[f"{name}_has"] = has
            for variant in VARIANTS:
                for position, stat in enumerate(STATS):
                    arrays[f"{name}_{variant}_{stat}"] = stats[variant][:, :, position] * has[:, None]
    finally:
        feats.tap(planned)

    if scorer is not None:
        result, scorer_arrays = scorer.result(feats, clock.seconds)
        result["note"] = "computed in the pass of llmenc.abilities.edges; seconds are those of both tests"
        write(root, key, instances.TEST, result, scorer_arrays, force)
        print(f"[{key}] instances: matched " + ", ".join(f"{n} {v:.3f}" for n, v in result["scores"]["auroc_matched"].items()), flush=True)
    if not need_edges:
        return

    metrics, scores = {}, {}
    for name in sets:
        for variant in VARIANTS:
            for stat in STATS:
                metric = f"{name}.{variant}.{stat}"
                metrics[metric] = {"kind": "ratio", "higher_is_better": True, "num": f"{name}_{variant}_{stat}",
                                   "den": f"{name}_has", "units": name}
                scores[metric] = by_depth(columns, arrays[f"{name}_{variant}_{stat}"].sum(0) / arrays[f"{name}_has"].sum())
    depth_columns = {name: "out" if block < 0 else f"b{block + 1}" for name, block in feats.plan.items()}
    result = {
        "test": TEST, **feats.meta(), "columns": columns, "depth_columns": depth_columns,
        "protocol": {
            "data": "COCO val2017 panoptic (the images of llmenc.abilities.instances); ADE20K validation, every second image",
            "grid": [GRID, GRID], "images": {name: int(arrays[f"{name}_has"].sum()) for name in sets},
            "min_pairs": MIN_PAIRS, "neighbors": "left-right and up-down",
        },
        "metrics": metrics, "primary": "coco.centered.gap", "scores": scores,
        "units": {"coco": [int(i) for i in samples.image_id], "ade": [int(i) for i in ade_index]},
        "seconds": clock.seconds,
    }
    write(root, key, TEST, result, arrays, force)
    gap = scores["coco.centered.gap"]
    best = max(columns, key=lambda c: gap[c])
    print(f"[{key}] {TEST}: COCO centered gap best {best} {gap[best]:.3f}, last block {gap[columns[-2]]:.3f}, out {gap['out']:.3f} "
          f"({clock.seconds / 60:.1f} min)", flush=True)


def main() -> None:
    import sys

    if sys.argv[1:2] == ["prepare"]:
        prepare()
        return
    parser = cli(__doc__)
    parser.add_argument("--with-instances", action="store_true")
    args = parser.parse_args()
    run(args.model, force=args.force, limit=args.limit, device=args.device, with_instances=args.with_instances)


if __name__ == "__main__":
    main()
