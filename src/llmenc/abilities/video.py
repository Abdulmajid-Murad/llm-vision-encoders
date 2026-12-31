"""Time: carry first-frame masks through a video, and follow points, by nearest neighbors over frozen tokens.

    python -m llmenc.abilities.video prepare          # once, on the CPU: unpack the TAP-Vid pickle into plain arrays
    python -m llmenc.abilities.video MODEL [--part davis tapvid] [--force] [--limit N] [--device cpu]
    python -m llmenc.abilities.video check [SEQUENCE ...]    # J and F of this file against the official DAVIS code (CPU)

Nothing is trained. Every frame is resized from 854x480 to a grid of 56x32
tokens (896x512 pixels for 16-pixel patches; 1.6% narrower than the frame,
because the grid must be even) and encoded on its own, frame by frame. The one
sequence with another shape (shooting, 1152x480) gets 76x32 tokens.

Part ``davis`` (result ``video_davis``): semi-supervised mask propagation on
the 30 sequences of DAVIS 2017 val at 480p, with the protocol of the DINO
paper (Caron et al. 2021, ``eval_video_segmentation.py``). The masks of the
first frame are given. For every later frame, each token takes its label from
the tokens of the first frame and of the 7 frames before it: the affinity is
``exp(cosine / 0.1)``, only source tokens within 12 tokens of the target in
both directions count, the 5 largest affinities per target are kept and
normalized, and the labels (soft, one channel per object and one for the
background) are their weighted sum. The label map is upsampled bilinearly to
the frame, each channel is rescaled to [0, 1], and the largest channel wins.
One difference from DINO's script: the upsampling goes to the frame's own
resolution in one step (DINO upsamples to the network input and resizes that
with nearest neighbor).
Scores, as the official evaluation computes them: region similarity J (IoU)
and boundary accuracy F (boundary F-measure with a tolerance of 0.8% of the
frame diagonal, 8 pixels), each averaged over the frames of an object without
the first and the last, then over all 61 objects; J&F is their mean. ``check``
compares this file's J and F with the official code on stored predictions.

Part ``tapvid`` (result ``video_tapvid``): TAP-Vid DAVIS (30 videos, the same
footage, with tracks annotated by hand). A track is queried at its first
visible frame (the benchmark's "first" mode) and followed through all later
frames, of which every second one is scored (frames 1, 3, 5, ...: each frame is
matched on its own, so this thins the sample and nothing else). The feature at the query point is read by bilinear interpolation from
the token grid of the query frame; in every later frame its cosine with all
tokens is computed, and the prediction is a soft-argmax: the mean position of
the tokens within 2 tokens of the best one, weighted by ``softmax(cosine / 0.05)``.
Score: the share of visible points whose prediction is within 1, 2, 4, 8 and 16
pixels on the benchmark's 256x256 frame, averaged over the five thresholds, per
video and then over videos (the position part of the benchmark's average
Jaccard; occlusion is not predicted). A token is 4.6 x 8 pixels on that frame.
Baseline without a network: the point does not move (column ``static``).

The point test is computed twice: on the raw tokens (``tap``) and on tokens with
the mean token of the video's first frame subtracted (``tap_centered``), because
some encoders carry a large vector that all tokens share. The mask test uses raw
tokens only (``jf``), as the DINO protocol does. In the pilot it also ran
centered, for DINOv3, SigLIP 2 and Qwen3-VL-8B (``jf_centered`` in their files):
the two agreed at each encoder's best depth to 0.001 and differed only at the
last block and the output of Qwen3-VL-8B, and the second pass cost as much as the
encoder (set ``DAVIS_VARIANTS`` to run it).

Units for resampling: videos (for J&F the objects of a resampled video stay together).
"""

from __future__ import annotations

import math
import pickle
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from llmenc.abilities.common import MissingData, ABILITIES, DATA, GRID, Clock, Feats, by_depth, cli, done, even, fit_frames, to_frames, write
from vfm.common import DATASETS

ROWS, COLS = GRID, even(GRID * 854 / 480)  # 32 x 56 for the usual 854x480 frame
TOPK, QUEUE, NEIGHBORHOOD, TEMPERATURE = 5, 7, 12, 0.1
BOUND = 0.008
TAP_RADIUS, TAP_TEMPERATURE = 2, 0.05
TAP_THRESHOLDS = (1, 2, 4, 8, 16)
TAP_STRIDE = 2  # every second frame is scored (frames 1, 3, 5, ...); a track is matched frame by frame, so this only thins the sample
TAP_SIDE = 256
VARIANTS = ("raw", "centered")
DAVIS_VARIANTS = ("raw",)  # the DINO protocol; the centered variant doubled the cost of the slowest test (see the docstring)
DAVIS = DATASETS / "davis" / "DAVIS"
TAPVID = DATASETS / "tapvid"
TAP_READY = TAPVID / "prepared"


def grid_of(height: int, width: int) -> tuple[int, int]:
    """32 tokens on the shorter side (the height of every DAVIS frame), the nearest even number on the other."""
    return GRID, even(GRID * width / height)


# --------------------------------------------------------------------------
# DAVIS: J and F


def seg2bmap(seg: torch.Tensor) -> torch.Tensor:
    """(N, H, W) bool masks -> their boundary maps, as `_seg2bmap` of the official code."""
    e, s, se = torch.zeros_like(seg), torch.zeros_like(seg), torch.zeros_like(seg)
    e[:, :, :-1] = seg[:, :, 1:]
    s[:, :-1, :] = seg[:, 1:, :]
    se[:, :-1, :-1] = seg[:, 1:, 1:]
    b = (seg ^ e) | (seg ^ s) | (seg ^ se)
    b[:, -1, :] = seg[:, -1, :] ^ e[:, -1, :]
    b[:, :, -1] = seg[:, :, -1] ^ s[:, :, -1]
    b[:, -1, -1] = False
    return b


def _disk(radius: int, device) -> torch.Tensor:
    axis = torch.arange(-radius, radius + 1, device=device)
    return ((axis[:, None] ** 2 + axis[None, :] ** 2) <= radius**2).float()[None, None]


def region_similarity(guess: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """(N, H, W) bool twice -> (N,) IoU; 1 where both are empty."""
    inter = (guess & truth).flatten(1).sum(1).double()
    union = (guess | truth).flatten(1).sum(1).double()
    return torch.where(union == 0, torch.ones_like(union), inter / union.clamp_min(1))


def boundary_accuracy(guess: torch.Tensor, truth: torch.Tensor, bound: float = BOUND) -> torch.Tensor:
    """(N, H, W) bool twice -> (N,) boundary F-measure, as `db_eval_boundary` of the official code."""
    radius = math.ceil(bound * math.hypot(*guess.shape[-2:]))
    kernel = _disk(radius, guess.device)
    fg, gt = seg2bmap(guess), seg2bmap(truth)

    def dilate(b):
        # counts of at most 197 pixels: exact in float16, which the GPU convolves faster
        x = b[:, None].half() if b.is_cuda else b[:, None].float()
        return F.conv2d(x, kernel.to(x.dtype), padding=radius)[:, 0] > 0.5

    fg_match = (fg & dilate(gt)).flatten(1).sum(1).double()
    gt_match = (gt & dilate(fg)).flatten(1).sum(1).double()
    n_fg, n_gt = fg.flatten(1).sum(1).double(), gt.flatten(1).sum(1).double()
    precision = torch.where(n_fg > 0, fg_match / n_fg.clamp_min(1), torch.ones_like(n_fg))
    recall = torch.where(n_gt > 0, gt_match / n_gt.clamp_min(1), torch.ones_like(n_gt))
    # official special cases: no predicted boundary but a true one -> (1, 0); the reverse -> (0, 1); neither -> (1, 1)
    precision = torch.where((n_fg > 0) & (n_gt == 0), torch.zeros_like(precision), precision)
    recall = torch.where((n_fg == 0) & (n_gt > 0), torch.zeros_like(recall), recall)
    total = precision + recall
    return torch.where(total == 0, torch.zeros_like(total), 2 * precision * recall / total.clamp_min(1e-12))


# --------------------------------------------------------------------------
# DAVIS: propagation


def neighborhood(rows: int, cols: int, size: int, device) -> torch.Tensor:
    """(rows*cols, rows*cols) 1 where source and target are within `size` tokens in both directions."""
    ys, xs = torch.meshgrid(torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij")
    ys, xs = ys.flatten(), xs.flatten()
    return (((ys[:, None] - ys[None]).abs() <= size) & ((xs[:, None] - xs[None]).abs() <= size)).float()


def propagate(target: torch.Tensor, sources: torch.Tensor, labels: torch.Tensor, near: torch.Tensor) -> torch.Tensor:
    """target (T, C) and sources (S, N, C) unit tokens, labels (S, K, N), near (T, N) -> labels of the target (K, T).

    The same arithmetic as DINO's `label_propagation`, laid out with the source tokens last: the five largest
    affinities of a target over all sources are found per source frame first and then among those candidates
    (checked against the literal form: the same labels to 2e-7)."""
    affinity = torch.exp(torch.matmul(target, sources.transpose(1, 2)).float() / TEMPERATURE) * near  # (S, target, source)
    candidates = torch.topk(affinity, TOPK, dim=-1).values  # (S, target, k)
    kth = torch.topk(candidates.permute(1, 0, 2).flatten(1), TOPK, dim=-1).values[:, -1]  # (target,)
    affinity = torch.where(affinity < kth[None, :, None], torch.zeros_like(affinity), affinity)
    affinity = affinity / affinity.sum(dim=(0, 2))[None, :, None]
    return torch.einsum("skn,stn->kt", labels, affinity)


def to_mask(labels: torch.Tensor, rows: int, cols: int, height: int, width: int) -> torch.Tensor:
    """Soft token labels (K, rows*cols) -> the object index of every pixel (height, width)."""
    up = F.interpolate(labels.reshape(1, -1, rows, cols), size=(height, width), mode="bilinear", align_corners=False)[0]
    low = up.flatten(1).min(1).values[:, None, None]
    high = up.flatten(1).max(1).values[:, None, None]
    scaled = torch.where(high > 0, (up - low) / (high - low).clamp_min(1e-12), up)
    return scaled.argmax(0)


def davis_videos(limit: int | None = None, subset: bool = False) -> list[str]:
    """The 30 sequences of DAVIS 2017 val; with `subset`, every second one in the order of the list (15)."""
    names = (DAVIS / "ImageSets" / "2017" / "val.txt").read_text().split()
    return (names[::2] if subset else names)[:limit]


def read_annotation(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path))  # palette indices: 0 background, 1.. objects


def run_davis(key: str, feats: Feats, root: Path, force: bool, limit: int | None, keep: Path | None = None,
              subset: bool = False) -> None:
    test = "video_davis"
    if done(root, key, test) and not force:
        print(f"[{key}] {test}: done already")
        return
    device = feats.device
    clock = Clock(f"{key} {test}")
    names = feats.names
    columns = [(name, variant) for variant in DAVIS_VARIANTS for name in names]
    nears: dict[tuple[int, int], torch.Tensor] = {}
    videos = davis_videos(limit, subset)
    j_rows, f_rows, video_of, object_of = [], [], [], []
    for number, video in enumerate(videos):
        paths = sorted((DAVIS / "JPEGImages" / "480p" / video).glob("*.jpg"))
        if limit:
            paths = paths[:8]
        first = read_annotation(DAVIS / "Annotations" / "480p" / video / "00000.png")
        height, width = first.shape
        rows, cols = grid_of(height, width)
        if (rows, cols) not in nears:
            nears[(rows, cols)] = neighborhood(rows, cols, NEIGHBORHOOD, device)
        near = nears[(rows, cols)]
        objects = [int(i) for i in np.unique(first) if i > 0]
        channels = max(objects) + 1
        small = np.asarray(Image.fromarray(first).resize((cols, rows), Image.NEAREST))
        first_labels = F.one_hot(torch.from_numpy(small.astype(np.int64)).to(device), channels).float().reshape(-1, channels).T
        state = {column: {"first": None, "queue": deque(maxlen=QUEUE), "mean": None} for column in columns}
        j_sum = torch.zeros(len(objects), len(columns), dtype=torch.float64, device=device)
        f_sum = torch.zeros_like(j_sum)
        ids = torch.tensor(objects, device=device)
        scored = 0
        for t, path in enumerate(paths):
            frame = to_frames(np.asarray(Image.open(path).convert("RGB"))[None], device)
            tokens = feats(fit_frames(frame, feats, rows, cols))
            masks = []
            for column in columns:
                name, variant = column
                s = state[column]
                flat = tokens[name][0].reshape(rows * cols, -1)
                if variant == "centered":
                    if t == 0:
                        s["mean"] = flat.mean(0, keepdim=True)
                    flat = flat - s["mean"]
                unit = F.normalize(flat, dim=-1)
                if t == 0:
                    s["first"] = unit
                    continue
                sources = torch.stack([s["first"]] + [q[0] for q in s["queue"]])
                labels = torch.stack([first_labels] + [q[1] for q in s["queue"]])
                guess = propagate(unit, sources, labels, near)
                s["queue"].append((unit, guess))
                masks.append(to_mask(guess, rows, cols, height, width))
            if t == 0:
                continue
            if keep is not None:  # for `check`: the masks of the last column, as the official code reads them
                folder = keep / video
                folder.mkdir(parents=True, exist_ok=True)
                Image.fromarray(masks[-1].cpu().numpy().astype(np.uint8)).save(folder / f"{path.stem}.png")
            if t == len(paths) - 1:
                continue  # the official evaluation leaves out the first and the last frame
            truth = torch.from_numpy(read_annotation(DAVIS / "Annotations" / "480p" / video / f"{path.stem}.png").astype(np.int64)).to(device)
            truth_masks = (truth[None] == ids[:, None, None]).repeat(len(masks), 1, 1)  # (columns * O, H, W)
            guess_masks = (torch.stack(masks)[:, None] == ids[None, :, None, None]).flatten(0, 1)
            j_sum += region_similarity(guess_masks, truth_masks).reshape(len(masks), -1).T
            f_sum += boundary_accuracy(guess_masks, truth_masks).reshape(len(masks), -1).T
            scored += 1
        j_rows.append((j_sum / max(scored, 1)).cpu().numpy())
        f_rows.append((f_sum / max(scored, 1)).cpu().numpy())
        video_of += [number] * len(objects)
        object_of += objects
        clock.tick(number + 1, len(videos), every=120)

    j, f = np.concatenate(j_rows), np.concatenate(f_rows)  # (objects, columns)
    video_of = np.array(video_of)
    per_video = lambda values: np.stack([values[video_of == v].sum(0) for v in range(len(videos))])  # noqa: E731
    count = np.array([(video_of == v).sum() for v in range(len(videos))], dtype=np.float64)
    arrays, metrics, scores = {"objects": count, "object_j": j, "object_f": f, "object_video": video_of}, {}, {}
    for v, variant in enumerate(DAVIS_VARIANTS):
        part = slice(v * len(names), (v + 1) * len(names))
        suffix = "" if variant == "raw" else "_centered"
        for label, values in (("jf", (j + f) / 2), ("j", j), ("f", f)):
            arrays[f"{label}{suffix}"] = per_video(values[:, part])
            metrics[f"{label}{suffix}"] = {"kind": "ratio", "higher_is_better": True, "num": f"{label}{suffix}",
                                           "den": "objects", "units": "videos"}
            scores[f"{label}{suffix}"] = by_depth(names, 100 * values[:, part].mean(0))
    result = {
        "test": test, **feats.meta(), "columns": names,
        "protocol": {
            "data": "DAVIS 2017 val, 480p, semi-supervised" + (", every second sequence" if subset else ""),
            "grid": [ROWS, COLS], "videos": len(videos), "objects": int(len(j)),
            "topk": TOPK, "queue": QUEUE, "neighborhood": NEIGHBORHOOD, "temperature": TEMPERATURE, "boundary_tolerance": BOUND,
            "scores": "percent in `scores`; fractions per video in the arrays",
        },
        "metrics": metrics, "primary": "jf", "scores": scores, "units": {"videos": videos}, "seconds": clock.seconds,
    }
    write(root, key, test, result, arrays, force)
    print(f"[{key}] {test}: J&F " + ", ".join(f"{n} {v:.1f}" for n, v in scores["jf"].items())
          + f" ({clock.seconds / 60:.1f} min)", flush=True)


# --------------------------------------------------------------------------
# TAP-Vid DAVIS


class _ArraysOnly(pickle.Unpickler):
    """Reads a pickle of dicts, lists, strings and numpy arrays, and refuses everything else."""

    ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"), ("numpy", "dtype"),
        ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
    }

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refused {module}.{name}")
        return super().find_class(module, name)


def prepare() -> None:
    """tapvid_davis.pkl -> prepared/<video>.npz (points, occluded) and <video>.frames.npy (uint8 frames)."""
    import zipfile

    if (TAP_READY / "videos.txt").exists():
        print(f"{TAP_READY} exists")
        return
    TAP_READY.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(TAPVID / "tapvid_davis.zip") as archive:
        member = next(n for n in archive.namelist() if n.endswith(".pkl"))
        with archive.open(member) as handle:
            data = _ArraysOnly(handle).load()
    names = sorted(data)
    for name in names:
        entry = data[name]
        video = np.asarray(entry["video"])
        if video.dtype != np.uint8 or video.ndim != 4:
            raise RuntimeError(f"{name}: unexpected video array {video.dtype} {video.shape}")
        np.save(TAP_READY / f"{name}.frames.npy", video)
        np.savez(TAP_READY / f"{name}.npz", points=np.asarray(entry["points"], dtype=np.float32),
                 occluded=np.asarray(entry["occluded"], dtype=bool))
        print(f"{name}: frames {video.shape}, tracks {entry['points'].shape[0]}", flush=True)
    (TAP_READY / "videos.txt").write_text("\n".join(names) + "\n")


def soft_argmax(similarity: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """(N, rows*cols) -> (N, 2) positions (x, y) in [0, 1]."""
    best = similarity.argmax(1)
    by, bx = best // cols, best % cols
    ys, xs = torch.meshgrid(torch.arange(rows, device=similarity.device), torch.arange(cols, device=similarity.device), indexing="ij")
    ys, xs = ys.flatten()[None], xs.flatten()[None]
    window = ((ys - by[:, None]).abs() <= TAP_RADIUS) & ((xs - bx[:, None]).abs() <= TAP_RADIUS)
    weights = torch.softmax((similarity / TAP_TEMPERATURE).masked_fill(~window, float("-inf")), dim=1)
    x = (weights * (xs + 0.5) / cols).sum(1)
    y = (weights * (ys + 0.5) / rows).sum(1)
    return torch.stack([x, y], dim=1)


def run_tapvid(key: str, feats: Feats, root: Path, force: bool, limit: int | None) -> None:
    test = "video_tapvid"
    if done(root, key, test) and not force:
        print(f"[{key}] {test}: done already")
        return
    if not (TAP_READY / "videos.txt").exists():
        raise MissingData("run `python -m llmenc.abilities.video prepare` first")
    device = feats.device
    clock = Clock(f"{key} {test}")
    names = feats.names
    columns = [(name, variant) for variant in VARIANTS for name in names]
    videos = (TAP_READY / "videos.txt").read_text().split()[:limit]
    thresholds = torch.tensor(TAP_THRESHOLDS, device=device, dtype=torch.float32)
    within = np.zeros((len(videos), len(columns) + 1, len(TAP_THRESHOLDS)))  # the last column is the static baseline
    for number, video in enumerate(videos):
        frames = np.load(TAP_READY / f"{video}.frames.npy", mmap_mode="r")
        rows, cols = grid_of(*frames.shape[1:3])
        stored = np.load(TAP_READY / f"{video}.npz")
        points = torch.from_numpy(stored["points"]).to(device)  # (N, T, 2) x, y in [0, 1]
        occluded = torch.from_numpy(stored["occluded"]).to(device)  # (N, T)
        if limit:
            frames, points, occluded = frames[:8], points[:, :8], occluded[:, :8]
        visible = ~occluded
        seen = visible.any(1)
        points, visible = points[seen], visible[seen]
        query_frame = visible.float().argmax(1)  # the first visible frame of each track
        query_point = points[torch.arange(len(points), device=device), query_frame]  # (N, 2)

        def encode(t: int) -> dict[str, torch.Tensor]:
            return feats(fit_frames(to_frames(np.asarray(frames[t])[None], device), feats, rows, cols))

        # pass 1: the feature at every query point, read from its query frame
        queries = {column: None for column in columns}
        means = {}
        first = encode(0)
        for name in names:
            means[name] = first[name][0].reshape(rows * cols, -1).mean(0)
        for t in [int(v) for v in query_frame.unique()]:
            tokens = first if t == 0 else encode(t)
            rows_here = (query_frame == t).nonzero()[:, 0]
            where = (query_point[rows_here] * 2 - 1)[None, None]  # (1, 1, n, 2) for grid_sample
            for name, variant in columns:
                grid = tokens[name]
                if variant == "centered":
                    grid = grid - means[name]
                sampled = F.grid_sample(grid.permute(0, 3, 1, 2), where, mode="bilinear", align_corners=False)[0, :, 0].T
                if queries[(name, variant)] is None:
                    queries[(name, variant)] = torch.zeros(len(points), sampled.shape[1], device=device)
                queries[(name, variant)][rows_here] = F.normalize(sampled, dim=-1)
        # pass 2: every frame against the queries
        hits = torch.zeros(len(columns) + 1, len(TAP_THRESHOLDS), dtype=torch.float64, device=device)
        total = 0.0
        for t in range(1, len(frames), TAP_STRIDE):
            scored = visible[:, t] & (query_frame < t)  # visible points of tracks queried earlier
            if not scored.any():
                continue
            tokens = encode(t)
            truth = points[:, t] * TAP_SIDE
            total += float(scored.sum())

            def count(guess: torch.Tensor) -> torch.Tensor:
                distance = (guess * TAP_SIDE - truth).norm(dim=1)
                return ((distance[:, None] < thresholds) & scored[:, None]).sum(0).double()

            for index, (name, variant) in enumerate(columns):
                flat = tokens[name][0].reshape(rows * cols, -1)
                if variant == "centered":
                    flat = flat - means[name]
                similarity = queries[(name, variant)] @ F.normalize(flat, dim=-1).T
                hits[index] += count(soft_argmax(similarity, rows, cols))
            hits[-1] += count(query_point)
        within[number] = (hits / max(total, 1.0)).cpu().numpy()
        clock.tick(number + 1, len(videos), every=120)

    ones = np.ones(len(videos))
    arrays, metrics, scores = {"ones": ones}, {}, {}
    for v, variant in enumerate(VARIANTS):
        part = list(range(v * len(names), (v + 1) * len(names))) + [len(columns)]
        suffix = "" if variant == "raw" else "_centered"
        shown = names + ["static"]
        arrays[f"tap{suffix}"] = within[:, part].mean(2)
        metrics[f"tap{suffix}"] = {"kind": "ratio", "higher_is_better": True, "num": f"tap{suffix}", "den": "ones", "units": "videos"}
        scores[f"tap{suffix}"] = by_depth(shown, 100 * within[:, part].mean(2).mean(0))
        for index, threshold in enumerate(TAP_THRESHOLDS):
            arrays[f"tap{suffix}_{threshold}px"] = within[:, part, index]
            scores[f"tap{suffix}_{threshold}px"] = by_depth(shown, 100 * within[:, part, index].mean(0))
    result = {
        "test": test, **feats.meta(), "columns": names + ["static"],
        "protocol": {
            "data": "TAP-Vid DAVIS, query at the first visible frame", "grid": [ROWS, COLS], "videos": len(videos),
            "thresholds_px_at_256": TAP_THRESHOLDS, "soft_argmax_radius": TAP_RADIUS, "soft_argmax_temperature": TAP_TEMPERATURE,
            "frame_stride": TAP_STRIDE,
            "scores": "percent in `scores`; fractions per video in the arrays",
        },
        "metrics": metrics, "primary": "tap", "scores": scores, "units": {"videos": videos}, "seconds": clock.seconds,
    }
    write(root, key, test, result, arrays, force)
    print(f"[{key}] {test}: within 1-16 px " + ", ".join(f"{n} {v:.1f}" for n, v in scores["tap"].items())
          + f" ({clock.seconds / 60:.1f} min)", flush=True)


def run(key: str, feats: Feats | None = None, force: bool = False, limit: int | None = None, device: str = "cuda",
        parts=("davis", "tapvid"), subset: bool = False) -> None:
    root = ABILITIES / "_smoke" if limit else ABILITIES
    wanted = [p for p in parts if force or not done(root, key, f"video_{p}")]
    if not wanted:
        print(f"[{key}] video: done already")
        return
    feats = feats or Feats(key, device)
    if "davis" in wanted:
        run_davis(key, feats, root, force, limit, subset=subset)
    if "tapvid" in wanted:  # raises MissingData while the TAP-Vid arrays are not prepared; the DAVIS part is written by then
        run_tapvid(key, feats, root, force, limit)


def check(sequences: list[str]) -> None:
    """J and F of this file against the official DAVIS code, on masks written by `run_davis(..., keep=...)`.

    The official package (github.com/davisvideochallenge/davis2017-evaluation) must be importable
    (clone it and add its folder to PYTHONPATH).
    """
    from davis2017.metrics import db_eval_boundary, db_eval_iou

    folder = DATA / "davis_check"
    worst = 0.0
    for video in sequences or sorted(p.name for p in folder.iterdir() if p.is_dir()):
        first = read_annotation(DAVIS / "Annotations" / "480p" / video / "00000.png")
        objects = [int(i) for i in np.unique(first) if i > 0]
        stems = sorted(p.stem for p in (folder / video).glob("*.png"))[:-1]
        mine, theirs = [], []
        for stem in stems:
            guess = np.asarray(Image.open(folder / video / f"{stem}.png"))
            truth = read_annotation(DAVIS / "Annotations" / "480p" / video / f"{stem}.png")
            g = torch.from_numpy(np.stack([guess == o for o in objects]))
            t = torch.from_numpy(np.stack([truth == o for o in objects]))
            mine.append(torch.stack([region_similarity(g, t), boundary_accuracy(g, t)]).numpy())
            theirs.append(np.array([[db_eval_iou(truth == o, guess == o) for o in objects],
                                    [db_eval_boundary(truth == o, guess == o) for o in objects]]))
        mine, theirs = np.mean(mine, 0), np.mean(theirs, 0)
        worst = max(worst, float(np.abs(mine - theirs).max()))
        print(f"{video}: J mine {mine[0].round(4).tolist()} official {theirs[0].round(4).tolist()} | "
              f"F mine {mine[1].round(4).tolist()} official {theirs[1].round(4).tolist()}")
    print(f"largest difference {worst:.2e}")


def main() -> None:
    import sys

    if sys.argv[1:2] == ["prepare"]:
        prepare()
        return
    if sys.argv[1:2] == ["check"]:
        check(sys.argv[2:])
        return
    parser = cli(__doc__)
    parser.add_argument("--part", nargs="+", default=["davis", "tapvid"], choices=["davis", "tapvid"])
    parser.add_argument("--keep-masks", action="store_true", help="store the output masks of the last depth for `check`")
    parser.add_argument("--subset", action="store_true", help="DAVIS: every second sequence (15), for the encoders with the short set of tests")
    args = parser.parse_args()
    if args.keep_masks:
        feats = Feats(args.model, args.device)
        run_davis(args.model, feats, ABILITIES / "_smoke", True, args.limit, keep=DATA / "davis_check")
        return
    run(args.model, force=args.force, limit=args.limit, device=args.device, parts=args.part, subset=args.subset)


if __name__ == "__main__":
    main()
