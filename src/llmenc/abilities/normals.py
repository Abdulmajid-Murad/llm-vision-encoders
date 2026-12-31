"""Surface normals: a linear readout of the unit normal of each token on NYU Depth v2.

    python -m llmenc.abilities.normals prepare        # once, on the CPU: normals from the depth maps (about 3 minutes)
    python -m llmenc.abilities.normals MODEL [--force] [--limit N] [--device cpu]

Data. The 1,449 labeled frames of NYU Depth v2 with the usual split (795 train,
654 test), as prepared by vfm.probes.data (``probes/nyu/images.npy``). The frames
are resized from 640x480 to a grid of 42x32 tokens (672x512 pixels for 16-pixel
patches; 1.6% narrower than the frame's aspect ratio, because the grid must be even).

Ground truth. The dataset has no normals, so they are computed from its depth
maps. A plane seen by a pinhole camera has an inverse depth that is linear in
the pixel coordinates, and the Kinect's noise is uniform in inverse depth, so
for every pixel a plane ``1/Z = a du + b dv + c`` is fitted by least squares to
the measured pixels (raw depth > 0) of a square window around it. The window has
a radius of 4 pixels where the depth is under 1.5 m, 7 up to 3.5 m and 11 beyond,
which keeps the angular noise of the fit near 3 degrees at every range. The
normal is ``K' (a, b, c)`` with the standard intrinsics of the RGB camera
(fx 518.86, fy 519.47, cx 325.58, cy 253.74), turned toward the camera. A pixel
is invalid if its raw depth is missing, if fewer than half of its window is
measured, or if the fit leaves an RMS residual above 0.006 1/m (a depth edge
inside the window). The camera frame is x right, y down, z forward.

Targets. The normal of a token is the mean normal of the valid pixels of its
cell, rescaled to unit length. A token is used if at least half of its pixels
are valid and the mean has a length of at least 0.85 before rescaling (the cell
lies on one surface).

Readout. Ridge regression from the token to the three components of its
normal, fitted from accumulated normal equations on all valid tokens of the 795
training frames; the penalty is chosen on the last fifth of them (common.Normal).
The prediction is rescaled to unit length.

Scores, on the valid tokens of the 654 test frames: mean and median angular
error in degrees, and the share of tokens within 11.25, 22.5 and 30 degrees.
The published numbers for this dataset are per pixel against other normals, so
they are not comparable. Baseline without a network: one constant normal, the
mean normal of the training tokens (``constant`` in the result).

Units for resampling: test frames (error sums, counts and a histogram of the
errors in half-degree bins per frame).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from llmenc.abilities.common import (
    MissingData, ABILITIES, DATA, GRID, Clock, Feats, Normal, by_depth, cli, done, even, fit_frames, held_start, rounded, to_frames, write,
)
from vfm.common import DATASETS, PROBES

TEST = "normals"
ROWS, COLS = GRID, even(GRID * 640 / 480)  # 32 x 42
FX, FY, CX, CY = 518.8579011745019, 519.4696111212749, 325.5824494111903, 253.7361663340047
RADII = ((0.0, 4), (1.5, 7), (3.5, 11))  # (from this depth in meters, window radius in pixels)
MAX_RESIDUAL = 0.006  # 1/m
MIN_VALID = 0.5
MIN_LENGTH = 0.85
BINS = 360  # half-degree bins
THRESHOLDS = (11.25, 22.5, 30.0)
TARGETS = DATA / "nyu_normals.npz"


def _box(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Sum over a (2r+1)^2 window, zero outside the frame. x: (N, 1, H, W)."""
    size = 2 * radius + 1
    return F.avg_pool2d(x, size, stride=1, padding=radius, count_include_pad=True) * (size * size)


def normals_from_depth(depth: torch.Tensor, raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """depth, raw: (N, H, W) meters -> unit normals (N, 3, H, W) toward the camera, valid (N, H, W)."""
    n, height, width = depth.shape
    depth, raw = depth.double(), raw.double()
    measured = (raw > 0).double()[:, None]
    q = (1.0 / depth.clamp_min(1e-3))[:, None] * measured
    v, u = torch.meshgrid(torch.arange(height, dtype=torch.float64), torch.arange(width, dtype=torch.float64), indexing="ij")
    u, v = u[None, None].to(depth.device), v[None, None].to(depth.device)
    normal = torch.zeros(n, 3, height, width, dtype=torch.float64, device=depth.device)
    valid = torch.zeros(n, height, width, dtype=torch.bool, device=depth.device)
    for index, (start, radius) in enumerate(RADII):
        stop = RADII[index + 1][0] if index + 1 < len(RADII) else float("inf")
        # Sums over the window of the measured pixels, in coordinates relative to the window's center.
        s1 = _box(measured, radius)
        su, sv = _box(measured * u, radius) - u * s1, _box(measured * v, radius) - v * s1
        suu = _box(measured * u * u, radius) - 2 * u * _box(measured * u, radius) + u * u * s1
        svv = _box(measured * v * v, radius) - 2 * v * _box(measured * v, radius) + v * v * s1
        suv = (_box(measured * u * v, radius) - u * _box(measured * v, radius) - v * _box(measured * u, radius) + u * v * s1)
        sq = _box(q, radius)
        squ, sqv = _box(q * u, radius) - u * sq, _box(q * v, radius) - v * sq
        sqq = _box(q * q, radius)
        # Normal equations of q = a du + b dv + c, solved in closed form (3x3, symmetric).
        gram = torch.stack([suu, suv, su, suv, svv, sv, su, sv, s1], dim=-1).reshape(n, height, width, 3, 3)
        gram = gram + 1e-9 * torch.eye(3, dtype=torch.float64, device=depth.device)
        rhs = torch.stack([squ, sqv, sq], dim=-1).reshape(n, height, width, 3, 1)
        solution = torch.linalg.solve(gram, rhs)[..., 0]  # (n, H, W, 3): a, b, c at the window's center
        a, b, c = solution.unbind(-1)
        residual = (sqq[:, 0] - (solution * rhs[..., 0]).sum(-1)).clamp_min(0) / s1[:, 0].clamp_min(1)
        # K' (a, b, c0) with c0 the intercept at pixel (0, 0); the plane is n . P = 1, so n points away from the camera.
        nz = c + a * (CX - u[0, 0]) + b * (CY - v[0, 0])
        vector = -torch.stack([FX * a, FY * b, nz], dim=1)
        vector = vector / vector.norm(dim=1, keepdim=True).clamp_min(1e-12)
        window = (2 * radius + 1) ** 2
        fine = (measured[:, 0] > 0) & (s1[:, 0] >= MIN_VALID * window) & (residual.sqrt() <= MAX_RESIDUAL)
        here = (depth >= start) & (depth < stop)
        normal = torch.where(here[:, None], vector, normal)
        valid = torch.where(here, fine, valid)
    return normal.float(), valid


def prepare() -> None:
    """Token normals of all 1,449 frames on the 32x42 grid, written once to abilities/data/nyu_normals.npz."""
    import h5py

    DATA.mkdir(parents=True, exist_ok=True)
    if TARGETS.exists():
        print(f"{TARGETS} exists")
        return
    torch.set_num_threads(4)
    targets, usable, pixel_valid = [], [], []
    with h5py.File(DATASETS / "nyuv2" / "nyu_depth_v2_labeled.mat", "r") as handle:
        count = handle["depths"].shape[0]
        for start in range(0, count, 16):
            depth = torch.from_numpy(np.transpose(handle["depths"][start : start + 16], (0, 2, 1)).copy())
            raw = torch.from_numpy(np.transpose(handle["rawDepths"][start : start + 16], (0, 2, 1)).copy())
            normal, valid = normals_from_depth(depth, raw)
            weight = valid.float()[:, None]
            share = F.adaptive_avg_pool2d(weight, (ROWS, COLS))
            mean = F.adaptive_avg_pool2d(normal * weight, (ROWS, COLS)) / share.clamp_min(1e-6)
            length = mean.norm(dim=1, keepdim=True)
            targets.append((mean / length.clamp_min(1e-6)).permute(0, 2, 3, 1).numpy().astype(np.float32))
            usable.append(((share >= MIN_VALID) & (length >= MIN_LENGTH))[:, 0].numpy())
            pixel_valid.append(valid.float().mean((1, 2)).numpy())
            print(f"normals {start + len(depth)}/{count}", flush=True)
    targets, usable = np.concatenate(targets), np.concatenate(usable)
    np.savez_compressed(TARGETS, normal=targets, usable=usable)
    print(f"valid pixels {np.concatenate(pixel_valid).mean():.3f}, usable tokens {usable.mean():.3f}, "
          f"mean normal {targets[usable].mean(0).round(3).tolist()}")


def angles(guess: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Degrees between rows of two (n, 3) arrays; `truth` has unit length."""
    guess = guess / guess.norm(dim=1, keepdim=True).clamp_min(1e-12)
    return torch.rad2deg(torch.acos((guess * truth).sum(1).clamp(-1, 1)))


def _summaries(errors: torch.Tensor) -> tuple[float, list[float], np.ndarray]:
    """One frame at one depth: (sum of errors, counts within the thresholds, histogram)."""
    hist = torch.histc(errors, bins=BINS, min=0.0, max=180.0).cpu().numpy()
    return float(errors.sum()), [float((errors <= t).sum()) for t in THRESHOLDS], hist


def median_from_hist(hist: np.ndarray) -> float:
    """Median of the pooled histogram, interpolated inside its bin. hist: (..., BINS) summed over frames already."""
    total = hist.sum()
    cumulative = np.cumsum(hist)
    index = int(np.searchsorted(cumulative, total / 2))
    before = cumulative[index - 1] if index else 0.0
    return (index + (total / 2 - before) / max(hist[index], 1e-12)) * 180.0 / BINS


def run(key: str, feats: Feats | None = None, force: bool = False, limit: int | None = None, device: str = "cuda") -> None:
    root = ABILITIES / "_smoke" if limit else ABILITIES
    if done(root, key, TEST) and not force:
        print(f"[{key}] {TEST}: done already")
        return
    if not TARGETS.exists():
        raise MissingData("run `python -m llmenc.abilities.normals prepare` first")
    feats = feats or Feats(key, device)
    device = feats.device
    clock = Clock(f"{key} {TEST}")
    images = np.load(PROBES / "nyu" / "images.npy", mmap_mode="r")
    stored = np.load(TARGETS)
    normal, usable = stored["normal"], stored["usable"]
    train = np.load(PROBES / "nyu" / "train.index.npy")[:limit]
    test = np.load(PROBES / "nyu" / "test.index.npy")[:limit]
    names = feats.names
    batch = feats.batch(ROWS * COLS)

    def tokens_of(indices: np.ndarray):
        for at in range(0, len(indices), batch):
            chunk = indices[at : at + batch]
            frames = fit_frames(to_frames(images[chunk], device), feats, ROWS, COLS)
            mask = torch.from_numpy(usable[chunk]).to(device).reshape(len(chunk), -1)
            truth = torch.from_numpy(normal[chunk]).to(device).reshape(len(chunk), -1, 3)
            yield at, chunk, feats(frames), mask, truth

    fits = {name: Normal(3, device) for name in names}
    first_held = held_start(len(train))
    mean_normal = torch.zeros(3, dtype=torch.float64, device=device)
    for at, chunk, tokens, mask, truth in tokens_of(train):
        mean_normal += truth[mask].double().sum(0)
        for position in range(len(chunk)):  # an image is either fitted or held out
            keep = mask[position]
            for name in names:
                x = tokens[name][position].reshape(-1, tokens[name].shape[-1])[keep]
                fits[name].add(x, truth[position][keep], held=at + position >= first_held)
        clock.tick(at + len(chunk), len(train))
    chosen = {name: fits[name].fit() for name in names}
    constant = (mean_normal / mean_normal.norm()).float()

    columns = names + ["constant"]
    err_sum = np.zeros((len(test), len(columns)))
    within = np.zeros((len(test), len(columns), len(THRESHOLDS)))
    hist = np.zeros((len(test), len(columns), BINS), dtype=np.float32)
    count = np.zeros(len(test))
    for at, chunk, tokens, mask, truth in tokens_of(test):
        for position in range(len(chunk)):
            keep = mask[position]
            count[at + position] = int(keep.sum())
            if not keep.any():
                continue
            target = truth[position][keep]
            for column, name in enumerate(columns):
                if name == "constant":
                    guess = constant.expand(len(target), 3)
                else:
                    guess = fits[name].predict(tokens[name][position].reshape(-1, tokens[name].shape[-1])[keep])
                err_sum[at + position, column], within[at + position, column], hist[at + position, column] = _summaries(
                    angles(guess, target)
                )
        clock.tick(at + len(chunk), len(test))

    total = count.sum()
    scores = {
        "mean_deg": by_depth(columns, err_sum.sum(0) / total),
        "median_deg": by_depth(columns, [median_from_hist(hist[:, c].sum(0)) for c in range(len(columns))]),
    }
    for index, threshold in enumerate(THRESHOLDS):
        scores[f"within_{threshold:g}"] = by_depth(columns, within[:, :, index].sum(0) / total)
    result = {
        "test": TEST, **feats.meta(), "columns": columns,
        "protocol": {
            "data": "NYU Depth v2 labeled, 795 train / 654 test", "grid": [ROWS, COLS], "train_images": len(train),
            "test_images": len(test), "test_tokens": int(total), "window_radii": RADII, "max_residual": MAX_RESIDUAL,
            "min_valid": MIN_VALID, "min_length": MIN_LENGTH, "readout": "ridge to the unit normal, penalty on the last fifth",
        },
        "metrics": {
            "mean_deg": {"kind": "ratio", "higher_is_better": False, "num": "err_sum", "den": "count", "units": "frames"},
            "median_deg": {"kind": "median", "higher_is_better": False, "hist": "hist", "scale": 180.0 / BINS, "units": "frames"},
            **{f"within_{t:g}": {"kind": "ratio", "higher_is_better": True, "num": f"within_{t:g}", "den": "count", "units": "frames"}
               for t in THRESHOLDS},
        },
        "primary": "mean_deg",
        "scores": scores, "fit": rounded(chosen), "units": {"frames": [int(i) for i in test]}, "seconds": clock.seconds,
    }
    arrays = {"err_sum": err_sum, "count": count, "hist": hist}
    arrays.update({f"within_{t:g}": within[:, :, i] for i, t in enumerate(THRESHOLDS)})
    write(root, key, TEST, result, arrays, force)
    print(f"[{key}] {TEST}: mean error " + ", ".join(f"{n} {v:.2f}" for n, v in scores["mean_deg"].items())
          + f" ({clock.seconds / 60:.1f} min)", flush=True)


def main() -> None:
    import sys

    if sys.argv[1:2] == ["prepare"]:
        prepare()
        return
    args = cli(__doc__).parse_args()
    run(args.model, force=args.force, limit=args.limit, device=args.device)


if __name__ == "__main__":
    main()
