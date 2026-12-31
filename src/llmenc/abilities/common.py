"""Shared pieces of the visual-ability tests (the modules of llmenc.abilities).

The tests read frozen patch tokens of an encoder at a few depths and never
train the encoder. This module holds what they share:

    Feats      one encoder of ``vfm.layers.tap`` tapped at the depths below, or the
               untrained baseline (key ``untrained``): SigLIP 2 So400m/16-512's
               architecture with freshly initialized weights (seed 0)
    Normal     ridge regression from accumulated normal equations (X'X, X'Y),
               one accumulator per depth, so no token bank is written
    write      result files that are never overwritten unless asked

Depths. Every test reads five depths of an encoder, named

    q1 q2 q3 q4   the raw residual stream after the blocks at 25%, 50%, 75% and
                  100% of the depth (``llmenc.decoders.pmt.tap_indices``: 27 blocks -> 7, 14, 20, 27)
    best          the block with the best linear semantic probe on ADE20K
                  (``probes/results/<key>.json``), if it is not one of the four
    out           the encoder's output: the last block after the final norm

When ``best`` is one of the four blocks, or the encoder has no final norm, the
name is an alias (``aliases`` in every result file) and nothing is computed twice.

Inputs. An image is resized (antialiased bicubic, as everywhere in this study)
to a grid of 32 tokens on its shorter side: 512 pixels for 16-pixel patches, 448
for 14, 640 for 20. Each encoder runs in its registered dtype (float16 autocast
unless the registry says ``amp=False``).

Result files. ``abilities/<key>/<test>.json`` holds the protocol constants, the
scores per depth and the list of units (images, videos, categories);
``<test>.npz`` beside it holds the per-unit numbers that ``llmenc.abilities.table``
resamples for its intervals. Three kinds of metric cover every test:

    ratio   value = sum(num) / sum(den) over units          arrays <name>.num, <name>.den  (units, depths)
    miou    value = mean over classes of tp / (pred + gt - tp), sums over units
                                                             arrays <name>.tp, .pred, .gt   (units, depths, classes)
    median  value = median from per-unit histograms          array  <name>.hist             (units, depths, bins)
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from vfm import encoders
from vfm.layers import tap as layers
from vfm.common import LAB, PROBES
from vfm.features.extract import resize
from llmenc.decoders.pmt import tap_indices

ABILITIES = LAB / "abilities"
ANOMALY = LAB / "anomaly"
DATA = ABILITIES / "data"  # targets and samples prepared once, the same for every encoder
GRID = 32  # tokens on the shorter side
UNTRAINED = "untrained"
UNTRAINED_BASE = "siglip2-512"
SEED = 0
RIDGES = (1e-3, 1e-2, 1e-1, 1.0, 10.0)  # as vfm.probes.fit: relative to unit variance per channel
HELD = 0.2  # the last fifth of the training images chooses the penalty


class MissingData(RuntimeError):
    """A prepared file or a dataset is not there yet. llmenc.abilities.run reports it and goes on with the other tests."""


# --------------------------------------------------------------------------
# Depths


def best_block(key: str) -> int | None:
    """Zero-based index of the block with the best ADE20K semantic probe, or None without a result."""
    path = PROBES / "results" / f"{key}.json"
    if not path.exists():
        return None
    miou = json.loads(path.read_text()).get("miou")
    return int(np.argmax(miou)) if miou else None


def depth_plan(key: str, depth: int, has_norm: bool) -> tuple[dict[str, int], dict[str, str], list[dict]]:
    """(computed name -> block index or -1 for the output, alias -> computed name, description)."""
    quarters = tap_indices(depth)
    computed = {f"q{i + 1}": block for i, block in enumerate(quarters)}
    aliases: dict[str, str] = {}
    best = best_block(key)
    if best is not None:
        if best in quarters:
            aliases["best"] = f"q{quarters.index(best) + 1}"
        else:
            computed["best"] = best
    if has_norm:
        computed["out"] = -1
    else:
        aliases["out"] = "q4"
    described = [{"name": name, "block": block + 1 if block >= 0 else None} for name, block in computed.items()]
    return computed, aliases, described


# --------------------------------------------------------------------------
# The frozen encoder


def _reinitialize(model: torch.nn.Module, seed: int = SEED) -> None:
    """Replace every weight by a fresh initialization of the same architecture."""
    torch.manual_seed(seed)
    fresh = type(model)(model.config)
    model.load_state_dict({k: v.to(next(model.parameters()).dtype) for k, v in fresh.state_dict().items()}, strict=True)
    untouched, total = encoders.untrained_norms(model)
    if not total or untouched != total:
        raise RuntimeError("the untrained baseline has trained normalization layers")


class Feats:
    """Patch tokens of a frozen encoder at the depths of ``depth_plan``.

        feats = Feats("qwen3vl-8b")
        tokens = feats(frames)            # {"q1": (B, H, W, C), ..., "out": ...} float32, on the device
        feats.tap(range(feats.depth))     # read other blocks; then feats.blocks(frames) -> list, output

    ``frames``: (B, 3, H, W) in [0, 1], already at the encoder's input size (``feats.size``).
    """

    def __init__(self, key: str, device: str = "cuda"):
        base = UNTRAINED_BASE if key == UNTRAINED else key
        tapped = layers.load(base, device)
        if key == UNTRAINED:
            _reinitialize(tapped.model)
        else:
            untouched, total = encoders.untrained_norms(tapped.model)
            if total and untouched == total:
                raise RuntimeError(f"{key}: every normalization layer is at its initial value: random weights")
        tapped.model.eval()
        for p in tapped.model.parameters():
            p.requires_grad_(False)
        self.key, self.device, self.tapped = key, device, tapped
        self.encoder, self.patch, self.depth, self.params = tapped.encoder, tapped.encoder.patch, tapped.depth, tapped.params
        self.amp = bool(tapped.encoder.amp) and device.startswith("cuda")
        self._stack = layers._blocks(tapped.model, layers._SPEC[base][0])
        for block in self._stack:
            block._forward_hooks.clear()  # layers.load keeps every block; the tests keep a few
        self._handles: list = []
        self._outputs: dict[int, torch.Tensor] = {}
        self.plan, self.aliases, self.described = depth_plan(key, self.depth, tapped.norm_name is not None)
        self.names = list(self.plan)
        self.tap(sorted({b for b in self.plan.values() if b >= 0}))

    # which blocks are kept during a forward pass
    def tap(self, indices) -> None:
        for handle in self._handles:
            handle.remove()
        self.indices = list(indices)
        self._handles = [self._stack[i].register_forward_hook(self._hook(i)) for i in self.indices]

    def _hook(self, index: int):
        def hook(module, args, output):
            self._outputs[index] = output[0] if isinstance(output, (tuple, list)) else output

        return hook

    def size(self, rows: int = GRID, cols: int = GRID) -> tuple[int, int]:
        """Input height and width in pixels for a grid of rows x cols tokens."""
        return rows * self.patch, cols * self.patch

    def batch(self, tokens: int = GRID * GRID, every_block: bool = False) -> int:
        """A batch size that fits a GPU with 8 GB beside the weights."""
        base = 8 if self.amp else 4
        if self.params > 600:
            base = 2
        if self.params > 1000:
            base = 1
        if every_block:
            base = max(1, base // 2)
        return max(1, int(base * (GRID * GRID) / tokens))

    @torch.inference_mode()
    def blocks(self, frames: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """The tapped blocks as (B, H, W, C) float32 grids, in the order of ``self.indices``, and the output."""
        self._outputs.clear()
        rows, cols = frames.shape[-2] // self.patch, frames.shape[-1] // self.patch
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            final = self.tapped._run(frames).float()
        grids = [self.tapped._grid(self._outputs[i], i, rows, cols).float() for i in self.indices]
        self._outputs.clear()
        return grids, final

    def __call__(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        grids, final = self.blocks(frames)
        by_block = dict(zip(self.indices, grids))
        return {name: final if block < 0 else by_block[block] for name, block in self.plan.items()}

    def meta(self) -> dict:
        """What every result file records about the encoder."""
        return {
            "key": self.key, "encoder": self.encoder.name if self.key != UNTRAINED else
            f"untrained: the architecture of {self.encoder.name}, freshly initialized (seed {SEED})",
            "source": self.encoder.source if self.key != UNTRAINED else "none",
            "patch": self.patch, "blocks": self.depth, "params_m": round(self.params, 1),
            "dtype": "float16 autocast" if self.encoder.amp else "float32",
            "depths": self.described, "aliases": self.aliases,
            # None: no probes/results/<key>.json when this ran, so the "best" depth is absent from this file
            "best_semantic_block": None if best_block(self.key) is None else best_block(self.key) + 1,
        }


def to_frames(images: np.ndarray, device: str) -> torch.Tensor:
    """uint8 (B, H, W, 3) -> float (B, 3, H, W) in [0, 1] on the device."""
    batch = torch.from_numpy(np.ascontiguousarray(images)).to(device)
    return batch.permute(0, 3, 1, 2).float() / 255.0


def fit_frames(frames: torch.Tensor, feats: Feats, rows: int = GRID, cols: int = GRID) -> torch.Tensor:
    """Resize to the encoder's input for a rows x cols token grid."""
    height, width = feats.size(rows, cols)
    return resize(frames, height, width)


def even(value: float) -> int:
    """The nearest even whole number (MiMo and Qwen order their tokens in 2x2 blocks)."""
    return max(2, 2 * int(round(value / 2)))


# --------------------------------------------------------------------------
# Ridge regression from accumulated normal equations


class Normal:
    """Sums a ridge fit with an intercept needs, for one depth, on the device.

    Features are first mapped by a fixed affine map taken from the first batch
    (``x -> (x - m0) / s0`` per channel), so that the products stay within what
    float32 holds even where a residual stream has values in the thousands.
    Targets are shifted by their first-batch mean and divided by one common
    scale for the same reason; the solution is returned in the targets' own units.
    Products of one batch are computed in float32 and summed in float64, as in
    vfm.probes.fit. Two sets of sums are kept: the images that fit and the held-out
    images that choose the penalty. The held-out squared error of any solution
    is computed from the sums themselves, so the tokens are seen once.

    The fit standardizes each channel with the statistics of the training
    tokens (computed from the sums), so a penalty means what it means in
    vfm.probes.fit.
    """

    def __init__(self, targets: int, device: str):
        self.targets, self.device = targets, device
        self.m0 = self.s0 = self.y0 = self.ys = None
        self.sums = None

    def _start(self, x: torch.Tensor, y: torch.Tensor) -> None:
        self.m0 = x.mean(0)
        spread = x.std(0) if len(x) > 1 else torch.ones_like(self.m0)
        self.s0 = spread.clamp_min(1e-6 * float(spread.mean()) + 1e-12)
        # targets: one shift per column and one common scale, so that sums of squares stay small
        self.y0 = y.mean(0)
        self.ys = (y - self.y0).pow(2).mean().sqrt().clamp_min(1e-6)
        width = x.shape[1]
        zeros = lambda *shape: torch.zeros(*shape, dtype=torch.float64, device=self.device)  # noqa: E731
        self.sums = [
            {"n": 0, "zz": zeros(width, width), "zy": zeros(width, self.targets), "z": zeros(width),
             "y": zeros(self.targets), "yy": zeros(self.targets)}
            for _ in range(2)
        ]

    def add(self, x: torch.Tensor, y: torch.Tensor, held: bool) -> None:
        """x (n, C) float32 tokens, y (n, T) float32 targets."""
        if len(x) == 0:
            return
        x, y = x.float(), y.float()
        if self.m0 is None:
            self._start(x, y)
        z = (x - self.m0) / self.s0
        y = (y - self.y0) / self.ys
        s = self.sums[int(held)]
        s["n"] += len(z)
        s["zz"] += (z.T @ z).double()
        s["zy"] += (z.T @ y).double()
        s["z"] += z.sum(0).double()
        s["y"] += y.double().sum(0)
        s["yy"] += y.double().pow(2).sum(0)

    @staticmethod
    def _solve(s: dict, ridges) -> list[tuple[torch.Tensor, torch.Tensor]]:
        n = s["n"]
        z_mean, y_mean = s["z"] / n, s["y"] / n
        covariance = s["zz"] / n - torch.outer(z_mean, z_mean)
        cross = s["zy"] / n - torch.outer(z_mean, y_mean)
        std = covariance.diagonal().clamp_min(0).sqrt()
        std = std.clamp_min(1e-6 * float(std.mean()) + 1e-12)
        correlation = covariance / torch.outer(std, std)
        values, vectors = torch.linalg.eigh(correlation)
        values = values.clamp_min(0)
        rotated = vectors.T @ (cross / std.unsqueeze(1))
        out = []
        for ridge in ridges:
            weights = (vectors @ (rotated / (values + ridge).unsqueeze(1))) / std.unsqueeze(1)
            out.append((weights, y_mean - z_mean @ weights))
        return out

    @staticmethod
    def _sse(s: dict, weights: torch.Tensor, intercept: torch.Tensor) -> float:
        """Sum of squared errors of (weights, intercept) on the rows behind the sums `s`."""
        total = s["yy"].sum() - 2 * (weights * s["zy"]).sum() - 2 * (intercept * s["y"]).sum()
        total = total + (weights * (s["zz"] @ weights)).sum() + 2 * ((s["z"] @ weights) * intercept).sum()
        total = total + s["n"] * intercept.pow(2).sum()
        return float(total)

    def fit(self) -> dict:
        """Choose the penalty on the held-out sums, then fit on all. Sets ``self.weights`` and ``self.intercept``."""
        fit, held = self.sums
        if held["n"] == 0:
            raise RuntimeError("no held-out rows")
        errors = [self._sse(held, w, b) / held["n"] for w, b in self._solve(fit, RIDGES)]
        choice = int(np.argmin(errors))
        both = {name: fit[name] + held[name] for name in fit}
        weights, intercept = self._solve(both, [RIDGES[choice]])[0]
        # back to the units of the targets
        self.weights, self.intercept = (weights * self.ys).float(), (intercept * self.ys + self.y0).float()
        return {"ridge": RIDGES[choice], "held_mse": errors[choice] * float(self.ys) ** 2, "train_rows": both["n"]}

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return ((x.float() - self.m0) / self.s0) @ self.weights + self.intercept


def held_start(count: int) -> int:
    """Index of the first held-out training image: the last fifth, in file order."""
    return int(count * (1 - HELD))


# --------------------------------------------------------------------------
# Result files


def result_paths(root: Path, key: str, test: str) -> tuple[Path, Path]:
    folder = root / key
    return folder / f"{test}.json", folder / f"{test}.npz"


def done(root: Path, key: str, test: str) -> bool:
    return result_paths(root, key, test)[0].exists()


def write(root: Path, key: str, test: str, result: dict, arrays: dict[str, np.ndarray], force: bool = False) -> Path:
    """Write <test>.npz and then <test>.json, each through a temporary file. An existing result stays unless `force`."""
    json_path, npz_path = result_paths(root, key, test)
    if json_path.exists() and not force:
        raise FileExistsError(f"{json_path} exists; pass --force to replace it")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = npz_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, npz_path)
    tmp = json_path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(result, indent=1) + "\n")
    os.replace(tmp, json_path)
    return json_path


def rounded(value, digits: int = 5):
    if isinstance(value, dict):
        return {k: rounded(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rounded(v, digits) for v in value]
    if isinstance(value, (float, np.floating)):
        return round(float(value), digits)
    return value


class Clock:
    """Seconds since the start, and a line of progress now and then."""

    def __init__(self, label: str):
        self.label, self.start, self.last = label, time.time(), time.time()

    def tick(self, done_count: int, total: int, every: float = 60.0) -> None:
        now = time.time()
        if now - self.last >= every or done_count == total:
            self.last = now
            print(f"[{self.label}] {done_count}/{total} ({(now - self.start) / 60:.1f} min)", flush=True)

    @property
    def seconds(self) -> float:
        return round(time.time() - self.start, 1)


def ratio_value(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """sum(num) / sum(den) over the first axis."""
    den = np.broadcast_to(den, num.shape) if den.ndim == num.ndim else np.broadcast_to(den[:, None], num.shape)
    return num.sum(0) / np.maximum(den.sum(0), 1e-12)


def by_depth(names: list[str], values) -> dict[str, float]:
    return {name: round(float(v), 5) for name, v in zip(names, values)}


def cli(description: str):
    """The argument parser every test shares: KEY [--force] [--limit N] [--device cpu]."""
    import argparse

    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help=f"a key of vfm.layers.tap, or '{UNTRAINED}'")
    parser.add_argument("--force", action="store_true", help="replace an existing result")
    parser.add_argument("--limit", type=int, default=None, help="use only the first N units (a smoke test; writes to abilities/_smoke)")
    parser.add_argument("--device", default="cuda")
    return parser
