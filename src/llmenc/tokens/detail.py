"""Does a token describe its own patch, or the 2x2 block a patch merger reads?

    python -m llmenc.tokens.detail KEY [KEY ...] [--force]

Most language models do not read patch tokens one by one. A merger joins each
2x2 block of them into one token first, so nothing in training asks a single
patch token to describe its own pixels. This script measures where a token's
content comes from, with linear readouts from one token to the pixels of

    own      its own patch
    inside   the neighbor that sits in the same 2x2 block
    across   the neighbor at the same distance on the other side of the block edge

(right, left, below and above, each from the tokens whose neighbor in that
direction is inside or across). An encoder whose tokens describe their own
patch scores own >> inside = across. One whose blocks share their content
scores inside >> across.

Two kinds of frames, both at 32x32 tokens (30x30 for an encoder behind a 3x3
merger, so that the blocks fit; ``--blocks 3`` measures any encoder against
3x3 blocks, as the control for those):

    natural    ADE20K images. The target is the patch at 8x8 pixels, split into
               its mean color and what is left (detail). Neighboring patches of
               a photo look alike, so inside and across are both well above
               zero; their difference is the measurement.
    patchwork  every patch is its own random grating (orientation, colors,
               phase), so a neighbor's content cannot be guessed from the scene
               and only what the encoder itself moved between patches is left.
               The target is the grating's orientation, as (cos 2a, sin 2a),
               and its mean color.

Read at three depths: the block halfway, the last block, and the output after
the encoder's final norm. Tokens above three times the median norm are scaled
down to it first, so that a few of them do not decide the fit. Written to
``mllm/lattice/<KEY>.json`` as the share of variance explained on held-out
frames.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from llmenc.names import ENCODERS
from vfm.layers import tap as layers
from vfm.common import LAB, PROBES
from vfm.features.extract import resize

OUT = LAB / "mllm" / "lattice"
GRID = 32
FIT_IMAGES, TEST_IMAGES = 1200, 300
FIT_PATCHWORK, TEST_PATCHWORK = 240, 80
RIDGE = 1e-3
DEVICE = "cuda"

def maps_for(period: int) -> dict:
    """name -> (row shift, column shift, which source tokens: (axis, places inside a block), or all).

    `period` is the side of the merger's blocks: 2 for a 2x2 merger, 3 for a 3x3 one. A token at place
    0 .. period-2 of its block has its right (or lower) neighbor inside the block; the one at place
    period-1 has it across the edge. The left (or upper) neighbor is across for place 0 and inside otherwise."""
    inner = tuple(range(period - 1))
    return {
        "own": (0, 0, None),
        "right_inside": (0, 1, ("col", inner)), "right_across": (0, 1, ("col", (period - 1,))),
        "left_inside": (0, -1, ("col", tuple(range(1, period)))), "left_across": (0, -1, ("col", (0,))),
        "below_inside": (1, 0, ("row", inner)), "below_across": (1, 0, ("row", (period - 1,))),
        "above_inside": (-1, 0, ("row", tuple(range(1, period)))), "above_across": (-1, 0, ("row", (0,))),
    }  # fmt: skip


PERIOD = 2
MAPS = maps_for(PERIOD)


def set_blocks(period: int) -> None:
    """Measure against blocks of this side. A 3x3 merger needs a grid that 3 divides: 30 tokens a side."""
    global PERIOD, MAPS, GRID
    PERIOD, MAPS, GRID = period, maps_for(period), 32 if period == 2 else 30


def merger_period(key: str) -> int:
    """Side of the blocks the encoder's merger reads (2 where there is none)."""
    return 3 if key in ENCODERS and ENCODERS[key]["merger"].startswith("3x3") else 2


def source_mask(name: str) -> torch.Tensor:
    """(GRID, GRID) bool: the tokens a map reads from (their neighbor exists and is on the right side)."""
    dr, dc, where = MAPS[name]
    rows = torch.arange(GRID).view(-1, 1).expand(GRID, GRID)
    cols = torch.arange(GRID).view(1, -1).expand(GRID, GRID)
    mask = (rows + dr >= 0) & (rows + dr < GRID) & (cols + dc >= 0) & (cols + dc < GRID)
    if where:
        place = (rows if where[0] == "row" else cols) % PERIOD
        mask &= torch.isin(place, torch.tensor(where[1]))
    return mask


def shifted(targets: torch.Tensor, name: str) -> torch.Tensor:
    """targets (B, GRID, GRID, T) -> the target of each token's neighbor in the map's direction."""
    dr, dc, _ = MAPS[name]
    return torch.roll(targets, shifts=(-dr, -dc), dims=(1, 2))


def natural_targets(frames: torch.Tensor) -> torch.Tensor:
    """frames (B, 3, H, W) in [0, 1] -> (B, GRID, GRID, 195): 192 values of detail, then the mean color."""
    small = F.interpolate(frames, size=(GRID * 8, GRID * 8), mode="area")
    patches = small.unfold(2, 8, 8).unfold(3, 8, 8)  # (B, 3, GRID, GRID, 8, 8)
    patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(len(frames), GRID, GRID, 3, 64)
    color = patches.mean(-1)
    detail = (patches - color.unsqueeze(-1)).reshape(len(frames), GRID, GRID, 192)
    return torch.cat([detail, color], dim=-1)


def patchwork(batch: int, patch: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Frames in which every patch is a random grating, and their targets (B, GRID, GRID, 5)."""
    shape = (batch, GRID, GRID)
    angle = torch.rand(shape, generator=generator, device=DEVICE) * math.pi
    phase = torch.rand(shape, generator=generator, device=DEVICE) * 2 * math.pi
    cycles = 1.5 + torch.rand(shape, generator=generator, device=DEVICE) * 1.5  # per patch
    c1 = torch.rand((*shape, 3), generator=generator, device=DEVICE)
    c2 = torch.rand((*shape, 3), generator=generator, device=DEVICE)
    coord = (torch.arange(patch, device=DEVICE).float() + 0.5) / patch - 0.5
    yy, xx = torch.meshgrid(coord, coord, indexing="ij")
    along = xx * torch.cos(angle)[..., None, None] + yy * torch.sin(angle)[..., None, None]
    wave = 0.5 + 0.5 * torch.sin(2 * math.pi * cycles[..., None, None] * along + phase[..., None, None])
    pixels = c1[..., None, None] + (c2 - c1)[..., None, None] * wave.unsqueeze(3)  # (B, G, G, 3, p, p)
    frames = pixels.permute(0, 3, 1, 4, 2, 5).reshape(batch, 3, GRID * patch, GRID * patch)
    targets = torch.cat([torch.cos(2 * angle)[..., None], torch.sin(2 * angle)[..., None], (c1 + c2) / 2], dim=-1)
    return frames, targets


class Readouts:
    """Ridge readouts for every map at every depth, from accumulated normal equations."""

    def __init__(self, depths: int, channels: int, targets: int):
        self.masks = {name: source_mask(name).to(DEVICE).flatten() for name in MAPS}
        size = channels + 1  # a constant column for the intercept
        self.xx = {n: torch.zeros(depths, size, size, dtype=torch.float64, device=DEVICE) for n in MAPS}
        self.xy = {n: torch.zeros(depths, size, targets, dtype=torch.float64, device=DEVICE) for n in MAPS}
        self.weights: dict[str, torch.Tensor] = {}
        self.sse = {n: torch.zeros(depths, targets, dtype=torch.float64, device=DEVICE) for n in MAPS}
        self.sst = {n: torch.zeros(targets, dtype=torch.float64, device=DEVICE) for n in MAPS}
        self.sum = {n: torch.zeros(targets, dtype=torch.float64, device=DEVICE) for n in MAPS}
        self.count = dict.fromkeys(MAPS, 0)

    @staticmethod
    def design(x: torch.Tensor) -> torch.Tensor:
        """x (B, GRID*GRID, C) -> clamp the norm at three times the median, scale, add the constant."""
        norm = x.norm(dim=-1, keepdim=True)
        median = norm.median()
        x = x * (3 * median / norm).clamp(max=1.0) / median
        return torch.cat([x, torch.ones_like(x[..., :1])], dim=-1)

    def add(self, streams: list[torch.Tensor], targets: torch.Tensor) -> None:
        designs = [self.design(stream.flatten(1, 2).float()) for stream in streams]
        for name in MAPS:
            mask = self.masks[name]
            y = shifted(targets, name).flatten(1, 2)[:, mask].flatten(0, 1).double()
            self.sum[name] += y.sum(0)
            self.count[name] += len(y)
            for d, stream in enumerate(streams):
                # Single precision for the products of one batch (double is several times slower on this GPU),
                # double for their sum over batches.
                x = designs[d][:, mask].flatten(0, 1)
                self.xx[name][d] += (x.T @ x).double()
                self.xy[name][d] += (x.T @ y.float()).double()

    def solve(self) -> None:
        for name in MAPS:
            xx, xy = self.xx[name], self.xy[name]
            eye = torch.eye(xx.shape[-1], dtype=xx.dtype, device=DEVICE)
            penalty = RIDGE * torch.diagonal(xx, dim1=-2, dim2=-1).mean(-1).view(-1, 1, 1)
            self.weights[name] = torch.linalg.solve(xx + penalty * eye, xy).float()
            self.mean = {n: self.sum[n] / self.count[n] for n in MAPS}
        del self.xx, self.xy

    def score(self, streams: list[torch.Tensor], targets: torch.Tensor) -> None:
        designs = [self.design(stream.flatten(1, 2).float()) for stream in streams]
        for name in MAPS:
            mask = self.masks[name]
            y = shifted(targets, name).flatten(1, 2)[:, mask].flatten(0, 1).float()
            self.sst[name] += (y - self.mean[name].float()).pow(2).sum(0).double()
            for d in range(len(streams)):
                x = designs[d][:, mask].flatten(0, 1)
                self.sse[name][d] += (y - x @ self.weights[name][d]).pow(2).sum(0).double()

    def explained(self, parts: dict[str, slice]) -> list[dict]:
        """Per depth: for each target part, the share of variance explained by each map, and the summaries."""
        out = []
        for d in range(len(next(iter(self.sse.values())))):
            row = {}
            for part, where in parts.items():
                r2 = {n: 1 - float(self.sse[n][d, where].sum() / self.sst[n][where].sum()) for n in MAPS}
                inside = float(np.mean([v for n, v in r2.items() if n.endswith("inside")]))
                across = float(np.mean([v for n, v in r2.items() if n.endswith("across")]))
                row[part] = {"own": r2["own"], "inside": inside, "across": across, "maps": r2}
            out.append(row)
        return out


def pick(stream: torch.Tensor, final: torch.Tensor, blocks: list[int]) -> list[torch.Tensor]:
    return [stream[:, b] for b in blocks] + [final]


def run(key: str, period: int | None = None, middle: int | None = None) -> dict:
    started = time.time()
    set_blocks(period or merger_period(key))
    tapped = layers.load(key, DEVICE)
    patch = tapped.encoder.patch
    side = GRID * patch
    wide = patch == 20 or not tapped.encoder.amp or tapped.depth > 30
    batch = 1 if tapped.params > 1000 else 4 if wide else 8
    blocks = [(middle or tapped.depth // 2) - 1, tapped.depth - 1]
    names = [f"block {blocks[0] + 1}", f"block {blocks[1] + 1} (last)", "output"]
    result = {"key": key, "depth": tapped.depth, "patch": patch, "depths": names, "grid": GRID, "block_side": PERIOD}

    # Natural frames.
    train = np.load(PROBES / "ade" / "train.images.npy", mmap_mode="r")
    val = np.load(PROBES / "ade" / "val.images.npy", mmap_mode="r")
    readouts = None
    for phase, images, count in (("fit", train, FIT_IMAGES), ("score", val, TEST_IMAGES)):
        for start in range(0, count, batch):
            frames = torch.from_numpy(np.ascontiguousarray(images[start : start + batch])).to(DEVICE)
            frames = frames.permute(0, 3, 1, 2).float() / 255.0
            stream, final = tapped(resize(frames, side, side))
            streams = pick(stream, final, blocks)
            if readouts is None:
                readouts = Readouts(len(streams), final.shape[-1], 195)
            targets = natural_targets(frames)
            (readouts.add if phase == "fit" else readouts.score)(streams, targets)
        if phase == "fit":
            readouts.solve()
    result["natural"] = readouts.explained({"detail": slice(0, 192), "color": slice(192, 195)})
    del readouts
    torch.cuda.empty_cache()

    # Patchwork frames.
    generator = torch.Generator(device=DEVICE).manual_seed(7)
    readouts = None
    for phase, count in (("fit", FIT_PATCHWORK), ("score", TEST_PATCHWORK)):
        for _ in range(0, count, batch):
            frames, targets = patchwork(batch, patch, generator)
            stream, final = tapped(frames)
            streams = pick(stream, final, blocks)
            if readouts is None:
                readouts = Readouts(len(streams), final.shape[-1], 5)
            (readouts.add if phase == "fit" else readouts.score)(streams, targets)
        if phase == "fit":
            readouts.solve()
    result["patchwork"] = readouts.explained({"orientation": slice(0, 2), "color": slice(2, 5)})
    result["minutes"] = (time.time() - started) / 60
    del readouts, tapped
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("keys", nargs="+")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--blocks", type=int, choices=[2, 3],
                        help="side of the merger blocks to measure against (default: the encoder's own merger, else 2); "
                             "with it the result is written as <KEY>.blocks<N>.json")
    parser.add_argument("--middle", type=int,
                        help="read this block (counted from 1) in place of the one halfway, to compare a start with a "
                             "descendant that keeps fewer blocks; the result is written as <KEY>.middle<N>.json")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for key in args.keys:
        path = OUT / (f"{key}.blocks{args.blocks}.json" if args.blocks else
                      f"{key}.middle{args.middle}.json" if args.middle else f"{key}.json")
        if path.exists() and not args.force:
            print(f"[{key}] done already")
            continue
        result = run(key, args.blocks, args.middle)
        path.write_text(json.dumps(result, indent=1))
        for name, nat, pw in zip(result["depths"], result["natural"], result["patchwork"]):
            n, p = nat["detail"], pw["orientation"]
            print(f"[{key}] {name:18s} detail own {n['own']:.3f} inside {n['inside']:.3f} across {n['across']:.3f} | "
                  f"grating own {p['own']:.3f} inside {p['inside']:.3f} across {p['across']:.3f}", flush=True)


if __name__ == "__main__":
    main()
