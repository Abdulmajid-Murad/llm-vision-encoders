"""A few first-frame masks carried through a clip by nearest neighbors over frozen tokens, for a video of the post.

    python -m llmenc.figures.masks run CLIP KEY [KEY ...]      # GPU; writes masks/<CLIP>/<KEY>.npz
    python -m llmenc.figures.masks run CLIP KEY --only q2      # that depth alone, for an encoder whose five depths do not fit on the card
    python -m llmenc.figures.masks score CLIP                  # J against the reference (SAM 2.1 on the same first masks)
    python -m llmenc.figures.masks video NAME CLIP KEY [KEY ...]   # the clip with each encoder's masks, at its best depth on DAVIS

The test is the DAVIS part of llmenc.abilities.video with its own functions (first frame and the 7 frames before, 5 nearest,
temperature 0.1), on a finer grid: 54x96 tokens, sources within 20 tokens instead of 12 of 32. Every depth of the ability
tests is carried on its own. ``clips/<CLIP>/masks.npz`` holds the first masks (labels, 0 = background), and
``clips/<CLIP>/reference.npz`` the reference; llmenc.figures.first_masks makes both.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from llmenc.abilities import video as V
from llmenc.abilities.common import Feats, fit_frames, to_frames
from vfm.common import CLIPS, LAB

ROWS, COLS, NEAR = 54, 96, 20
HEIGHT, WIDTH = 540, 960
OUT = LAB / "masks"


def run(clip: str, key: str, only: list[str] | None = None) -> None:
    out = OUT / clip / f"{key}.npz"
    if out.exists():
        print(f"[{key}] already there", flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    began, feats = time.time(), Feats(key)
    device, names = feats.device, [n for n in feats.names if not only or n in only]
    first = np.load(CLIPS / clip / "masks.npz")["labels"]
    channels = int(first.max()) + 1
    # the share of each object in a token, not its nearest pixel: necks are thinner than a token
    onehot = F.one_hot(torch.from_numpy(first.astype(np.int64)), channels).permute(2, 0, 1)[None].float()
    small = F.interpolate(onehot, size=(ROWS, COLS), mode="area")[0].reshape(channels, -1).to(device)
    near = V.neighborhood(ROWS, COLS, NEAR, device)
    paths = sorted((CLIPS / clip / "frames").glob("*.png"))
    labels = np.zeros((len(names), len(paths), HEIGHT, WIDTH), np.uint8)
    begin = np.asarray(Image.fromarray(first).resize((WIDTH, HEIGHT), Image.NEAREST))
    labels[:, 0] = begin
    state = {name: (None, deque(maxlen=V.QUEUE)) for name in names}
    with torch.inference_mode():
        for t, path in enumerate(paths):
            frame = to_frames(np.asarray(Image.open(path).convert("RGB"))[None], device)
            tokens = feats(fit_frames(frame, feats, ROWS, COLS))
            for slot, name in enumerate(names):
                unit = F.normalize(tokens[name][0].reshape(ROWS * COLS, -1), dim=-1)
                start, queue = state[name]
                if t == 0:
                    state[name] = (unit, queue)
                    continue
                sources = torch.stack([start] + [q[0] for q in queue])
                known = torch.stack([small] + [q[1] for q in queue])
                guess = V.propagate(unit, sources, known, near)
                queue.append((unit, guess))
                labels[slot, t] = V.to_mask(guess, ROWS, COLS, HEIGHT, WIDTH).byte().cpu().numpy()
    np.savez_compressed(out, labels=labels, names=np.array(names))
    print(f"[{key}] {len(paths)} frames, depths {names}, {(time.time() - began) / 60:.1f} min, "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)


def davis_depth(key: str) -> tuple[str, int | None]:
    """The depth that follows the masks of DAVIS best (llmenc.abilities.video), and its block; not chosen on the clip."""
    d = json.loads((LAB / "abilities" / key / "video_davis.json").read_text())
    name = max(d["scores"]["jf"], key=d["scores"]["jf"].get)
    return name, next(row["block"] for row in d["depths"] if row["name"] == name)


def paint(picture: np.ndarray, labels: np.ndarray, table: np.ndarray) -> np.ndarray:
    """The masks in color, with their outline, over a dimmed gray picture."""
    import cv2

    gray = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY).astype(np.float32)[..., None]
    out = np.repeat(gray * 0.5, 3, axis=2)
    inside = labels > 0
    color = table[labels]
    out[inside] = color[inside] * (0.35 + 0.75 * gray[inside] / 255)
    edge = cv2.dilate(labels, np.ones((3, 3), np.uint8)) != cv2.erode(labels, np.ones((3, 3), np.uint8))
    out[edge & inside] = color[edge & inside]
    return out.round().clip(0, 255).astype(np.uint8)


def video(name: str, clip: str, keys: list[str], out: Path, crf: int = 27) -> None:
    import cv2
    from vfm.layers import render as R
    from llmenc.figures.common import CLASS_COLORS, _rgb
    from llmenc.figures.sweep import TILE_NAMES

    meta = json.loads((CLIPS / clip / "clip.json").read_text())
    paths = sorted((CLIPS / clip / "frames").glob("*.png"))
    frames = [cv2.resize(cv2.imread(str(p))[:, :, ::-1], (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA) for p in paths]
    table = np.stack([np.zeros(3)] + [_rgb(CLASS_COLORS[i]) for i in (1, 0, 3, 2, 4, 5)]).astype(np.float32)
    first = cv2.resize(np.load(CLIPS / clip / "masks.npz")["labels"], (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
    hold = round(meta["fps"])  # the given masks for a second, then the clip
    tiles = [R.Tile("Input clip", [paint(frames[0], first, table)] * hold + frames[hold:])]
    for key in keys:
        depth, block = davis_depth(key)
        with np.load(OUT / clip / f"{key}.npz") as data:
            labels = data["labels"][[str(n) for n in data["names"]].index(depth)]
        text = f"{TILE_NAMES.get(key, key)} · " + ("output" if block is None else f"layer {block}")
        tiles.append(R.Tile(text, [paint(f, m, table) for f, m in zip(frames, labels)]))
    for suffix, cols, tile, shown in (("", 4, 384, 1240), ("-narrow", 2, 320, 390)):
        R.compose(tiles, cols, out / f"{name}{suffix}.mp4", tile, len(frames), meta["fps"], shown, len(frames) - 1, crf)


def overlap(guess: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """(frames, H, W) twice -> (objects, frames) IoU, NaN where the object is in neither."""
    rows = []
    for number in range(1, int(truth.max()) + 1):
        a, b = guess == number, truth == number
        union = (a | b).sum((1, 2))
        rows.append(np.where(union > 0, (a & b).sum((1, 2)) / np.maximum(union, 1), np.nan))
    return np.array(rows)


def score(clip: str) -> None:
    truth = np.load(CLIPS / clip / "reference.npz")["labels"]
    for path in sorted((OUT / clip).glob("*.npz")):
        with np.load(path) as data:
            names, labels = [str(n) for n in data["names"]], data["labels"]
        print(path.stem.ljust(18), "  ".join(
            f"{name} {np.nanmean(o[:, 1:]):.2f} (end {np.nanmean(o[:, -12:]):.2f})" for name, o in
            ((name, overlap(labels[slot], truth)) for slot, name in enumerate(names))), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["run", "score", "video"])
    parser.add_argument("clip")
    parser.add_argument("keys", nargs="*")
    parser.add_argument("--only", nargs="+", help="names of the depths to carry")
    parser.add_argument("--out", type=Path, default=LAB / "renders" / "sweep")
    args = parser.parse_args()
    if args.what == "score":
        score(args.clip)
        return
    if args.what == "video":  # NAME CLIP KEY ...
        video(args.clip, args.keys[0], args.keys[1:], args.out)
        return
    failed = []
    for key in args.keys:
        try:
            run(args.clip, key, args.only)
        except Exception as error:  # noqa: BLE001  one encoder must not stop the others
            print(f"FAILED {key}: {error!r}"[:300], flush=True)
            failed.append(key)
        gc.collect()
        torch.cuda.empty_cache()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
