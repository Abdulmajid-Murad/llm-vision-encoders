"""The clip through every block of an encoder: the pictures behind the videos of the post.

    python -m llmenc.figures.sweep extract CLIP KEY [KEY ...] [--device cuda] [--frames N]
    python -m llmenc.figures.sweep blocks NAME CLIP KEY [KEY ...]           the blocks go by while the clip plays
    python -m llmenc.figures.sweep similar NAME CLIP QUERY KEY [KEY ...]    the same for similarity to one patch
    python -m llmenc.figures.sweep norms NAME CLIP KEY [KEY ...]            the same for token norms, over the median of the block
    python -m llmenc.figures.sweep post [features masks similar norms seg cover]  the videos of the post, into out/<post>/
    python -m llmenc.figures.sweep sheet NAME CLIP KEY [KEY ...]            a still: encoders down, blocks across

``extract`` runs each frame at 96x54 tokens, twice: once over every fifth frame for the mean, the covariance and the
first three principal components of each block, and once over all frames. It writes ``features/<CLIP>/sweep/<KEY>.npz``:

    pca    (frames, blocks, 54, 96, 3) float16   principal components, each scaled to unit variance
    norm   (frames, blocks, 54, 96) float16      token norm over the block's median
    sim    (queries, frames, blocks, 54, 96)     cosine to each query patch, after subtracting the block's mean
    share  (blocks, 3)                           share of the variance of the three components

Tokens above three times the median norm are left out of the fit and drawn gray, as in vfm.features.pca. The queries are in
``clips/<CLIP>/queries.json`` (name -> frame, col, row on the 96x54 grid).

Colors: the components of each block are rotated (an orthogonal 3x3 matrix) to agree as well as they can with those of
DINOv3's last block and of the block before, so that a thing keeps its color through the blocks and between encoders.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from llmenc.names import NAMES
from vfm.common import CLIPS, FEATURES, LAB

COLS, ROWS = 96, 54
OUTLIER = 3.0
REFERENCE = "dinov3"
FIT_EVERY = 5
TILE_NAMES = {**NAMES, "dinov3": "DINOv3", "siglip2-512": "SigLIP 2", "siglip": "SigLIP", "pe-core": "PE-Core", "pe-lang": "PE-Lang"}


def folder(clip: str) -> Path:
    return FEATURES / clip / "sweep"


def extract(clip: str, key: str, device: str, count: int | None) -> None:
    from vfm.layers import tap as layers
    from vfm.features.extract import read_frame, resize

    out = folder(clip) / f"{key}.npz"
    if out.exists():
        print(f"[{key}] already there", flush=True)
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = sorted((CLIPS / clip / "frames").glob("*.png"))[:count]
    queries = json.loads((CLIPS / clip / "queries.json").read_text())
    tapped = layers.load(key, device)
    height, width = ROWS * tapped.encoder.patch, COLS * tapped.encoder.patch

    def stream(path) -> torch.Tensor:
        x, _ = tapped(resize(read_frame(path, device)[None], height, width))
        x = x[0].float().to(device)
        if not torch.isfinite(x).all():
            raise RuntimeError(f"{key}: non-finite tokens")
        return x.flatten(1, 2)  # (blocks, tokens, channels)

    total = outer = kept = None
    medians = []
    for path in paths[::FIT_EVERY]:
        x = stream(path)
        if total is None:
            blocks, _, channels = x.shape
            total = torch.zeros(blocks, channels, dtype=torch.float64, device=device)
            outer = torch.zeros(blocks, channels, channels, dtype=torch.float64, device=device)
            kept = torch.zeros(blocks, dtype=torch.float64, device=device)
        norm = x.norm(dim=-1)
        median = norm.median(dim=1).values
        medians.append(median)
        for block in range(blocks):
            y = x[block][norm[block] <= OUTLIER * median[block]].double()
            total[block] += y.sum(0)
            outer[block] += y.T @ y
            kept[block] += len(y)
    median = torch.stack(medians).median(dim=0).values
    mean = (total / kept[:, None]).float()
    basis, share = [], []
    for block in range(blocks):
        m = total[block] / kept[block]
        values, vectors = torch.linalg.eigh(outer[block] / kept[block] - torch.outer(m, m))
        values = values.flip(0).clamp_min(1e-12)
        basis.append((vectors.flip(1)[:, :3] / values[:3].sqrt()).float())
        share.append((values[:3] / values.sum()).cpu().numpy())
    basis = torch.stack(basis)
    del outer, total

    seeds = {}
    for name, q in queries.items():
        x = stream(paths[q["frame"]])
        seeds[name] = F.normalize(x[:, q["row"] * COLS + q["col"]] - mean, dim=-1)
    pca = np.empty((len(paths), blocks, ROWS, COLS, 3), np.float16)
    ratio = np.empty((len(paths), blocks, ROWS, COLS), np.float16)
    sim = np.empty((len(queries), len(paths), blocks, ROWS, COLS), np.float16)
    for index, path in enumerate(paths):
        x = stream(path)
        ratio[index] = (x.norm(dim=-1) / median[:, None]).reshape(blocks, ROWS, COLS).cpu().numpy()
        x = x - mean[:, None]
        pca[index] = torch.bmm(x, basis).reshape(blocks, ROWS, COLS, 3).clamp(-6e4, 6e4).cpu().numpy()
        x = F.normalize(x, dim=-1)
        for slot, seed in enumerate(seeds.values()):
            sim[slot, index] = (x * seed[:, None]).sum(-1).reshape(blocks, ROWS, COLS).cpu().numpy()
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, pca=pca, norm=ratio, sim=sim, share=np.stack(share), queries=np.array(list(queries)))
    tmp.replace(out)
    loud = (ratio > OUTLIER).mean(axis=(0, 2, 3))
    print(f"[{key}] {len(paths)} frames, {blocks} blocks, high-norm tokens in the last block {loud[-1]:.3f}, "
          f"first three components of the last block {np.stack(share)[-1].sum():.2f}", flush=True)


# --------------------------------------------------------------------------
# Drawing


def colors(clip: str, key: str) -> np.ndarray:
    """uint8 (frames, blocks, 54, 96, 3)."""
    from vfm.render import rotation_to, to_rgb

    cache = folder(clip) / f"{key}.colors.npy"
    source, anchor = folder(clip) / f"{key}.npz", folder(clip) / f"{REFERENCE}.npz"
    if cache.exists() and cache.stat().st_mtime > max(source.stat().st_mtime, anchor.stat().st_mtime):
        return np.load(cache, mmap_mode="r")
    with np.load(anchor) as data:
        reference = data["pca"][::FIT_EVERY, -1].astype(np.float64)
        reference_ok = data["norm"][::FIT_EVERY, -1] <= OUTLIER
    with np.load(source) as data:
        pca, norm = data["pca"], data["norm"]
    out = np.empty(pca.shape, np.uint8)
    before = None
    for block in range(pca.shape[1]):
        values, ok = pca[:, block].astype(np.float64), norm[:, block] <= OUTLIER
        fit, both = values[::FIT_EVERY], ok[::FIT_EVERY] & reference_ok
        target = reference if before is None else reference + before
        values = values @ rotation_to(target[both], fit[both])
        before = np.where(ok[::FIT_EVERY][..., None], values[::FIT_EVERY], 0.0)
        out[:, block] = to_rgb(values, ok, reach=3.0)
        out[:, block][~ok] = 128
    np.save(cache, out)
    return out


def position(frames: int, fps: float, first: float = 0.3, middle: float = 1.3, last: float = 2.4) -> np.ndarray:
    """Where in the network each frame is, 0 to 1: a short stop at the first block, a stop halfway, a long stop at the last."""
    start, half, stop = int(first * fps), int(middle * fps), int(last * fps)
    run = frames - start - half - stop
    up = run // 2
    return np.concatenate([np.zeros(start), np.linspace(0, 0.5, up), np.full(half, 0.5), np.linspace(0.5, 1, run - up), np.ones(stop)])


def run_through(stack, where: np.ndarray, paint=None) -> np.ndarray:
    """One picture per frame from (frames, blocks, ...): the block the clock points at, faded into the next."""
    out = []
    for frame, w in enumerate(where):
        at = w * (stack.shape[1] - 1)
        low = min(int(at), stack.shape[1] - 1)
        high, mix = min(low + 1, stack.shape[1] - 1), at - int(at)
        picture = (1 - mix) * stack[frame, low].astype(np.float32) + mix * stack[frame, high].astype(np.float32)
        out.append(paint(picture) if paint else picture.round().astype(np.uint8))
    return np.stack(out)


def video(name: str, clip: str, keys: list[str], query: str | None, out: Path, norms: bool = False,
          crf: int = 27) -> None:
    os.environ["LAYERS_CLIP"] = clip
    from vfm.layers import render as R
    from vfm.render import similarity_ramp

    meta = json.loads((CLIPS / clip / "clip.json").read_text())
    frames = sorted((CLIPS / clip / "frames").glob("*.png"))
    where = position(len(frames), meta["fps"])
    mark, legend = None, None
    ramp = similarity_ramp()
    if query:
        q = json.loads((CLIPS / clip / "queries.json").read_text())[query]
        spot = ((q["col"] + 0.5) * 64 / COLS - 0.5, (q["row"] + 0.5) * 36 / ROWS - 0.5)
        mark = [spot] * len(frames)
        legend = lambda width, line, size: R.legend_strip(width, line, ramp, size)  # noqa: E731
    if norms:
        from llmenc.figures import common as M

        legend = lambda width, line, size: M._norm_legend(width, line, ramp, size)  # noqa: E731
    first = [frames[q["frame"]]] * len(frames) if query else frames
    tiles = [R.Tile("Input clip", frames)]
    if query:  # the patch is on one frame, so the first tile shows that frame with its ring for a second, then the clip
        hold = round(meta["fps"])
        tiles = [R.Tile("Input clip", first[:hold] + frames[hold:], mark=[mark[0]] * hold + [(-99, -99)])]
    for key in keys:
        if query:
            with np.load(folder(clip) / f"{key}.npz") as data:
                stack = data["sim"][list(data["queries"]).index(query)]
            pictures = run_through(stack, where, lambda v: ramp[(np.clip(v, 0, 1) * (len(ramp) - 1) + 0.5).astype(int)])
        elif norms:  # over the median of the block, log scale from 1 to NORM_TOP
            with np.load(folder(clip) / f"{key}.npz") as data:
                stack = np.log2(np.maximum(data["norm"].astype(np.float32), 1.0)) / np.log2(M.NORM_TOP)
            pictures = run_through(stack, where, lambda v: ramp[(np.clip(v, 0, 1) * (len(ramp) - 1) + 0.5).astype(int)])
        else:
            pictures = run_through(colors(clip, key), where)
        with np.load(folder(clip) / f"{key}.npz") as data:
            depth = len(data["share"])
        text = [f"{TILE_NAMES.get(key, key)} · layer {round(w * (depth - 1)) + 1}/{depth}" for w in where]
        tiles.append(R.Tile(text, pictures, edge=bool(query) or norms, progress=(where * (depth - 1) + 1) / depth))
    still = int(np.searchsorted(where, 0.6))
    for suffix, cols, tile, shown in (("", 4, 384, 1240), ("-narrow", 2, 320, 390)):
        R.compose(tiles, cols, out / f"{name}{suffix}.mp4", tile, len(frames), meta["fps"], shown, still, crf, legend=legend)


def sheet(name: str, clip: str, keys: list[str], out: Path, frame: int, marks: list[float], tile: int = 384) -> None:
    import cv2
    from PIL import Image
    from vfm.render import BACKGROUND, text_strip

    gap, line = 8, 34
    height = tile * ROWS // COLS
    picture = cv2.imread(str(sorted((CLIPS / clip / "frames").glob("*.png"))[frame]))[:, :, ::-1]
    picture = cv2.resize(picture, (tile, height), interpolation=cv2.INTER_AREA)
    canvas = np.empty(((height + line + gap) * len(keys), (tile + gap) * len(marks) - gap, 3), np.uint8)
    canvas[:] = BACKGROUND
    for row, key in enumerate(keys):
        stack, y = colors(clip, key), row * (height + line + gap)
        for col, m in enumerate(marks):
            block = max(0, round(m * stack.shape[1]) - 1)
            x = col * (tile + gap)
            canvas[y : y + height, x : x + tile] = cv2.resize(stack[frame, block], (tile, height), interpolation=cv2.INTER_NEAREST)
            strip = text_strip(tile, line, f"{TILE_NAMES.get(key, key)} · layer {block + 1}/{stack.shape[1]}", 15)
            canvas[y + height : y + height + line, x : x + strip.shape[1]] = strip
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas).save(out / f"{name}.jpg", quality=90, optimize=True, progressive=True)
    print(out / f"{name}.jpg", canvas.shape)


ENCODERS = ["dinov3", "siglip2-512", "qwen3vl-8b", "qwen3.8-27b", "kimi-k25", "kimi-k3", "mimo-patches", "pe-lang", "gemma4-31b",
            "deepseek-v41", "glm54"]
NORMS = ["siglip2-512", "qwen3vl-8b", "qwen3.8-27b", "deepseek-v41", "kimi-k3", "mimo-patches", "glm54"]
COVER = ["siglip2-512", "qwen3vl-8b", "qwen3.8-27b", "kimi-k25", "kimi-k3", "mimo-patches", "pe-lang", "deepseek-v41", "glm54"]


def cover(clip: str, out: Path, public: Path, seconds: float = 5.5, crf: int = 30) -> None:
    """cover.mp4 and cover.jpg (960x600), social.jpg (1200x630): nine encoders halfway through, without the clip."""
    import subprocess

    os.environ["LAYERS_CLIP"] = clip
    from vfm.layers import render as R
    from vfm import render

    fps = json.loads((CLIPS / clip / "clip.json").read_text())["fps"]
    tiles = []
    for key in COVER:
        stack = colors(clip, key)
        tiles.append(R.Tile(TILE_NAMES.get(key, key), np.asarray(stack[:, (stack.shape[1] - 1) // 2])))
    grid = out / "cover-grid.mp4"
    R.compose(tiles, 3, grid, 320, len(tiles[0].frames), fps, 972, 0, 18)
    background = "0x%02x%02x%02x" % tuple(int(v) for v in render.BACKGROUND)

    def fit(width: int, height: int) -> str:
        return (f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
                f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:color={background}")

    quiet = ["ffmpeg", "-loglevel", "error", "-y"]
    subprocess.run(quiet + ["-i", str(grid), "-t", f"{seconds:.2f}", "-vf", fit(960, 600), "-c:v", "libx264", "-preset", "veryslow",
                            "-crf", str(crf), "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart", "-an",
                            str(public / "cover.mp4")], check=True)
    subprocess.run(quiet + ["-i", str(public / "cover.mp4"), "-frames:v", "1", "-q:v", "3", str(public / "cover.jpg")], check=True)
    subprocess.run(quiet + ["-i", str(grid.with_suffix(".jpg")), "-vf", fit(1200, 630), "-q:v", "3", str(public / "social.jpg")], check=True)


def masks(out: Path) -> None:
    os.environ["LAYERS_CLIP"] = "flamingos"
    from llmenc.figures.masks import OUT, video as mask_video

    mask_video("masks", "flamingos", [k for k in ENCODERS if (OUT / "flamingos" / f"{k}.npz").exists()], out)


def named_classes(out: Path) -> None:
    from llmenc.figures import classes

    clip, still = "livingroom", 62
    tags = ["dinov3", "siglip2-512", "glm54", "ovis25-9b", "qwen3vl-8b", "qwen3.8-27b", "kimi-k25", "kimi-k3"]
    maps = {t: np.load(classes.LAB / "seg" / t / f"{clip}.npz")["labels"] for t in tags}
    frames = sorted((CLIPS / clip / "frames").glob("*.png"))
    fps = json.loads((CLIPS / clip / "clip.json").read_text())["fps"]
    classes.draw(frames, maps, fps, out, "seg", still, False)


def post(which: list[str], out: Path) -> None:
    import shutil

    from llmenc.figures.common import PUBLIC

    PUBLIC.mkdir(parents=True, exist_ok=True)
    make = {
        "features": lambda: video("features", "flamingos", ENCODERS, None, out, crf=29),
        "masks": lambda: masks(out),
        "similar": lambda: video("similar", "flamingos", ENCODERS, "beak", out),
        "norms": lambda: video("norms", "flamingos", NORMS, None, out, norms=True),
        "seg": lambda: named_classes(out),
    }
    for name in which or [*make, "cover"]:
        if name == "cover":
            cover("flamingos", out, PUBLIC)
        else:
            make[name]()
            for suffix in ("", "-narrow"):
                for ext in (".mp4", ".jpg"):
                    shutil.copy(out / f"{name}{suffix}{ext}", PUBLIC / f"{name}{suffix}{ext}")
        print(name, {p.name: round(p.stat().st_size / 1e6, 2) for p in sorted(PUBLIC.glob(f"{name}*"))}, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["extract", "blocks", "similar", "norms", "post", "sheet"])
    parser.add_argument("args", nargs="*")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frames", type=int)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--marks", type=float, nargs="+", default=[0.3, 0.5, 0.8, 1.0])
    parser.add_argument("--out", type=Path, default=LAB / "renders" / "sweep")
    a = parser.parse_args()
    if a.what == "extract":
        clip, *keys = a.args
        for key in keys:
            extract(clip, key, a.device, a.frames)
            gc.collect()
            torch.cuda.empty_cache()
    elif a.what == "blocks":
        video(a.args[0], a.args[1], a.args[2:], None, a.out)
    elif a.what == "norms":
        video(a.args[0], a.args[1], a.args[2:], None, a.out, norms=True)
    elif a.what == "post":
        post(a.args, a.out)
    elif a.what == "similar":
        video(a.args[0], a.args[1], a.args[3:], a.args[2], a.out)
    else:
        sheet(a.args[0], a.args[1], a.args[2:], a.out, a.frame, a.marks)


if __name__ == "__main__":
    sys.exit(main())
