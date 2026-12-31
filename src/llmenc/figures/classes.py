"""A clip under the trained segmentation decoders, with the name of each class written on its region.

    python -m llmenc.figures.classes CLIP TAG [TAG ...] [--name seg] [--out DIR] [--still FRAME] [--preview]

Reads ``seg/<TAG>/<CLIP>.npz`` (llmenc.decoders.clip) and writes NAME.mp4 (three columns) and NAME-narrow.mp4 (two, for
phones) with a still of each. The predictions are drawn as they are, frame by frame; only the *place* of a name is
smoothed over time. A name sits where its largest region is widest and fades out when the region gets too small
for it. The classes that every scene has (sky, trees, ground, walls) have quiet colors, all others loud ones.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from vfm import render
from vfm.common import CLIPS, LAB
from llmenc.figures.common import CHECKOUT, class_names, decoder_label

FONT = CHECKOUT / "node_modules/@fontsource-variable/manrope/files"  # `npm install`; without it another bold font is used
ALPHA = 0.62  # class color over the frame
QUIET = {"sky": "#8dbcf0", "tree": "#1d7d4c", "grass": "#9ccc55", "plant": "#3fa58a", "earth": "#b8946a", "path": "#d9bd8b", "field": "#c7c95c",
         "road": "#8c8f9c", "sidewalk": "#b3b0b8", "dirt track": "#a5825c", "sand": "#e0c485", "mountain": "#7d86b8", "hill": "#7f9a6b",
         "rock": "#8f8a94", "water": "#3f7fd0", "sea": "#2f6fc4", "river": "#4a90d9", "lake": "#4a90d9", "floor": "#a79a86", "land": "#c2a878", "wall": "#b9b2c4", "ceiling": "#d9d6cf", "rug": "#6f93c4"}
LOUD = {"truck": "#ff7a1a", "car": "#f0344a", "bus": "#ffd021", "building": "#8f73ff", "van": "#ff9ecb", "person": "#ffffff", "animal": "#ff4fc8",
        "house": "#c79bff", "tower": "#c79bff", "boat": "#22d3ee", "ship": "#22d3ee", "airplane": "#22d3ee", "fence": "#e8a87c",
        "bridge": "#ff9ecb", "door": "#c98f5a", "windowpane": "#a9d4ff", "tank": "#b6e34b", "sofa": "#ff4f8b", "armchair": "#ff9a3c",
        "chair": "#ffb86b", "coffee table": "#ffd021", "table": "#ff7a1a", "ottoman": "#b6e34b", "painting": "#22d3ee", "curtain": "#8f73ff",
        "cushion": "#ffb3d1", "cabinet": "#c9a27a", "wardrobe": "#e879f9", "pot": "#d06b4c", "lamp": "#fff27a"}
SPARE = ["#22d3ee", "#e879f9", "#f4f1a0", "#fb7185", "#5eead4", "#fca5a5"]


def rgb(color: str) -> np.ndarray:
    return np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)], np.float32)


def palette(maps: list[np.ndarray], least: float = 0.004) -> tuple[np.ndarray, dict[int, str]]:
    """(256, 3) colors, and the names of the classes that cover at least `least` of some tile's pixels."""
    names = class_names()
    share = np.max([np.bincount(m[:: max(1, len(m) // 24)].ravel(), minlength=256)[:150] / m[:: max(1, len(m) // 24)].size for m in maps], 0)
    table = np.tile(rgb("#6f8177"), (256, 1))
    taken = {QUIET.get(names[c]) or LOUD.get(names[c]) for c in np.flatnonzero(share >= least)}
    spare = [color for color in SPARE if color not in taken]
    shown = {}
    for c in np.argsort(share)[::-1]:
        name = names[c]
        color = QUIET.get(name) or LOUD.get(name)
        if color is None and share[c] >= least:
            color = spare.pop(0) if spare else "#6f8177"
        if color:
            table[c] = rgb(color)
        if share[c] >= least:
            shown[int(c)] = name
    return table, shown


def face(size: int) -> ImageFont.FreeTypeFont:
    for path in sorted(FONT.glob("manrope-latin-wght-normal.*")):
        try:
            font = ImageFont.truetype(str(path), size)
            font.set_variation_by_axes([750])
            return font
        except (OSError, ValueError):
            continue
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)


JUMP = 14  # pixels of the small map a name may glide in one frame
INSIDE = 0.36  # least share of the box of a name that lies on its own region


def smooth(values: np.ndarray, sigma: float) -> np.ndarray:
    if len(values) < 3:
        return values
    kernel = np.exp(-0.5 * (np.arange(-int(3 * sigma) - 1, int(3 * sigma) + 2) / max(sigma, 0.01)) ** 2)
    pad = len(kernel) // 2
    return np.convolve(np.pad(values, pad, mode="edge"), kernel / kernel.sum(), mode="valid")


def places(labels: np.ndarray, shown: dict[int, str], size: int, width: int, fps: float) -> list[list[tuple]]:
    """For every frame the names to write: (name, x, y, opacity), in pixels of a tile `width` wide."""
    small = 192  # work on a small map: the place of a name needs no more
    scale = width / small
    frames, h = len(labels), round(labels.shape[1] * small / labels.shape[2])
    maps = np.stack([cv2.resize(m, (small, h), interpolation=cv2.INTER_NEAREST) for m in labels])
    result: list[list[tuple]] = [[] for _ in range(frames)]
    font = face(size)
    for c, name in shown.items():
        half_w = font.getlength(name) / 2 / scale + 1.5
        half_h = size * 0.62 / scale + 0.5
        track, last, when = np.full((frames, 3), np.nan), None, 0
        for i, m in enumerate(maps):
            if i - when > 0.3 * fps:  # gone for a while: the next place owes nothing to the last one
                last = None
            region = (m == c).astype(np.uint8)
            if region.sum() < 4 * half_h * half_w * 0.7:
                continue
            count, parts, stats, _ = cv2.connectedComponentsWithStats(region, connectivity=4)
            part = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            inside = cv2.copyMakeBorder((parts == part).astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_CONSTANT)
            wide = cv2.distanceTransform(inside, cv2.DIST_L2, 5)[1:-1, 1:-1]
            # how much of the box of the name would lie on its own region
            box = cv2.boxFilter((parts == part).astype(np.float32), -1, (2 * int(half_w) + 1, 2 * max(1, int(half_h)) + 1), borderType=cv2.BORDER_CONSTANT)
            value = 40 * box + np.minimum(wide, 3 * half_h)
            margin = np.zeros_like(value)
            margin[int(half_h) + 1 : h - int(half_h) - 1, int(half_w) + 1 : small - int(half_w) - 1] = 1
            value = np.where(margin > 0, value, -1e3)
            if last is not None:
                yy, xx = np.mgrid[0:h, 0:small]
                value = value - 0.5 * np.hypot(yy - last[1], xx - last[0])
            y, x = np.unravel_index(int(np.argmax(value)), value.shape)
            if box[y, x] >= INSIDE:
                track[i], last, when = (x, y, 1), (x, y), i
        # A name glides within a region and never between two: each run without a jump is smoothed by itself and
        # fades in and out at its ends.
        runs, start = [], None
        for i in range(frames + 1):
            seen = i < frames and not np.isnan(track[i, 0])
            jump = seen and start is not None and np.hypot(*(track[i, :2] - track[i - 1, :2])) > JUMP
            if start is not None and (not seen or jump):
                runs.append((start, i))
                start = None
            if seen and start is None:
                start = i
        for a, b in runs:
            if b - a < min(frames, 0.27 * fps):
                continue
            x, y = smooth(track[a:b, 0], 0.4 * fps), smooth(track[a:b, 1], 0.4 * fps)
            for k in range(b - a):
                fade = 1.0
                if a > 0:
                    fade = min(fade, (k + 1) / (0.14 * fps))
                if b < frames:
                    fade = min(fade, (b - a - k) / (0.14 * fps))
                result[a + k].append((name, x[k] * scale, y[k] * scale, min(1.0, fade), c))
    # Where two names meet, the one that is less of the scene's furniture stays.
    for i, names in enumerate(result):
        keep: list[tuple] = []
        for item in sorted(names, key=lambda n: (n[0] in QUIET, -(maps[i] == n[4]).sum())):
            w = font.getlength(item[0]) / 2 + size * 0.5
            if all(abs(item[1] - o[1]) > w + font.getlength(o[0]) / 2 + size * 0.5 or abs(item[2] - o[2]) > 1.55 * size for o in keep):
                keep.append(item)
        result[i] = keep
    return result


def paint(frame: np.ndarray, labels: np.ndarray, table: np.ndarray, names: list[tuple], size: int, width: int) -> np.ndarray:
    """One tile: the frame in gray under the class colors, a light line between classes, and the names."""
    height = round(width * frame.shape[0] / frame.shape[1])
    w2, h2 = 2 * width, 2 * height  # drawn at twice the size, then reduced
    big = cv2.resize(labels, (w2, h2), interpolation=cv2.INTER_NEAREST)
    picture = cv2.resize(frame, (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32)
    gray = picture.mean(2, keepdims=True)
    base = 0.75 * gray + 0.25 * picture
    # the class color carries the hue, the frame the light and shade
    img = ALPHA * table[big] * (0.55 + 0.75 * gray / 255) + (1 - ALPHA) * base
    edge = np.zeros((h2, w2), np.uint8)
    edge[:, 1:] |= (big[:, 1:] != big[:, :-1]).astype(np.uint8)
    edge[1:] |= (big[1:] != big[:-1]).astype(np.uint8)
    edge = cv2.dilate(edge, np.ones((2, 2), np.uint8))[..., None]
    img = np.where(edge > 0, 0.25 * img + 0.75 * np.array([16, 23, 21], np.float32), img)
    img = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), (width, height), interpolation=cv2.INTER_AREA)
    if names:
        layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        font = face(size)
        out = Image.fromarray(img).convert("RGBA")
        for name, x, y, there, c in sorted(names, key=lambda n: n[3]):
            layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
            draw = ImageDraw.Draw(layer)
            half = font.getlength(name) / 2 + size * 0.42
            x = float(np.clip(x, half + 2, width - half - 2))
            y = float(np.clip(y, size * 0.75 + 2, height - size * 0.75 - 2))
            a = round(255 * there)
            draw.rounded_rectangle([x - half, y - size * 0.7, x + half, y + size * 0.7], radius=size * 0.3, fill=(16, 23, 21, round(0.86 * a)))
            color = tuple(int(v) for v in 0.5 * table[c] + 0.5 * 255)
            draw.text((x, y), name, font=font, fill=(*color, a), anchor="mm")
            out = Image.alpha_composite(out, layer)
        img = np.asarray(out.convert("RGB"))
    return img


def stacked(first: np.ndarray, caption: np.ndarray, rest: np.ndarray, gap: int) -> np.ndarray:
    """The input clip across the whole width, the grid of the others under it."""
    width = rest.shape[1]
    first = cv2.resize(first, (width, round(width * 9 / 16)), interpolation=cv2.INTER_AREA)
    strip = np.empty((caption.shape[0] + gap, width, 3), np.uint8)
    strip[:] = render.BACKGROUND
    strip[: caption.shape[0], : caption.shape[1]] = caption
    canvas = np.concatenate([first, strip, rest])
    return canvas[: len(canvas) // 2 * 2]


def grid(tiles: list[np.ndarray], captions: list[np.ndarray], cols: int, gap: int) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    line = captions[0].shape[0]
    rows = -(-len(tiles) // cols)
    width, height = cols * w + (cols - 1) * gap, rows * (h + line) + (rows - 1) * gap
    canvas = np.empty((height + height % 2, width + width % 2, 3), np.uint8)
    canvas[:] = render.BACKGROUND
    for i, (tile, caption) in enumerate(zip(tiles, captions)):
        r, c = divmod(i, cols)
        x, y = c * (w + gap), r * (h + line + gap)
        canvas[y : y + h, x : x + w] = tile
        canvas[y + h : y + h + line, x : x + w] = caption
    return canvas


LAYOUTS = (("", 3, 512, 1240, 14.5), ("-narrow", 2, 384, 390, 11.5))  # suffix, columns, tile width, width on the page, size of a name there


def draw(frames: list[Path], maps: dict[str, np.ndarray], fps: float, out: Path, name: str, still: int, preview: bool, crf: int = 27,
         only: str | None = None) -> None:
    table, shown = palette(list(maps.values()))
    print("classes:", ", ".join(shown.values()), flush=True)
    for suffix, cols, tile, page, points in LAYOUTS:
        if only and (only == "narrow") != bool(suffix):
            continue
        gap = max(6, round(tile * 0.018) // 2 * 2)
        total = cols * tile + (cols - 1) * gap
        size, small = round(points * total / page), round(10.5 * total / page)
        height = round(tile * 9 / 16)
        line = round(small * 2.3) // 2 * 2
        captions = [render.text_strip(tile, line, "input clip", small)] + [render.text_strip(tile, line, decoder_label(t), small) for t in maps]
        where = {t: places(m, shown, size, tile, fps) for t, m in maps.items()}
        path = out / f"{name}{suffix}.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        encoder = None
        for i in [still] if preview else range(len(frames)):
            frame = cv2.imread(str(frames[i]))[:, :, ::-1]
            tiles = [cv2.resize(frame, (tile, height), interpolation=cv2.INTER_AREA)]
            tiles += [paint(frame, m[i], table, where[t][i], size, tile) for t, m in maps.items()]
            canvas = grid(tiles, captions, cols, gap) if cols > 2 else stacked(frame, captions[0], grid(tiles[1:], captions[1:], cols, gap), gap)
            if i == still:
                Image.fromarray(canvas).save(path.with_suffix(".jpg"), quality=88, optimize=True, progressive=True)
            if preview:
                continue
            if encoder is None:
                h, w = canvas.shape[:2]
                encoder = subprocess.Popen(
                    ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
                     "-c:v", "libx264", "-preset", "veryslow", "-crf", str(crf), "-pix_fmt", "yuv420p", "-profile:v", "high",
                     "-movflags", "+faststart", "-an", str(path)], stdin=subprocess.PIPE)
            encoder.stdin.write(canvas.tobytes())
        if encoder:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("ffmpeg failed")
            print(path.name, f"{path.stat().st_size / 1e6:.2f} MB", flush=True)
        else:
            print(path.with_suffix(".jpg"), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip")
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--name", default="seg")
    parser.add_argument("--out", type=Path, default=LAB / "renders" / "classes")
    parser.add_argument("--still", type=int)
    parser.add_argument("--only", choices=["wide", "narrow"])
    parser.add_argument("--preview", action="store_true", help="only the still")
    a = parser.parse_args()
    frames = sorted((CLIPS / a.clip / "frames").glob("*.png"))
    fps = json.loads((CLIPS / a.clip / "clip.json").read_text())["fps"]
    maps = {t: np.load(LAB / "seg" / t / f"{a.clip}.npz")["labels"] for t in a.tags}
    draw(frames, maps, fps, a.out, a.name, len(frames) // 2 if a.still is None else a.still, a.preview, only=a.only)


if __name__ == "__main__":
    main()
