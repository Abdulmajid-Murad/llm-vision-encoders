"""What the videos and charts of the post share: its folder, the names on the tiles, colors and the norm legend."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from llmenc.names import NAMES
from vfm import render
from vfm.common import LAB, OUT

CHECKOUT = Path(__file__).resolve().parents[3]  # this repository, installed with `pip install -e .`
SLUG = "can-we-use-an-llms-vision-encoder"
PUBLIC = OUT / SLUG  # out/<post>/, where the finished figures go

NORM_TOP = 16.0  # the norm tiles end at 16 times the median
# the categorical colors of vfm.charts, for the masks of llmenc.figures.masks
CLASS_COLORS = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"]
ADE_NAMES = LAB / "datasets" / "ade20k" / "ADEChallengeData2016" / "objectInfo150.txt"


def _rgb(hex_color: str) -> np.ndarray:
    return np.array([int(hex_color[i : i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)


def class_names() -> list[str]:
    """The 150 ADE20K class names, first synonym only."""
    lines = ADE_NAMES.read_text().splitlines()[1:]
    return [line.split("\t")[4].split(",")[0].strip() for line in lines]


def decoder_label(tag: str) -> str:
    """The name of an encoder with the score of its trained mask decoder (llmenc.decoders.train)."""
    result = LAB / "seg" / tag / "result.json"
    name = NAMES.get(tag, tag)
    return f"{name} · {json.loads(result.read_text())['miou']:.1f} mIoU" if result.exists() else name


def _norm_legend(width: int, height: int, ramp: np.ndarray, size: int) -> np.ndarray:
    """As render.legend_strip, for the norm tiles (log scale, 1x to NORM_TOP x the median)."""
    from PIL import ImageDraw

    image = Image.new("RGB", (width, height), render.BACKGROUND)
    draw = ImageDraw.Draw(image)
    face = render.font(size)
    bar_w, bar_h = int(size * 9), max(6, int(size * 0.7))
    title = "TOKEN NORM OVER THE MEDIAN, LOG SCALE"
    if draw.textlength(title, font=face) + bar_w + size * 8 > width:
        title = "NORM / MEDIAN"
    draw.text((1, height // 2), title, font=face, fill=render.SUBTLE, anchor="lm")
    x = 1 + draw.textlength(title, font=face) + size * 1.6
    draw.text((x, height // 2), "1", font=face, fill=render.TEXT, anchor="lm")
    x += draw.textlength("1", font=face) + size * 0.7
    top = (height - bar_h) // 2
    bar = ramp[np.linspace(0, len(ramp) - 1, bar_w).astype(int)][None].repeat(bar_h, 0)
    image.paste(Image.fromarray(bar), (int(x), top))
    draw.rectangle([int(x) - 1, top - 1, int(x) + bar_w, top + bar_h], outline=render.SUBTLE)
    draw.text((x + bar_w + size * 0.7, height // 2), f"{NORM_TOP:g}", font=face, fill=render.TEXT, anchor="lm")
    return np.asarray(image)
