"""Paired comparisons for llmenc.decoders.depth: RMSE differences with 95% intervals over the test images.

    python -m llmenc.decoders.depth_facts            Qwen3-VL-2B's language model, its encoder, and encoders against each other
    python -m llmenc.decoders.depth_facts lines      every encoder against its public start, linear probe and decoder side by side
    python -m llmenc.decoders.depth_facts best       the decoder at the best of its depths (the lowest error on the held-out fifth of
                                                  the training images), all encoders against DINOv3, SigLIP 2 and their public start

Bootstrap over the 654 NYU test images, 10,000 draws, the same draws for both sides. Reads lab/probes/decoder/*.npz (squared
error per image, mean of three seeds) and, for the linear probe, the same files. CPU only.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from llmenc.names import ENCODERS, START, root
from vfm.common import LAB

DECODER = LAB / "probes" / "decoder"
DRAWS = np.random.default_rng(0).integers(0, 654, (10_000, 654))


def squared(name: str, label: str) -> np.ndarray:
    with np.load(DECODER / f"{name}.npz") as z:
        return z[label].astype(np.float64)


def compare(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """RMSE of a minus RMSE of b, with its interval."""
    drawn = np.sqrt(a[DRAWS].mean(1)) - np.sqrt(b[DRAWS].mean(1))
    low, high = np.percentile(drawn, [2.5, 97.5])
    return float(np.sqrt(a.mean()) - np.sqrt(b.mean())), float(low), float(high)


def line(a: tuple[str, str], b: tuple[str, str]) -> None:
    for kind in ("linear", "point", "conv"):
        try:
            x, y = squared(a[0], f"{a[1]}.{kind}"), squared(b[0], f"{b[1]}.{kind}")
        except KeyError:
            continue
        d, low, high = compare(x, y)
        call = "better" if high < 0 else "worse" if low > 0 else "even"
        print(f"{' '.join(a):42s} - {' '.join(b):42s} {kind:7s}{np.sqrt(x.mean()):.3f} {np.sqrt(y.mean()):.3f} {d:+.3f} [{low:+.3f}, {high:+.3f}] {call}")


def best(name: str) -> str:
    return f"block{json.loads((DECODER / f'{name}.json').read_text())['block']}"


def public_starts() -> dict[str, str]:
    return {key: root(key) for key in ENCODERS if key in START}  # the public start, not the previous version of the same encoder


def places(key: str) -> dict[str, tuple[float, np.ndarray]]:
    """block -> (error on the held-out training images, squared error per test image) of the convolutional decoder"""
    found = {}
    for folder in (DECODER, DECODER / "depths"):
        if not (folder / f"{key}.json").exists():
            continue
        scores = json.loads((folder / f"{key}.json").read_text())["scores"]
        with np.load(folder / f"{key}.npz") as z:
            for label, row in scores.items():
                if label.startswith("block") and label[5:].isdigit():
                    found[label] = (min(row["conv"]["held"]), z[f"{label}.conv"].astype(np.float64))
    return found


def best_of_depths() -> None:
    roots, chosen, calls = public_starts(), {}, {}
    keys = [path.stem for path in sorted((DECODER / "depths").glob("*.json"))]
    for key in keys:
        found = places(key)
        label = min(found, key=lambda k: found[k][0])
        chosen[key] = (label, found[label][1])
        print(f"{key:20s} " + "  ".join(f"{k[5:]:>3s} {np.sqrt(v[1].mean()):.3f}{'*' if k == label else ' '}" for k, v in found.items()))
    for title, other in (("DINOv3", lambda k: "dinov3"), ("SigLIP 2", lambda k: "siglip2-512"), ("public start", roots.get)):
        print(f"\nagainst {title}")
        for key in keys:
            if other(key) not in chosen or other(key) == key:
                continue
            a, b = chosen[key], chosen[other(key)]
            d, low, high = compare(a[1], b[1])
            call = "better" if high < 0 else "worse" if low > 0 else "even"
            calls.setdefault(title, []).append(call)
            print(f"  {key:20s}{np.sqrt(a[1].mean()):.3f} {np.sqrt(b[1].mean()):.3f} {d:+.3f} [{low:+.3f}, {high:+.3f}] {call}")
        print("  " + ", ".join(f"{calls.get(title, []).count(c)} {c}" for c in ("better", "even", "worse")))


def lines() -> None:
    for key, start in public_starts().items():
        if (DECODER / f"{key}.npz").exists() and (DECODER / f"{start}.npz").exists():
            line((key, best(key)), (start, best(start)))


def main() -> None:
    if sys.argv[1:] in (["lines"], ["best"]):
        lines() if sys.argv[1] == "lines" else best_of_depths()
        return
    lm, plain, random, bare = "qwen3vl-2b-lm", "qwen3vl-2b-lm-nodeepstack", "qwen3vl-2b-lm-random0", "qwen3vl-2b-lm-random0-nodeepstack"
    for stage in (1, 3, 8, 16, 28):
        line((lm, f"stage{stage}"), (lm, "stage0"))
    for stage in (1, 12, 28):
        line((plain, f"stage{stage}"), (lm, "stage0"))
    for stage in (1, 3, 28):
        line((random, f"stage{stage}"), (lm, "stage0"))
    line((lm, "stage3"), (random, "stage3"))
    line((bare, "stage1"), (lm, "stage0"))
    line((plain, "stage1"), (bare, "stage1"))
    for other in ("block14", "block14.cells"):
        line((lm, "stage3"), ("qwen3vl-2b", other))
        line((lm, "stage0"), ("qwen3vl-2b", other))
    for key in ("qwen3vl-2b", "qwen3vl-8b", "qwen3.8-27b"):
        line((key, "block14"), ("siglip2-512", "block14"))
        line((key, "block14"), ("dinov3", "block24"))
    line(("siglip2-512", "block14"), ("dinov3", "block24"))


if __name__ == "__main__":
    main()
