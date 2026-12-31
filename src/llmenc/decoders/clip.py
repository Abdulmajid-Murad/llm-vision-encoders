"""Apply a trained PMT decoder to every frame of a clip.

    python -m llmenc.decoders.clip TAG --clip CLIP [--released PATH --key dinov3]

Uses the same sliding-window inference as the ADE20K evaluation and writes
``seg/<TAG>/<clip>.npz``: ``labels`` (frames, H, W) uint8 ADE20K classes at the
resized resolution (shorter side = crop size), and ``confidence`` (frames, H, W)
float16, the winning class score.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from llmenc.decoders import pmt
from llmenc.decoders import train
from vfm.common import CLIPS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tag")
    parser.add_argument("--clip", required=True)
    parser.add_argument("--key", help="encoder key, default: from the run's result.json")
    parser.add_argument("--released", type=Path)
    args = parser.parse_args()

    folder = train.SEG / args.tag
    run = json.loads((folder / "result.json").read_text()) if (folder / "result.json").exists() else {}
    key = args.key or run["key"]
    model = pmt.PMT(key, final_norm=run.get("final_norm", True)).cuda()
    if args.released:
        pmt.load_released(model, args.released)
    else:
        model.load_state_dict(torch.load(folder / "decoder.pt", map_location="cpu"), strict=False)
    model.eval()
    model.masked = False

    frames = sorted((CLIPS / args.clip / "frames").glob("*.png"))
    labels, confidence = [], []
    for path in frames:
        img = cv2.imread(str(path))[:, :, ::-1].copy()
        h, w = img.shape[:2]
        factor = model.crop / min(h, w)
        size = (round(h * factor), round(w * factor))
        tensor = torch.from_numpy(img).permute(2, 0, 1).cuda()
        scores = train.predict(model, tensor)  # (150, H, W) at the original size
        scores = torch.nn.functional.interpolate(scores[None].float(), size, mode="bilinear")[0]
        best, cls = scores.max(0)
        labels.append(cls.to(torch.uint8).cpu().numpy())
        confidence.append(best.half().cpu().numpy())
    np.savez_compressed(folder / f"{args.clip}.npz", labels=np.stack(labels), confidence=np.stack(confidence))
    counts = np.bincount(np.stack(labels).ravel(), minlength=150)
    top = np.argsort(counts)[::-1][:8]
    print(f"[{args.tag}] {len(frames)} frames; most frequent classes {top.tolist()} "
          f"({(counts[top] / counts.sum()).round(3).tolist()})")


if __name__ == "__main__":
    main()
