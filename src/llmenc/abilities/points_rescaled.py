"""Does rescaling the channels help points through video as it helps matching between viewpoints (llmenc.abilities.views_repaired)?

    python -m llmenc.abilities.points_rescaled KEY [KEY ...] [--limit VIDEOS]     TAP-Vid DAVIS, six depths
    python -m llmenc.abilities.points_rescaled show

The test of llmenc.abilities.video (query at the first visible frame, soft argmax, five thresholds, every second frame), with the tokens

    centered   less the mean token of the video's first frame; has to repeat ``tap_centered``
    scaled     also divided, channel by channel, by the standard deviation over the tokens of that frame

Writes lab/mllm/points-fix/<key>.json and .npz (score per video, depth and variant). One encoder per process: a second one
may not fit on the card.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from llmenc.abilities import video as A
from llmenc.abilities.common import ABILITIES, Feats, fit_frames, to_frames
from vfm.common import LAB

OUT = LAB / "mllm" / "points-fix"
VARIANTS = ("centered", "scaled")


@torch.inference_mode()
def run(key: str, limit: int | None) -> None:
    began, feats = time.time(), Feats(key, "cuda" if torch.cuda.is_available() else "cpu")
    device, names = feats.device, feats.names
    videos = (A.TAP_READY / "videos.txt").read_text().split()[:limit]
    limits, score = torch.tensor(A.TAP_THRESHOLDS, device=device, dtype=torch.float32), np.zeros((len(videos), len(names), len(VARIANTS)))
    for number, video in enumerate(videos):
        frames = np.load(A.TAP_READY / f"{video}.frames.npy", mmap_mode="r")
        rows, cols = A.grid_of(*frames.shape[1:3])
        with np.load(A.TAP_READY / f"{video}.npz") as z:
            points, visible = torch.from_numpy(z["points"]).to(device), ~torch.from_numpy(z["occluded"]).to(device)
        points, visible = points[visible.any(1)], visible[visible.any(1)]
        start = visible.float().argmax(1)
        query = points[torch.arange(len(points), device=device), start]

        def encode(t: int) -> dict[str, torch.Tensor]:
            return {n: x[0].float() for n, x in feats(fit_frames(to_frames(np.asarray(frames[t])[None], device), feats, rows, cols)).items()}

        first = encode(0)
        mean = {n: first[n].flatten(0, 1).mean(0) for n in names}
        spread = {n: first[n].flatten(0, 1).std(0).clamp_min(1e-6) for n in names}

        def change(x: torch.Tensor, name: str, variant: str) -> torch.Tensor:
            return x - mean[name] if variant == "centered" else (x - mean[name]) / spread[name]

        asked = {(n, v): torch.zeros(len(points), first[n].shape[-1], device=device) for n in names for v in VARIANTS}
        for t in [int(v) for v in start.unique()]:
            tokens, here = first if t == 0 else encode(t), (start == t).nonzero()[:, 0]
            where = (query[here] * 2 - 1)[None, None]
            for (n, v), store in asked.items():
                grid = change(tokens[n], n, v).permute(2, 0, 1)[None]
                store[here] = F.normalize(F.grid_sample(grid, where, mode="bilinear", align_corners=False)[0, :, 0].T, dim=-1)
        hits, total = torch.zeros(len(names), len(VARIANTS), dtype=torch.float64, device=device), 0.0
        for t in range(1, len(frames), A.TAP_STRIDE):
            scored = visible[:, t] & (start < t)
            if not scored.any():
                continue
            tokens, truth = encode(t), points[:, t] * A.TAP_SIDE
            total += float(scored.sum())
            for i, n in enumerate(names):
                for j, v in enumerate(VARIANTS):
                    guess = A.soft_argmax(asked[n, v] @ F.normalize(change(tokens[n], n, v).flatten(0, 1), dim=-1).T, rows, cols)
                    far = (guess * A.TAP_SIDE - truth).norm(dim=1)
                    hits[i, j] += ((far[:, None] < limits) & scored[:, None]).double().mean(1).sum()
        score[number] = (hits / max(total, 1.0)).cpu().numpy()
    test = ABILITIES / key / "video_tapvid.json"  # missing for the encoders that had the short set of tests
    result = {"key": key, "videos": len(videos), "stored": json.loads(test.read_text())["scores"]["tap_centered"] if test.exists() else {},
              "scores": {n: {v: 100 * float(score[:, i, j].mean()) for j, v in enumerate(VARIANTS)} for i, n in enumerate(names)}}
    if limit is None:
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(OUT / f"{key}.npz", share=score, depths=np.array(names), variants=np.array(VARIANTS))
        (OUT / f"{key}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(line(result) + f"  ({(time.time() - began) / 60:.1f} min)", flush=True)


def line(d: dict) -> str:
    return f"{d['key']:18s} " + "  ".join(f"{n} {d['stored'].get(n, float('nan')):.1f}: {s['centered']:.1f}/{s['scaled']:.1f}" for n, s in d["scores"].items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("keys", nargs="+")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.keys == ["show"]:
        print("depth stored: centered/scaled")
        for path in sorted(OUT.glob("*.json")):
            print(line(json.loads(path.read_text())))
        return
    for key in args.keys:
        if args.limit or not (OUT / f"{key}.json").exists():
            run(key, args.limit)


if __name__ == "__main__":
    main()
