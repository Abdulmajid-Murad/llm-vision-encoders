"""The other tests that compare tokens by cosine, with every channel standardized over its image.

    python -m llmenc.abilities.rescaled KEY [--only masks objects keypoints]
    python -m llmenc.abilities.rescaled show

llmenc.abilities.views_repaired found that dividing each channel by its standard deviation lifts matching between viewpoints from .37 to .51 in
SigLIP 2 and changes little in others. Here the same step (less the mean of the image, divided by its standard deviation) goes in
front of three more tests, whose code is used as it is:

    masks       DAVIS 2017, J&F            (video.run_davis; stored: raw tokens)
    objects     separate objects, AUROC    (instances.run; stored: less the image's mean)
    keypoints   SPair-71k, PCK             (bank.spair; all blocks and the output)

Writes lab/mllm/scaled/<key>/. The stored results stay where they are.
"""

from __future__ import annotations

import argparse
import json

import torch

from llmenc.abilities import instances
from llmenc.abilities import video
from vfm.layers import tap as layers
from vfm.probes import bank
from llmenc.abilities.common import ABILITIES, Feats
from vfm.common import LAB, PROBES

OUT = LAB / "mllm" / "scaled"
TESTS = {"masks": ("video_davis", "jf"), "objects": ("instances", "auroc_matched")}


def standard(x: torch.Tensor, over: tuple[int, ...]) -> torch.Tensor:
    x = x.float()
    return (x - x.mean(over, keepdim=True)) / x.std(over, keepdim=True).clamp_min(1e-6)


class Scaled(Feats):
    def __call__(self, frames):
        return {name: standard(x, (1, 2)) for name, x in super().__call__(frames).items()}


class ScaledTap:
    """layers.Tapped with standardized blocks, for bank.spair."""

    def __init__(self, tapped):
        self.__dict__["inner"] = tapped

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __setattr__(self, name, value):
        setattr(self.inner, name, value)

    def __call__(self, frames):
        stream, final = self.inner(frames)  # (B, L, rows, cols, C), (B, rows, cols, C)
        return standard(stream, (2, 3)), standard(final, (1, 2))


def show() -> None:
    for key in sorted(p.name for p in OUT.iterdir() if p.is_dir()):
        for test, (file, name) in TESTS.items():
            if (OUT / key / f"{file}.json").exists():
                new = json.loads((OUT / key / f"{file}.json").read_text())["scores"][name]
                old = json.loads((ABILITIES / key / f"{file}.json").read_text())["scores"][name]
                print(f"{key:18s}{test:10s}" + "  ".join(f"{d} {old[d]:.3f}/{v:.3f}" for d, v in new.items() if d in old))
        path = OUT / key / "spair.json"
        if path.exists():
            new, old = json.loads(path.read_text()), json.loads((PROBES / "bank" / key / "spair.json").read_text())
            for title, d in (("as they are", old), ("scaled", new)):
                pck = d.get("pck_centred") or d["pck_centered"]
                best = max(range(len(pck)), key=pck.__getitem__)
                print(f"{key:18s}keypoints {title:12s} best {pck[best]:.3f} at {best + 1} of {len(pck)}, last {pck[-1]:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("key")
    parser.add_argument("--only", nargs="+", default=["masks", "objects", "keypoints"], choices=["masks", "objects", "keypoints"])
    args = parser.parse_args()
    if args.key == "show":
        show()
        return
    (OUT / args.key).mkdir(parents=True, exist_ok=True)
    if set(args.only) & set(TESTS):
        feats = Scaled(args.key, "cuda")
        if "masks" in args.only:
            video.run_davis(args.key, feats, OUT, False, None)
        if "objects" in args.only:
            instances.ABILITIES = OUT
            instances.run(args.key, feats=feats)
        del feats
        torch.cuda.empty_cache()
    path = OUT / args.key / "spair.json"
    if "keypoints" in args.only and not path.exists():
        with torch.inference_mode():
            path.write_text(json.dumps(bank.spair(ScaledTap(layers.load(args.key, "cuda")), "cuda")) + "\n")
        print(f"[{args.key}] keypoints written", flush=True)


if __name__ == "__main__":
    main()
