"""What rescaled channels change in the viewpoint test: reads lab/mllm/views-fix/*.npz (llmenc.abilities.views_repaired).

    python -m llmenc.abilities.views_repaired_facts

For every encoder the best of its depths with the tokens as they are (centered) and with every channel divided by its standard
deviation over the pair (scaled); then the calls against DINOv3, SigLIP 2 So400m/16 and the public start, both sides treated the
same way. Paired bootstrap over the 59 viewpoint scenes, 10,000 draws, the best depth chosen again in every draw. CPU only.
"""

from __future__ import annotations

import numpy as np

from vfm.common import LAB
from llmenc.decoders.depth_facts import public_starts

FIX = LAB / "mllm" / "views-fix"
WAYS = ("centered", "scaled")


def main() -> None:
    share, depths = {}, {}
    for path in sorted(FIX.glob("*.npz")):
        with np.load(path) as z:
            names = [str(v) for v in z["variants"]]
            share[path.stem] = {w: z["share"][:, :, names.index(w)] for w in WAYS}
            share[path.stem]["any"] = z["share"].reshape(len(z["share"]), -1)
            depths[path.stem] = [str(d) for d in z["depths"]]
    scenes = len(next(iter(share.values()))["scaled"])
    draws = np.random.default_rng(0).integers(0, scenes, (10_000, scenes))
    best = {k: {w: v[w][draws].mean(1).max(1) for w in WAYS} for k, v in share.items()}
    gains = {}
    print(f"{'':20s}{'as they are':>16s}{'scaled':>14s}   gain at each depth")
    for key, v in share.items():
        a, b = v["centered"].mean(0), v["scaled"].mean(0)
        gains[key] = b.max() - a.max()
        print(f"{key:20s}{a.max():10.3f} {depths[key][a.argmax()]:>5s}{b.max():9.3f} {depths[key][b.argmax()]:>4s}   "
              + " ".join(f"{d}{g:+.3f}" for d, g in zip(depths[key], b - a)))
    roots = public_starts()
    for title, other in (("DINOv3", lambda k: "dinov3"), ("SigLIP 2", lambda k: "siglip2-512"), ("the public start", roots.get)):
        for way in WAYS:
            calls = {"better": [], "even": [], "worse": []}
            for key in share:
                if other(key) not in share or other(key) == key or (title != "the public start" and key in set(roots.values())):
                    continue
                low, high = np.percentile(best[key][way] - best[other(key)][way], [2.5, 97.5])
                d = share[key][way].mean(0).max() - share[other(key)][way].mean(0).max()
                calls["better" if low > 0 else "worse" if high < 0 else "even"].append(f"{key} {d:+.3f} [{low:+.3f}, {high:+.3f}]")
            print(f"\nagainst {title}, {way}: " + ", ".join(f"{len(v)} {k}" for k, v in calls.items()))
            for k, v in calls.items():
                for entry in v:
                    print(f"  {k:7s}{entry}")


if __name__ == "__main__":
    main()
