"""Viewpoint matching with each encoder at its best of about ten blocks: reads lab/mllm/views-depths/*.npz (llmenc.abilities.views_finer).

    python -m llmenc.abilities.views_finer_facts

Best block with the tokens as they are and with rescaled channels, then the calls against DINOv3, SigLIP 2 So400m/16 and the public
start. Paired bootstrap over the 59 viewpoint scenes, 10,000 draws, the best block chosen again in every draw. CPU only.
"""

from __future__ import annotations

import numpy as np

from vfm.common import LAB
from llmenc.decoders.depth_facts import public_starts

FOLDER = LAB / "mllm" / "views-depths"
WAYS = ("as is", "scaled")


def main() -> None:
    share, blocks, depth = {}, {}, {}
    for path in sorted(FOLDER.glob("*.npz")):
        with np.load(path) as z:
            share[path.stem], blocks[path.stem], depth[path.stem] = z["share"], z["blocks"], int(z["depth"])
    draws = np.random.default_rng(0).integers(0, 59, (10_000, 59))
    best = {k: v[draws].mean(1).max(1) for k, v in share.items()}  # draws x ways
    top = {k: v.mean(0).max(0) for k, v in share.items()}
    for key in sorted(share, key=lambda k: -top[k][1]):
        at = share[key].mean(0).argmax(0)
        print(f"{key:18s}" + "   ".join(f"{w} {top[key][v]:.3f} at {blocks[key][at[v]]:2d}/{depth[key]} ({blocks[key][at[v]] / depth[key]:.2f})"
                                         for v, w in enumerate(WAYS)))
    roots = public_starts()
    for title, other in (("DINOv3", lambda k: "dinov3"), ("SigLIP 2", lambda k: "siglip2-512"), ("the public start", roots.get)):
        for v, way in enumerate(WAYS):
            calls = {"better": [], "even": [], "worse": []}
            for key in share:
                if other(key) not in share or other(key) == key or (title != "the public start" and key in set(roots.values())):
                    continue
                low, high = np.percentile(best[key][:, v] - best[other(key)][:, v], [2.5, 97.5])
                d = top[key][v] - top[other(key)][v]
                calls["better" if low > 0 else "worse" if high < 0 else "even"].append((d, f"{key} {d:+.3f} [{low:+.3f}, {high:+.3f}]"))
            print(f"\nagainst {title}, {way}: " + ", ".join(f"{len(c)} {k}" for k, c in calls.items()))
            for k, c in calls.items():
                print(f"  {k:7s}" + "; ".join(text for _, text in sorted(c, reverse=True)))


if __name__ == "__main__":
    main()
