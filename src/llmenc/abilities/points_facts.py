"""Points through video with each encoder at its best of every second block: reads lab/mllm/points-depths (llmenc.abilities.finer points).

    python -m llmenc.abilities.points_facts

Best block with the channels as they are (the mean taken off) and rescaled, then the calls against DINOv3, SigLIP 2 So400m/16 and the
public start. Paired bootstrap over the 30 TAP-Vid DAVIS videos, 10,000 draws, the best block
chosen again in every draw. CPU only.
"""

from __future__ import annotations

import numpy as np

from vfm.common import LAB
from llmenc.decoders.depth_facts import public_starts

FOLDER = LAB / "mllm" / "points-depths"
WAYS = ("as is", "scaled")


def main() -> None:
    share, blocks = {}, {}
    for path in sorted(FOLDER.glob("*.npz")):
        with np.load(path) as z:
            share[path.stem], blocks[path.stem] = z["share"] * 100, [int(n[1:]) for n in z["depths"]]
        late = FOLDER / "late" / path.name
        if late.exists():
            with np.load(late) as z:
                share[path.stem] = np.concatenate([share[path.stem], z["share"] * 100], 1)
                blocks[path.stem] += [int(n[1:]) for n in z["depths"]]
    draws = np.random.default_rng(0).integers(0, 30, (10_000, 30))
    best = {k: v[draws].mean(1).max(1) for k, v in share.items()}  # draws x ways
    top = {k: v.mean(0).max(0) for k, v in share.items()}
    for key in sorted(share, key=lambda k: -top[k][1]):
        at, last = share[key].mean(0).argmax(0), len(blocks[key]) - 1
        print(f"{key:18s}" + "   ".join(f"{w} {top[key][v]:.1f} at block {blocks[key][at[v]]:2d}{' (edge)' if at[v] in (0, last) else ''}"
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
                calls["better" if low > 0 else "worse" if high < 0 else "even"].append((d, f"{key} {d:+.1f} [{low:+.1f}, {high:+.1f}]"))
            print(f"\nagainst {title}, {way}: " + ", ".join(f"{len(c)} {k}" for k, c in calls.items()))
            for k, c in calls.items():
                print(f"  {k:7s}" + "; ".join(text for _, text in sorted(c, reverse=True)))


if __name__ == "__main__":
    main()
