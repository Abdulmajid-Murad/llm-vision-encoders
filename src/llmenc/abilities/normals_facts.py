"""Surface normals at finer depths: each encoder against SigLIP 2 and DINOv3, and against the public checkpoint it came from,
at the best block and after the last one.

    python -m llmenc.abilities.normals_facts

Reads abilities/<key>/normals.npz (six depths) and mllm/finer/<key>/normals.npz (every second block; every third in the
giants). Paired bootstrap over the 654 test frames, 10,000 draws, the best block chosen again in every draw.
"""

from __future__ import annotations

import json
from statistics import median

import numpy as np

from vfm.common import LAB
from llmenc.names import NO_START, START, root

DRAWS = 10_000
PUBLIC = ["siglip2-512", "siglip2-l-512", "siglip2-p14-384", "siglip2-g384", "siglip", "pe-core", "rice-vit-l", "internvit-300m"]


def load(key: str):
    """(frames, blocks) error sums over the tokens, tokens per frame, block numbers, column of the last block, number of blocks."""
    six, fine = LAB / "abilities" / key, LAB / "mllm" / "finer" / key
    a, b = json.loads((six / "normals.json").read_text()), json.loads((fine / "normals.json").read_text())
    with np.load(six / "normals.npz") as y, np.load(fine / "normals.npz") as z:
        assert (y["count"] == z["count"]).all()
        cols, blocks, places = [], [], {}
        for d, folder, stored in ((a, y, a["columns"]), (b, z, b["columns"])):
            at = {x["name"]: x["block"] for x in d["depths"]}
            for i, name in enumerate(stored):
                block = at.get(name)
                if name in ("constant", "out") or block is None or block in blocks:
                    continue
                places[name] = len(cols)
                cols.append(folder["err_sum"][:, i])
                blocks.append(block)
        return np.stack(cols, 1), y["count"], blocks, places["q4"], a["blocks"]


def main() -> None:
    mllm = list(dict.fromkeys([*START, *NO_START]))
    data = {k: load(k) for k in dict.fromkeys(["dinov3", *PUBLIC, *mllm])}
    n = len(data["dinov3"][1])
    weights = np.random.default_rng(0).multinomial(n, np.full(n, 1 / n), size=DRAWS).astype(np.float32)
    draws, point = {}, {}
    for k, (err, count, blocks, last, depth) in data.items():
        boot = weights @ err.astype(np.float32) / (weights @ count.astype(np.float32))[:, None]
        mean = err.sum(0) / count.sum()
        draws[k], point[k] = (boot.min(1), boot[:, last]), (mean.min(), mean[last])
        print(f"{k:18s} best {mean.min():6.2f} at block {blocks[int(mean.argmin())]:2d} of {depth}, last block {mean[last]:6.2f} (block {blocks[last]})")
    for name, group in (("LLM encoders", mllm), ("public", PUBLIC)):
        print(f"{name}: best at {median(sorted(data[k][2][int((data[k][0].sum(0)).argmin())] / data[k][4] for k in group)):.2f} of the depth; the last block costs {median(100 * (point[k][1] / point[k][0] - 1) for k in group):.0f}%")

    def compare(key: str, ref: str, place: int):
        d = draws[key][place] - draws[ref][place]
        low, high = np.percentile(d, [2.5, 97.5])
        return point[key][place] - point[ref][place], low, high, "better" if high < 0 else "worse" if low > 0 else "level"

    for ref in ("siglip2-512", "dinov3"):
        calls = {k: compare(k, ref, 0) for k in mllm}
        print(f"\nbest against {ref}:", {c: [k for k in mllm if calls[k][3] == c] for c in ("better", "level", "worse")})
        for k in sorted(mllm, key=lambda k: calls[k][0])[:6]:
            print(f"   {k:18s} {calls[k][0]:+.2f} [{calls[k][1]:+.2f}, {calls[k][2]:+.2f}] {calls[k][3]}")
    for place, name in ((0, "best against best"), (1, "last block against last block")):
        calls = {k: compare(k, root(k), place) for k in START}
        print(f"\nagainst the start, {name}:", {c: sum(v[3] == c for v in calls.values()) for c in ("better", "level", "worse")})
        for k in sorted(START, key=lambda k: calls[k][0]):
            print(f"   {k:18s} {calls[k][0]:+.2f} [{calls[k][1]:+.2f}, {calls[k][2]:+.2f}] {calls[k][3]}  ({root(k)})")


if __name__ == "__main__":
    main()
