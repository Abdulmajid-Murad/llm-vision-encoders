"""Points through video and surface normals, read at every second block instead of six depths.

    python -m llmenc.abilities.finer points  KEY     TAP-Vid DAVIS (llmenc.abilities.points_rescaled), a quarter to three quarters -> mllm/points-depths/
    python -m llmenc.abilities.finer normals KEY     surface normals (llmenc.abilities.normals), an eighth to seven eighths   -> mllm/finer/<key>/normals.*
    python -m llmenc.abilities.finer late    KEY     points again, three quarters to the last block               -> mllm/points-depths/late/
    python -m llmenc.abilities.finer show

llmenc.abilities.views_finer showed why: matching under another viewpoint peaks at a third of the depth, between two of the six depths,
and the six gave the wrong sign for several encoders against their start. Depths are named b<block>, counted from 1.
"""

from __future__ import annotations

import argparse
import json

from llmenc.abilities import common
from llmenc.abilities import normals
from llmenc.abilities import points_rescaled
from vfm.common import LAB

NORMALS, POINTS = LAB / "mllm" / "finer", LAB / "mllm" / "points-depths"


class Finer(common.Feats):
    def __init__(self, key: str, device: str, low: float, high: float):
        super().__init__(key, device)
        step = 3 if self.depth > 36 else 2
        blocks = range(max(1, round(self.depth * low)) - 1, round(self.depth * high), step)
        self.plan, self.aliases = {f"b{b + 1}": b for b in blocks}, {}
        self.described = [{"name": name, "block": b + 1} for name, b in self.plan.items()]
        self.names = list(self.plan)
        self.tap(blocks)


def show() -> None:
    for path in sorted(POINTS.glob("*.json")):
        d = json.loads(path.read_text())
        print(f"points  {d['key']:18s}" + " ".join(f"{n}:{s['centered']:.1f}/{s['scaled']:.1f}" for n, s in d["scores"].items()))
    for path in sorted(NORMALS.glob("*/normals.json")):
        d = json.loads(path.read_text())
        print(f"normals {d['key']:18s}" + " ".join(f"{n}:{v:.2f}" for n, v in d["scores"]["mean_deg"].items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["points", "late", "normals", "show"])
    parser.add_argument("key", nargs="?")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.what == "show":
        show()
    elif args.what in ("points", "late"):
        low, high = (0.25, 0.75) if args.what == "points" else (0.8, 1.0)
        points_rescaled.OUT = POINTS if args.what == "points" else POINTS / "late"
        points_rescaled.Feats = lambda key, device: Finer(key, args.device, low, high)
        if args.limit or not (points_rescaled.OUT / f"{args.key}.json").exists():
            points_rescaled.run(args.key, args.limit)
    else:
        normals.ABILITIES = NORMALS
        normals.run(args.key, feats=Finer(args.key, args.device, 0.125, 0.875), limit=args.limit)


if __name__ == "__main__":
    main()
