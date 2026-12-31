"""Two tables of the post: what reading at one fixed place costs, and how many encoders got better or worse than their start.

    python -m llmenc.abilities.fixed_depth

Cost: how far an encoder's score at a quarter, half, three quarters or all of its depth, or at the output after the final norm, is
from its own best score, in percent of that; the median over the 23 LLM encoders and, for comparison, over the public
checkpoints and for DINOv3. A few tokens with huge norms can spoil a linear probe at the late blocks, so where the probe on whitened
features (llmenc.probes.whitened) scores higher at a block, that score counts.

Better or worse: each encoder against the checkpoint it started from, both at their best; level when the 95% interval of the
difference includes zero (llmenc.abilities.table). The two rows with rescaled channels are printed by
llmenc.abilities.views_finer_facts and llmenc.abilities.points_facts. Reads results only, no GPU.
"""

from __future__ import annotations

import json
from statistics import median

from llmenc.facts import ability_table
from llmenc.names import NO_START, START, root
from llmenc.probes.whitened import OUT as WHITENED
from llmenc.tasks import PUBLIC, SKIP

LLM = list(dict.fromkeys([*START, *NO_START]))
PLACES = {"q1": "a quarter", "q2": "halfway", "q3": "3 quarters", "q4": "last layer", "out": "output"}


def whitened(key: str, field: str, depth: int, higher: bool) -> dict:
    """The best score of the whitened probes at each place, for the two probes that have this control."""
    path = WHITENED / f"{key}.json"
    if not path.exists():
        return {}
    rows = {row["place"]: row[field] for row in json.loads(path.read_text())["rows"] if field in row}
    names = {f"q{q}": f"block {round(depth * q / 4)}" for q in range(1, 5)} | {"out": "output"}
    return {place: (max if higher else min)(rows[name]) for place, name in names.items() if name in rows}


def cost(test: dict, key: str) -> dict | None:
    """Percent of its best score that an encoder loses at each place."""
    metric = test["metrics"][test["primary"]]
    cell, higher = metric["encoders"].get(key), metric["higher_is_better"]
    if not cell or "best" not in cell or "by_depth" not in cell:
        return None
    best, floor = cell["best"]["value"], 0.5 if test["file"] == "instances" else 0.0  # an AUROC counts from chance
    at = {place: c["value"] for place, c in cell["by_depth"].items()}
    if "out" in cell:
        at["out"] = cell["out"]["value"]
    if test["file"] in ("semantic", "depth"):
        depth = json.loads((WHITENED.parent / "results" / f"{key}.json").read_text())["depth"]
        for place, score in whitened(key, test["primary"], depth, higher).items():
            at[place] = (max if higher else min)(at[place], score)
    return {place: 100 * ((best - at[place]) / (best - floor) if higher else (at[place] - best) / best) for place in PLACES if place in at}


def main() -> None:
    table = ability_table()
    if table is None:
        raise SystemExit("no lab/abilities/table.json yet: run python -m llmenc.abilities.table")
    tests = [t for t in table["tests"] if t["file"] not in SKIP]
    for title, keys in (("LLM encoders", LLM), ("public checkpoints", PUBLIC), ("DINOv3", ["dinov3"])):
        print(f"== {title}: percent of the best score lost at a fixed place, median (worst)")
        print(f"{'':48s}" + "".join(f"{name:>14s}" for name in PLACES.values()))
        for test in tests:
            costs = [c for key in keys if (c := cost(test, key))]
            if costs:
                cells = [[c[place] for c in costs if place in c] for place in PLACES]
                print(f"{test['label'][:46]:46s}{len(costs):2d}" + "".join(f"{median(c):7.0f} ({max(c):4.0f})" if c else " " * 14 for c in cells))
        print()
    print("== against the public start, each at its best: better, level, worse")
    for test in tests:
        lines = test["metrics"][test["primary"]]["lines"]
        found = [line["best"] for key in START if (line := lines.get(f"{root(key)} -> {key}"))]
        if test.get("probe"):  # no interval, so only the direction
            up = sum(line["better"] for line in found)
            print(f"{test['label'][:46]:48s}{up:3d}    {len(found) - up:3d}   (no interval)")
        else:
            up, down = (sum(line["called"] and line["better"] is side for line in found) for side in (True, False))
            print(f"{test['label'][:46]:48s}{up:3d} {len(found) - up - down:3d} {down:3d}")


if __name__ == "__main__":
    main()
