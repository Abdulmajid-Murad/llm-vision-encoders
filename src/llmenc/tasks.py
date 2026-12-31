"""Every vision task of the post seen from the user's side: DINOv3, the public image-text checkpoints,
and the encoders taken out of multimodal models, each at its own best depth.

    python -m llmenc.tasks [--samples 2000]      prints the board, writes lab/mllm/tasks.json

Per task: the score of every encoder; the best encoder of each group; and for every multimodal encoder the paired
difference to DINOv3 and to SigLIP 2 So400m/16 (the bootstrap of llmenc.abilities.table, the depth chosen again in every draw).
Encoders scored on a shorter set (fewer videos or categories) are compared on the units both have and are listed, but
the best of a group is taken over encoders with the full set only. The probes and the decoder have no interval.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from statistics import median

from llmenc.abilities.table import TESTS, compare, load
from vfm.common import LAB
from llmenc.facts import ability_table
from llmenc.names import NAMES, NO_START, START

MLLM = [k for k in dict.fromkeys([*START, *NO_START]) if k != "pe-lang"] + ["pe-lang"]
PUBLIC = ["siglip2-512", "siglip2-l-512", "siglip2-p14-384", "siglip2-g384", "siglip", "pe-core", "rice-vit-l", "internvit-300m"]
SKIP = {"edges"}  # an untrained network does as well on them
AGAINST = ("dinov3", "siglip2-512")


def probes() -> dict:
    """The three probes of the second post (from the ability table) and the mask decoder."""
    out = {}
    names = {"semantic": "linear segmentation (mIoU)", "depth": "linear depth (RMSE, m)", "spair": "keypoints across objects (PCK)"}
    for test in ability_table()["tests"]:
        metric = test["metrics"][test["primary"]]
        if test["file"] == "depth-decoder":  # one of the two trained readouts, with intervals
            entry = {"file": test["file"], "higher": False, "scores": {k: {"value": c["best"]["value"], "depth": c["best"]["depth"]}
                     for k, c in metric["encoders"].items() if k in {"dinov3", *PUBLIC, *MLLM}}, "against": {}}
            for other in AGAINST:
                entry["against"][other] = {k: {f: metric["lines"][f"{other} -> {k}"]["best"][f] for f in ("difference", "low", "high", "called", "better")}
                                           for k in MLLM if f"{other} -> {k}" in metric["lines"]}
            out["depth, small decoder (RMSE, m)"] = entry
        if test["file"] not in names:
            continue
        out[names[test["file"]]] = {"file": test["file"], "higher": metric["higher_is_better"], "scores": {
            k: {"value": c["best"]["value"], "depth": c["best"]["depth"], "out": c.get("out", {}).get("value")}
            for k, c in metric["encoders"].items() if "best" in c and k in {"dinov3", *PUBLIC, *MLLM}}}
    scores = {}
    for key in ["dinov3", *PUBLIC, *MLLM]:
        path = LAB / "seg" / key / "result.json"
        if path.exists():
            scores[key] = {"value": json.loads(path.read_text())["miou"]}
    out["segmentation, frozen under a mask decoder (mIoU)"] = {"file": "decoder", "higher": True, "scores": scores}
    return out


def percent(entry: dict, key: str, other: str, depth: str = "value") -> float:
    """Change of a score against another encoder's, in percent of the other's; positive is better."""
    floor = 0.5 if entry["file"] == "instances" else 0.0
    a, b = entry["scores"][other]["value"], entry["scores"][key][depth]
    return (1 if entry["higher"] else -1) * 100 * (b - a) / abs(a - floor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, default=2000)
    args = parser.parse_args()
    board = probes()
    table = json.loads((LAB / "abilities" / "table.json").read_text())
    for label, folder, name, metric in TESTS:
        if name in SKIP:
            continue
        cells = next(t for t in table["tests"] if t["label"] == label)["metrics"][metric]
        full = cells["encoders"]["dinov3"]["units"]
        entry = {"file": name, "higher": cells["higher_is_better"], "scores": {}, "against": {}}
        for key in ["dinov3", *PUBLIC, *MLLM, "untrained"]:
            cell = cells["encoders"].get(key)
            if cell is None or "best" not in cell:
                continue
            entry["scores"][key] = {"value": cell["best"]["value"], "depth": cell["best"]["depth"], "out": cell.get("out", {}).get("value"),
                                    "full": cell["units"] == full}
        for other in AGAINST:
            base = load(folder, other, name)
            for key in MLLM:
                mine = load(folder, key, name)
                if mine is not None and key in entry["scores"]:
                    c = compare(base, mine, metric, args.samples)["best"]
                    entry["against"].setdefault(other, {})[key] = {k: c[k] for k in ("difference", "low", "high", "called", "better")}
        board[label] = entry
    for entry in board.values():
        for other in AGAINST:
            entry.setdefault("percent", {})[other] = {k: percent(entry, k, other) for k in entry["scores"] if k != "untrained"}
        entry["output_loss"] = {k: percent(entry, k, k, "out") for k, c in entry["scores"].items() if c.get("out") is not None and k != "untrained"}
    (LAB / "mllm" / "tasks.json").write_text(json.dumps(board, indent=1))
    for label, entry in board.items():
        scores, sign = entry["scores"], 1 if entry["higher"] else -1
        best = lambda keys: max((k for k in keys if k in scores and scores[k].get("full", True)), key=lambda k: sign * scores[k]["value"], default=None)  # noqa: B023, E731
        a, b = best(PUBLIC), best(MLLM)
        text = "  ".join(f"{who} {NAMES.get(k, k)} {scores[k]['value']:.3f}" for who, k in (("DINOv3:", "dinov3"), ("public:", a), ("multimodal:", b)) if k)
        print(f"\n{label} ({'higher' if entry['higher'] else 'lower'} is better)\n  {text}")
        ranked = sorted((k for k in MLLM if k in scores), key=lambda k: -sign * scores[k]["value"])
        print("  " + ", ".join(f"{NAMES.get(k, k)} {scores[k]['value']:.3f}{'' if scores[k].get('full', True) else '*'}" for k in ranked))
        for other in AGAINST:
            rows = entry.get("against", {}).get(other)
            if rows:
                up = [NAMES.get(k, k) for k, c in rows.items() if c["called"] and c["better"]]
                down = [k for k, c in rows.items() if c["called"] and not c["better"]]
                print(f"  against {NAMES.get(other, other)}: better {len(up)} ({', '.join(up)}), worse {len(down)}, no call {len(rows) - len(up) - len(down)}")
            else:
                ahead = [NAMES.get(k, k) for k in ranked if sign * (scores[k]["value"] - scores[other]["value"]) > 0]
                print(f"  above {NAMES.get(other, other)} (no interval): {len(ahead)} of {len(ranked)} ({', '.join(ahead)})")

    print("\n== depth: where the best of the banked depths lies, over the ability tests, and what the output costs (median % of the best)")
    for group, keys in (("multimodal", MLLM), ("public", PUBLIC), ("DINOv3", ["dinov3"])):
        cells = [(e["file"], k, e["scores"][k]) for e in board.values() for k in keys if k in e["scores"] and e["scores"][k].get("depth")]
        where = Counter("finer" if c["depth"][0] == "b" and c["depth"] != "best" else c["depth"]
                        for f, _, c in cells if f not in ("semantic", "depth", "spair", "depth-decoder"))
        print(f"  {group}: {dict(where)}")
        for label, e in board.items():
            loss = [v for k, v in e["output_loss"].items() if k in keys]
            if loss:
                print(f"    {label:52s} median {median(loss):+6.1f}%  worst {min(loss):+6.1f}%  within 2%: {sum(v > -2 for v in loss)} of {len(loss)}")


if __name__ == "__main__":
    main()
