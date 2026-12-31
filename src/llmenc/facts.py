"""Print the numbers of the post, from the results in lab/.

    python -m llmenc.facts [encoders family sameblock abilities tokens seg]      (no argument: all)

    encoders   the table of all encoders, as Markdown (data/encoders.json, and the two comparisons with the start)
    family     weights against the start: mean, first and last block of every encoder with a public start
    sameblock  tokens against the start at the same block
    abilities  the ability tests: the change along every line, as a Markdown table, and each encoder's values
    tokens     detail of a token's own patch, its place in the merger's block, variance along one direction, ranks
    seg        the mask decoders, with second seeds and per class

The tasks against DINOv3 and SigLIP 2 are printed by llmenc.tasks, the depth decoder by llmenc.decoders.depth_facts.
"""

from __future__ import annotations

import json
import re
import sys

import numpy as np

from vfm.common import LAB
from llmenc.names import ENCODERS, NAMES, NO_START, START, root
from llmenc.weights.compare import DRIFT

M = LAB / "mllm"


def _load(path):
    return json.loads(path.read_text()) if path.exists() else None


def cosine(key: str) -> np.ndarray | None:
    """Per block: cosine of the encoder's weights with its start's, mean of the four matrices."""
    if key not in DRIFT:
        return None
    d = _load(M / "weights" / "drift.{}.{}.json".format(*DRIFT[key]))
    return None if d is None else np.mean([d["cos"][m] for m in ("qkv", "proj", "fc1", "fc2")], axis=0)


def token_cosine(key: str) -> np.ndarray | None:
    """Per shared block: cosine of the encoder's tokens with those of the public checkpoint its line started from
    (llmenc.weights.same_layer), after subtracting each encoder's mean token, both without the tokens above three times the median norm."""
    r = _load(M / "sameblock" / f"{key}.{root(key)}.json") if key in START else None
    return None if r is None else np.array([b["cosine_usual"] for b in r["blocks"]])


ROOT_ORDER = ["siglip2-512", "siglip2-l-512", "siglip2-p14-384", "siglip2-g384", "siglip", "pe-core", "internvit-300m", "rice-vit-l"]
def encoders() -> None:
    """The table of all encoders: each public start, then the encoders trained from it; then those without one."""
    # maker, month, blocks and width are in the diagrams (diagrams/)
    print("| Encoder | Started from | Weights | Tokens | Patch | Merger | License |")
    print("| --- | --- | ---: | ---: | ---: | --- | --- |")

    def rank(key: str) -> tuple:
        if key == "dinov3":
            return (3, 0, 0, "")
        if key in NO_START:
            return (2, 0, 0, ENCODERS[key]["released"])
        cos = cosine(key)
        return (1, ROOT_ORDER.index(root(key)), key != root(key), 0 if cos is None else -float(cos.mean()))

    for key in sorted(ENCODERS, key=rank):
        r = ENCODERS[key]
        cos = cosine(key)
        weights = "" if cos is None else f"{cos.mean():.3f}"
        tokens = "" if (like := token_cosine(key)) is None else f"{like.mean():.2f}"
        if key in START:
            start = NAMES[START[key]]
        elif key in NO_START:
            start = r.get("start_note") or ("nothing (from scratch)" if r.get("from_scratch") else "not stated")
            start = start.split("; in the weights")[0].split("; frozen")[0].removeprefix("nothing public: ").removeprefix("nothing: ")
        elif key == "internvit-300m":  # its model card: trained with a next-token loss behind a 2x2 merger
            start = "a public checkpoint, itself trained with a language model"
        else:
            start = "a public checkpoint" if key != "dinov3" else "the reference"
        name = f"[{NAMES[key]}](https://huggingface.co/{r['repository']})"
        print(f"| {name} | {start} | {weights} | {tokens} | {r['patch']} px | {re.sub(r'(?<=[0-9])x(?=[0-9])', '×', r['merger'])} | {r['license']} |")


def family() -> None:
    print("== weights against the start: mean over the blocks, first block, last block, lowest block")
    for key in sorted(DRIFT, key=lambda k: -1 if cosine(k) is None else cosine(k).mean()):
        cos = cosine(key)
        if cos is not None:
            print(f"  {NAMES[key]:22s} from {NAMES[root(key)]:20s} mean {cos.mean():.4f}  first {cos[0]:.3f}  last {cos[-1]:.3f}  "
                  f"lowest {cos.min():.3f} (block {int(cos.argmin()) + 1} of {len(cos)})")


def tokens_against_start() -> None:
    """llmenc.weights.same_layer: the two encoders' tokens of the same patch at the same block."""
    print("== tokens against the start at the same block (cosine after subtracting each encoder's mean token; as they "
          "are in brackets): mean over the shared blocks, first block, halfway, last shared block; weights for comparison")
    rows = []
    for path in sorted((M / "sameblock").glob("*.*.json")):  # <key>.<base>.json; checks.json holds the two method checks
        r = json.loads(path.read_text())
        if r["key"] not in START:
            continue
        centered = np.array([b["cosine_usual"] for b in r["blocks"]])
        raw = np.array([b["cosine"] for b in r["blocks"]])
        weights = cosine(r["key"]) if DRIFT.get(r["key"], ("", ""))[1].startswith(r["base"]) else None
        rows.append((centered.mean(), r, centered, raw, weights))
    for _, r, centered, raw, weights in sorted(rows, key=lambda row: -row[0]):
        half = len(centered) // 2 - 1
        print(f"  {NAMES[r['key']]:18s} from {NAMES[r['base']]:20s} mean {centered.mean():.3f}  first {centered[0]:.3f} "
              f"({raw[0]:.3f})  halfway {centered[half]:.3f} ({raw[half]:.3f})  last {centered[-1]:.3f} ({raw[-1]:.3f})  "
              f"norm ratio at the last {r['blocks'][-1]['norm_ratio']:.2f}  grid {r['grid']}, blocks {r['depths']}"
              + ("" if weights is None else f"  | weights {weights.mean():.4f}"))


PROBE_TESTS = [  # (label, file, field of probes/results/<key>.json, higher is better)
    ("semantic segmentation, linear (mIoU)", "semantic", "miou", True),
    ("depth, linear (RMSE in meters)", "depth", "depth_rmse", False),
    ("keypoints across objects (PCK@0.1)", "spair", "spair", True),
]


def probe_tests(lines: list[tuple[str, str]]) -> list[dict]:
    """The three linear probes (vfm.probes) in the form of the ability table's tests.

    They were fitted once per block on fixed splits and keep no per-image
    scores, so they carry no interval: ``called`` is always False. "best" is the
    best of all blocks and the output.
    """
    tests = []
    for label, file, field, higher in PROBE_TESTS:
        encoders = {}
        for key in NAMES:
            r = _load(LAB / "probes" / "results" / f"{key}.json")
            if r is None:
                continue
            if field == "spair":
                sp = r["spair"]
                blocks = sp.get("pck_centered", sp.get("pck_centred"))
                out = sp.get("pck_output_centered", sp.get("pck_output_centred"))
            else:
                blocks, out = r[field], r["combos"]["output"].get(field)
            depth = len(blocks)
            named = {f"block {i + 1}": float(v) for i, v in enumerate(blocks)}
            if out is not None:
                named["out"] = float(out)
            best = (max if higher else min)(named, key=named.get)
            cell = {"units": None, "best": {"value": named[best], "depth": best, "low": None, "high": None},
                    "by_depth": {f"q{q + 1}": {"value": float(blocks[round(depth * (q + 1) / 4) - 1])} for q in range(4)}}
            cell["out"] = {"value": float(out if out is not None else blocks[-1])}
            cell["by_depth"]["out"] = cell["out"]
            encoders[key] = cell
        compared = {}
        for start, after in lines:
            if start in encoders and after in encoders:
                entry = {}
                for which in ("best", "out"):
                    a, b = encoders[start][which]["value"], encoders[after][which]["value"]
                    entry[which] = {"start": a, "descendant": b, "difference": b - a, "low": None, "high": None, "called": False,
                                    "better": (b > a) == higher}
                compared[f"{start} -> {after}"] = entry
        tests.append({"label": label, "file": file, "primary": field, "probe": True,
                      "metrics": {field: {"higher_is_better": higher, "baselines": {}, "encoders": encoders, "lines": compared}}})
    return tests


def depth_decoder_test(lines: list[tuple[str, str]]) -> dict:
    """Depth with the small convolutional decoder (llmenc.decoders.depth) in the form of the ability table's tests.

    "best" is the block with the lowest error on the held-out fifth of the training frames, "out" is left out (not read). The
    intervals are the bootstrap over the 654 test frames of llmenc.decoders.depth_facts.
    """
    from llmenc.decoders import depth_facts as D

    chosen, encoders, compared = {}, {}, {}
    for path in sorted((D.DECODER / "depths").glob("*.json")):
        found = D.places(path.stem)
        label = min(found, key=lambda k: found[k][0])
        chosen[path.stem] = (label, found[label][1])
        encoders[path.stem] = {"units": 654, "best": {"value": float(np.sqrt(found[label][1].mean())), "depth": label, "low": None, "high": None}}
    pairs = dict.fromkeys(lines + [(ref, key) for ref in ("dinov3", "siglip2-512") for key in chosen if key != ref])
    for start, after in pairs:
        if start in chosen and after in chosen:
            d, low, high = D.compare(chosen[after][1], chosen[start][1])
            compared[f"{start} -> {after}"] = {"units": 654, "best": {
                "start": encoders[start]["best"]["value"], "descendant": encoders[after]["best"]["value"], "difference": d, "low": low, "high": high,
                "called": low > 0 or high < 0, "better": (d < 0) if low > 0 or high < 0 else None}}
    return {"label": "depth, small decoder (RMSE in meters)", "file": "depth-decoder", "primary": "rmse",
            "metrics": {"rmse": {"higher_is_better": False, "baselines": {}, "encoders": encoders, "lines": compared}}}


def ability_table() -> dict | None:
    """abilities/table.json (llmenc.abilities.table) with the three linear probes and the depth decoder as its first rows."""
    table = _load(LAB / "abilities" / "table.json")
    if table is None:
        return None
    lines = [tuple(pair) for pair in table["lines"]]
    table["tests"] = probe_tests(lines) + [depth_decoder_test(lines)] + table["tests"]
    return table


def abilities() -> None:
    table = ability_table()
    if table is None:
        return
    print(f"== ability tests (table of {table['generated']})")
    lines = [tuple(pair) for pair in table["lines"]]
    for depth in ("best", "out"):
        have = [pair for pair in lines if any(f"{pair[0]} -> {pair[1]}" in t["metrics"][t["primary"]]["lines"] for t in table["tests"])]
        print(f"\n-- change from the start to the descendant, {'each at its best depth' if depth == 'best' else 'both at the output'}"
              " (bold: the 95% interval excludes zero; the first three rows are the linear probes of vfm.probes, "
              "which have no interval)\n")
        print("| Ability | " + " | ".join(f"{NAMES.get(a, a)} → {NAMES.get(b, b)}" for a, b in have) + " |")
        print("| --- | " + " | ".join("---:" for _ in have) + " |")
        for test in table["tests"]:
            metric = test["metrics"][test["primary"]]
            cells = []
            for a, b in have:
                line = metric["lines"].get(f"{a} -> {b}")
                if line is None or depth not in line:
                    cells.append("")
                    continue
                d = line[depth]
                text = f"{d['difference']:+.3g}"
                cells.append(f"**{text} {'better' if d['better'] else 'worse'}**" if d["called"] else text)
            print(f"| {test['label']} | " + " | ".join(cells) + " |")
    print("\n-- every encoder: best depth (value, depth), output")
    for test in table["tests"]:
        metric = test["metrics"][test["primary"]]
        print(f"  {test['label']}; no network: {metric.get('baselines')}")
        for key, cell in metric["encoders"].items():
            if "best" in cell:
                out = cell.get("out", {}).get("value")
                interval = ("no interval" if cell["best"]["low"] is None
                            else f"{cell['best']['low']:.4g} to {cell['best']['high']:.4g}")
                print(f"    {NAMES.get(key, key):22s} best {cell['best']['value']:.4g} ({cell['best']['depth']}, {interval})"
                      f"  out {out if out is None else format(out, '.4g')}  units {cell['units']}")


def tokens() -> None:
    print("== own-patch detail (share of variance read from the token): half depth, last block, output; and block mate / across")
    for path in sorted((M / "lattice").glob("*.json")):
        if path.name.endswith(".code.json") or ".blocks" in path.name:
            continue
        r = json.loads(path.read_text())
        d = [x["detail"] for x in r["natural"]]
        print(f"  {NAMES.get(r['key'], r['key']):22s} own {d[0]['own']:.3f} {d[1]['own']:.3f} {d[2]['own']:.3f}   "
              f"mate {d[1]['inside']:.3f} across {d[1]['across']:.3f} (last block)")
    print("== place in the merger block: recall of a linear readout at the two banked depths (chance 0.25 / 0.111), "
          "share of variance between the place means at the last block")
    for path in sorted((M / "lattice").glob("*.code.json")):
        r = json.loads(path.read_text())
        row = f"  {NAMES.get(r['key'], r['key']):22s}"
        for period in (2, 3):
            row += f" {period}x{period}: " + " / ".join(f"{d[f'period{period}']['accuracy']:.3f}" for d in r["depths"])
            row += f" (variance {r['depths'][-1][f'period{period}']['share']:.4f})"
        print(row + ("" if "scaled_down" in r["depths"][-1] else "   [old readout]"))
    print("== the same after the encoder's final norm (what its merger reads): readout at the merger's period, variance "
          "between the place means, share of tokens above three times the median norm before and after the norm, "
          "largest share of the high-norm tokens at one place of the block")
    for path in sorted((M / "lattice").glob("*.code.json")):
        r = json.loads(path.read_text())
        if "output" not in r:
            continue
        o, raw = r["output"], r["depths"][-1]
        row = f"  {NAMES.get(r['key'], r['key']):22s}"
        if o is None:
            print(row + f" no final norm; high-norm {raw['scaled_down']:.3f}")
            continue
        row += f" {o['norm']:24s}"
        for period in (2, 3):
            at = o[f"period{period}"].get("high_norm_at_one_place")
            row += (f" {period}x{period}: {raw[f'period{period}']['accuracy']:.3f} -> {o[f'period{period}']['accuracy']:.3f}, variance "
                    f"{raw[f'period{period}']['share']:.4f} -> {o[f'period{period}']['share']:.4f}"
                    + ("" if at is None else f", at one place {at:.2f}") + ";")
        print(row + f" high-norm {raw['scaled_down']:.3f} -> {o['scaled_down']:.3f}")
    print("== share of the variance along the first principal component: tokens as they are / their centered directions; "
          "three quarters of the depth, last block, after the final norm")
    for path in sorted((M / "lattice").glob("*.code.json")):
        r = json.loads(path.read_text())
        if "first_component" not in r["depths"][-1]:
            continue
        cells = [d["first_component"] for d in r["depths"]] + ([r["output"]["first_component"]] if r.get("output") else [])
        print(f"  {NAMES.get(r['key'], r['key']):22s} " + "   ".join(f"{c['as_is']:.3f} / {c['unit']:.3f}" for c in cells)
              + ("" if r.get("output") else "   (no final norm)")
              + ("" if "unit_channels_for_90" not in cells[0] else "    channels holding 90% of the direction (of the unit tokens): "
                 + ", ".join(str(c["unit_channels_for_90"]) for c in cells) + f" of {r.get('width', '?')}"))
    for field, title in (("median_norm_by_place", "median norm of the tokens at each place of the merger's block, over the median of all"),
                         ("class_readout_by_place", "accuracy of a class readout fitted and scored at one place of the merger's block")):
        print(f"== {title}: three quarters of the depth | last block -> after the final norm")
        for path in sorted((M / "lattice").glob("*.code.json")):
            r = json.loads(path.read_text())
            period = 3 if r["key"] in ("gemma4-31b", "deepseek-v41") else 2
            if field not in r["depths"][-1][f"period{period}"]:
                continue
            row = f"  {NAMES.get(r['key'], r['key']):22s} " + " | ".join(" ".join(f"{v:.2f}" for v in d[f"period{period}"][field]) for d in r["depths"])
            if r.get("output"):
                row += "  ->  " + " ".join(f"{v:.2f}" for v in r["output"][f"period{period}"][field])
            print(row)
    print("== effective rank of the tokens (participation ratio of the variance, ordinary tokens): best block, three quarters "
          "of the depth, the last three blocks; then the share of high-norm tokens in the last three blocks (vfm.probes.fit)")
    for key in NAMES:
        r = _load(LAB / "probes" / "results" / f"{key}.json")
        if r is None:
            continue
        rank, high = r["effective_rank"], r["outlier_share"]
        print(f"  {NAMES[key]:22s} best {max(rank):6.1f}  three quarters {rank[round(0.75 * len(rank)) - 1]:6.1f}  last three "
              + " ".join(f"{v:6.1f}" for v in rank[-3:]) + "   high-norm " + " ".join(f"{v:.3f}" for v in high[-3:]))


def seg() -> None:
    print("== PMT decoders (ADE20K validation, quarter schedule)")
    results = {f.parent.name: json.loads(f.read_text()) for f in sorted((LAB / "seg").glob("*/result.json"))}
    for tag, r in results.items():
        base = tag.replace("-seed1", "").replace("-raw", "")
        start = results.get(root(base)) if base in START else None
        change = "" if start is None or tag != base else f"  change from {NAMES[root(base)]}: {r['miou'] - start['miou']:+.2f}"
        print(f"  {tag:22s} mIoU {r['miou']:.2f}  steps {r.get('steps', '-')}{change}")
    for tag in results:
        if tag.endswith("-seed1") and tag[:-6] in results:
            a, b = results[tag[:-6]]["miou"], results[tag]["miou"]
            print(f"  two seeds of {tag[:-6]}: {a:.2f} and {b:.2f}, mean {(a + b) / 2:.2f}, apart {abs(a - b):.2f}")

    # Per class (the 150 ADE20K classes; a class absent from the 2,000 images has no IoU): on how many is the second
    # encoder lower. The seed pairs say how many a rerun alone moves down.
    def iou(tag):
        return np.array([np.nan if v is None else v for v in results[tag]["iou"]], dtype=float)

    def compare(before, after):
        d = iou(after) - iou(before)
        ok = ~np.isnan(d)
        print(f"  {after:20s} vs {before:16s} {results[after]['miou'] - results[before]['miou']:+6.2f} mIoU, lower on "
              f"{int(np.sum(d[ok] < 0)):3d} of {int(ok.sum())} classes, median class {np.median(d[ok]):+.2f}")

    print("== PMT per class: each encoder trained with a language model against the public root of its line")
    for tag in results:
        if tag in START and root(tag) in results:
            compare(root(tag), tag)
    print("== PMT per class: the encoders with no public start against the contrastive starts")
    for tag in [t for t in NO_START if t in results]:
        for start in ("siglip2-512", "siglip2-p14-384", "siglip"):
            if start in results:
                compare(start, tag)
    print("== PMT per class: second seeds")
    for tag in results:
        if tag.endswith("-seed1") and tag[:-6] in results:
            compare(tag[:-6], tag)


SECTIONS = {"encoders": encoders, "family": family, "sameblock": tokens_against_start, "abilities": abilities, "tokens": tokens, "seg": seg}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(SECTIONS):
        SECTIONS[name]()
