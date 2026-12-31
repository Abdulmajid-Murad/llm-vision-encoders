"""The numbers of the visual-ability tests: every encoder at every depth, and every line of encoders, with intervals.

    python -m llmenc.abilities.table [--samples 2000] [--all-metrics] [--markdown]

Reads ``lab/abilities/<key>/<test>.json`` and ``.npz`` (and
``lab/anomaly/<key>/``), prints one block per test, and writes
``lab/abilities/table.json``, the one file the charts and the post's table read.

Depths. ``q1`` to ``q4`` are the blocks at the four quarters of the depth,
``best`` the block with the best semantic probe, ``out`` the output after the
final norm. For every line (a start and an encoder trained further from it,
directly or through another encoder) and every test, two comparisons:

    best   each encoder at its own best depth among these
    out    both at their output

Intervals. A bootstrap over the units of a test (images, videos, scenes or
categories; 2,000 draws, seed 0) gives a 95% percentile interval for every
number, and a paired one (the same draw for both encoders) for "descendant
minus start". For ``best`` the depth is chosen again inside every draw, so the
interval includes the choice. A change is called only if its interval excludes
zero (``called``), and ``better`` says in which direction, since for some
scores lower is better. With 12 or 15 categories (defects) or 30 videos the
intervals are wide. Where two encoders were scored on different sets of units
(an encoder with the short set of tests has 15 DAVIS sequences and 9 defect
categories), they are compared on the units both have (``units`` in the cell).

``table.json``:

    lines      [[start, descendant], ...]
    tests[]    label, file, primary (the headline metric), metrics{}
    metrics{}  higher_is_better; baselines{} (what needs no network: a constant, position alone, ...);
               encoders{key} -> units, best{value, depth, low, high}, out{value, low, high},
                                by_depth{depth -> value, low, high, block}, columns{} (edges: every block);
               lines{"start -> descendant"} -> units, best{start, descendant, difference, low, high, called,
                                better, start_depth, descendant_depth}, out{...}
    missing    which results an encoder does not have yet

Finer depths. Matching under another viewpoint, points through video and surface
normals were read again at about every second block (``llmenc.abilities.views_finer``,
``llmenc.abilities.views_repaired``, ``llmenc.abilities.finer``), because the first peaks between two of
the six depths. Where those files exist, ``Finer`` adds their blocks (``b9``: the
ninth) to the primary metric of the test, for the best depth and the lines alike.

The untrained baseline is the encoder ``untrained``. Lines and encoders come
from ``data/encoders.json`` (``key`` and ``start_key``).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from llmenc.abilities.common import ABILITIES, ANOMALY, UNTRAINED
from llmenc.names import ENCODERS
from vfm.common import LAB

DEPTHS = ["q1", "q2", "q3", "q4", "best", "out"]
# (label, folder, file, primary metric)
TESTS = [
    ("surface normals (mean error, degrees)", ABILITIES, "normals", "mean_deg"),
    ("separate objects (AUROC at equal distance)", ABILITIES, "instances", "auroc_matched"),
    # the AUROC, not the gap: the gap grows and shrinks with the spread of an encoder's cosines (llmenc.abilities.edges)
    ("edges (COCO, AUROC of the centered neighbor cosine)", ABILITIES, "edges", "coco.centered.auroc"),
    ("parts (mIoU)", ABILITIES, "parts", "miou"),
    ("another viewpoint (share matched)", ABILITIES, "views", "view"),
    ("masks through video (J&F)", ABILITIES, "video_davis", "jf"),
    ("points through video (within 1-16 px)", ABILITIES, "video_tapvid", "tap_centered"),
    ("scene (top-1)", ABILITIES, "scene", "top1"),
    ("defects, MVTec AD (AUPRO)", ANOMALY, "mvtec", "aupro"),
    ("defects, VisA (AUPRO)", ANOMALY, "visa", "aupro"),
]
BASELINE_COLUMNS = ("constant", "distance", "position", "static", "zero", "mean")


class Result:
    """One result file with its per-unit arrays."""

    def __init__(self, folder, key: str, name: str):
        self.info = json.loads((folder / key / f"{name}.json").read_text())
        self.arrays = np.load(folder / key / f"{name}.npz")
        self.columns = self.info["columns"]
        self.blocks = {d["name"]: d["block"] for d in self.info["depths"]}
        self.depths = DEPTHS

    def resolve(self, depth: str) -> str:
        return self.info.get("aliases", {}).get(depth, depth)

    def column_of(self, depth: str) -> int | None:
        depth = self.resolve(depth)
        column = self.info["depth_columns"].get(depth, depth) if "depth_columns" in self.info else depth
        return self.columns.index(column) if column in self.columns else None

    def units(self, metric: str) -> list:
        return self.info["units"][self.info["metrics"][metric]["units"]]

    def values(self, metric: str, weights: np.ndarray | None = None, rows: list[int] | None = None) -> np.ndarray:
        """The metric for every column: (columns,), or (draws, columns) with `weights` (draws, units); `rows` picks units."""
        spec = self.info["metrics"][metric]

        def array(name: str) -> np.ndarray:
            values = self.arrays[spec[name]].astype(np.float64)
            return values if rows is None else values[rows]

        if spec["kind"] == "ratio":
            num, den = array("num"), array("den")
            if weights is None:
                return num.sum(0) / np.maximum(den.sum(0), 1e-12)
            top, bottom = weights @ num, weights @ den
            return top / np.maximum(bottom if bottom.ndim == 2 else bottom[:, None], 1e-12)
        if spec["kind"] == "miou":
            first = spec.get("first_class", 0)
            parts = [array(n)[..., first:] for n in ("tp", "pred", "gt")]
            shape = parts[0].shape[1:]
            if weights is None:
                tp, pred, gt = (p.sum(0) for p in parts)
            else:
                tp, pred, gt = ((weights @ p.reshape(len(p), -1)).reshape(len(weights), *shape) for p in parts)
            present = gt > 0
            return ((tp / np.maximum(pred + gt - tp, 1e-12)) * present).sum(-1) / np.maximum(present.sum(-1), 1)
        if spec["kind"] == "median":
            hist = array("hist")
            shape = hist.shape[1:]
            pooled = hist.sum(0)[None] if weights is None else (weights @ hist.reshape(len(hist), -1)).reshape(len(weights), *shape)
            cumulative = np.cumsum(pooled, axis=-1)
            half = cumulative[..., -1:] / 2
            index = (cumulative < half).sum(-1)
            before = np.take_along_axis(np.concatenate([np.zeros_like(cumulative[..., :1]), cumulative], -1), index[..., None], -1)[..., 0]
            inside = np.take_along_axis(pooled, np.minimum(index, pooled.shape[-1] - 1)[..., None], -1)[..., 0]
            median = (index + (half[..., 0] - before) / np.maximum(inside, 1e-12)) * spec["scale"]
            return median[0] if weights is None else median
        raise ValueError(spec["kind"])


class Finer(Result):
    """The primary metric of a test at the six depths and at every second block together."""

    def __init__(self, base: Result | None, metric: str, spec: dict, units: list, scores: dict[str, np.ndarray], den: np.ndarray, of: int):
        self.columns = list(scores)
        self.arrays = {"num": np.stack([scores[c] for c in self.columns], 1), "den": den}
        self.blocks = {c: int(c[1:]) for c in self.columns if c[0] == "b" and c[1:].isdigit()}
        aliases = {}
        if base is not None:
            self.blocks |= base.blocks
            aliases = dict(base.info.get("aliases", {}))
        for quarter in range(1, 5):  # an encoder without the six depths: the finer block next to a quarter stands for it
            name, wanted = f"q{quarter}", round(of * quarter / 4)
            near = min((b for c, b in self.blocks.items() if c in scores and b is not None), key=lambda b: abs(b - wanted))
            if name not in scores and name not in aliases and abs(near - wanted) <= 1:
                aliases[name] = next(c for c, b in self.blocks.items() if b == near and c in scores)
        self.info = {"metrics": {metric: {"kind": "ratio", "higher_is_better": spec["higher_is_better"], "num": "num", "den": "den",
                                          "units": spec["units"]}}, "units": {spec["units"]: units}, "aliases": aliases}
        self.depths = DEPTHS + [c for c in self.columns if c not in DEPTHS and c in self.blocks]


def finer(key: str, name: str, base: Result | None) -> Result | None:
    """The finer reading of a test for one encoder joined to its six depths, or None where there is none."""
    of = {d["block"] for d in base.info["depths"] if d["name"] == "q4"}.pop() if base is not None else None
    scores: dict[str, np.ndarray] = {}
    if name == "normals":
        path = LAB / "mllm" / "finer" / key / "normals"
        if base is None or not path.with_suffix(".json").exists():
            return None
        extra = Result(path.parent, key="", name="normals")
        if extra.units("mean_deg") != base.units("mean_deg") or not np.array_equal(extra.arrays["count"], base.arrays["count"]):
            raise RuntimeError(f"{key}: the finer normals are not on the same tokens")
        for r in (base, extra):
            scores |= {c: r.arrays["err_sum"][:, i].astype(np.float64) for i, c in enumerate(r.columns)}
        return Finer(base, "mean_deg", base.info["metrics"]["mean_deg"], base.units("mean_deg"), scores, base.arrays["count"].astype(np.float64), of)
    if name == "views":
        fine, six = LAB / "mllm" / "views-depths" / f"{key}.npz", LAB / "mllm" / "views-fix" / f"{key}.npz"
        if not (fine.exists() and six.exists()):
            return None
        with np.load(six) as z:
            way = [str(v) for v in z["variants"]].index("centered")
            scores |= {str(d): z["share"][:, i, way] for i, d in enumerate(z["depths"])}
        with np.load(fine) as z:
            scores |= {f"b{int(b)}": z["share"][:, i, 0] for i, b in enumerate(z["blocks"])}
            of = int(z["depth"])
        metric, units = "view", "scenes"
    elif name == "video_tapvid":
        fine = LAB / "mllm" / "points-depths" / f"{key}.npz"
        if not fine.exists():
            return None
        if base is not None:
            scores |= {c: base.arrays["tap_centered"][:, i].astype(np.float64) for i, c in enumerate(base.columns)}
        for path in (fine, fine.parent / "late" / fine.name):
            if path.exists():
                with np.load(path) as z:
                    scores |= {str(d): z["share"][:, i, 0] for i, d in enumerate(z["depths"])}
        if of is None:
            of = len(json.loads((LAB / "probes" / "results" / f"{key}.json").read_text())["miou"])
        metric, units = "tap_centered", "videos"
    else:
        return None
    count = len(next(iter(scores.values())))
    return Finer(base, metric, {"higher_is_better": True, "units": units}, list(range(count)), scores, np.ones(count), of)


def load(folder, key: str, name: str, plain: bool = False) -> Result | None:
    """The result of a test with its finer depths, or, `plain`, only the six (with every secondary metric)."""
    try:
        base = Result(folder, key, name)
    except FileNotFoundError:
        base = None
    return base if plain else finer(key, name, base) or base


_DRAWS: dict[tuple[int, int], np.ndarray] = {}


def draws(units: int, samples: int, seed: int = 0) -> np.ndarray:
    """(samples, units): how often each unit is drawn in each bootstrap sample."""
    if (units, samples) not in _DRAWS:
        rng = np.random.default_rng(seed)
        _DRAWS[(units, samples)] = rng.multinomial(units, np.full(units, 1.0 / units), size=samples).astype(np.float64)
    return _DRAWS[(units, samples)]


def picked(result: Result, metric: str, weights: np.ndarray | None, rows: list[int] | None = None):
    """(best value over the depths, its depth name, value at the output); with weights, arrays over the draws."""
    sign = 1.0 if result.info["metrics"][metric]["higher_is_better"] else -1.0
    values = result.values(metric, weights, rows)
    available = [(d, result.column_of(d)) for d in result.depths]
    available = [(d, c) for d, c in available if c is not None]
    stacked = np.stack([values[..., c] for _, c in available], axis=-1)
    best = (sign * stacked).argmax(-1)
    out = None if result.column_of("out") is None else values[..., result.column_of("out")]  # some have only the finer blocks
    if weights is None:
        return float(stacked[best]), available[int(best)][0], None if out is None else float(out)
    return np.take_along_axis(stacked, best[:, None], 1)[:, 0], None, out


def interval(values: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(values, [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def compare(start: Result, after: Result, metric: str, samples: int) -> dict:
    us, ua = start.units(metric), after.units(metric)
    rows_s = rows_a = None
    count = len(us)
    if us != ua:  # the units both have, in the order of the start
        shared = set(ua)
        common = [u for u in us if u in shared]
        if not common:
            raise RuntimeError(f"{metric}: the two encoders share no unit")
        where_s, where_a = {u: i for i, u in enumerate(us)}, {u: i for i, u in enumerate(ua)}
        rows_s, rows_a, count = [where_s[u] for u in common], [where_a[u] for u in common], len(common)
    weights = draws(count, samples)
    higher = start.info["metrics"][metric]["higher_is_better"]
    s_best, s_depth, s_out = picked(start, metric, None, rows_s)
    a_best, a_depth, a_out = picked(after, metric, None, rows_a)
    sb, _, so = picked(start, metric, weights, rows_s)
    ab, _, ao = picked(after, metric, weights, rows_a)
    out = {"units": count}
    for name, s, a, s_draws, a_draws, extra in (
        ("best", s_best, a_best, sb, ab, {"start_depth": s_depth, "descendant_depth": a_depth}),
        ("out", s_out, a_out, so, ao, {}),
    ):
        if s is None or a is None:
            continue
        low, high = interval(a_draws - s_draws)
        called = low > 0 or high < 0
        out[name] = {"start": round(s, 4), "descendant": round(a, 4), "difference": round(a - s, 4), "low": low, "high": high,
                     "called": bool(called), "better": (bool((a - s > 0) == higher) if called else None), **extra}
    return out


def single(result: Result, metric: str, samples: int) -> dict:
    units = result.units(metric)
    weights = draws(len(units), samples)
    best, depth, out = picked(result, metric, None)
    b, _, o = picked(result, metric, weights)
    values, sampled = result.values(metric), result.values(metric, weights)
    by_depth = {}
    for d in result.depths:
        column = result.column_of(d)
        if column is not None:
            low, high = interval(sampled[:, column])
            by_depth[d] = {"value": round(float(values[column]), 4), "low": low, "high": high, "block": result.blocks.get(result.resolve(d))}
    entry = {"units": len(units), "best": {"value": round(best, 4), "depth": depth, "low": interval(b)[0], "high": interval(b)[1]},
             "by_depth": by_depth}
    if out is not None:
        entry["out"] = {"value": round(out, 4), "low": interval(o)[0], "high": interval(o)[1]}
    if "depth_columns" in result.info:  # the edge test reads every block
        entry["columns"] = {c: round(float(v), 4) for c, v in zip(result.columns, values)}
    return entry


def lines_and_encoders() -> tuple[list[tuple[str, str]], list[str]]:
    """The encoders of data/encoders.json, and (start, encoder) for the start of each and every earlier start of its line."""
    lines = []
    for key in ENCODERS:
        ancestor = ENCODERS[key]["start_key"]
        while ancestor:
            lines.append((ancestor, key))
            ancestor = ENCODERS[ancestor]["start_key"]
    return lines, list(ENCODERS)


def cell(c: dict) -> str:
    mark = "" if not c["called"] else (" better" if c["better"] else " worse")
    return f"{c['start']:8.4f} -> {c['descendant']:8.4f}  {c['difference']:+8.4f} [{c['low']:+.4f}, {c['high']:+.4f}]{mark}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--all-metrics", action="store_true", help="print the secondary scores of every test too (the file always has them)")
    parser.add_argument("--markdown", action="store_true", help="print the table of changes as Markdown")
    args = parser.parse_args()
    lines, keys = lines_and_encoders()
    keys = list(dict.fromkeys(keys + [UNTRAINED]))
    table = {"generated": time.strftime("%Y-%m-%d %H:%M"), "samples": args.samples, "depths": DEPTHS,
             "lines": [list(line) for line in lines], "encoders": keys, "tests": []}
    missing = {key: [] for key in keys}
    for label, folder, name, primary in TESTS:
        results, plain = {}, {}
        for key in keys:
            result, base = load(folder, key, name), load(folder, key, name, plain=True)
            if base is None:
                missing[key].append(name)
            if base is not None:
                plain[key] = base
            if result is not None:
                results[key] = result
        if not results:
            continue
        entry = {"label": label, "file": name, "primary": primary, "metrics": {}}
        names = list(dict.fromkeys(m for r in plain.values() for m in r.info["metrics"]))
        for metric in [primary] + [m for m in names if m != primary]:
            having = {key: r for key, r in (results if metric == primary else plain).items() if metric in r.info["metrics"]}
            if not having:
                continue
            anyone = next(iter(having.values()))
            spec = anyone.info["metrics"][metric]
            block = {"higher_is_better": spec["higher_is_better"], "unit": spec["units"], "baselines": {}, "encoders": {}, "lines": {}}
            values = anyone.values(metric)
            for column in BASELINE_COLUMNS:
                if column in anyone.columns:
                    block["baselines"][column] = round(float(values[anyone.columns.index(column)]), 4)
            for key, result in having.items():
                block["encoders"][key] = single(result, metric, args.samples)
            for start, after in lines:
                if start in having and after in having:
                    block["lines"][f"{start} -> {after}"] = compare(having[start], having[after], metric, args.samples)
            entry["metrics"][metric] = block
            if metric != primary and not args.all_metrics:
                continue
            direction = "higher is better" if spec["higher_is_better"] else "lower is better"
            print(f"\n== {label}: {metric} ({direction}; unit: {spec['units']})")
            if block["baselines"]:
                print("   without a network: " + ", ".join(f"{k} {v}" for k, v in block["baselines"].items()))
            for key, s in block["encoders"].items():
                depths = "  ".join(f"{d} {v['value']:.4f}" for d, v in s["by_depth"].items())
                print(f"   {key:18s} n={s['units']:<5d} best {s['best']['value']:8.4f} at {s['best']['depth']:4s} "
                      f"[{s['best']['low']:.4f}, {s['best']['high']:.4f}]   {depths}")
            for line, c in block["lines"].items():
                print(f"   {line:32s} best  {cell(c['best'])}   ({c['best']['start_depth']} -> {c['best']['descendant_depth']}; n={c['units']})")
                if "out" in c:
                    print(f"   {'':32s} out   {cell(c['out'])}")
        table["tests"].append(entry)
    table["missing"] = {key: names for key, names in missing.items() if names}
    path = ABILITIES / "table.json"
    tmp = path.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(table) + "\n")
    tmp.replace(path)
    print(f"\nwrote {path}")
    partly = {k: v for k, v in table["missing"].items() if len(v) < len(TESTS) - 1}
    if partly:
        print("missing results: " + "; ".join(f"{k}: {', '.join(v)}" for k, v in partly.items()))
    none = [k for k, v in table["missing"].items() if len(v) >= len(TESTS) - 1]
    if none:
        print("no results yet: " + ", ".join(none))
    if args.markdown:
        print(markdown(table))


def markdown(table: dict) -> str:
    """Rows are the lines, columns the tests; a cell is the change at the best depth (then at the output), bold when called."""
    tests = [t for t in table["tests"] if t["primary"] in t["metrics"] and t["metrics"][t["primary"]]["lines"]]
    lines = [" -> ".join(line) for line in table["lines"]]
    lines = [line for line in lines if any(line in t["metrics"][t["primary"]]["lines"] for t in tests)]
    rows = []
    for which in ("best", "out"):
        rows.append(f"\nChange from the start to the descendant, {'each at its best depth' if which == 'best' else 'both at the output'} "
                    "(start → descendant; bold: the 95% interval excludes zero):\n")
        rows.append("| line | " + " | ".join(t["file"] for t in tests) + " |")
        rows.append("|---|" + "---|" * len(tests))
        for line in lines:
            cells = []
            for test in tests:
                c = test["metrics"][test["primary"]]["lines"].get(line)
                if c is None or which not in c:
                    cells.append("")
                    continue
                c = c[which]
                text = f"{c['start']:.3f} → {c['descendant']:.3f}"
                cells.append(f"**{text}**" if c["called"] else text)
            rows.append(f"| {line} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    main()
