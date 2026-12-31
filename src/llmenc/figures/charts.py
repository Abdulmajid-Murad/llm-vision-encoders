"""Draw the chart panels of the post.

    python -m llmenc.figures.charts [FIGURE ...] [--preview DIR]

Writes one SVG per panel to ``out/<post>/charts/<figure>-<n>.svg``,
using the panel style of vfm.charts. ``--preview DIR`` also writes an HTML
page with every panel drawn, to look at outside the site.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from vfm import charts
from vfm.charts import Scale, Series
from vfm.common import LAB, PROBES
from llmenc.figures.common import PUBLIC as POST
from llmenc.names import NAMES, root

PUBLIC = POST / "charts"
WEIGHTS = LAB / "mllm" / "weights"

# The family figure: (panel title, [(name, after, before), ...]), each a file drift.<after>.<before>.json.
FAMILY = [
    ("From SigLIP 2, 16-pixel patches", [
        ("Ovis2.5-9B", "ovis25-9b", "siglip2-512-local"),
        ("Qwen3-VL-2B", "qwen3vl-2b", "siglip2-l-512-local"),
        ("Hy4-flash", "hy4-flash", "siglip2-512-local"),
        ("Qwen3-VL-8B", "qwen3vl-8b", "siglip2-512-local"),
        ("Qwen3.8-27B", "qwen3.8-27b", "siglip2-512-local"),
        ("Hy4", "hy4", "siglip2-g384"),
    ]),
    ("From SigLIP or SigLIP 2, 14-pixel patches", [
        ("Molmo2-O-7B", "molmo2-o-7b", "siglip2-p14-384"),
        ("Molmo2-4B", "molmo2-4b", "siglip2-p14-384"),
        ("Keye-VL 1.5", "keye-vl15-8b", "siglip-384-local"),
        ("MiniCPM-V 4.5", "minicpm-v45", "siglip2-p14-384"),
        ("Kimi K2.5", "kimi-k25-local", "siglip-384"),
    ]),
    ("From PE-Core, RICE, InternViT", [
        ("LLaVA-OV-1.5", "llava-ov15-8b", "rice-vit-l"),
        ("PE-Lang", "pe-lang", "pe-core"),
        ("Inkling 2 Small", "inkling2", "pe-core"),
        ("InternVL3.5-14B", "internvl35-14b", "internvit-300m"),
        ("InternVL3.5-1B", "internvl35-1b", "internvit-300m"),
    ]),
]

REFERENCE = ("dinov3", "DINOv3 (reference)", 0)
# lineages for the per-block probe panels: (title, [(key, name, slot), ...]), as the rows of pairs.mp4
LINEAGES = [
    ("SigLIP 2 → Qwen", [REFERENCE, ("siglip2-512", "SigLIP 2", 1), ("qwen3vl-8b", "Qwen3-VL-8B", 2),
                         ("qwen3.8-27b", "Qwen3.8-27B", 3)]),
    ("SigLIP → Kimi", [REFERENCE, ("siglip", "SigLIP", 1), ("kimi-k25", "Kimi K2.5", 2),
                       ("kimi-k3", "Kimi K3 (from scratch)", 3)]),
    ("PE-Core → PE-Lang → Inkling 2", [REFERENCE, ("pe-core", "PE-Core", 1), ("pe-lang", "PE-Lang", 2),
                                       ("inkling2-patches", "Inkling 2 Small", 3)]),
]


def block_cosine(after: str, before: str) -> np.ndarray:
    """Cosine between each block's weights and the same block of the start, averaged over its four matrices."""
    d = json.loads((WEIGHTS / f"drift.{after}.{before}.json").read_text())
    return np.mean([d["cos"][m] for m in ("qkv", "proj", "fc1", "fc2")], axis=0)


# Names of the weight comparisons that differ from the registry's keys.
REGISTERED = {"hy4": "hy4-patches", "kimi-k25-local": "kimi-k25", "inkling2": "inkling2-patches",
              "siglip2-512-local": "siglip2-512", "siglip2-l-512-local": "siglip2-l-512",
              "siglip-384-local": "siglip", "siglip-384": "siglip"}
SAMEBLOCK = LAB / "mllm" / "sameblock"


def token_cosine(after: str, before: str) -> np.ndarray | None:
    """Cosine between the two encoders' tokens of the same patch at each shared block (llmenc.weights.same_layer)."""
    path = SAMEBLOCK / f"{REGISTERED.get(after, after)}.{REGISTERED.get(before, before)}.json"
    if not path.exists():
        return None
    return np.array([block["cosine_usual"] for block in json.loads(path.read_text())["blocks"]])


def family() -> list[str]:
    """How far each encoder is from its start: in its weights, and in the tokens it gives for the same images."""
    panels = []
    rows_needed = max(len(members) for _, members in FAMILY)
    for title, members in FAMILY:
        rows, said = [], []
        for name, after, before in members:
            cos = block_cosine(after, before)
            tip = f"{name}, weights: mean {cos.mean():.3f} over {len(cos)} layers, from {cos.min():.2f} to {cos.max():.2f}"
            markers = [(2, float(cos.mean()), float(cos.min()), float(cos.max()), tip)]
            text = f"{name} weights {cos.mean():.3f}"
            tokens = token_cosine(after, before)
            if tokens is not None:
                half = float(tokens[len(tokens) // 2 - 1])
                markers.append((3, float(tokens.mean()), float(tokens.min()), float(tokens.max()),
                                f"{name}, tokens: mean {tokens.mean():.2f} over {len(tokens)} layers; {tokens[0]:.2f} after "
                                f"the first layer, {half:.2f} halfway, {tokens[-1]:.2f} after the last"))
                text += f", tokens {tokens.mean():.2f} ({tokens[-1]:.2f} after the last layer)"
            rows.append((name, markers))
            said.append(text)
        rows += [("", [])] * (rows_needed - len(rows))
        description = (f"{title}: cosine similarity between the encoder and the checkpoint it started from, in the "
                       "weights of each layer and in the tokens the two give for the same patch after each layer; "
                       "the mean over the layers and the range between them. " + "; ".join(said) + ".")
        ticks = [(0.0, "0"), (0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75"), (1.0, "1")]
        panels.append(charts.dots(title, rows, [("weights", 2), ("tokens of the same patch", 3)],
                                  description, low=0.0, high=1.0, ticks=ticks, x_label="cosine to the start",
                                  label_width=96, legend_columns=2))
    return panels


def probe(key: str) -> dict | None:
    path = PROBES / "results" / f"{key}.json"
    return json.loads(path.read_text()) if path.exists() else None


# Image tokens inside the language model behind four of the encoders (llmenc.language.layers)
LANGUAGE = [("qwen3vl-2b", 4), ("qwen3vl-8b", 2), ("qwen3.8-27b", 3), ("gemma4-31b", 5)]
LANGUAGE_ENDS = ("in the tokens it receives", "after its last layer")  # the first point is the input of layer 1
LLM = LAB / "llm"


def language_run(name: str) -> dict:
    return _json(LLM / f"{name}.json") or {}


def _curve(rows: dict, field: str) -> tuple[list[float], list[int]]:
    at = sorted(int(k) for k in rows if k.isdigit())
    return [rows[str(k)][field] for k in at], at


def language() -> list[str]:
    """Depth and classes read from the image tokens: through the encoder's blocks, then through the language model's layers."""
    panels = []
    for part, field, scale, y_label, what in (
        ("depth", "depth_rmse", Scale(0.5, 1.3, [0.5, 0.7, 0.9, 1.1, 1.3], 1), "RMSE, m", "Linear depth on NYU Depth v2 (RMSE in meters)"),
        ("ade-small", "miou", Scale(0, 30, [0, 10, 20, 30], 0), "mIoU",
         "Linear segmentation of ADE20K tokens (mIoU, 2,000 training and 1,000 validation images)"),
    ):
        inside, outside = [], []
        factor = 100 if field == "miou" else 1  # mIoU in points, as in the post's text and tables
        for key, slot in LANGUAGE:
            rows = language_run(key).get(part)
            if part == "depth":
                r = probe(key)
                before = (r["depth_rmse"], None) if r else None
            else:
                small = language_run(f"encoder-{key}").get(part)
                before = _curve(small, field) if small else None
            if not rows or not before:
                continue
            name = NAMES[key]
            outside.append(Series(name, slot, [factor * float(v) for v in before[0]], None, key, before[1]))
            values, at = _curve(rows, field)
            inside.append(Series(name, slot, [factor * v for v in values], None, key, at))
        if len(inside) < 2:
            continue
        if part == "ade-small" and (control := language_run("qwen3vl-2b-random0").get(part)):  # for depth it is in random_lm()
            values, at = _curve(control, field)
            inside.append(Series("VL-2B, random", 1, [factor * v for v in values], None, "qwen3vl-2b", at))
        for title, series, x_label, where in (
            ("Vision encoder", outside, "layer ÷ depth", "after the layers of the vision encoder"),
            ("Language model", inside, "layer ÷ depth", "at the input of the layers of the language model behind it and after the last "
             "(the first point is what the language model receives)"),
        ):
            panels.append(charts.lines(title, series, scale, f"{what} from the image tokens of {', '.join(s.name for s in series)}, {where}.",
                                       y_label, x_label=x_label, show_output=False, legend_rows=2, unit="layer",
                                       ends=LANGUAGE_ENDS if series is inside else None))
    return panels


def random_lm() -> list[str]:
    """The control: Qwen3-VL-2B's own language model against one with random weights, with and without the encoder features
    that its first three layers get besides the merger's output (DeepStack)."""
    series = []
    for run, name, slot in (("", "trained", 4), ("-nodeepstack", "trained, no shortcut", 6), ("-random0", "random", 1),
                            ("-random0-nodeepstack", "random, no shortcut", 0)):
        rows = language_run(f"qwen3vl-2b{run}").get("depth")
        if not rows:
            return []
        values, at = _curve(rows, "depth_rmse")
        series.append(Series(name, slot, values, None, "qwen3vl-2b", at))
    rows, said = [], []
    for key in ("dinov3", "siglip2-512", "qwen3vl-2b", "qwen3vl-8b", "qwen3.8-27b"):  # llmenc.language.context
        d = _json(LAB / "probes" / "context" / f"{key}.json")
        marks = [(0, d["scores"]["block"]["token"]["depth_rmse"], f"layer {d['block']} of {d['of']}"),
                 (1, d["scores"]["block"]["token+before"]["depth_rmse"], f"layer {d['block']} with the mean of the tokens before each")]
        if inner := language_run(key).get("depth") if key.startswith("qwen") else None:
            stage = min((k for k in inner if k.isdigit()), key=lambda k: inner[k]["depth_rmse"])
            marks.append((4, inner[stage]["depth_rmse"], f"after {stage} layers of its language model"))
        rows.append((SHORT[key] if key != "siglip2-512" else "SigLIP 2", [(slot, v, v, v, f"{NAMES[key]}, {what}: {v:.3f} m") for slot, v, what in marks]))
        said += [f"{NAMES[key]}, {what} {v:.3f}" for _, v, what in marks]
    added = charts.dots("One average added", rows, [("best layer of the encoder", 0), ("the same, with the average", 1), ("best layer of the language model", 4)],
                        "Linear depth on NYU Depth v2 (RMSE in meters; lower is better). " + "; ".join(said) + ".", low=0.45, high=0.75,
                        ticks=[(0.45, "0.45"), (0.55, "0.55"), (0.65, "0.65"), (0.75, "0.75")], x_label="RMSE, m · ← better", label_width=92,
                        legend_columns=1, swarm=True)
    return [charts.lines("Trained and random weights", series, Scale(0.5, 1.3, [0.5, 0.7, 0.9, 1.1, 1.3], 1),
                         "Linear depth on NYU Depth v2 (RMSE in meters) from the image tokens of Qwen3-VL-2B at the input of the layers of its "
                         "language model and after the last, with its own weights and with random ones, each with and without the features "
                         "of three encoder layers that its first three layers also get.", "RMSE, m", x_label="layer ÷ depth",
                         show_output=False, legend_rows=2, ends=LANGUAGE_ENDS), added]


# --------------------------------------------------------------------------
# One row per encoder, the start and what training with a language model made of it

LATTICE = LAB / "mllm" / "lattice"
SHORT = {**NAMES, "llava-ov15-8b": "LLaVA-OV-1.5", "siglip2-512": "SigLIP 2 So400m/16", "inkling2-patches": "Inkling 2 Small"}
# Encoders with a public start, by how far their weights moved from it (mean block cosine, most first), in two
# panels split at 0.99; then those trained with a language model that have no public start, and the reference.
MOVED = ["hy4-patches", "qwen3.8-27b", "kimi-k25", "qwen3vl-8b", "minicpm-v45", "hy4-flash", "internvl35-1b",
         "internvl35-14b", "qwen3vl-2b", "inkling2-patches", "pe-lang", "ovis25-9b"]
STAYED = ["keye-vl15-8b", "llava-ov15-8b", "molmo2-4b", "molmo2-o-7b"]
ALONE = ["kimi-k3", "mimo-patches", "gemma4-31b", "deepseek-v41", "glm54", "qwen25vl-7b", "mistral-small4"]
def _json(path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None

MOVED_TITLE = "Weights below 0.99 of the start"
STAYED_TITLE = "Weights above 0.99 of the start"

def paired(value, show, what: str, low: float, high: float, ticks: list[tuple[float, str]], x_label: str,
           alone_title: str = "No public start", note=lambda key: "", start_value=None) -> list[str]:
    """Three panels: encoders whose weights moved away from their start, those whose weights stayed within
    0.99 of it in cosine similarity, and those without a start.

    value(key) -> float or None (not measured). In the first two panels a row
    is an encoder, with its start's value and its own on one line.
    start_value(key) -> the start's value to set beside encoder `key`, where
    that is not simply value(root(key)).
    """
    panels = []
    for title, keys in ((MOVED_TITLE, MOVED), (STAYED_TITLE, STAYED)):
        rows = []
        for key in keys:
            own, start = value(key), start_value(key) if start_value else value(root(key))
            if own is None or start is None:
                continue
            rows.append((SHORT[key], [
                (1, start, start, start, f"{NAMES[root(key)]}, the start of {NAMES[key]}: {show(start)}"),
                (2, own, min(own, start), max(own, start), f"{NAMES[key]}: {show(own)} (its start: {show(start)}){note(key)}"),
            ]))
        if rows:
            description = (f"{what}. {title}: " + "; ".join(
                f"{name} {show(markers[1][1])}, its start {show(markers[0][1])}" for name, markers in rows) + ".")
            panels.append(charts.dots(title, rows, [("its start", 1), ("LLM encoder", 2)], description,
                                      low=low, high=high, ticks=ticks, x_label=x_label, label_width=96, swarm=True,
                                      legend_columns=1))
    rows = []
    for key in ALONE + ["dinov3"]:
        own = value(key)
        if own is not None:
            rows.append((SHORT[key], [(0 if key == "dinov3" else 3, own, own, own, f"{NAMES[key]}: {show(own)}{note(key)}")]))
    if rows:
        description = f"{what}. {alone_title}: " + "; ".join(f"{name} {show(markers[0][1])}" for name, markers in rows) + "."
        # not "trained with a language model": Gemma 4's report says its encoder is frozen.
        panels.append(charts.dots(alone_title, rows, [("LLM encoder", 3), ("DINOv3", 0)], description,
                                  low=low, high=high, ticks=ticks, x_label=x_label, label_width=96, swarm=True,
                                  legend_columns=1))
    return panels


def detail() -> list[str]:
    """How much of the fine detail of its own patch a token holds, halfway through the encoder."""
    def value(key: str) -> float | None:
        r = _json(LATTICE / f"{key}.json")
        return None if r is None else float(r["natural"][0]["detail"]["own"])

    def start_value(key: str) -> float | None:
        """The start at the block the descendant is read at, where the descendant keeps fewer blocks (Molmo2)."""
        own, start = _json(LATTICE / f"{key}.json"), _json(LATTICE / f"{root(key)}.json")
        if own is not None and start is not None and own["depth"] != start["depth"]:
            same = _json(LATTICE / f"{root(key)}.middle{own['depth'] // 2}.json")
            if same is not None:
                return float(same["natural"][0]["detail"]["own"])
        return value(root(key))

    return paired(value, lambda v: f"{v:.2f}",
                  "Share of the variance of a patch's pixel detail (the patch at 8x8 pixels, less its mean color) that a "
                  "linear readout recovers from the patch's own token, at the layer halfway through the encoder",
                  0.0, 1.0, [(0.0, "0"), (0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75"), (1.0, "1")],
                  "detail read from the token", start_value=start_value)


def one_direction() -> list[str]:
    """How much of the last block lies along one direction (first principal component of the token directions)."""
    def cell(key: str, where: str) -> float | None:
        r = _json(LATTICE / f"{key}.code.json")
        if r is None or "first_component" not in r["depths"][-1]:
            return None
        if where == "last":
            return float(r["depths"][-1]["first_component"]["unit"])
        return float(r["output"]["first_component"]["unit"]) if r.get("output") else None

    def note(key: str) -> str:
        after = cell(key, "output")
        return "; it has no final norm" if after is None else f"; after its final norm {after:.0%}"

    return paired(lambda key: cell(key, "last"), lambda v: f"{v:.0%}",
                  "Share of the variance of the last layer's tokens that lies along one direction: the first principal "
                  "component of the tokens after subtracting their mean and scaling each to unit length, on ADE20K "
                  "validation images", 0.0, 1.0, [(0.0, "0"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1.0, "100%")],
                  "share along one direction", note=note)


def decoder() -> list[str]:
    """Segmentation with PMT's mask decoder (seg/<key>/result.json, the first seed), best first."""
    def miou(key: str) -> float | None:
        r = _json(LAB / "seg" / key / "result.json")
        return None if r is None else float(r["miou"])

    axis = {"low": 44.0, "high": 58.0, "ticks": [(45.0, "45"), (50.0, "50"), (55.0, "55")], "x_label": "mIoU on ADE20K",
            "label_width": 104, "swarm": True, "legend_columns": 1}
    what = "Segmentation of ADE20K (mIoU) with a mask decoder trained on the frozen encoder"
    rows, said = [], []
    for key in sorted((k for k in MOVED + STAYED if miou(k) is not None), key=lambda k: -miou(k)):
        own, start = miou(key), miou(root(key))
        rows.append((SHORT[key], [
            (1, start, start, start, f"{NAMES[root(key)]}, the start of {NAMES[key]}: {start:.1f}"),
            (2, own, min(own, start), max(own, start), f"{NAMES[key]}: {own:.1f} ({own - start:+.1f} from its start)"),
        ]))
        said.append(f"{SHORT[key]} {own:.1f}, its start {start:.1f}")
    title = "Trained from a public checkpoint"
    panels = [charts.dots(title, rows, [("its start", 1), ("LLM encoder", 2)], f"{what}. {title}: " + "; ".join(said) + ".", **axis)]
    rows, said = [], []
    for slot, keys in ((3, sorted((k for k in ALONE if miou(k) is not None), key=lambda k: -miou(k))),
                       (1, ["siglip2-512", "rice-vit-l"]), (0, ["dinov3"])):
        for key in keys:
            rows.append((SHORT[key], [(slot, miou(key), miou(key), miou(key), f"{NAMES[key]}: {miou(key):.1f}")]))
            said.append(f"{SHORT[key]} {miou(key):.1f}")
    title = "No public start, and references"
    panels.append(charts.dots(title, rows, [("LLM encoder", 3), ("public checkpoint", 1), ("DINOv3", 0)],
                              f"{what}. {title}: " + "; ".join(said) + ".", **axis))
    return panels


# --------------------------------------------------------------------------
# The ability tests (llmenc.abilities.table writes abilities/table.json)

def _test(file: str) -> tuple[dict, dict] | None:
    from llmenc import facts

    table = facts.ability_table()  # abilities/table.json with the three linear probes added
    if table is None:
        return None
    for test in table["tests"]:
        if test["file"] == file:
            return test, test["metrics"][test["primary"]]
    return None


# The abilities of the overview, in the order of its rows: (test file, row label)
OVERVIEW = [
    ("semantic", "Segmentation, linear"), ("parts", "Part segmentation"), ("scene", "Scene classification"), ("depth", "Depth, linear"),
    ("depth-decoder", "Depth, decoder"),
    ("normals", "Surface normals"), ("instances", "Instance separation"), ("spair", "Semantic correspondence"),
    ("views", "Geometric correspondence"), ("video_davis", "Video object segmentation"),
    ("video_tapvid", "Point tracking"), ("mvtec", "Anomalies, MVTec AD"), ("visa", "Anomalies, VisA"),
]
# marker color by the family of the start
FAMILY_SLOT = {"siglip2-512": 2, "siglip2-l-512": 2, "siglip2-p14-384": 2, "siglip2-g384": 2, "siglip": 3, "pe-core": 1,
               "internvit-300m": 1, "rice-vit-l": 1}
OVERVIEW_LIMIT = 40.0


def overview(depth: str = "best") -> list[str]:
    """Every ability at once: the change of each encoder against its start, in percent of the start's score.

    A row is an ability and a dot is an encoder; right of zero is better. The
    score of the object test (an AUROC) is counted from 0.5, where chance is.
    Dots beyond the axis are drawn at its end; the tooltip has the numbers. The
    edge test is not a row: an untrained network scores 0.747 on it, in the
    middle of the eight public starts (0.721 to 0.781), so it does not show what
    training added.
    """
    panels = []
    for title, keys in ((MOVED_TITLE, MOVED), (STAYED_TITLE, STAYED)):
        rows, said = [], []
        for file, label in OVERVIEW:
            found = _test(file)
            if found is None:
                continue
            test, metric = found
            floor = 0.5 if file == "instances" else 0.0  # an AUROC: chance is 0.5
            markers = []
            for key in keys:
                line = metric["lines"].get(f"{root(key)} -> {key}")
                if line is None or depth not in line:
                    continue
                d = line[depth]
                change = 100 * (d["descendant"] - d["start"]) / abs(d["start"] - floor)
                change = change if metric["higher_is_better"] else -change
                if d["low"] is None:
                    verdict = "one fit, no interval"
                else:
                    verdict = ("better" if d["better"] else "worse") if d["called"] else "within the interval"
                tip = (f"{label}, {NAMES[key]}: {d['descendant']:.3g} against {d['start']:.3g} for {NAMES[root(key)]} "
                       f"({change:+.0f}% {'better' if change > 0 else 'worse'}; {verdict})")
                shown = max(-OVERVIEW_LIMIT, min(OVERVIEW_LIMIT, change))
                markers.append((FAMILY_SLOT[root(key)], shown, shown, shown, tip))
                said.append(f"{label}, {SHORT[key]} {change:+.0f}%")
            if markers:
                rows.append((label, markers))
        if rows:
            where = "each encoder at its best depth" if depth == "best" else "both at the output"
            description = (f"{title}: change of each ability from the start to the encoder trained with a language model, in "
                           f"percent of the start's score, {where}; positive is better. " + "; ".join(said) + ".")
            ticks = [(-40.0, "−40%"), (-20.0, "−20%"), (0.0, "0"), (20.0, "+20%"), (40.0, "+40%")]
            panels.append(charts.dots(title, rows, [("from SigLIP 2", 2), ("from SigLIP", 3), ("from PE-Core, InternViT, RICE", 1)],
                                      description, low=-OVERVIEW_LIMIT, high=OVERVIEW_LIMIT, ticks=ticks,
                                      x_label="← worse · better →", label_width=140, swarm=True,
                                      legend_columns=1, radius=3.0))
    return panels


def views_finer() -> list[str]:
    """Matching under another viewpoint at every second block up to three quarters (llmenc.abilities.views_finer), then at three quarters,
    the last block and the output (llmenc.abilities.views_repaired), tokens as they are."""
    from llmenc.abilities.common import tap_indices

    name = "share matched within one token"
    what = ("Geometric correspondence: share of tokens whose nearest neighbor in a "
            "second view of the scene is within one token of the right place, HPatches")
    panels = []
    for title, members in LINEAGES:
        series = []
        for key, label, slot in members:
            with np.load(LAB / "mllm" / "views-depths" / f"{key}.npz") as fine, np.load(LAB / "mllm" / "views-fix" / f"{key}.npz") as six:
                depth, by = int(fine["depth"]), dict(zip([int(b) - 1 for b in fine["blocks"]], fine["share"].mean(0)[:, 0]))
                places = dict(zip([str(d) for d in six["depths"]], six["share"].mean(0)[:, [str(v) for v in six["variants"]].index("centered")]))
            by |= {block: places[f"q{i + 1}"] for i, block in enumerate(tap_indices(depth))}
            at = sorted(by)
            series.append(Series(label, slot, [float(by[b]) for b in at], float(places["out"]) if "out" in places else None, key, at=at))
        description = f"{what}, after about twelve layers and at the output, for {', '.join(x.name for x in series)}."
        panels.append(charts.lines(title, series, Scale(0.0, 0.8, [0.0, 0.2, 0.4, 0.6]), description, name,
                                   x_label="layer ÷ depth", unit="layer", legend_rows=2))
    return panels


TASK_ROWS = [("decoder", "Segmentation, decoder"), ("semantic", "Segmentation, linear")] + [
    (file, label) for file, label in (*OVERVIEW,) if file != "semantic"]


def tasks() -> list[str]:
    """Every task of llmenc.tasks: all encoders taken out of multimodal models against DINOv3 and against SigLIP 2.

    A dot is an encoder at its own best depth, in percent of the reference's score at its best depth; the score for
    separate objects is counted from 0.5. Dots beyond the axis are drawn at its end; the tooltip has the numbers.
    """
    board = {entry["file"]: entry for entry in _json(LAB / "mllm" / "tasks.json").values()}
    panels = []
    for other, title, low, high in (("dinov3", "Against DINOv3 L/16", -80.0, 40.0), ("siglip2-512", "Against SigLIP 2 So400m/16", -60.0, 40.0)):
        rows, said = [], []
        for file, label in TASK_ROWS:
            entry, markers = board[file], []
            for key, slot in [(k, 2) for k in MOVED + STAYED] + [(k, 3) for k in ALONE]:
                if key not in entry["scores"]:
                    continue
                change = entry["percent"][other][key]
                call = entry.get("against", {}).get(other, {}).get(key)
                verdict = "one fit, no interval" if call is None else ("within the interval" if not call["called"]
                                                                      else "better" if call["better"] else "worse")
                tip = (f"{label}, {NAMES[key]}: {entry['scores'][key]['value']:.3g} against {entry['scores'][other]['value']:.3g} for "
                       f"{NAMES[other]} ({change:+.0f}%; {verdict})")
                shown = max(low, min(high, change))
                markers.append((slot, shown, shown, shown, tip))
                said.append(f"{label}, {SHORT[key]} {change:+.0f}%")
            rows.append((label, markers))
        description = (f"{title}: score of each vision encoder taken out of a multimodal model, in percent of the reference's score, "
                       "both at their best depth; positive is better. " + "; ".join(said) + ".")
        ticks = [(-80.0, "−80%"), (-40.0, "−40%"), (0.0, "0"), (40.0, "+40%")]
        if low == -60.0:
            ticks = [(-60.0, "−60%"), (-30.0, "−30%"), (0.0, "0"), (30.0, "+30%")]
        panels.append(charts.dots(title, rows, [("trained from a public checkpoint", 2), ("no public start", 3)], description, low=low,
                                  high=high, ticks=ticks, x_label="← worse · better →", label_width=140, swarm=True,
                                  legend_columns=1, radius=2.9))
    return panels


FIGURES = {"tasks": tasks, "decoder": decoder, "abd-views": views_finer, "one-direction": one_direction, "family": family,
           "overview": overview, "detail": detail, "language": language, "random-lm": random_lm}  # in the order of the post


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figures", nargs="*")
    parser.add_argument("--preview")
    args = parser.parse_args()
    PUBLIC.mkdir(parents=True, exist_ok=True)
    drawn = []
    for name in args.figures or list(FIGURES):
        for index, svg in enumerate(FIGURES[name](), start=1):
            path = PUBLIC / f"{name}-{index}.svg"
            path.write_text(svg)
            drawn.append(path)
            print(path)
    if args.preview:
        from pathlib import Path

        page = "".join(f"<div style='display:inline-block;margin:8px'>{p.read_text()}</div>" for p in drawn)
        Path(args.preview).mkdir(parents=True, exist_ok=True)
        (Path(args.preview) / "charts.html").write_text(
            f"<html><body style='background:#101715;color:#f1f0e8'>{page}</body></html>")


if __name__ == "__main__":
    main()
