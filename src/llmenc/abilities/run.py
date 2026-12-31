"""Run the visual-ability tests of one encoder, one after the other, with the encoder loaded once.

    python -m llmenc.abilities.run MODEL [--only TEST ...] [--reduced] [--no-best] [--force] [--anomaly-categories NAME ...]

    MODEL   a key of vfm.layers.tap, or ``untrained`` (SigLIP 2 So400m/16-512's architecture, freshly initialized)
    TEST    normals instances edges parts views video scene anomaly   (default: all)
            also video-davis, video-tapvid, anomaly-mvtec, anomaly-visa for one half of a test

``--reduced`` is the short set for the encoders that are not in the post's main lines: normals, instances,
edges, the DAVIS test on every second sequence and defects on a fixed subset of categories.

The best semantic block comes from ``lab/probes/results/MODEL.json``. If that file is missing the
run stops before it starts, so that no result is written without that depth by accident; ``--no-best``
runs without it on purpose (``untrained`` never has it).

A test whose result exists is skipped; nothing is overwritten without
``--force``. Results go to ``lab/abilities/<MODEL>/<test>.json`` (and
``.npz`` with the per-image numbers), the defect test to
``lab/anomaly/<MODEL>/``. ``instances`` and ``edges`` share one pass
over the COCO images when both are asked for. A test that fails is reported
and the others still run; the exit code is 1 if any failed.

Each test is documented in its own file (llmenc.abilities.normals, llmenc.abilities.instances,
llmenc.abilities.edges, llmenc.abilities.parts, llmenc.abilities.views, llmenc.abilities.video, llmenc.abilities.scene,
llmenc.abilities.anomaly) and can be run on its own. ``llmenc.abilities.table`` turns
the results into the table of changes per line of encoders.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import traceback

import torch

from llmenc.abilities.common import ABILITIES, ANOMALY, UNTRAINED, Feats, best_block, done

TESTS = ["normals", "instances", "edges", "parts", "views", "video", "scene", "anomaly"]
REDUCED = ["normals", "instances", "edges", "video-davis", "anomaly"]
OPTIONAL = ["video-davis", "video-tapvid", "anomaly-mvtec", "anomaly-visa"]


def finished(key: str, test: str) -> bool:
    if test == "video":
        return done(ABILITIES, key, "video_davis") and done(ABILITIES, key, "video_tapvid")
    if test == "anomaly":
        return done(ANOMALY, key, "mvtec") and done(ANOMALY, key, "visa")
    if test.startswith("anomaly-"):
        return done(ANOMALY, key, test.split("-")[1])
    return done(ABILITIES, key, test.replace("-", "_"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("--only", nargs="+", default=None, choices=TESTS + OPTIONAL)
    parser.add_argument("--reduced", action="store_true", help="the short set of tests, on subsets of DAVIS and of the defect categories")
    parser.add_argument("--no-best", action="store_true", help="run although the encoder has no probe result (no best semantic block)")
    parser.add_argument("--force", action="store_true", help="replace existing results")
    parser.add_argument("--anomaly-categories", nargs="+", default=None, help="a pilot of the defect test on these categories")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    key = args.model
    args.only = args.only or (REDUCED if args.reduced else TESTS)
    if key != UNTRAINED and best_block(key) is None and not args.no_best:
        raise SystemExit(f"[{key}] no probes/results/{key}.json: the best semantic block is unknown. "
                         "Run the probes first, or pass --no-best to run without that depth.")
    pilot = args.anomaly_categories is not None
    todo = [t for t in args.only if args.force or not finished(key, t) or (t.startswith("anomaly") and pilot)]
    if not todo:
        print(f"[{key}] nothing to do")
        return
    started = time.time()
    feats = Feats(key, args.device)
    print(f"[{key}] loaded in {time.time() - started:.0f} s: {json.dumps(feats.meta())}", flush=True)
    failed, seconds = [], {}
    for test in todo:
        tick = time.time()
        try:
            if test == "normals":
                from llmenc.abilities import normals

                normals.run(key, feats, args.force)
            elif test == "instances":
                if "edges" in todo:
                    continue  # computed in the pass of the edge test
                from llmenc.abilities import instances

                instances.run(key, feats, args.force)
            elif test == "edges":
                from llmenc.abilities import edges

                edges.run(key, feats, args.force, with_instances="instances" in todo)
            elif test == "parts":
                from llmenc.abilities import parts

                parts.run(key, feats, args.force)
            elif test == "views":
                from llmenc.abilities import views

                views.run(key, feats, args.force)
            elif test.startswith("video"):
                from llmenc.abilities import video

                video.run(key, feats, args.force, parts=[test.split("-")[1]] if "-" in test else ("davis", "tapvid"),
                               subset=args.reduced)
            elif test == "scene":
                from llmenc.abilities import scene

                scene.run(key, feats, args.force)
            elif test.startswith("anomaly"):
                from llmenc.abilities import anomaly

                anomaly.run(key, feats, args.force, only=args.anomaly_categories, subset=args.reduced,
                            data=[test.split("-")[1]] if "-" in test else ("mvtec", "visa"))
        except Exception:  # one test must not take the others down
            traceback.print_exc()
            failed.append(test)
        seconds[test] = round(time.time() - tick)
        gc.collect()
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
            print(f"[{key}] {test}: {seconds[test]} s, peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
            torch.cuda.reset_peak_memory_stats()
    print(f"[{key}] finished in {(time.time() - started) / 60:.1f} min: {seconds}" + (f"; FAILED: {failed}" if failed else ""), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
