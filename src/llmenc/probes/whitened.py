"""Do the linear segmentation and depth scores depend on the conditioning of the features?

    python -m llmenc.probes.whitened KEY [KEY ...]      writes probes/check-depths/<KEY>.json
    python -m llmenc.probes.whitened show               the table of all encoders done so far

vfm.probes.fit standardizes every channel. Tokens hundreds of times larger than the rest (GLM-5.4 from block 14 on) then
set the scale of the channels, the other tokens are squeezed, and the penalty weighs more for them: GLM-5.4's block 18
scores 0.09 mIoU, and 0.32 on whitened features. This repeats both probes on whitened features, with the functions of
vfm.probes.check, at the places the post speaks about: half and three quarters of the depth, the last block, the output
after the final norm, and the blocks the standard probes found best.
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time

import numpy as np
import torch

from vfm.probes import check as C
from vfm.probes import fit as P
from vfm.common import PROBES

OUT = PROBES / "check-depths"


def places(depth: int, standard: dict) -> list[tuple[int, bool]]:
    """(zero-based block, through the final norm)"""
    blocks = {round(depth * f) - 1 for f in (0.5, 0.75, 1.0)}
    blocks |= {int(np.argmax(standard["miou"])), int(np.argmin(standard["depth_rmse"]))}
    return [(b, False) for b in sorted(blocks)] + [(depth - 1, True)]


def run(key: str) -> None:
    path, folder = OUT / f"{key}.json", PROBES / "bank" / key
    if path.exists():
        print(f"[{key}] already there", flush=True)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    P.L2S = C.L2S
    began = time.time()
    try:
        subprocess.run([sys.executable, "vfm.probes.bank", key, "--only", "ade", "noise", "nyu"], check=True)
        banked = time.time() - began
        probes = P.Probes(key)
        standard = json.loads((PROBES / "results" / f"{key}.json").read_text())
        rows = []
        for block, norm in places(probes.depth, standard):
            if norm and probes.ade_train.meta["norm"]["kind"] == "none":
                continue  # no final norm: the output is the last block
            z = lambda source, reference: probes.z(source, reference, block, norm)  # noqa: B023, E731
            train = z(probes.ade_train, probes.ade_train)
            matrix = C.whitener(train)
            train = C.apply(train, matrix)
            weight, bias, l2 = P.softmax_select([train], probes.y_train, probes.held_ade)
            del train
            val = C.apply(z(probes.ade_val, probes.ade_train), matrix)
            scores, _ = P.segmentation_scores(P.softmax_logits([val], weight, bias).argmax(1), probes.y_val)
            del val, matrix
            torch.cuda.empty_cache()
            train = z(probes.nyu_train, probes.nyu_train)
            matrix = C.whitener(train)
            train = C.apply(train, matrix)
            w, b, ridge, _ = P.ridge_fit([train], probes.log_train, probes.held_nyu)
            del train
            test = C.apply(z(probes.nyu_test, probes.nyu_train), matrix)
            depth = P.depth_scores(P.predict([test], w, b).squeeze(1), probes.log_test.double())["depth_rmse"]
            del test, matrix
            torch.cuda.empty_cache()
            before = standard["combos"]["output"] if norm else {k: standard[k][block] for k in ("miou", "depth_rmse")}
            rows.append({"place": "output" if norm else f"block {block + 1}", "miou": [before.get("miou"), round(scores["miou"], 5)],
                         "depth_rmse": [before.get("depth_rmse"), round(depth, 5)], "l2": l2, "ridge": ridge})
            print(f"[{key}] {rows[-1]['place']:9s} of {probes.depth}: mIoU {before.get('miou'):.3f} -> {scores['miou']:.3f} whitened; "
                  f"depth {before.get('depth_rmse'):.3f} -> {depth:.3f}", flush=True)
        path.write_text(json.dumps({"key": key, "depth": probes.depth, "rows": rows}) + "\n")
        print(f"[{key}] {(time.time() - began) / 60:.0f} min, {banked / 60:.0f} of them for the tokens", flush=True)
    finally:
        for file in folder.glob("*.npy"):  # tokens written above, about 30 GB
            file.unlink()


def show() -> None:
    """Best place and what the last block and the output cost, standard and whitened."""
    for path in sorted(OUT.glob("*.json")):
        d = json.loads(path.read_text())
        for field, pick in (("miou", max), ("depth_rmse", min)):
            line = []
            for version in (0, 1):
                scores = {r["place"]: r[field][version] for r in d["rows"]}
                best = pick(scores, key=scores.get)
                end = scores[f"block {d['depth']}"]
                line.append(f"best {scores[best]:.3f} at {best:9s} last {end:.3f} output {scores.get('output', end):.3f}")
            print(f"{d['key']:18s} {field:10s} " + "   | whitened ".join(line))


def main() -> None:
    if sys.argv[1:] == ["show"]:
        show()
        return
    failed = []
    for key in sys.argv[1:]:
        try:
            run(key)
        except Exception as error:  # noqa: BLE001  one encoder must not stop the others
            print(f"FAILED {key}: {error!r}"[:300], flush=True)
            failed.append(key)
        gc.collect()
        torch.cuda.empty_cache()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
