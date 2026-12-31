"""What can an untrained layer of a language model add to the image tokens? Linear depth on NYU with simple additions to each token.

    python -m llmenc.language.context KEY [KEY ...]     writes lab/probes/context/<KEY>.json
    python -m llmenc.language.context show              the table

A language model with random weights brings the depth of the merger's output back (llmenc.language.layers, --random-lm). Attention
mixes tokens and the MLP is a nonlinear function of each one, so the ridge probe of vfm.probes.fit reads, next to the token:

    place        its cell on the 15x20 grid, one-hot
    all          the mean of the image's tokens
    before       the mean of the tokens up to it in raster order: causal attention with equal weights
    nonlinear    as many random GELU features of the same token: an MLP nobody trained

at the merger's output, where there is one, and at the encoder's best block for depth. The plain scores must match
probes/results/<KEY>.json and stage 0 of llm/<KEY>.json.
"""

from __future__ import annotations

import gc
import json
import shutil
import sys
import time

import numpy as np
import torch

from vfm.layers import tap as layers
from vfm.probes import fit as P
from vfm.common import PROBES
from vfm.features.extract import resize

OUT, NYU, TMP = PROBES / "context", PROBES / "nyu", PROBES / "context" / "tmp"
ROWS, COLS, BATCH, WIDE = 30, 40, 4, 6000
VARIANTS = [(), ("place",), ("all",), ("all", "place"), ("before",), ("before", "place"), ("nonlinear",), ("before", "nonlinear")]
narrow_solve = P.Ridge.solve


def solve(self, ridges=P.RIDGES):
    """As vfm.probes.fit.Ridge.solve, on the CPU where the matrices do not fit beside the tokens on an 8 GB card."""
    if len(self.z) <= WIDE:
        return narrow_solve(self, ridges)
    z_mean, y_mean = (self.z / self.count).cpu(), (self.y / self.count).cpu()
    covariance = self.zz.cpu().div_(self.count).addr_(z_mean, z_mean, alpha=-1)
    cross = self.zy.cpu() / self.count - torch.outer(z_mean, y_mean)
    values, vectors = torch.linalg.eigh(covariance)
    del covariance
    rotated, values = vectors.T @ cross, values.clamp_min(0)
    out = []
    for ridge in ridges:
        weights = vectors @ (rotated / (values + ridge).unsqueeze(1))
        out.append((weights.to(P.DEVICE), (y_mean - z_mean @ weights).to(P.DEVICE)))
    return out


P.Ridge.solve = solve


def store(key: str, index: dict, tokens: dict, block: int) -> list[str]:
    """Writes the token, the mean up to it and the image's mean, per split, for the best block and the merger's output."""
    tapped, merged = layers.load(key, "cuda"), []
    merger = getattr(tapped.model, "merger", None)
    if merger is not None:
        merger.register_forward_hook(lambda module, args, output: merged.append(output.detach()))
    images = np.load(NYU / "images.npy", mmap_mode="r")
    files, spots = {}, []
    with torch.no_grad():
        for split, rows in index.items():
            for at in range(0, len(rows), BATCH):
                some = rows[at:at + BATCH]
                frames = torch.from_numpy(np.ascontiguousarray(images[some])).to("cuda").permute(0, 3, 1, 2).float() / 255
                merged.clear()
                stream, _ = tapped(resize(frames, ROWS * tapped.encoder.patch, COLS * tapped.encoder.patch))
                where = torch.from_numpy(tokens[split][at:at + len(some)].astype(np.int64)).to("cuda")
                maps = {"block": (stream[:, block].to("cuda").float().flatten(1, 2), where)}
                if merger is not None:
                    maps["merger"] = (merged[-1].float().reshape(len(some), ROWS * COLS // 4, -1),
                                      (where // COLS // 2) * (COLS // 2) + (where % COLS) // 2)
                spots = list(maps)
                for spot, (x, place) in maps.items():
                    before = x.cumsum(1) / torch.arange(1, x.shape[1] + 1, device="cuda").view(1, -1, 1)
                    pick = lambda y: y.gather(1, place[:, :, None].expand(-1, -1, y.shape[-1])).half().cpu().numpy()  # noqa: B023, E731
                    for name, value in (("token", pick(x)), ("before", pick(before)), ("all", x.mean(1).half().cpu().numpy())):
                        name = f"{spot}.{name}.{split}"
                        if name not in files:
                            files[name] = np.lib.format.open_memmap(TMP / f"{name}.npy", "w+", np.float16, (len(rows), *value.shape[1:]))
                        files[name][at:at + len(some)] = value
    for file in files.values():
        file.flush()
    return spots


def run(key: str) -> None:
    path = OUT / f"{key}.json"
    if path.exists():
        print(f"[{key}] already there", flush=True)
        return
    TMP.mkdir(parents=True, exist_ok=True)
    began = time.time()
    index = {s: np.load(NYU / f"{s}.index.npy") for s in ("train", "test")}
    tokens = {s: np.load(NYU / f"{s}.tokens.npy") for s in ("train", "test")}
    log_train = torch.from_numpy(np.load(NYU / "train.logdepth.npy")).reshape(-1, 1).to("cuda")
    log_test = torch.from_numpy(np.load(NYU / "test.logdepth.npy")).reshape(-1).to("cuda").double()
    held = P.held_start_of(*tokens["train"].shape)
    standard = json.loads((PROBES / "results" / f"{key}.json").read_text())["depth_rmse"]
    block = int(np.argmin(standard))
    result = {"key": key, "block": block + 1, "of": len(standard), "standard": min(standard), "scores": {}}
    errors = {}
    try:
        spots = store(key, index, tokens, block)
        gc.collect()
        torch.cuda.empty_cache()

        def source(spot: str, name: str, split: str) -> torch.Tensor:
            """(N, C) float32 on the GPU"""
            if name == "place":
                t = torch.from_numpy(tokens[split].astype(np.int64)).to("cuda").flatten()
                return torch.nn.functional.one_hot((t // COLS // 2) * (COLS // 2) + (t % COLS) // 2, ROWS * COLS // 4).float()
            if name == "nonlinear":
                x = np.load(TMP / f"{spot}.token.{split}.npy", mmap_mode="r").reshape(-1, widths[spot])
                generator = torch.Generator("cuda").manual_seed(0)
                mix = torch.randn(x.shape[1], x.shape[1], device="cuda", generator=generator) / x.shape[1] ** 0.5
                mean, std = scales[spot]
                return torch.cat([torch.nn.functional.gelu((torch.from_numpy(np.array(x[a:a + 8192])).to("cuda").float() - mean) / std @ mix)
                                  for a in range(0, len(x), 8192)])
            x = torch.from_numpy(np.array(np.load(TMP / f"{spot}.{name}.{split}.npy", mmap_mode="r"))).to("cuda").float()
            return x.repeat_interleave(tokens[split].shape[1], 0) if name == "all" else x.flatten(0, 1)

        widths, scales = {}, {}
        for spot in spots:
            x = source(spot, "token", "train")
            widths[spot], scales[spot] = x.shape[1], (x.mean(0), x.std(0).clamp_min(1e-6))
            del x
            for variant in VARIANTS:
                if len({"before", "nonlinear"} & set(variant)) == 2 and widths[spot] > 2048:
                    continue  # three wide inputs do not fit on an 8 GB card
                stats, parts = [], []
                for name in ("token", *variant):
                    x = source(spot, name, "train")
                    stats.append(P.moments(x))
                    parts.append(P.standardized(x, stats[-1]))
                    del x
                    torch.cuda.empty_cache()
                weights, intercept, ridge, _ = P.ridge_fit(parts, log_train, held)
                del parts
                torch.cuda.empty_cache()
                parts = []
                for name, s in zip(("token", *variant), stats):
                    parts.append(P.standardized(source(spot, name, "test"), s))
                    torch.cuda.empty_cache()
                guess = P.predict(parts, weights, intercept).squeeze(1)
                del parts, weights
                torch.cuda.empty_cache()
                name = "+".join(("token", *variant))
                result["scores"].setdefault(spot, {})[name] = {"depth_rmse": P.depth_scores(guess, log_test)["depth_rmse"], "ridge": ridge}
                errors[f"{spot}.{name}"] = (guess.exp() - log_test.exp()).pow(2).reshape(tokens["test"].shape).mean(1).cpu().numpy()
                print(f"[{key}] {spot} {name}: {result['scores'][spot][name]['depth_rmse']:.3f} m", flush=True)
        np.savez(OUT / f"{key}.npz", **errors)  # squared error per test image, for paired intervals
        path.write_text(json.dumps(result, indent=1) + "\n")
        print(f"[{key}] {(time.time() - began) / 60:.0f} min", flush=True)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)  # the tokens written above


def show() -> None:
    names = ["+".join(("token", *v)) for v in VARIANTS]
    print(f"{'':30s}" + "".join(f"{n.replace('token+', '+'):>18s}" for n in names))
    for path in sorted(OUT.glob("*.json")):
        d = json.loads(path.read_text())
        for spot, scores in d["scores"].items():
            label = f"{d['key']} " + (f"block {d['block']}/{d['of']}" if spot == "block" else spot)
            print(f"{label:30s}" + "".join(f"{scores[n]['depth_rmse']:18.3f}" if n in scores else f"{'':>18s}" for n in names))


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
