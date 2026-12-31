"""Depth from frozen tokens with a small convolutional decoder instead of the linear probe.

    python -m llmenc.decoders.depth encoder KEY [KEY ...]     the best block for depth and the merger's output of an encoder
    python -m llmenc.decoders.depth depths KEY [KEY ...]      the convolutional decoder at three quarters of the depth, at the last block
                                                           and, if the best block is far from it, halfway: decoder/depths/
                                                           (the best block is run first if it is missing)
    python -m llmenc.decoders.depth lm                        Qwen3-VL-2B: what its language model receives and its layers,
                                                           with trained and with random weights
    python -m llmenc.decoders.depth show                      the table
    --last (encoder: the last block too, instead of the 2x2 cells), --only-best (encoder: the best block alone), --limit N (images per split, a smoke test that writes nothing)

A linear probe reads one token at a time. Inside a language model depth reads better than in the encoder with that probe,
and most of the gain comes from attention over the tokens before (llmenc.language.context). ProbeBench (Endo et al., 2026) finds depth
getting worse there, with a decoder of four convolutions. So, for the same images, places and targets as the linear probe:

    conv    1x1, 3x3, 3x3, 1x1 convolutions, 256 wide, batch norm and GELU between them (ProbeBench, appendix B.2)
    point   the same with 1x1 everywhere: as nonlinear, but each token alone
    linear  the ridge probe of vfm.probes.fit on the same tokens; has to repeat the stored value

The learning rate is chosen on the last fifth of the training images, then three seeds are trained on all of them.
"cells" puts the four tokens of each 2x2 block side by side, so that an encoder is read on the grid of the language model.
Writes lab/probes/decoder/<name>.json and .npz (squared error per test image, mean of the seeds).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import sys
import time

import numpy as np
import torch
from torch import nn

from vfm.layers import tap as layers
from vfm.probes import fit as P
from vfm.common import PROBES
from vfm.features.extract import resize

OUT, NYU, TMP = PROBES / "decoder", PROBES / "nyu", PROBES / "decoder" / "tmp"
ROWS, COLS, BATCH = 30, 40, 4
RATES, SEEDS, EPOCHS, IMAGES, DECAY = (3e-4, 1e-3, 3e-3), (0, 1, 2), 40, 16, 1e-3
DEVICE = P.DEVICE


def batch_of(tapped) -> int:
    """layers.Tapped stacks all blocks as float32, which does not fit beside a model of a billion weights."""
    return 1 if tapped.params > 900 else BATCH


def cell_of(place: torch.Tensor) -> torch.Tensor:
    return (place // COLS // 2) * (COLS // 2) + (place % COLS) // 2


class Targets:
    def __init__(self, limit: int | None):
        self.index = {s: np.load(NYU / f"{s}.index.npy")[:limit] for s in ("train", "test")}
        self.where = {s: torch.from_numpy(np.load(NYU / f"{s}.tokens.npy")[:limit].astype(np.int64)).to(DEVICE) for s in self.index}
        self.depth = {s: torch.from_numpy(np.load(NYU / f"{s}.logdepth.npy")[:limit]).to(DEVICE).float() for s in self.index}
        self.images = np.load(NYU / "images.npy", mmap_mode="r")

    def frames(self, split: str, at: int, count: int) -> torch.Tensor:
        some = self.index[split][at:at + count]
        return torch.from_numpy(np.ascontiguousarray(self.images[some])).to(DEVICE).permute(0, 3, 1, 2).float() / 255


class Maps:
    """Whole token maps on disk, float16: name -> split -> (images, tokens, channels)."""

    def __init__(self, targets: Targets):
        self.targets, self.files = targets, {}

    def add(self, name: str, split: str, at: int, x: torch.Tensor) -> None:
        if (name, split) not in self.files:
            TMP.mkdir(parents=True, exist_ok=True)
            shape = (len(self.targets.index[split]), *x.shape[1:])
            self.files[name, split] = np.lib.format.open_memmap(TMP / f"{name}.{split}.npy", "w+", np.float16, shape)
        self.files[name, split][at:at + len(x)] = x.float().clamp(-65000, 65000).half().cpu().numpy()

    def get(self, name: str, split: str) -> torch.Tensor:
        """The training maps go to the card, the test maps stay in memory and are read in small batches."""
        return torch.from_numpy(np.array(self.files[name, split])).to(DEVICE if split == "train" else "cpu")

    def names(self) -> list[str]:
        return list(dict.fromkeys(name for name, _ in self.files))


class Decoder(nn.Module):
    def __init__(self, width: int, side: int):
        super().__init__()
        hidden, extra = 256, {"kernel_size": side, "padding": side // 2, "padding_mode": "replicate" if side > 1 else "zeros"}
        self.net = nn.Sequential(nn.Conv2d(width, hidden, 1), nn.BatchNorm2d(hidden), nn.GELU(),
                                 nn.Conv2d(hidden, hidden, **extra), nn.BatchNorm2d(hidden), nn.GELU(),
                                 nn.Conv2d(hidden, hidden, **extra), nn.BatchNorm2d(hidden), nn.GELU(), nn.Conv2d(hidden, 1, 1))

    def forward(self, x):
        return self.net(x).flatten(1)


def train(x, mean, std, grid, where, truth, rows, side: int, rate: float, seed: int):
    """x (images, tokens, C) float16 on the card; fits log depth at the sampled places of the images `rows`."""
    torch.manual_seed(seed)
    model, middle = Decoder(x.shape[-1], side).to(DEVICE).train(), truth[rows].mean()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=DECAY)
    steps = max(1, len(rows) // IMAGES) * EPOCHS
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1, (s + 1) / (0.05 * steps)) * 0.5 * (1 + np.cos(np.pi * s / steps)))
    generator, step = torch.Generator().manual_seed(seed), 0
    while step < steps:
        for some in torch.randperm(len(rows), generator=generator).split(IMAGES):
            if step == steps or len(some) < min(IMAGES, len(rows)):
                break
            some = rows[some.to(DEVICE)]
            guess = model(((x[some].float() - mean) / std).transpose(1, 2).unflatten(2, grid)).gather(1, where[some])
            loss = (guess + middle - truth[some]).pow(2).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 35)
            optimizer.step()
            schedule.step()
            step += 1
    return model.eval(), middle


@torch.inference_mode()
def read(model, x, mean, std, grid, where, middle):
    return torch.cat([model(((x[a:a + 32].to(DEVICE).float() - mean) / std).transpose(1, 2).unflatten(2, grid)).gather(1, where[a:a + 32]) + middle
                      for a in range(0, len(x), 32)])


def fit(maps: Maps, name: str, targets: Targets, cells: bool = False, kinds: tuple = ("linear", "point", "conv")) -> tuple[dict, dict]:
    began, data, where = time.time(), {}, {}
    for split in ("train", "test"):
        x, grid = maps.get(name, split), (ROWS, COLS)
        if x.shape[1] == ROWS * COLS and cells:  # four tokens side by side
            x = x.unflatten(1, (ROWS // 2, 2, COLS // 2, 2)).permute(0, 1, 3, 2, 4, 5).flatten(3).flatten(1, 2)
        where[split] = targets.where[split]
        if x.shape[1] == ROWS * COLS // 4:
            grid, where[split] = (ROWS // 2, COLS // 2), cell_of(where[split])
        data[split] = x
    x = data["train"]
    wide = torch.zeros(2, x.shape[-1], device=DEVICE, dtype=torch.double)
    for part in x.split(32):
        flat = part.double().flatten(0, 1)
        wide += torch.stack([flat.sum(0), flat.pow(2).sum(0)])
    mean = wide[0] / x[..., 0].numel()
    std = (wide[1] / x[..., 0].numel() - mean ** 2).clamp_min(1e-12).sqrt().float()
    mean = mean.float()
    truth, row, errors = targets.depth, {"channels": x.shape[-1], "grid": list(grid)}, {}

    def score(guess: torch.Tensor) -> tuple[float, np.ndarray]:
        wrong = (guess.double().exp() - truth["test"].double().exp()).pow(2)
        return float(wrong.mean().sqrt()), wrong.mean(1).cpu().numpy()

    if "linear" in kinds and x.shape[-1] <= 1280:  # the stored ridge probe again, on these tokens (wider ones do not fit beside the maps)
        picked = {s: data[s].gather(1, where[s][:, :, None].expand(-1, -1, x.shape[-1]).to(data[s].device)).to(DEVICE).float().flatten(0, 1)
                  for s in data}
        stats = P.moments(picked["train"])
        weights, bias, _, _ = P.ridge_fit([P.standardized(picked["train"], stats)], truth["train"].reshape(-1, 1),
                                          P.held_start_of(*truth["train"].shape))
        guess = P.predict([P.standardized(picked["test"], stats)], weights, bias).reshape(truth["test"].shape)
        row["linear"], errors["linear"] = score(guess)
        del picked, weights
        torch.cuda.empty_cache()
    images = len(x)
    fifth = int(images * 0.8)
    first, last, everything = torch.arange(fifth, device=DEVICE), slice(fifth, images), torch.arange(images, device=DEVICE)
    for kind, side in (("point", 1), ("conv", 3)):
        if kind not in kinds:
            continue
        held = []
        for rate in RATES:
            model, middle = train(x, mean, std, grid, where["train"], truth["train"], first, side, rate, 0)
            guess = read(model, x[last], mean, std, grid, where["train"][last], middle)
            held.append(float((guess - truth["train"][last]).pow(2).mean()))
        rate, runs = RATES[int(np.argmin(held))], []
        for seed in SEEDS:
            model, middle = train(x, mean, std, grid, where["train"], truth["train"], everything, side, rate, seed)
            runs.append(score(read(model, data["test"], mean, std, grid, where["test"], middle)))
        row[kind] = {"depth_rmse": float(np.mean([r[0] for r in runs])), "seeds": [round(r[0], 5) for r in runs], "rate": rate, "held": held}
        errors[kind] = np.mean([r[1] for r in runs], 0)
    row["seconds"] = round(time.time() - began)
    return row, errors


def encoder(key: str, targets: Targets, limit: int | None, last: bool, only: bool = False) -> None:
    standard = json.loads((PROBES / "results" / f"{key}.json").read_text())["depth_rmse"]
    block, maps, merged = int(np.argmin(standard)), Maps(targets), []
    tapped = layers.load(key, DEVICE)
    merger = None if only else getattr(tapped.model, "merger", None)
    if merger is not None:
        merger.register_forward_hook(lambda module, args, output: merged.append(output.detach()))
    batch = batch_of(tapped)
    with torch.inference_mode():
        for split, rows in targets.index.items():
            for at in range(0, len(rows), batch):
                frames = targets.frames(split, at, batch)
                merged.clear()
                stream, _ = tapped(resize(frames, ROWS * tapped.encoder.patch, COLS * tapped.encoder.patch))
                maps.add(f"block{block + 1}", split, at, stream[:, block].float().flatten(1, 2))
                if last and block + 1 < len(standard):
                    maps.add(f"block{len(standard)}", split, at, stream[:, -1].float().flatten(1, 2))
                if merger is not None:
                    maps.add("merger", split, at, merged[-1].float().reshape(len(frames), ROWS * COLS // 4, -1))
    del tapped, merger, stream
    merged.clear()
    finish(key, maps, targets, limit, {"block": block + 1, "of": len(standard), "standard": min(standard), "standard_last": standard[-1]}, both=not last and not only)


def depths(key: str, targets: Targets, limit: int | None) -> None:
    """The convolutional decoder alone at two more depths, so that an encoder can be compared at the best of three."""
    if limit is None and not (OUT / f"{key}.json").exists():
        encoder(key, targets, limit, last=False, only=True)
        shutil.rmtree(TMP, ignore_errors=True)
        gc.collect()
        torch.cuda.empty_cache()
    done = json.loads((OUT / f"{key}.json").read_text())
    half, wanted = round(0.5 * done["of"]), {round(0.75 * done["of"]), done["of"]}
    if abs(done["block"] - half) > 0.1 * done["of"]:  # else the best block stands for the middle
        wanted.add(half)
    wanted = sorted(wanted - {int(label[5:]) for label in done["scores"] if label.startswith("block") and label[5:].isdigit()})
    tapped, maps = layers.load(key, DEVICE), Maps(targets)
    batch = batch_of(tapped)
    with torch.inference_mode():
        for split, rows in targets.index.items():
            for at in range(0, len(rows), batch):
                stream, _ = tapped(resize(targets.frames(split, at, batch), ROWS * tapped.encoder.patch, COLS * tapped.encoder.patch))
                for block in wanted:
                    maps.add(f"block{block}", split, at, stream[:, block - 1].float().flatten(1, 2))
    del tapped, stream
    finish(key, maps, targets, limit, {"of": done["of"]}, both=False, kinds=("conv",), folder=OUT / "depths")


def language(targets: Targets, limit: int | None, random: int | None, deepstack: bool, stages: list[int]) -> None:
    from llmenc.language.layers import Reader

    reader = Reader("qwen3vl-2b", None, random, torch.float16, deepstack=deepstack)
    maps = Maps(targets)
    for split, rows in targets.index.items():
        for at in range(0, len(rows), 2):
            frames = resize(targets.frames(split, at, 2), reader.side(ROWS // 2), reader.side(COLS // 2))
            for stage, x in reader(frames, stages).items():
                maps.add(f"stage{stage}", split, at, x)
    reader.model = reader.core = reader.lm = reader.layers = reader.last = None
    name = "qwen3vl-2b-lm" + ("" if random is None else f"-random{random}") + ("" if deepstack else "-nodeepstack")
    finish(name, maps, targets, limit, {"random": random, "deepstack": deepstack, "layers": reader.depth - 1}, both=False)


def finish(name: str, maps: Maps, targets: Targets, limit: int | None, about: dict, both: bool,
           kinds: tuple = ("linear", "point", "conv"), folder=OUT) -> None:
    gc.collect()
    torch.cuda.empty_cache()
    result, errors = {"name": name, **about, "scores": {}}, {}
    for spot in maps.names():
        for cells in ((False, True) if both and spot != "merger" else (False,)):
            label = spot + (".cells" if cells else "")
            row, wrong = fit(maps, spot, targets, cells, kinds)
            result["scores"][label] = row
            errors |= {f"{label}.{k}": v for k, v in wrong.items()}
            torch.cuda.empty_cache()
            line = f"linear {row['linear']:.3f}  " if "linear" in row else ""
            line += f"point {row['point']['depth_rmse']:.3f} {row['point']['seeds']}  " if "point" in row else ""
            print(f"[{name}] {label:16s} {line}"
                  f"conv {row['conv']['depth_rmse']:.3f} {row['conv']['seeds']}  ({row['seconds']} s)", flush=True)
    if limit is None:
        folder.mkdir(parents=True, exist_ok=True)
        np.savez(folder / f"{name}.npz", **errors)
        (folder / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")


def show() -> None:
    print(f"{'':44s}{'linear':>8s}{'point':>8s}{'conv':>8s}   seeds of conv")
    for path in sorted(OUT.glob("*.json")):
        d = json.loads(path.read_text())
        for label, row in d["scores"].items():
            linear = f"{row['linear']:8.3f}" if "linear" in row else " " * 8
            print(f"{d['name'] + ' ' + label:44s}{linear}{row['point']['depth_rmse']:8.3f}{row['conv']['depth_rmse']:8.3f}   {row['conv']['seeds']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=["encoder", "depths", "lm", "show"])
    parser.add_argument("keys", nargs="*")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--last", action="store_true")
    parser.add_argument("--only-best", action="store_true")
    args = parser.parse_args()
    if args.what == "show":
        show()
        return
    targets, failed = Targets(args.limit), []
    jobs = [(key, lambda key=key: encoder(key, targets, args.limit, args.last, args.only_best)) for key in args.keys] if args.what == "encoder" else [
        ("qwen3vl-2b-lm", lambda: language(targets, args.limit, None, True, [0, 1, 3, 8, 16, 28])),
        ("qwen3vl-2b-lm-nodeepstack", lambda: language(targets, args.limit, None, False, [1, 12, 28])),
        ("qwen3vl-2b-lm-random0", lambda: language(targets, args.limit, 0, True, [1, 3, 28])),
        ("qwen3vl-2b-lm-random0-nodeepstack", lambda: language(targets, args.limit, 0, False, [1, 28]))]
    folder = OUT
    if args.what == "depths":
        folder, jobs = OUT / "depths", [(key, lambda key=key: depths(key, targets, args.limit)) for key in args.keys]
    for name, job in jobs:
        if args.limit is None and (folder / f"{name}.json").exists():
            print(f"[{name}] already there", flush=True)
            continue
        began = time.time()
        try:
            job()
        except Exception as error:  # noqa: BLE001  one source must not stop the others
            print(f"FAILED {name}: {error!r}"[:400], flush=True)
            failed.append(name)
        finally:
            shutil.rmtree(TMP, ignore_errors=True)  # the token maps written above
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[{name}] {(time.time() - began) / 60:.0f} min", flush=True)
    sys.stdout.flush()
    os._exit(1 if failed else 0)


if __name__ == "__main__":
    main()
