"""Does a token say where in its merger block it sits?

    python -m llmenc.tokens.place KEY [KEY ...] [--normed] [--device cuda]

The principal components of an encoder trained from scratch behind a 2x2 patch
merger show a fine checkerboard. llmenc.tokens.detail found that this is not shared
content: a token reads its block mate's pixels no better than those of the
neighbor across the block edge. The other thing a checkerboard can be is a
code for the token's place in its block (top left, top right, ...), which the
merger can use to tell its four inputs apart. This script measures that, from
the tokens llmenc.tokens.bank banked (the 64 sampled tokens of each of 2,000 ADE20K
validation images, 32x32 tokens a frame), at the two banked depths:

    share      of the variance of the tokens that lies between the means of the
               period x period places (the checkerboard's share of the features)
    norms      the median norm of the tokens at each place (in Kimi K3's last
               block one corner of every block has a twentieth of the others')
    class      accuracy of a readout of the ADE20K class fitted and scored on the
               tokens of one place alone (does a marked token still describe
               its own patch?)

and, beside them, ``first_component``: the share of the tokens' variance that
lies along one direction.
    accuracy   of a linear readout of the place, fit on the first 1,000 images
               and scored on the other 1,000: the mean over the places of the
               share of a place's tokens read right (chance is 1 / period^2)

for periods 2 and 3. An encoder has one merger, so the other period is its
control: learned position embeddings alone make neither period readable.
Tokens above three times the median norm are scaled down to it, as in
llmenc.tokens.detail; none is left out, because in some encoders the high-norm
tokens sit at one place of the block and leaving them out would empty it.
Written to ``mllm/lattice/<KEY>.code.json``.

Most of these encoders end in a normalization layer that the merger reads
through (vfm.layers.tap names it). ``--normed`` adds an ``output`` entry: the same
two numbers for the last block after that layer, and the share of tokens above
three times the median norm before and after it. A layer norm rescales every
token, so it can remove both a large norm and a large mark. It loads the
encoder for that layer's weights: on the CPU, or with ``--device cuda`` for an
encoder too large for main memory. A run without ``--normed`` keeps the
``output`` entry of an earlier run.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from vfm.common import LAB, PROBES

OUT = LAB / "mllm" / "lattice"
BANK = LAB / "mllm" / "new" / "bank"
GRID = 32
RIDGE = 1e-2


def measure(x: torch.Tensor, place: torch.Tensor, fit: torch.Tensor, classes: int) -> dict:
    """x (n, c) centered; place (n,) in 0..classes-1; fit marks the rows the readout is fit on."""
    total = float(x.pow(2).sum())
    means = torch.zeros(classes, x.shape[1], dtype=x.dtype).index_add_(0, place, x)
    count = torch.bincount(place, minlength=classes).clamp_min(1)
    means = means / count[:, None]
    between = float((means.pow(2).sum(1) * count).sum())
    onehot = torch.nn.functional.one_hot(place, classes).float()
    xf, yf = x[fit], onehot[fit] - 1.0 / classes
    xx = (xf.T @ xf).double()
    eye = torch.eye(xx.shape[0], dtype=xx.dtype)
    w = torch.linalg.solve(xx + RIDGE * torch.trace(xx) / xx.shape[0] * eye, (xf.T @ yf).double()).float()
    right = ((x[~fit] @ w).argmax(1) == place[~fit]).float()
    recall = torch.zeros(classes).index_add_(0, place[~fit], right) / torch.bincount(place[~fit], minlength=classes).clamp_min(1)
    return {"share": between / total, "accuracy": float(recall.mean()), "chance": 1.0 / classes}


def first_component(x: torch.Tensor, sample: int = 32768) -> dict:
    """Share of the variance that lies along one direction: of the tokens as they are, and of their directions.

    A share near 1 means the tokens differ mostly in how much they have of one
    vector; cosine similarity between such tokens says little about content
    until that direction is removed. Principal components of a fixed sample.
    """
    pick = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:sample]
    out = {}
    for name, part in (("as_is", x[pick]), ("unit", torch.nn.functional.normalize(x[pick] - x[pick].mean(0), dim=-1))):
        part = part - part.mean(0)
        values, vectors = torch.linalg.eigh((part.T @ part).double())
        out[name] = float(values[-1] / part.pow(2).sum())
        # is the direction a few channels? the number of channels that hold 90% of its squared weights
        energy = vectors[:, -1].pow(2).sort(descending=True).values.cumsum(0)
        out[f"{name}_channels_for_90"] = int((energy < 0.9).sum()) + 1
    return out


def class_readout(x: torch.Tensor, labels: torch.Tensor, fit: torch.Tensor, test: torch.Tensor) -> float:
    """Accuracy of a ridge readout of the ADE20K class, fitted and scored on the given tokens alone.

    Channels are standardized with the fitting tokens' statistics, so a group of
    tokens at another scale (Kimi K3's corner tokens) gets a fair readout.
    """
    mean, std = x[fit].mean(0), x[fit].std(0).clamp_min(1e-6)
    xf, xt = (x[fit] - mean) / std, (x[test] - mean) / std
    y = torch.nn.functional.one_hot(labels[fit], 150).float()
    y = y - y.mean(0)
    xx = (xf.T @ xf).double()
    eye = torch.eye(xx.shape[0], dtype=xx.dtype)
    w = torch.linalg.solve(xx + 0.1 * torch.trace(xx) / xx.shape[0] * eye, (xf.T @ y).double()).float()
    return float(((xt @ w).argmax(1) == labels[test]).float().mean())


def places(x: torch.Tensor, row: torch.Tensor, col: torch.Tensor, image: torch.Tensor, labels: torch.Tensor) -> dict:
    """x (n, c) in any units: the share of high-norm tokens, and the two readouts with those tokens scaled down."""
    norm = x.norm(dim=-1, keepdim=True)
    limit = 3 * norm.median()
    high = norm[:, 0] > limit
    entry = {"scaled_down": float(high.float().mean()), "first_component": first_component(x)}
    x = x * (limit / norm).clamp(max=1)
    x = x - x.mean(0)
    for period in (2, 3):
        place = (row % period) * period + col % period
        entry[f"period{period}"] = measure(x, place, image < 1000, period * period)
        # median norm of the tokens at each place, over the median of all (before the scaling down)
        entry[f"period{period}"]["median_norm_by_place"] = [float(norm[place == i].median() / norm.median())
                                                           for i in range(period * period)]
        # does the token at each place describe its own patch as well as the others? one class readout per place
        entry[f"period{period}"]["class_readout_by_place"] = [
            class_readout(x, labels, (place == i) & (image < 1000), (place == i) & (image >= 1000)) for i in range(period * period)]
        # where the high-norm tokens sit: the largest share of them at one place of the block
        if high.any():
            at = torch.bincount(place[high], minlength=period * period).float()
            entry[f"period{period}"]["high_norm_at_one_place"] = float(at.max() / at.sum())
    return entry


def run(key: str, normed: bool = False, device: str = "cpu") -> dict:
    bank = np.load(BANK / f"{key}.npy", mmap_mode="r")
    meta = json.loads((BANK / f"{key}.json").read_text())
    tokens = torch.from_numpy(np.load(PROBES / "ade" / "val.tokens.npy").astype(np.int64))  # (2000, 64) on 32x32
    row, col = (tokens // GRID).flatten(), (tokens % GRID).flatten()
    image = torch.arange(tokens.numel()) // tokens.shape[1]
    labels = torch.from_numpy(np.load(PROBES / "ade" / "val.labels.npy").astype(np.int64)).flatten() - 1
    out = {"key": key, "blocks": meta["blocks"], "width": int(bank.shape[-1]), "depths": []}
    for slot, block in enumerate(meta["blocks"]):
        x = torch.from_numpy(np.asarray(bank[slot], dtype=np.float32))  # in units of the median norm
        out["depths"].append({"block": block, **places(x, row, col, image, labels)})
    if normed:
        from vfm.layers import tap as layers

        tapped = layers.load(key, device)
        if tapped.norm_name:
            x = torch.from_numpy(np.asarray(bank[-1], dtype=np.float32)) * meta["median_norm"][-1]
            x = torch.cat([tapped.normed(part.to(device)).cpu() for part in x.split(16384)])
            out["output"] = {"norm": tapped.norm_name, **places(x, row, col, image, labels)}
        else:
            out["output"] = None
        del tapped
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("keys", nargs="+")
    parser.add_argument("--normed", action="store_true", help="also the last block after the encoder's final norm")
    parser.add_argument("--device", default="cpu", help="where --normed loads the encoder")
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    for key in args.keys:
        if not (BANK / f"{key}.npy").exists():
            print(f"[{key}] no bank")
            continue
        result = run(key, args.normed, args.device)
        path = OUT / f"{key}.code.json"
        if not args.normed and path.exists():
            earlier = json.loads(path.read_text())
            if "output" in earlier:
                result["output"] = earlier["output"]
        path.write_text(json.dumps(result, indent=1))
        for d in result["depths"]:
            two, three = d["period2"], d["period3"]
            print(f"[{key}] block {d['block']:2d}: 2x2 share {two['share']:.4f} accuracy {two['accuracy']:.3f} (chance 0.25) | "
                  f"3x3 share {three['share']:.4f} accuracy {three['accuracy']:.3f} (chance 0.111)", flush=True)
        if args.normed:
            o, raw = result["output"], result["depths"][-1]
            if o is None:
                print(f"[{key}] no final norm: the merger reads the last block as it is "
                      f"(high-norm tokens {raw['scaled_down']:.3f})", flush=True)
            else:
                print(f"[{key}] after {o['norm']}: 2x2 share {o['period2']['share']:.4f} accuracy {o['period2']['accuracy']:.3f} | "
                      f"3x3 share {o['period3']['share']:.4f} accuracy {o['period3']['accuracy']:.3f} | high-norm tokens "
                      f"{raw['scaled_down']:.3f} before, {o['scaled_down']:.3f} after", flush=True)


if __name__ == "__main__":
    main()
