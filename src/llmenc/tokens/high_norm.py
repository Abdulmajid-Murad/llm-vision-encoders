"""What an encoder's high-norm tokens hold: are they registers?

    python -m llmenc.tokens.high_norm KEY [KEY ...] [--normed]

Darcet et al. (2024) found that vision transformers turn some patch tokens in
plain regions into scratch space: their norm grows, they stop describing their
own patch, and they hold facts about the whole image. They called the cure
registers. The last block of Qwen3-VL's encoder has many tokens of this kind
(norm above three times the median). This script asks of them what Darcet et
al. asked, from files that exist already and without running an encoder:

    where      share of high-norm tokens; how many per image; the ADE20K classes
               they fall on against the classes' base rates; whether their patches
               are plainer than the rest (standard deviation of the patch's pixels)
    own patch  accuracy of the linear class probe of the last block on high-norm
               tokens and on the others, and of the probe of the block before on
               the same two groups of tokens (were they already hard to read?)
    the image  from the mean of an image's high-norm tokens, a linear readout of
               (a) the image's scene label and (b) which classes are in the image
               (the histogram of its 64 sampled tokens); the same from the mean
               of as many ordinary tokens of that image, and from all 64

It reads ``mllm/new/bank/<KEY>.npy`` (llmenc.tokens.bank: the last block at the
64 sampled tokens of each of 2,000 validation images, in units of the median
norm), ``probes/results/<KEY>.npz`` (the probes' predictions at those tokens)
and the prepared ADE20K validation data. Written to ``mllm/registers/<KEY>.json``.

``--normed`` asks the same of the tokens the merger reads: the last block after
the encoder's final normalization layer (vfm.layers.tap names it; the encoder is
loaded on the CPU for its weights). That layer rescales every token, so the set
of high-norm tokens changes: it empties in Kimi K2.5 and MiMo, grows in the
Qwen encoders, and in Kimi K3 becomes one corner of every 2x2 block. Written to
``mllm/registers/<KEY>.out.json``; the class probe is still the last block's.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from vfm.common import DATASETS, LAB, PROBES

OUT = LAB / "mllm" / "registers"
BANK = LAB / "mllm" / "new" / "bank"
FACTOR = 3.0  # as render.OUTLIER_FACTOR and the draft's "above three times the median"
MIN_HIGH = 4  # an image enters the image-level test with at least this many high-norm tokens
RIDGES = (1e-2, 1e-1, 1.0, 10.0)


def scenes() -> np.ndarray:
    """Scene label of each of the 2,000 validation images, in the order of the prepared data."""
    lines = (DATASETS / "ade20k" / "ADEChallengeData2016" / "sceneCategories.txt").read_text().split("\n")
    pairs = sorted(line.split() for line in lines if line.startswith("ADE_val"))
    return np.array([scene for _, scene in pairs])


def readout(x_fit, y_fit, x_test, y_test) -> tuple[float, float]:
    """Ridge from x to the columns of y; returns (variance explained, share of rows whose largest column is right)."""
    mean_x, mean_y = x_fit.mean(0), y_fit.mean(0)
    xf, yf = x_fit - mean_x, y_fit - mean_y
    half = len(xf) * 3 // 4
    xx, xy = (xf[:half].T @ xf[:half]).double(), (xf[:half].T @ yf[:half]).double()
    scale = torch.trace(xx) / xx.shape[0]
    eye = torch.eye(xx.shape[0], dtype=xx.dtype)
    best, ridge_best = -1e9, RIDGES[0]
    for ridge in RIDGES:
        w = torch.linalg.solve(xx + ridge * scale * eye, xy).float()
        r = yf[half:] - xf[half:] @ w
        score = 1 - float(r.pow(2).sum() / yf[half:].pow(2).sum())
        if score > best:
            best, ridge_best = score, ridge
    xx, xy = (xf.T @ xf).double(), (xf.T @ yf).double()
    w = torch.linalg.solve(xx + ridge_best * torch.trace(xx) / xx.shape[0] * eye, xy).float()
    pred = (x_test - mean_x) @ w
    yt = y_test - mean_y
    explained = 1 - float((yt - pred).pow(2).sum() / yt.pow(2).sum())
    right = float((pred.argmax(1) == yt.argmax(1)).float().mean())
    return explained, right


def run(key: str, normed: bool = False) -> dict | None:
    tokens = torch.from_numpy(np.load(BANK / f"{key}.npy", mmap_mode="r")[1].astype(np.float32))  # last block
    meta = json.loads((BANK / f"{key}.json").read_text())
    if normed:
        from vfm.layers import tap as layers

        tapped = layers.load(key, "cpu")
        if not tapped.norm_name:
            return None
        tokens = torch.cat([tapped.normed(part * meta["median_norm"][1]) for part in tokens.split(16384)]).clone()
        tokens = tokens / tokens.norm(dim=-1).median()
        del tapped
    labels = torch.from_numpy(np.load(PROBES / "ade" / "val.labels.npy").astype(np.int64))  # (2000, 64), 1..150
    images, per_image = labels.shape
    tokens = tokens.view(images, per_image, -1)
    norm = tokens.norm(dim=-1)  # in units of the median
    high = norm > FACTOR
    classes = json.loads((PROBES / "ade" / "meta.json").read_text())["classes"]
    out = {"key": key, "block": meta["blocks"][1], "after_final_norm": normed, "share_high": float(high.float().mean()),
           "images_with_any": float(high.any(1).float().mean()), "max_over_median": float(norm.max())}
    if high.sum() < 200:
        out["note"] = "too few high-norm tokens for the tests"
        return out

    # Where they are.
    base = torch.bincount(labels.flatten(), minlength=151).float()
    found = torch.bincount(labels[high], minlength=151).float()
    lift = (found / found.sum()) / (base / base.sum()).clamp_min(1e-9)
    order = torch.argsort(found, descending=True)[:8].tolist()
    out["classes"] = [{"class": classes[i - 1], "share_of_high": float(found[i] / found.sum()), "lift": float(lift[i])} for i in order]
    pixels = torch.from_numpy(np.load(PROBES / "ade" / "val.pixels.npy")).float().view(images, per_image, -1)
    contrast = pixels.std(dim=-1)
    out["patch_contrast"] = {"high": float(contrast[high].mean()), "ordinary": float(contrast[~high].mean()),
                             "share_of_high_among_plainest_fifth": float(high[contrast <= contrast.quantile(0.2)].float().mean()),
                             "share_of_high_among_busiest_fifth": float(high[contrast >= contrast.quantile(0.8)].float().mean())}

    # Their own patch.
    probe = PROBES / "results" / f"{key}.npz"
    if probe.exists():
        predictions = np.load(probe)["predictions"]
        block = meta["blocks"][1] - 1
        truth = (labels.flatten() - 1).numpy()
        flat = high.flatten().numpy()
        for name, at in (("last_block", block), ("block_before", block - 1)):
            right = predictions[at] == truth
            out[f"probe_accuracy_{name}"] = {"high": float(right[flat].mean()), "ordinary": float(right[~flat].mean())}

    # The image.
    enough = high.sum(1) >= MIN_HIGH
    generator = torch.Generator().manual_seed(0)
    mean_high, mean_same, mean_all = [], [], []
    for i in torch.nonzero(enough).flatten().tolist():
        h = torch.nonzero(high[i]).flatten()
        o = torch.nonzero(~high[i]).flatten()
        take = o[torch.randperm(len(o), generator=generator)[: len(h)]]
        if len(take) < MIN_HIGH:
            enough[i] = False
            continue
        unit = torch.nn.functional.normalize(tokens[i], dim=-1)  # directions only: the norms differ by design
        mean_high.append(unit[h].mean(0))
        mean_same.append(unit[take].mean(0))
        mean_all.append(unit.mean(0))
    index = torch.nonzero(enough).flatten()
    if len(index) < 200:
        out["image"] = {"images": int(len(index)), "note": "too few images with enough high-norm tokens"}
        return out
    features = {"high": torch.stack(mean_high), "as_many_ordinary": torch.stack(mean_same), "all_64": torch.stack(mean_all)}
    histogram = torch.stack([torch.bincount(labels[i], minlength=151)[1:].float() / per_image for i in index.tolist()])
    scene = scenes()[index.numpy()]
    fit = index < images // 2
    names, counts = np.unique(scene[fit.numpy()], return_counts=True)
    kept = names[counts >= 5]
    in_kept = torch.from_numpy(np.isin(scene, kept))
    onehot = torch.from_numpy((scene[:, None] == kept[None, :]).astype(np.float32))
    out["image"] = {"images": int(len(index)), "scene_classes": int(len(kept)),
                    "scene_test_images": int((~fit & in_kept).sum())}
    for name, x in features.items():
        explained, _ = readout(x[fit], histogram[fit], x[~fit], histogram[~fit])
        _, accuracy = readout(x[fit & in_kept], onehot[fit & in_kept], x[~fit & in_kept], onehot[~fit & in_kept])
        out["image"][name] = {"classes_in_image_r2": explained, "scene_accuracy": accuracy}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("keys", nargs="+")
    parser.add_argument("--normed", action="store_true", help="the last block after the encoder's final norm")
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    for key in args.keys:
        result = run(key, args.normed)
        if result is None:
            print(f"[{key}] no final norm", flush=True)
            continue
        (OUT / (f"{key}.out.json" if args.normed else f"{key}.json")).write_text(json.dumps(result, indent=1))
        print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
