"""Scene: a linear readout of the scene label from the mean token of an image.

    python -m llmenc.abilities.scene MODEL [--force] [--limit N] [--device cpu]

Data. ADE20K with its scene labels (``sceneCategories.txt``). The training
images are the 8,000 that the existing probes use (vfm.probes.data: a fixed
random draw of the 20,210, reproduced here from its seed and checked against
the stored pixels); the test images are the 2,000 validation images. Both are
the 512x512 center crops of ``probes/ade``: 32x32 tokens.

Classes. A scene class is kept if at least 20 of the 8,000 training images
have it; the catch-all label ``misc`` is dropped. That leaves 47 classes, 3,940
training images and 981 validation images; images of other classes are not
used at all.

Readout. The feature of an image at a depth is the mean of its 1,024 tokens,
standardized per channel with the statistics of the training images. The
readout is multinomial logistic regression with an L2 penalty, solved with
L-BFGS (up to 500 iterations), the same kind of fit as the semantic probe of
vfm.probes.fit. (The readouts on tokens are ridge fits from normal equations;
here the features are 3,940 vectors per depth, which need no token bank.) The
penalty is chosen from 1e-4, 1e-3, 1e-2 and 1e-1 on a held-out fifth of the
training images, drawn at random with a fixed seed because the files are
ordered by scene, and the readout is then fitted on all of them.

Score: top-1 accuracy on the validation images, and the mean of the per-class
accuracies. Baseline without a network: always the most frequent
training class (column ``constant``).

Units for resampling: validation images.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from llmenc.abilities.common import ABILITIES, HELD, SEED, Clock, Feats, by_depth, cli, done, fit_frames, to_frames, write
from vfm.common import DATASETS, PROBES

TEST = "scene"
MIN_TRAIN = 20
L2S = (1e-4, 1e-3, 1e-2, 1e-1)
ADE = DATASETS / "ade20k" / "ADEChallengeData2016"


def labels() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """(train rows of probes/ade/train.images.npy, their classes, validation rows, their classes, class names)."""
    scene = dict(line.split() for line in (ADE / "sceneCategories.txt").read_text().splitlines())
    paths = sorted((ADE / "images" / "training").glob("*.jpg"))
    rng = np.random.default_rng(0)  # vfm.probes.data.ade(): its first draw chooses the training images
    chosen = np.sort(rng.choice(len(paths), 8000, replace=False))
    train = [scene[paths[i].stem] for i in chosen]
    val = [scene[p.stem] for p in sorted((ADE / "images" / "validation").glob("*.jpg"))]
    names, counts = np.unique(train, return_counts=True)
    kept = [str(n) for n, c in zip(names, counts) if c >= MIN_TRAIN and n != "misc"]
    index = {name: i for i, name in enumerate(kept)}
    train_rows = np.array([i for i, s in enumerate(train) if s in index])
    val_rows = np.array([i for i, s in enumerate(val) if s in index])
    return (train_rows, np.array([index[train[i]] for i in train_rows]), val_rows,
            np.array([index[val[i]] for i in val_rows]), kept)


def check_selection() -> None:
    """Three of the stored training crops must equal the files this module believes they came from."""
    from PIL import Image

    from llmenc.abilities.instances import square

    paths = sorted((ADE / "images" / "training").glob("*.jpg"))
    chosen = np.sort(np.random.default_rng(0).choice(len(paths), 8000, replace=False))
    stored = np.load(PROBES / "ade" / "train.images.npy", mmap_mode="r")
    for row in (0, 3999, 7999):
        image = np.asarray(square(Image.open(paths[chosen[row]]).convert("RGB"), 512, Image.BICUBIC))
        if not np.array_equal(image, stored[row]):
            raise RuntimeError(f"probes/ade/train.images.npy row {row} is not {paths[chosen[row]].name}")


def softmax_fit(x: torch.Tensor, y: torch.Tensor, classes: int, l2: float, iterations: int = 500) -> tuple[torch.Tensor, torch.Tensor]:
    weight = torch.zeros(x.shape[1], classes, device=x.device, requires_grad=True)
    bias = torch.zeros(classes, device=x.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], lr=1.0, max_iter=iterations, history_size=20,
                                  tolerance_grad=1e-6, tolerance_change=1e-9, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.cross_entropy(x @ weight + bias, y) + 0.5 * l2 * weight.pow(2).sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return weight.detach(), bias.detach()


def run(key: str, feats: Feats | None = None, force: bool = False, limit: int | None = None, device: str = "cuda") -> None:
    root = ABILITIES / "_smoke" if limit else ABILITIES
    if done(root, key, TEST) and not force:
        print(f"[{key}] {TEST}: done already")
        return
    check_selection()
    train_rows, train_y, val_rows, val_y, classes = labels()
    if limit:  # a smoke test: a few images of every split, spread over the classes
        train_rows, train_y = train_rows[:: max(1, len(train_rows) // limit)], train_y[:: max(1, len(train_y) // limit)]
        val_rows, val_y = val_rows[:: max(1, len(val_rows) // limit)], val_y[:: max(1, len(val_y) // limit)]
    feats = feats or Feats(key, device)
    device = feats.device
    clock = Clock(f"{key} {TEST}")
    names = feats.names
    batch = feats.batch()

    def mean_tokens(split: str, rows: np.ndarray) -> dict[str, torch.Tensor]:
        images = np.load(PROBES / "ade" / f"{split}.images.npy", mmap_mode="r")
        out = {name: [] for name in names}
        for at in range(0, len(rows), batch):
            tokens = feats(fit_frames(to_frames(images[rows[at : at + batch]], device), feats))
            for name in names:
                out[name].append(tokens[name].mean(dim=(1, 2)))
            clock.tick(at + batch, len(rows))
        return {name: torch.cat(parts) for name, parts in out.items()}

    train_x, val_x = mean_tokens("train", train_rows), mean_tokens("val", val_rows)
    y, truth = torch.from_numpy(train_y).to(device), torch.from_numpy(val_y).to(device)
    order = np.random.default_rng(SEED).permutation(len(train_rows))
    held = torch.from_numpy(np.sort(order[int(len(order) * (1 - HELD)):])).to(device)
    kept = torch.from_numpy(np.sort(order[: int(len(order) * (1 - HELD))])).to(device)

    columns = names + ["constant"]
    correct = np.zeros((len(val_rows), len(columns)))
    chosen = {}
    with torch.enable_grad():
        for column, name in enumerate(names):
            mean, std = train_x[name].mean(0), train_x[name].std(0)
            std = std.clamp_min(1e-6 * float(std.mean()) + 1e-12)
            x, x_val = (train_x[name] - mean) / std, (val_x[name] - mean) / std
            held_accuracy = []
            for l2 in L2S:
                weight, bias = softmax_fit(x[kept], y[kept], len(classes), l2)
                held_accuracy.append(float(((x[held] @ weight + bias).argmax(1) == y[held]).float().mean()))
            l2 = L2S[int(np.argmax(held_accuracy))]
            weight, bias = softmax_fit(x, y, len(classes), l2)
            correct[:, column] = ((x_val @ weight + bias).argmax(1) == truth).float().cpu().numpy()
            chosen[name] = {"l2": l2, "held_accuracy": round(max(held_accuracy), 4)}
    majority = int(np.bincount(train_y, minlength=len(classes)).argmax())
    correct[:, -1] = val_y == majority

    present = [c for c in range(len(classes)) if (val_y == c).any()]
    per_class = np.stack([correct[val_y == c].mean(0) for c in present])
    scores = {"top1": by_depth(columns, correct.mean(0)), "class_mean": by_depth(columns, per_class.mean(0))}
    result = {
        "test": TEST, **feats.meta(), "columns": columns,
        "protocol": {
            "data": "ADE20K scene labels; the 8,000 training images of vfm.probes.data and the 2,000 validation images",
            "grid": [32, 32], "min_train_images": MIN_TRAIN, "classes": classes, "train_images": len(train_rows),
            "val_images": len(val_rows), "val_classes_present": len(present), "feature": "mean token, standardized",
            "readout": "multinomial logistic regression, L2 chosen on a random fifth of the training images",
        },
        "metrics": {"top1": {"kind": "ratio", "higher_is_better": True, "num": "correct", "den": "ones", "units": "images"}},
        "primary": "top1", "scores": scores, "fit": chosen,
        "units": {"images": [int(i) for i in val_rows]}, "seconds": clock.seconds,
    }
    write(root, key, TEST, result, {"correct": correct, "ones": np.ones(len(val_rows)), "label": val_y}, force)
    print(f"[{key}] {TEST}: top-1 " + ", ".join(f"{n} {v:.3f}" for n, v in scores["top1"].items())
          + f" ({clock.seconds / 60:.1f} min)", flush=True)


def main() -> None:
    args = cli(__doc__).parse_args()
    run(args.model, force=args.force, limit=args.limit, device=args.device)


if __name__ == "__main__":
    main()
