"""Parts: linear part segmentation on Pascal-Part.

    python -m llmenc.abilities.parts prepare          # once, on the CPU: token labels from the annotations (about 10 minutes)
    python -m llmenc.abilities.parts MODEL [--force] [--limit N] [--device cpu]

Data. Pascal-Part (Chen et al., CVPR 2014): part masks for the objects of the
10,103 trainval images of PASCAL VOC 2010. The split is VOC 2010's own
(``ImageSets/Main/train.txt`` and ``val.txt``). From each split, the images
that show at least one labeled part after cropping are shuffled with a fixed
seed, and the first 2,000 training and 1,000 validation images are used
(3,000 and 1,500 are prepared).
An image is resized to 512 pixels on its shorter side and center-cropped to a
square: 32x32 tokens.

Part classes. The annotation has about 190 part names, many of them left/right
or numbered copies. They are merged into 52 classes over 15 objects, close to
the 58-class scheme that part-segmentation papers use on this dataset, with
three differences: license plates are part of the vehicle's body, the five
objects that have a silhouette only (boat, chair, sofa, table, train) are left
out instead of being one class each, and birds keep a tail.

    aeroplane   body, engine, wing, tail (with the stern), wheel
    bicycle     wheel, frame (saddle, handlebar, chain wheel, light, and what no part covers)
    bird        head (eyes, beak), torso (neck), wing, leg (foot), tail
    bottle      cap, body
    bus         window, wheel, body (sides, roof, doors, mirrors, lights, plates, and what no part covers)
    car         window, wheel, light, body (as for the bus, without the lights)
    cat, dog    head (eyes, ears, nose, muzzle), torso (neck), leg (paws), tail
    cow, horse  head (eyes, ears, muzzle, horns), torso (neck), leg (hooves), tail
    sheep       head, torso (neck, tail), leg
    motorbike   wheel, body (handlebar, saddle, light, and what no part covers)
    person      head (face parts, hair), torso (neck), upper arm, lower arm (hand), upper leg, lower leg (foot)
    pottedplant pot, plant
    tvmonitor   screen, frame (what the screen does not cover)

Parts of one object are painted from the largest to the smallest, so a window
lies on its side panel. Pixels of an animal or a person that no part covers,
and all pixels of the five silhouette-only objects, are ignored: they are
neither fitted nor scored. Everything else is background.

Targets. A token has the class (a part, or background) that covers at least
half of its cell; tokens without such a class, or whose class is "ignored",
are left out.

Readout. Ridge regression from the token to the one-hot vector of its class
(53 columns), from accumulated normal equations over all labeled tokens of the
training images; the penalty is chosen on the last fifth of them
(common.Normal). The prediction is the largest column. A least-squares
classifier is weaker than the logistic regression of the semantic probe, in
particular on rare classes, and equally so for every encoder.

Score, on the labeled tokens of the validation images: mean IoU over the part
classes that occur there (background is fitted and predicted but not averaged;
``miou_all`` includes it). Baseline without a network: predicting background
everywhere scores 0 by construction.

Units for resampling: validation images (per-image counts of hits, predictions and labels per class).
"""

from __future__ import annotations

import fnmatch

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from llmenc.abilities.common import MissingData, ABILITIES, DATA, GRID, SEED, Clock, Feats, Normal, by_depth, cli, done, fit_frames, held_start, rounded, to_frames, write
from llmenc.abilities.instances import CELL, SIDE, read_square_rgb, square, token_majority
from vfm.common import DATASETS

TEST = "parts"
N_TRAIN, N_VAL = 3000, 1500  # prepared
USE_TRAIN, USE_VAL = 2000, 1000  # used: the first of the prepared (shuffled) images, to keep a run near ten minutes
ANNOTATIONS = DATASETS / "pascal-part" / "Annotations_Part"
VOC = DATASETS / "voc2010" / "VOCdevkit" / "VOC2010"
LABELS = DATA / "pascal_parts.npz"
IGNORE = 255

_FACE = ["head", "leye", "reye", "lear", "rear", "nose", "muzzle", "lhorn", "rhorn"]
_FOUR_LEGS = [f"{side}{end}{part}" for side in "lr" for end in "fb" for part in ("leg", "pa", "uleg", "lleg", "ho")]
_SIDES = ["frontside", "leftside", "rightside", "backside", "roofside", "leftmirror", "rightmirror", "fliplate", "bliplate", "door_*"]
MERGE: dict[str, dict[str, list[str]]] = {
    "aeroplane": {"body": ["body"], "engine": ["engine_*"], "wing": ["lwing", "rwing"], "tail": ["stern", "tail"], "wheel": ["wheel_*"]},
    "bicycle": {"wheel": ["fwheel", "bwheel"], "frame": ["saddle", "handlebar", "chainwheel", "headlight_*"]},
    "bird": {"head": ["head", "leye", "reye", "beak"], "torso": ["torso", "neck"], "wing": ["lwing", "rwing"],
             "leg": ["lleg", "lfoot", "rleg", "rfoot"], "tail": ["tail"]},
    "bottle": {"cap": ["cap"], "body": ["body"]},
    "bus": {"window": ["window_*"], "wheel": ["wheel_*"], "body": _SIDES + ["headlight_*"]},
    "car": {"window": ["window_*"], "wheel": ["wheel_*"], "light": ["headlight_*"], "body": _SIDES},
    "cat": {"head": _FACE, "torso": ["torso", "neck"], "leg": _FOUR_LEGS, "tail": ["tail"]},
    "cow": {"head": _FACE, "torso": ["torso", "neck"], "leg": _FOUR_LEGS, "tail": ["tail"]},
    "dog": {"head": _FACE, "torso": ["torso", "neck"], "leg": _FOUR_LEGS, "tail": ["tail"]},
    "horse": {"head": _FACE, "torso": ["torso", "neck"], "leg": _FOUR_LEGS, "tail": ["tail"]},
    "motorbike": {"wheel": ["fwheel", "bwheel"], "body": ["handlebar", "saddle", "headlight_*"]},
    "person": {"head": ["head", "leye", "reye", "lear", "rear", "lebrow", "rebrow", "nose", "mouth", "hair"], "torso": ["torso", "neck"],
               "upper arm": ["luarm", "ruarm"], "lower arm": ["llarm", "rlarm", "lhand", "rhand"],
               "upper leg": ["luleg", "ruleg"], "lower leg": ["llleg", "rlleg", "lfoot", "rfoot"]},
    "pottedplant": {"pot": ["pot"], "plant": ["plant"]},
    "sheep": {"head": _FACE, "torso": ["torso", "neck", "tail"], "leg": _FOUR_LEGS},
    "tvmonitor": {"screen": ["screen"], "frame": []},
}
REST = {"bicycle": "frame", "bus": "body", "car": "body", "motorbike": "body", "tvmonitor": "frame"}  # what no part covers
CLASSES = ["background"] + [f"{obj} {part}" for obj, parts in MERGE.items() for part in parts]
INDEX = {name: i for i, name in enumerate(CLASSES)}


def part_class(obj: str, part: str) -> int | None:
    """Class index of a raw part name, or None if the scheme has no place for it."""
    for merged, patterns in MERGE.get(obj, {}).items():
        if any(fnmatch.fnmatchcase(part, pattern) for pattern in patterns):
            return INDEX[f"{obj} {merged}"]
    return None


def label_map(path) -> tuple[np.ndarray, set[str]]:
    """One annotation file -> (H, W) uint8 class map (0 background, 255 ignored), raw part names without a class."""
    from scipy.io import loadmat

    annotation = loadmat(path, squeeze_me=True, struct_as_record=False)["anno"]
    labels, unknown = None, set()
    for obj in np.atleast_1d(annotation.objects):
        name = getattr(obj, "class")
        mask = np.asarray(obj.mask, dtype=bool)
        if labels is None:
            labels = np.zeros(mask.shape, dtype=np.uint8)
        if name not in MERGE:
            labels[mask] = IGNORE
            continue
        labels[mask] = INDEX[f"{name} {REST[name]}"] if name in REST else IGNORE
        parts = [(np.asarray(p.mask, dtype=bool), p.part_name) for p in np.atleast_1d(obj.parts)]
        for part_mask, part_name in sorted(parts, key=lambda p: -int(p[0].sum())):
            index = part_class(name, part_name)
            if index is None:
                unknown.add(f"{name}:{part_name}")
            else:
                labels[part_mask & mask] = index
    return labels, unknown


def prepare() -> None:
    """Token labels of the chosen images, written once to abilities/data/pascal_parts.npz."""
    DATA.mkdir(parents=True, exist_ok=True)
    if LABELS.exists():
        print(f"{LABELS} exists")
        return
    annotated = {p.stem for p in ANNOTATIONS.glob("*.mat")}
    arrays, unknown = {}, set()
    for split, wanted in (("train", N_TRAIN), ("val", N_VAL)):
        names = [n for n in (VOC / "ImageSets" / "Main" / f"{split}.txt").read_text().split() if n in annotated]
        order = np.random.default_rng([SEED, len(split)]).permutation(len(names))
        kept_names, kept_labels = [], []
        for count, i in enumerate(order):
            if len(kept_names) == wanted:
                break
            labels, missing = label_map(ANNOTATIONS / f"{names[i]}.mat")
            unknown |= missing
            cropped = np.asarray(square(Image.fromarray(labels), SIDE, Image.NEAREST)).astype(np.int64)
            tokens = token_majority(cropped, CELL).reshape(-1)
            tokens[tokens == IGNORE] = -1
            if (tokens > 0).any():
                kept_names.append(names[i])
                kept_labels.append(tokens.astype(np.int16))
            if count % 500 == 0:
                print(f"{split}: {len(kept_names)} kept of {count + 1} read", flush=True)
        arrays[f"{split}_names"], arrays[f"{split}_labels"] = np.array(kept_names), np.stack(kept_labels)
        labels = arrays[f"{split}_labels"]
        print(f"{split}: {len(kept_names)} images; tokens: background {(labels == 0).mean():.3f}, parts {(labels > 0).mean():.3f}, "
              f"left out {(labels < 0).mean():.3f}; part classes present {len(np.unique(labels[labels > 0]))}/{len(CLASSES) - 1}")
    if unknown:
        print("raw part names without a class:", sorted(unknown))
    np.savez_compressed(LABELS, **arrays)


def miou(tp: np.ndarray, pred: np.ndarray, gt: np.ndarray, background: bool = False) -> np.ndarray:
    """Counts summed over images, (..., classes) -> mean IoU over the classes that occur."""
    first = 0 if background else 1
    tp, pred, gt = tp[..., first:], pred[..., first:], gt[..., first:]
    present = gt > 0
    iou = tp / np.maximum(pred + gt - tp, 1)
    return (iou * present).sum(-1) / np.maximum(present.sum(-1), 1)


def run(key: str, feats: Feats | None = None, force: bool = False, limit: int | None = None, device: str = "cuda") -> None:
    root = ABILITIES / "_smoke" if limit else ABILITIES
    if done(root, key, TEST) and not force:
        print(f"[{key}] {TEST}: done already")
        return
    if not LABELS.exists():
        raise MissingData("run `python -m llmenc.abilities.parts prepare` first")
    stored = np.load(LABELS)
    feats = feats or Feats(key, device)
    device = feats.device
    clock = Clock(f"{key} {TEST}")
    names = feats.names
    classes = len(CLASSES)
    batch = feats.batch()

    def tokens_of(split: str):
        most = limit or (USE_TRAIN if split == "train" else USE_VAL)
        files, labels = stored[f"{split}_names"][:most], stored[f"{split}_labels"][:most]
        for at in range(0, len(files), batch):
            images = np.stack([read_square_rgb(VOC / "JPEGImages" / f"{n}.jpg") for n in files[at : at + batch]])
            truth = torch.from_numpy(labels[at : at + batch].astype(np.int64)).to(device)
            yield at, len(files), feats(fit_frames(to_frames(images, device), feats)), truth

    fits = {name: Normal(classes, device) for name in names}
    count = len(stored["train_names"][: limit or USE_TRAIN])
    first_held = held_start(count)
    for at, total, tokens, truth in tokens_of("train"):
        for position in range(len(truth)):
            keep = truth[position] >= 0
            target = F.one_hot(truth[position][keep], classes).float()
            for name in names:
                x = tokens[name][position].reshape(-1, tokens[name].shape[-1])[keep]
                fits[name].add(x, target, held=at + position >= first_held)
        clock.tick(at + len(truth), total)
    chosen = {name: fits[name].fit() for name in names}

    files = stored["val_names"][: limit or USE_VAL]
    counts = np.zeros((3, len(files), len(names), classes), dtype=np.int32)  # hits, predictions, labels
    for at, total, tokens, truth in tokens_of("val"):
        for position in range(len(truth)):
            keep = truth[position] >= 0
            target = truth[position][keep]
            for column, name in enumerate(names):
                guess = fits[name].predict(tokens[name][position].reshape(-1, tokens[name].shape[-1])[keep]).argmax(1)
                counts[0, at + position, column] = torch.bincount(target[guess == target], minlength=classes).cpu().numpy()
                counts[1, at + position, column] = torch.bincount(guess, minlength=classes).cpu().numpy()
                counts[2, at + position, column] = torch.bincount(target, minlength=classes).cpu().numpy()
        clock.tick(at + len(truth), total)

    tp, pred, gt = counts.sum(1)
    iou = tp / np.maximum(pred + gt - tp, 1)
    scores = {"miou": by_depth(names, miou(tp, pred, gt)), "miou_all": by_depth(names, miou(tp, pred, gt, background=True)),
              "accuracy": by_depth(names, tp.sum(-1) / gt.sum(-1))}
    result = {
        "test": TEST, **feats.meta(), "columns": names,
        "protocol": {
            "data": "Pascal-Part on PASCAL VOC 2010, the split of VOC 2010", "grid": [GRID, GRID], "classes": CLASSES,
            "train_images": count, "val_images": len(files), "val_tokens": int(gt[0].sum()),
            "part_classes_in_val": int((gt[0, 1:] > 0).sum()),
            "readout": "ridge to one-hot classes, penalty on the last fifth of the training images",
        },
        "metrics": {
            "miou": {"kind": "miou", "higher_is_better": True, "tp": "tp", "pred": "pred", "gt": "gt", "first_class": 1, "units": "images"},
            "miou_all": {"kind": "miou", "higher_is_better": True, "tp": "tp", "pred": "pred", "gt": "gt", "first_class": 0, "units": "images"},
        },
        "primary": "miou", "scores": scores, "class_iou": {name: rounded(iou[c].tolist(), 4) for c, name in enumerate(names)},
        "fit": rounded(chosen), "units": {"images": [str(n) for n in files]}, "seconds": clock.seconds,
    }
    write(root, key, TEST, result, {"tp": counts[0], "pred": counts[1], "gt": counts[2]}, force)
    print(f"[{key}] {TEST}: mIoU " + ", ".join(f"{n} {v:.3f}" for n, v in scores["miou"].items())
          + f" ({clock.seconds / 60:.1f} min)", flush=True)


def main() -> None:
    import sys

    if sys.argv[1:2] == ["prepare"]:
        prepare()
        return
    args = cli(__doc__).parse_args()
    run(args.model, force=args.force, limit=args.limit, device=args.device)


if __name__ == "__main__":
    main()
