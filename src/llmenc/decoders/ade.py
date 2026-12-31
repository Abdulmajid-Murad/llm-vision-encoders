"""ADE20K scene parsing for the PMT runs, read from the extracted dataset.

The training augmentation is PMT's (``image/datasets/transforms.py`` in
tue-mps/pmt, MIT license): color jitter, horizontal flip, large-scale jitter
between 0.5 and 2 times the crop size, padding, and a random square crop.
Every class present in an annotation becomes one target mask. Label 0 ("other")
is ignored, labels 1..150 become classes 0..149.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import tv_tensors
from torchvision.transforms import v2 as T
from torchvision.transforms.v2 import functional as F

from vfm.common import DATASETS

ADE = DATASETS / "ade20k" / "ADEChallengeData2016"
IGNORE = 255


def _pairs(split: str) -> list[tuple[Path, Path]]:
    folder = "training" if split == "train" else "validation"
    images = sorted((ADE / "images" / folder).glob("*.jpg"))
    return [(p, ADE / "annotations" / folder / (p.stem + ".png")) for p in images]


class Augment:
    def __init__(self, crop: int, scale_range=(0.5, 2.0)):
        self.crop = crop
        self.flip = T.RandomHorizontalFlip()
        self.jitter = T.ScaleJitter(target_size=(crop, crop), scale_range=scale_range)
        self.random_crop = T.RandomCrop((crop, crop))

    @staticmethod
    def _factor(spread, center=1.0):
        return torch.empty(1).uniform_(center - spread, center + spread).item()

    def _color(self, img):
        if torch.rand(()) < 0.5:
            img = F.adjust_brightness(img, self._factor(32 / 255))

        def contrast(i):
            return F.adjust_contrast(i, self._factor(0.5)) if torch.rand(()) < 0.5 else i

        def sat_hue(i):
            if torch.rand(()) < 0.5:
                i = F.adjust_saturation(i, self._factor(0.5))
            if torch.rand(()) < 0.5:
                i = F.adjust_hue(i, self._factor(18 / 360, center=0.0))
            return i

        if torch.rand(()) < 0.5:
            return sat_hue(contrast(img))
        return contrast(sat_hue(img))

    def __call__(self, img, target):
        original = (img, target)
        img = self._color(img)
        img, target = self.flip(img, target)
        img, target = self.jitter(img, target)
        pad_h, pad_w = max(0, self.crop - img.shape[-2]), max(0, self.crop - img.shape[-1])
        if pad_h or pad_w:
            img = F.pad(img, [0, 0, pad_w, pad_h])
            target["masks"] = F.pad(target["masks"], [0, 0, pad_w, pad_h])
        img, target = self.random_crop(img, target)
        valid = target["masks"].flatten(1).any(1)
        if not valid.any():
            return self(*original)
        return img, {"masks": target["masks"][valid], "labels": target["labels"][valid]}


class ADE20K(torch.utils.data.Dataset):
    def __init__(self, split: str, crop: int | None = None, limit: int | None = None):
        self.pairs = _pairs(split)[:limit]
        self.train = split == "train"
        self.augment = Augment(crop) if self.train else None

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        image_path, label_path = self.pairs[i]
        img = tv_tensors.Image(np.asarray(Image.open(image_path).convert("RGB")).transpose(2, 0, 1).copy())
        label = torch.from_numpy(np.asarray(Image.open(label_path), dtype=np.int64).copy())
        if not self.train:
            semantic = label - 1
            semantic[label == 0] = IGNORE
            return img.as_subclass(torch.Tensor), semantic
        classes = [c for c in label.unique().tolist() if 1 <= c <= 150]
        if not classes:  # PMT drops images without any labeled class (check_empty_targets)
            return self[(i + 1) % len(self)]
        masks = tv_tensors.Mask(torch.stack([label == c for c in classes]))
        target = {"masks": masks, "labels": torch.tensor([c - 1 for c in classes])}
        img, target = self.augment(img, target)
        return img.as_subclass(torch.Tensor), {
            "masks": target["masks"].as_subclass(torch.Tensor),
            "labels": target["labels"],
        }


def train_collate(batch):
    return torch.stack([b[0] for b in batch]), [b[1] for b in batch]


def eval_collate(batch):
    return [b[0] for b in batch], [b[1] for b in batch]
