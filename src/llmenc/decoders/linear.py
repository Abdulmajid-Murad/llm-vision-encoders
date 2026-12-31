"""Linear segmentation on ADE20K the usual way: batch norm and one linear layer on frozen tokens, scored on pixels.

    python -m llmenc.decoders.linear KEY [KEY ...] [--steps 5000]
    python -m llmenc.decoders.linear show
    --limit N (N training steps, 20 held-out and 20 validation images, a smoke test that writes nothing)

The probes of the post are fitted on 32 sampled patches an image and scored on patches, so their numbers cannot be set beside
published ones. This is the protocol of the DINOv2 and DINOv3 papers, shorter: random crops of 32 x 32 patches with flips, scale
0.5 to 2 and color jitter (llmenc.decoders.ade), batches of 16, AdamW, 5,000 steps instead of 40,000. The loss is taken at a quarter of
the crop's resolution. Validation: all 2,000 images, shorter side at the crop size, overlapping windows, pixel mIoU over the 150
classes at the original size (as llmenc.decoders.train).

One head per place (the block halfway, at three quarters, the last block, and the output after the final norm) and per learning
rate, all trained in one pass over the same batches. The rate is chosen on 500 training images that are held out; every place is
reported. Writes lab/seg-linear/<key>.json.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import torch
import torch.nn.functional as F
from torch import nn

from llmenc.decoders import ade
from llmenc.decoders import pmt
from llmenc.decoders import train
from vfm.common import LAB

OUT = LAB / "seg-linear"
RATES, DECAY, BATCH, CHUNK, HELD = (3e-4, 1e-3, 3e-3), 1e-3, 16, 4, 500
PLACES = ("half", "three quarters", "last block", "output")


class Tokens:
    """images in [0, 1] -> {place: (B, C, rows, cols)}"""

    def __init__(self, key: str):
        depth = pmt.layers.load(key, "cpu").depth
        self.blocks = [round(depth / 2) - 1, round(3 * depth / 4) - 1, depth - 1]
        self.encoder = pmt.FrozenTaps(key, "cuda", self.blocks, final_norm=False)
        self.patch, self.norm = self.encoder.patch, self.encoder._tapped.norm
        self.crop = pmt.GRID * self.patch

    @torch.no_grad()
    def __call__(self, frames: torch.Tensor) -> dict[str, torch.Tensor]:
        rows, cols = frames.shape[-2] // self.patch, frames.shape[-1] // self.patch
        parts = []
        for at in range(0, len(frames), CHUNK):
            taps = [t.float() for t in self.encoder(frames[at:at + CHUNK])]
            parts.append([*taps, self.norm(taps[-1].unflatten(1, (rows, cols))).flatten(1, 2)])
        return {p: torch.cat(x).transpose(1, 2).unflatten(2, (rows, cols)) for p, x in zip(PLACES, zip(*parts))}


def labels_of(targets: list[dict]) -> torch.Tensor:
    maps = []
    for t in targets:
        label = torch.full(t["masks"].shape[-2:], ade.IGNORE, dtype=torch.long)
        for mask, c in zip(t["masks"], t["labels"]):
            label[mask.bool()] = int(c)
        maps.append(label)
    return torch.stack(maps)


def collate(batch):
    return torch.stack([b[0] for b in batch]), labels_of([b[1] for b in batch])


@torch.no_grad()
def score(tokens: Tokens, heads: dict, data) -> dict:
    """Pixel mIoU of every head over the images of `data`."""
    for head in heads.values():
        head.eval()
    confusion = {k: torch.zeros(150, 150, dtype=torch.int64, device="cuda") for k in heads}
    loader = torch.utils.data.DataLoader(data, batch_size=1, num_workers=4, collate_fn=ade.eval_collate)
    for imgs, labels in loader:
        img, label = imgs[0].cuda(), labels[0].cuda()
        crops, spans, (nh, nw) = train._windows(img, tokens.crop)
        x, valid = tokens(crops / 255.0), label != ade.IGNORE
        for (place, rate), head in heads.items():
            logits = F.interpolate(head(x[place]).float(), (tokens.crop, tokens.crop), mode="bilinear")
            sums, counts = torch.zeros(150, nh, nw, device="cuda"), torch.zeros(1, nh, nw, device="cuda")
            for k, (a, b) in enumerate(spans):
                where = (slice(None), slice(a, b)) if nh > nw else (slice(None), slice(None), slice(a, b))
                sums[where] += logits[k].softmax(0)
                counts[where] += 1
            guess = F.interpolate((sums / counts)[None], img.shape[-2:], mode="bilinear")[0].argmax(0)
            confusion[place, rate] += torch.bincount(label[valid] * 150 + guess[valid], minlength=150 * 150).reshape(150, 150)
    out = {}
    for k, c in confusion.items():
        c = c.double()
        union = c.sum(0) + c.sum(1) - c.diag()
        out[k] = float((c.diag() / union)[union > 0].mean() * 100)
    return out


def run(key: str, steps: int, limit: int | None) -> None:
    began = time.time()
    torch.manual_seed(0)
    tokens = Tokens(key)
    data = ade.ADE20K("train", crop=tokens.crop)
    order = torch.randperm(len(data.pairs), generator=torch.Generator().manual_seed(7)).tolist()
    held = ade.ADE20K("val")
    held.pairs = [data.pairs[i] for i in order[:20 if limit else HELD]]
    data.pairs = [data.pairs[i] for i in sorted(order[HELD:])]
    width = tokens(torch.rand(1, 3, tokens.crop, tokens.crop, device="cuda"))[PLACES[0]].shape[1]
    heads = {(p, r): nn.Sequential(nn.BatchNorm2d(width), nn.Conv2d(width, 150, 1)).cuda().train() for p in PLACES for r in RATES}
    for head in heads.values():
        nn.init.normal_(head[1].weight, std=0.01)
        nn.init.zeros_(head[1].bias)
    optimizer = torch.optim.AdamW([{"params": h.parameters(), "lr": r, "base": r} for (_, r), h in heads.items()], weight_decay=DECAY)
    sampler = torch.utils.data.RandomSampler(data, replacement=False, num_samples=steps * BATCH, generator=torch.Generator().manual_seed(0))
    loader = torch.utils.data.DataLoader(data, batch_size=BATCH, sampler=sampler, num_workers=10, collate_fn=collate, drop_last=True,
                                         persistent_workers=True, prefetch_factor=3)
    print(f"[{key}] blocks {[b + 1 for b in tokens.blocks]} and output, crop {tokens.crop}, {width} channels", flush=True)
    for step, (images, labels) in enumerate(loader):
        x = tokens(images.cuda(non_blocking=True) / 255.0)
        target = labels[:, 2::4, 2::4].cuda(non_blocking=True)
        share = min(1.0, (step + 1) / (0.05 * steps)) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for group in optimizer.param_groups:
            group["lr"] = group["base"] * share
        losses = {}
        for (place, rate), head in heads.items():
            logits = F.interpolate(head(x[place]), target.shape[-2:], mode="bilinear")
            loss = F.cross_entropy(logits, target, ignore_index=ade.IGNORE)
            loss.backward()
            losses[place, rate] = float(loss)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % 250 == 0 or limit:
            print(f"[{key}] step {step}: " + " ".join(f"{losses[p, RATES[1]]:.3f}" for p in PLACES)
                  + f"  ({(time.time() - began) / (step + 1):.2f} s a step, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB)", flush=True)
    del loader
    chosen_by = score(tokens, heads, held)
    rate = {p: max(RATES, key=lambda r: chosen_by[p, r]) for p in PLACES}
    val = ade.ADE20K("val", limit=20 if limit else None)
    final = score(tokens, {(p, rate[p]): heads[p, rate[p]] for p in PLACES}, val)
    result = {"key": key, "steps": steps, "crop": tokens.crop, "blocks": [b + 1 for b in tokens.blocks], "images": len(val),
              "miou": {p: final[p, rate[p]] for p in PLACES}, "rate": rate,
              "held_out": {p: {str(r): chosen_by[p, r] for r in RATES} for p in PLACES}, "minutes": (time.time() - began) / 60}
    print(line(result), flush=True)
    if not limit:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / f"{key}.json").write_text(json.dumps(result, indent=1) + "\n")


def line(d: dict) -> str:
    return f"{d['key']:16s} " + "  ".join(f"{p} {v:.2f}" for p, v in d["miou"].items()) + f"  ({d['images']} images, {d['minutes']:.0f} min)"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("keys", nargs="+")
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.keys == ["show"]:
        for path in sorted(OUT.glob("*.json")):
            print(line(json.loads(path.read_text())))
    else:
        for name in args.keys:
            if (OUT / f"{name}.json").exists() and not args.limit:
                continue
            run(name, args.limit or args.steps, args.limit)
            torch.cuda.empty_cache()
