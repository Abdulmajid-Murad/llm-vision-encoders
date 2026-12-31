"""Train and evaluate a PMT decoder on a frozen encoder, on ADE20K.

    python -m llmenc.decoders.train KEY [--steps 20000] [--micro 4]     train, resuming if a checkpoint exists
    python -m llmenc.decoders.train KEY --eval-only                      evaluate the last checkpoint
    python -m llmenc.decoders.train dinov3 --released PATH               evaluate a decoder released with tue-mps/pmt
    python -m llmenc.decoders.train KEY --bench 20                       time 20 training steps and stop

Writes ``seg/<KEY>/``: ``state.pt`` (decoder, optimizer, step; every 500 steps),
``log.jsonl``, ``decoder.pt`` at the end, and ``result.json`` (mIoU and IoU
per class on the 2,000 validation images).

The recipe is PMT's ADE20K semantic configuration: batch 16, AdamW at 2e-4
with weight decay 0.05, linear warmup over 6,000 of 20,208 steps (16 epochs)
then cosine decay, masked attention annealed block by block, the Mask2Former
loss on the prediction after every decoder block, the gradient norm clipped at
0.01, float16 mixed precision. ``--steps`` shortens the
schedule; warmup and annealing are scaled with it. Evaluation is PMT's:
shorter side resized to the crop, overlapping crops along the longer side,
class scores averaged and resized to the original image.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.mask2former.modeling_mask2former import Mask2FormerHungarianMatcher, Mask2FormerLoss

from llmenc.decoders import ade
from llmenc.decoders import pmt
from vfm.common import LAB

SEG = LAB / "seg"
PMT_STEPS = 20208  # 16 epochs of 20,210 images at batch 16
PMT_WARMUP = 6000
PMT_ANNEAL_START = [0, 5384, 7403, 9422, 11442, 13461]
PMT_ANNEAL_END = [3000, 8749, 10769, 12788, 14807, 16826]


class MaskClassificationLoss(Mask2FormerLoss):
    """PMT's loss (tue-mps/pmt ``training/mask_classification_loss.py``, MIT)."""

    def __init__(self, num_labels: int, num_points=12544, oversample_ratio=3.0, importance_sample_ratio=0.75,
                 mask_coefficient=5.0, dice_coefficient=5.0, class_coefficient=2.0, no_object_coefficient=0.1):
        nn.Module.__init__(self)
        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio
        self.mask_coefficient, self.dice_coefficient, self.class_coefficient = (
            mask_coefficient, dice_coefficient, class_coefficient,
        )
        self.num_labels = num_labels
        self.eos_coef = no_object_coefficient
        empty_weight = torch.ones(num_labels + 1)
        empty_weight[-1] = no_object_coefficient
        self.register_buffer("empty_weight", empty_weight)
        self.matcher = Mask2FormerHungarianMatcher(
            num_points=num_points, cost_mask=mask_coefficient, cost_dice=dice_coefficient, cost_class=class_coefficient
        )

    def forward(self, masks_queries_logits, targets, class_queries_logits):
        mask_labels = [t["masks"].to(masks_queries_logits.dtype) for t in targets]
        class_labels = [t["labels"].long() for t in targets]
        indices = self.matcher(
            masks_queries_logits=masks_queries_logits, mask_labels=mask_labels,
            class_queries_logits=class_queries_logits, class_labels=class_labels,
        )
        losses = super().loss_masks(masks_queries_logits, mask_labels, indices, 1)
        num_masks = max(1.0, float(sum(len(t) for _, t in indices)))
        losses = {k: v / num_masks for k, v in losses.items()}
        losses |= self.loss_labels(class_queries_logits, class_labels, indices)
        return (
            self.mask_coefficient * losses["loss_mask"]
            + self.dice_coefficient * losses["loss_dice"]
            + self.class_coefficient * losses["loss_cross_entropy"]
        )


def lr_at(step: int, steps: int, warmup: int, base: float, floor: float = 1e-9) -> float:
    if step < warmup:
        return base * step / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return floor + 0.5 * (base - floor) * (1 + math.cos(math.pi * progress))


def anneal(step: int, steps: int) -> torch.Tensor:
    """Probability of masked attention per decoder block, PMT's schedule scaled to `steps`."""
    scale = steps / PMT_STEPS
    probs = []
    for start, end in zip(PMT_ANNEAL_START, PMT_ANNEAL_END):
        start, end = start * scale, end * scale
        if step < start:
            probs.append(1.0)
        elif step >= end:
            probs.append(0.0)
        else:
            probs.append((1.0 - (step - start) / (end - start)) ** 0.9)
    return torch.tensor(probs)


def _save(obj, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# Evaluation


def _windows(img: torch.Tensor, crop: int):
    """PMT's sliding window: shorter side to `crop`, crops along the longer side."""
    h, w = img.shape[-2:]
    factor = crop / min(h, w)
    nh, nw = round(h * factor), round(w * factor)
    # PMT resizes with PIL's bilinear filter, which smooths when it shrinks
    resized = F.interpolate(img[None].float(), (nh, nw), mode="bilinear", antialias=True)[0]
    long = max(nh, nw)
    n = math.ceil(long / crop)
    overlap = n * crop - long
    step = overlap / (n - 1) if n > 1 and overlap > 0 else 0
    crops, spans = [], []
    for j in range(n):
        start = int(j * (crop - step))
        end = start + crop
        crops.append(resized[:, start:end, :] if nh > nw else resized[:, :, start:end])
        spans.append((start, end))
    return torch.stack(crops), spans, (nh, nw)


@torch.no_grad()
def predict(model: pmt.PMT, img: torch.Tensor, chunk: int = 4) -> torch.Tensor:
    """img: (3, H, W) uint8 on the GPU -> (150, H, W) float16 class scores."""
    crop = model.crop
    crops, spans, (nh, nw) = _windows(img, crop)
    sums = torch.zeros(150, nh, nw, device=img.device)
    counts = torch.zeros(1, nh, nw, device=img.device)
    for i in range(0, len(crops), chunk):
        with torch.autocast("cuda", dtype=torch.float16):
            masks, classes = model(crops[i : i + chunk] / 255.0)
        masks = F.interpolate(masks[-1].float(), (crop, crop), mode="bilinear")
        scores = pmt.per_pixel_logits(masks, classes[-1].float())
        for k, (start, end) in enumerate(spans[i : i + chunk]):
            if nh > nw:
                sums[:, start:end] += scores[k]
                counts[:, start:end] += 1
            else:
                sums[:, :, start:end] += scores[k]
                counts[:, :, start:end] += 1
    scores = (sums / counts)[None]
    return F.interpolate(scores, img.shape[-2:], mode="bilinear")[0].half()


@torch.no_grad()
def evaluate(model: pmt.PMT, limit: int | None = None) -> dict:
    model.eval()
    model.masked = False
    data = ade.ADE20K("val", limit=limit)
    loader = torch.utils.data.DataLoader(data, batch_size=1, num_workers=4, collate_fn=ade.eval_collate)
    confusion = torch.zeros(150, 150, dtype=torch.int64, device="cuda")
    started = time.time()
    for n, (imgs, labels) in enumerate(loader):
        img, label = imgs[0].cuda(), labels[0].cuda()
        pred = predict(model, img).argmax(0)
        valid = label != ade.IGNORE
        confusion += torch.bincount(label[valid] * 150 + pred[valid], minlength=150 * 150).reshape(150, 150)
        if n % 250 == 0:
            print(f"  eval {n}/{len(data)} {time.time() - started:.0f}s", flush=True)
    confusion = confusion.double()
    inter = confusion.diag()
    union = confusion.sum(0) + confusion.sum(1) - inter
    iou = (inter / union).cpu().numpy()
    present = union.cpu().numpy() > 0
    model.masked = True
    return {
        "miou": float(np.mean(iou[present]) * 100),
        "pixel_acc": float(inter.sum() / confusion.sum() * 100),
        "iou": [float(x * 100) if p else None for x, p in zip(iou, present)],
        "images": len(data),
        "seconds": round(time.time() - started),
    }


# --------------------------------------------------------------------------
# Training


def train(args) -> None:
    out = SEG / (args.tag or args.key)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True  # every training batch has the same shape
    model = pmt.PMT(args.key, final_norm=not args.no_final_norm, indices=args.taps).cuda()
    if not args.no_compile:
        model.decoder.compile_masks()
    params = model.trainable()
    print(f"[{args.key}] taps {model.encoder.indices} of {model.encoder.depth} blocks, crop {model.crop}, "
          f"decoder {sum(p.numel() for p in params) / 1e6:.1f}M parameters", flush=True)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda")
    criterion = MaskClassificationLoss(150).cuda()
    warmup = round(PMT_WARMUP * args.steps / PMT_STEPS)

    step = 0
    state_path = out / "state.pt"
    if state_path.exists() and not args.bench:
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["decoder"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step = state["step"]
        print(f"[{args.key}] resumed at step {step}", flush=True)

    data = ade.ADE20K("train", crop=model.crop)
    sampler = torch.utils.data.RandomSampler(data, replacement=False, num_samples=10**8,
                                             generator=torch.Generator().manual_seed(args.seed + step))
    loader = torch.utils.data.DataLoader(
        data, batch_size=args.micro, sampler=sampler, num_workers=args.workers, collate_fn=ade.train_collate,
        drop_last=True, persistent_workers=True, prefetch_factor=4,
    )
    accum = args.batch // args.micro
    batches = iter(loader)
    log = open(out / "log.jsonl", "a")
    model.train()
    last, window = time.time(), []
    stop = args.bench if args.bench else args.steps
    while step < stop:
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, args.steps, warmup, args.lr)
        model.decoder.attn_mask_probs.copy_(anneal(step, args.steps))
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for _ in range(accum):
            imgs, targets = next(batches)
            imgs = imgs.cuda(non_blocking=True) / 255.0
            targets = [{k: v.cuda(non_blocking=True) for k, v in t.items()} for t in targets]
            with torch.autocast("cuda", dtype=torch.float16):
                masks, classes = model(imgs)
            loss = sum(criterion(m.float(), targets, c.float()) for m, c in zip(masks, classes)) / accum
            scaler.scale(loss).backward()
            total += loss.item()
        scaler.unscale_(optimizer)
        grad = torch.nn.utils.clip_grad_norm_(params, 0.01)  # PMT and EoMT clip at 0.01
        scaler.step(optimizer)
        scaler.update()
        step += 1
        window.append(total)
        if step % 25 == 0 or step == stop:
            now = time.time()
            record = {
                "step": step, "loss": float(np.mean(window)), "lr": optimizer.param_groups[0]["lr"],
                "grad": float(grad), "s_per_step": (now - last) / len(window),
                "mem_gb": torch.cuda.max_memory_allocated() / 2**30,
            }
            print(json.dumps(record), flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()
            last, window = now, []
        if not args.bench and (step % args.save_every == 0 or step == args.steps):
            _save({"decoder": model.decoder_state(), "optimizer": optimizer.state_dict(),
                   "scaler": scaler.state_dict(), "step": step}, state_path)
    if args.bench:
        return
    torch.save(model.decoder_state(), out / "decoder.pt")
    # Free the training state before evaluating. Otherwise the Adam moments, gradients and cached blocks leave too little room
    # for the full-size score maps of the larger encoders (Qwen3.8-27B ran out of memory halfway through evaluation).
    optimizer.zero_grad(set_to_none=True)
    del batches, loader, optimizer, scaler, criterion, params
    torch.cuda.empty_cache()
    result = evaluate(model, limit=args.limit) | {"key": args.key, "steps": args.steps, "batch": args.batch,
                                "taps": model.encoder.indices, "crop": model.crop,
                                "final_norm": model.encoder.final_norm}
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(f"[{args.key}] mIoU {result['miou']:.2f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("key")
    parser.add_argument("--steps", type=int, default=PMT_STEPS)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--micro", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--no-compile", action="store_true", help="run the mask upscale eagerly")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=500, help="steps between saved states")
    parser.add_argument("--tag", help="output folder name, default the key")
    parser.add_argument("--no-final-norm", action="store_true",
                        help="ablation: feed the decoder the raw block outputs, not through the encoder's final norm")
    parser.add_argument("--taps", type=int, nargs=4, help="0-based blocks to read; default: evenly spaced and ending at the last")
    parser.add_argument("--bench", type=int, default=0)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--released", type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    if args.released or args.eval_only:
        model = pmt.PMT(args.key, final_norm=not args.no_final_norm, indices=args.taps).cuda()
        out = SEG / (args.tag or args.key)
        if args.released:
            pmt.load_released(model, args.released)
            name = "released"
        else:
            model.load_state_dict(torch.load(out / "decoder.pt", map_location="cpu"), strict=False)
            name = "result"
        result = evaluate(model, limit=args.limit) | {"key": args.key, "final_norm": model.encoder.final_norm}
        out.mkdir(parents=True, exist_ok=True)
        suffix = f".{args.limit}" if args.limit else ""
        (out / f"{name}{suffix}.json").write_text(json.dumps(result, indent=1))
        print(f"[{args.key}] {name}: mIoU {result['miou']:.2f} on {result['images']} images", flush=True)
        return
    train(args)


if __name__ == "__main__":
    main()
