"""Tokens of the ADE20K validation images at two blocks of an encoder, for tokens.place and tokens.high_norm.

    python -m llmenc.tokens.bank KEY [KEY ...] [--blocks 20 27]

Keeps the residual stream after two blocks, by default the one at three quarters
of the depth and the last one, at the 64 sampled tokens of each of the 2,000
validation images the probes use (``probes/ade/val.tokens.npy``), as
``mllm/new/bank/<KEY>.npy`` float16 (2, 128000, channels), each block divided by
its median token norm. Needs the GPU.
"""

from __future__ import annotations

import argparse
import gc
import json

import numpy as np
import torch

from vfm.common import LAB, PROBES

OUT = LAB / "mllm" / "new"
def default_blocks(depth: int) -> list[int]:
    """1-based block numbers: three quarters of the depth, and the last."""
    return [round(0.75 * depth), depth]


def bank(key: str, blocks: list[int] | None) -> None:
    from vfm.layers import tap as layers
    from vfm.features.extract import resize

    device = "cuda"
    tapped = layers.load(key, device)
    blocks = blocks or default_blocks(tapped.depth)
    patch = tapped.encoder.patch
    wide = patch == 20 or not tapped.encoder.amp or tapped.depth > 30
    batch = 1 if tapped.params > 1000 else 4 if wide else 8
    images = np.load(PROBES / "ade" / "val.images.npy", mmap_mode="r")
    tokens = torch.from_numpy(np.load(PROBES / "ade" / "val.tokens.npy").astype(np.int64)).to(device)
    out = None
    for start in range(0, len(images), batch):
        frames = torch.from_numpy(np.ascontiguousarray(images[start : start + batch])).to(device)
        frames = frames.permute(0, 3, 1, 2).float() / 255.0
        stream, _ = tapped(resize(frames, 32 * patch, 32 * patch))
        picked = stream[:, [b - 1 for b in blocks]].flatten(2, 3)  # (B, 2, 1024, C)
        index = tokens[start : start + len(frames)][:, None, :, None].expand(-1, len(blocks), -1, picked.shape[-1])
        picked = picked.gather(2, index).float()  # (B, 2, 64, C)
        if out is None:
            out = torch.empty(len(blocks), len(images) * tokens.shape[1], picked.shape[-1])
        out[:, start * tokens.shape[1] : (start + len(frames)) * tokens.shape[1]] = picked.transpose(0, 1).flatten(1, 2).cpu()
    median = out.norm(dim=-1).median(dim=-1).values
    out = out / median.view(-1, 1, 1)
    (OUT / "bank").mkdir(parents=True, exist_ok=True)
    np.save(OUT / "bank" / f"{key}.npy", out.clamp(-65000, 65000).half().numpy())
    (OUT / "bank" / f"{key}.json").write_text(json.dumps({"key": key, "blocks": blocks, "depth": tapped.depth,
                                                           "median_norm": median.tolist()}))
    print(f"[{key}] banked blocks {blocks}, median norms {[round(float(m), 2) for m in median]}", flush=True)
    del tapped
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("keys", nargs="+")
    parser.add_argument("--blocks", type=int, nargs=2)
    args = parser.parse_args()
    for key in args.keys:
        if (OUT / "bank" / f"{key}.npy").exists():
            print(f"[{key}] banked already")
            continue
        bank(key, args.blocks)


if __name__ == "__main__":
    main()
