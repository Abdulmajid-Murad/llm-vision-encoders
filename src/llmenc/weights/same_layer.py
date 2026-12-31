"""How far an encoder's tokens are from those of the checkpoint it started from.

The weights of a fine-tuned encoder can stay within a fraction of a percent of
the start in cosine similarity and still give different tokens. This compares
the two directly: the same images go through both encoders, each as its own
code feeds it, and the tokens are compared block by block, since a fine-tuned
encoder keeps the channels of its start.

Per block: the mean cosine similarity between the two encoders' tokens of the
same patch, as they are and after subtracting each encoder's mean token, and
the ratio of the median norms. ``cosine_usual`` leaves out the tokens with more
than three times the median norm of their encoder, from the mean and from the
average: a few tokens hundreds of times the median can move the mean so far that
all other tokens end up on one side of it, and two encoders then look alike. The grid is the one the start's position table
was trained with, so that neither port resizes it.

    python -m llmenc.weights.same_layer                 # every line of llmenc.names.START
    python -m llmenc.weights.same_layer molmo2-o-7b     # one descendant
    python -m llmenc.weights.same_layer qwen3.8-27b --base qwen3vl-8b

Two checks of the method, on the CPU, written to <lab>/mllm/sameblock/checks.json:

    python -m llmenc.weights.same_layer --check noise   # a start against itself with random noise on every matrix
    python -m llmenc.weights.same_layer --check port    # SigLIP 2's weights inside the Molmo2 port against SigLIP 2
    python -m llmenc.weights.same_layer --check rice    # RICE-ViT's weights inside the LLaVA-OneVision-1.5 port against RICE-ViT

Writes <lab>/mllm/sameblock/<key>.<base>.json.
"""

from __future__ import annotations

import argparse
import gc
import json

import numpy as np
import torch
import torch.nn.functional as F

from vfm.layers import tap as layers
from vfm.common import LAB, PROBES
from vfm.features.extract import resize
from llmenc.names import START

OUT = LAB / "mllm" / "sameblock"
IMAGES = 16
# Side of the position table each start was trained with, in patches.
NATIVE = {
    "siglip2-512": 32, "siglip2-l-512": 32, "siglip2-p14-384": 27, "siglip2-g384": 24, "siglip": 27,
    "pe-core": 24, "pe-lang": 32, "internvit-300m": 32, "rice-vit-l": 27, "qwen3vl-8b": 32,
}


def stream_of(key: str, frames: torch.Tensor, grid: int, device: str) -> tuple[torch.Tensor, int]:
    tapped = layers.load(key, device)
    side = grid * tapped.encoder.patch
    wide = tapped.params > 600
    parts = []
    with torch.no_grad():
        for start in range(0, len(frames), 2 if wide else 4):
            stream, _ = tapped(resize(frames[start : start + (2 if wide else 4)].to(device), side, side))
            parts.append(stream.float().cpu().half())
    depth = tapped.depth
    del tapped
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return torch.cat(parts), depth


def usual(x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    """The centered cosine over the tokens of usual norm in both encoders, and their share."""
    a, b = x.norm(dim=-1), y.norm(dim=-1)
    keep_x, keep_y = a <= 3 * a.median(), b <= 3 * b.median()
    both = keep_x & keep_y
    return F.cosine_similarity(x[both] - x[keep_x].mean(0), y[both] - y[keep_y].mean(0), dim=-1).mean().item(), both.float().mean().item()


def run(key: str, base: str, device: str) -> dict:
    grid = NATIVE[base]
    images = np.load(PROBES / "ade" / "val.images.npy", mmap_mode="r")
    frames = torch.from_numpy(np.array(images[:IMAGES])).permute(0, 3, 1, 2).float() / 255.0
    try:
        a, depth_a = stream_of(key, frames, grid, device)
    except (RuntimeError, ValueError, AssertionError) as error:
        # A port that cuts 2x2 blocks needs an even grid; the start then resizes its position table by one patch.
        print(f"[{key}] not at {grid}x{grid} ({str(error)[:80]}); at {grid + 1}x{grid + 1}", flush=True)
        grid += 1
        a, depth_a = stream_of(key, frames, grid, device)
    b, depth_b = stream_of(base, frames, grid, device)
    if a.shape[2:] != b.shape[2:]:
        raise SystemExit(f"{key} {tuple(a.shape)} and {base} {tuple(b.shape)} do not share a grid and a width")
    blocks = []
    for block in range(min(depth_a, depth_b)):
        x = a[:, block].float().flatten(0, 2)
        y = b[:, block].float().flatten(0, 2)
        blocks.append(
            {
                "block": block + 1,
                "cosine": F.cosine_similarity(x, y, dim=-1).mean().item(),
                "cosine_centered": F.cosine_similarity(x - x.mean(0), y - y.mean(0), dim=-1).mean().item(),
                "norm_ratio": (x.norm(dim=-1).median() / y.norm(dim=-1).median()).item(),
                **dict(zip(("cosine_usual", "usual_share"), usual(x, y))),
            }
        )
    return {"key": key, "base": base, "grid": grid, "images": IMAGES, "depths": [depth_a, depth_b], "blocks": blocks}


def _frames(count: int) -> torch.Tensor:
    images = np.load(PROBES / "ade" / "val.images.npy", mmap_mode="r")
    return torch.from_numpy(np.array(images[:count])).permute(0, 3, 1, 2).float() / 255.0


def _compare(a: torch.Tensor, b: torch.Tensor, blocks: list[int]) -> list[dict]:
    rows = []
    for block in blocks:
        x, y = a[:, block].float().flatten(0, 2), b[:, block].float().flatten(0, 2)
        rows.append({"block": block + 1, "cosine": F.cosine_similarity(x, y, dim=-1).mean().item(),
                     "cosine_centered": F.cosine_similarity(x - x.mean(0), y - y.mean(0), dim=-1).mean().item(),
                     "cosine_usual": usual(x, y)[0],
                     "largest_difference": (x - y).abs().max().item(), "largest_value": y.abs().max().item()})
    return rows


def check_noise(key: str = "siglip2-p14-384", relative: float = 0.04, grid: int = 27) -> dict:
    """The start against a copy with Gaussian noise of `relative` times its norm on every matrix of every block.

    Molmo2-O-7B's matrices differ from this start by 2 to 5% of their norm. If any change of that size moved
    the tokens as far as Molmo2's training did, the comparison would say nothing about training."""
    tapped = layers.load(key, "cpu")
    frames = resize(_frames(4), grid * tapped.encoder.patch, grid * tapped.encoder.patch)
    clean = tapped(frames)[0].float().clone()
    generator = torch.Generator().manual_seed(0)
    changed = 0
    with torch.no_grad():
        for name, parameter in tapped.model.named_parameters():
            if "encoder.layers" in name and name.endswith("weight") and parameter.ndim == 2:
                noise = torch.randn(parameter.shape, generator=generator)
                parameter.add_(noise * (relative * parameter.norm() / noise.norm()))
                changed += 1
    noisy = tapped(frames)[0].float()
    return {"key": key, "relative": relative, "matrices": changed, "grid": grid,
            "blocks": _compare(noisy, clean, [0, tapped.depth // 2 - 1, 24, tapped.depth - 1])}


def check_port(grid: int = 27) -> dict:
    """SigLIP 2 So400m/14's weights inside the Molmo2 port (llmenc.ports.molmo2_vit): the same weights must give the same tokens."""
    from safetensors.torch import load_file

    from llmenc.ports import molmo2_vit
    from llmenc.towers import TOWERS

    source = {k.removeprefix("vision_model."): v for k, v in load_file(str(TOWERS / "siglip2-p14-384.safetensors")).items()}
    width = source["embeddings.patch_embedding.weight"].shape[0]
    state = {
        "positional_embedding": source["embeddings.position_embedding.weight"],
        # transformers keeps the patch embedding as a convolution, Molmo2 as a linear layer over (row, column, channel)
        "patch_embedding.weight": source["embeddings.patch_embedding.weight"].permute(0, 2, 3, 1).reshape(width, -1),
        "patch_embedding.bias": source["embeddings.patch_embedding.bias"],
    }
    names = {"attention.wq": "self_attn.q_proj", "attention.wk": "self_attn.k_proj", "attention.wv": "self_attn.v_proj",
             "attention.wo": "self_attn.out_proj", "attention_norm": "layer_norm1", "ffn_norm": "layer_norm2",
             "feed_forward.w1": "mlp.fc1", "feed_forward.w2": "mlp.fc2"}
    depth = 27
    for block in range(depth):
        for mine, theirs in names.items():
            for part in ("weight", "bias"):
                state[f"transformer.resblocks.{block}.{mine}.{part}"] = source[f"encoder.layers.{block}.{theirs}.{part}"]
    model = molmo2_vit.Molmo2ViT(dict(molmo2_vit.CONFIG, depth=depth))
    model.load_state_dict(state, strict=True)
    model = model.float().eval()
    frames = resize(_frames(2), grid * 14, grid * 14)
    taps = []
    hooks = [block.register_forward_hook(lambda module, args, output: taps.append(output)) for block in model.blocks]
    with torch.no_grad():
        model((frames - 0.5) / 0.5)
    for hook in hooks:
        hook.remove()
    ported = torch.stack([t.reshape(len(frames), grid, grid, -1) for t in taps], dim=1)
    reference = layers.load("siglip2-p14-384", "cpu")(frames)[0].float()
    return {"grid": grid, "blocks": _compare(ported, reference, [0, 12, 24, 26])}


def check_rice(grid: int = 27) -> dict:
    """RICE-ViT L/14's weights inside the LLaVA-OneVision-1.5 port (llmenc.ports.rice_vit): the same weights must give the same tokens."""
    from safetensors.torch import load_file

    from llmenc.ports import rice_vit
    from llmenc.towers import TOWERS, _clip

    source = {k.removeprefix("vision_model."): v for k, v in load_file(str(TOWERS / "rice-vit-l.safetensors")).items()}
    model = rice_vit.RiceViT()
    state = model.state_dict()  # the merger keeps its random weights: the comparison stops at the last block
    state["patch_embed.proj.weight"] = source["embeddings.patch_embedding.weight"]
    state["class_embedding"] = source["embeddings.class_embedding"]
    state["class_pos_emb"] = source["class_pos_emb"]
    for part in ("weight", "bias"):
        state[f"pre_layernorm.{part}"] = source[f"pre_layrnorm.{part}"]  # the checkpoint's own spelling
        for block in range(rice_vit.CONFIG["depth"]):
            theirs, mine = f"encoder.layers.{block}", f"blocks.{block}"
            state[f"{mine}.attn.qkv.{part}"] = torch.cat([source[f"{theirs}.self_attn.{m}_proj.{part}"] for m in "qkv"])
            state[f"{mine}.attn.proj.{part}"] = source[f"{theirs}.self_attn.out_proj.{part}"]
            for a, b in (("norm1", "layer_norm1"), ("norm2", "layer_norm2"), ("mlp.fc1", "mlp.fc1"), ("mlp.fc2", "mlp.fc2")):
                state[f"{mine}.{a}.{part}"] = source[f"{theirs}.{b}.{part}"]
    model.load_state_dict(state, strict=True)
    model = model.float().eval()
    frames = resize(_frames(2), grid * 14, grid * 14)
    taps = []
    hooks = [block.register_forward_hook(lambda module, args, output: taps.append(output)) for block in model.blocks]
    with torch.no_grad():
        model(_clip(frames), output="raw")
    for hook in hooks:
        hook.remove()
    ported = torch.stack([t[:, 1:].reshape(len(frames), grid, grid, -1) for t in taps], dim=1)
    reference = layers.load("rice-vit-l", "cpu")(frames)[0].float()
    return {"grid": grid, "blocks": _compare(ported, reference, [0, 11, 23])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("keys", nargs="*")
    parser.add_argument("--base")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check", choices=["noise", "port", "rice"])
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.check:
        path = OUT / "checks.json"
        results = json.loads(path.read_text()) if path.exists() else {}
        results[args.check] = {"noise": check_noise, "port": check_port, "rice": check_rice}[args.check]()
        path.write_text(json.dumps(results, indent=1))
        for row in results[args.check]["blocks"]:
            print(f"[{args.check}] block {row['block']:2d}: cosine {row['cosine']:.5f} ({row['cosine_centered']:.5f} centered), "
                  f"largest difference {row['largest_difference']:.4f} of {row['largest_value']:.1f}", flush=True)
        return
    keys = args.keys or sorted(START)
    for key in keys:
        base = args.base or START[key]
        path = OUT / f"{key}.{base}.json"
        if path.exists() and not args.force:
            continue
        result = run(key, base, args.device)
        path.write_text(json.dumps(result, indent=1))
        b = result["blocks"]
        pick = [b[0], b[len(b) // 2 - 1], b[-1]]
        print(
            f"[{key} against {base}] "
            + "  ".join(f"block {p['block']}: {p['cosine']:.3f} ({p['cosine_centered']:.3f} centered)" for p in pick),
            flush=True,
        )


if __name__ == "__main__":
    main()
