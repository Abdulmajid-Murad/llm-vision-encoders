"""Compare the weights of vision towers block by block.

    python -m llmenc.weights.compare identify qwen3vl-8b siglip2-256 siglip2-384 siglip2-512 siglip2-naflex
    python -m llmenc.weights.compare drift qwen3vl-8b siglip2-512          per block, written to mllm/weights/
    python -m llmenc.weights.compare post                                  drift for the sixteen encoders with a public start

A tower is named by a key of SOURCES below: a local file from llmenc.weights.fetch,
or a Hugging Face repository read with range requests (only the tensors
needed are downloaded, and kept in memory). Every tower is brought to the same
form: per block the fused query-key-value matrix, the attention output, and
the two MLP matrices, plus the patch embedding as a (width, 3*p*p) matrix
(a two-frame patch embedding is summed over its frames, which is what a
still image repeated twice sees).

identify   cosine similarity of every matrix of the first tower with the
           same matrix of each candidate, on five blocks spread over depth.
drift      for every block and matrix: cosine similarity and relative change
           |A - B| / |B| between tower A and the tower B it started from.
"""

from __future__ import annotations

import json
import re
import sys
import time
import urllib.error

import numpy as np
import torch

from vfm.common import LAB, WEIGHTS
from vfm.fetch_weights import _read_range, remote_header

OUT = LAB / "mllm" / "weights"
MATRICES = ("qkv", "proj", "fc1", "fc2")
# Towers whose linear patch embedding takes a patch flattened as (p, p, 3); the others take (3, p, p).
_PATCH_CHANNELS_LAST = {"gemma4", "molmo2"}

_DTYPES = {"F32": (torch.float32, 4), "BF16": (torch.bfloat16, 2), "F16": (torch.float16, 2)}

# key -> (kind, location, prefix): "local" files of llmenc.weights.fetch under weights/towers, "file" a path or
# hf:<repository> in the Hub cache, "hub" repository@revision:file read with range requests
SOURCES: dict[str, tuple[str, str, str]] = {
    # the encoders of the post
    "qwen3vl-2b": ("local", "qwen3vl-2b", "model.visual."),
    "qwen3vl-8b": ("local", "qwen3vl-8b", "model.visual."),
    "qwen3.8-27b": ("local", "qwen3.8-27b", "model.visual."),
    "qwen25vl-7b": ("local", "qwen25vl-7b", "visual."),
    "hy4-flash": ("local", "hy4-flash", "vit."),
    "hy4": ("file", str(WEIGHTS / "hy4-vision.safetensors"), "vit."),
    "ovis25-9b": ("local", "ovis25-9b", "visual_tokenizer.vit.vision_model."),
    "kimi-k25-local": ("local", "kimi-k25", "vision_tower."),
    "kimi-k3-local": ("local", "kimi-k3", "vision_tower."),
    "keye-vl15-8b": ("local", "keye-vl15-8b", "visual.vision_model."),
    "minicpm-v45": ("local", "minicpm-v45", "vpm."),
    "molmo2-4b": ("local", "molmo2-4b", "model.vision_backbone.image_vit."),
    "molmo2-o-7b": ("local", "molmo2-o-7b", "model.vision_backbone.image_vit."),
    "pe-lang": ("file", "hf:timm/vit_pe_lang_large_patch14_448.fb", ""),
    "inkling2": ("file", str(WEIGHTS / "inkling2-small-vision.safetensors"), "model.visual.backbone."),
    "internvl35-1b": ("local", "internvl35-1b", "vision_model."),
    "internvl35-14b": ("local", "internvl35-14b", "vision_model."),
    "llava-ov15-8b": ("local", "llava-ov15-8b", "visual."),
    "deepseek-v41": ("local", "deepseek-v41", "vision."),
    "gemma4-31b": ("local", "gemma4-31b", "model.vision_tower."),
    "mistral-small4": ("local", "mistral-small4", "vision_tower."),
    "glm54": ("local", "glm54", "model.visual."),
    # the public checkpoints they started from
    "siglip-384": ("hub", "google/siglip-so400m-patch14-384@main:model.safetensors", "vision_model."),
    "siglip-384-local": ("file", "hf:google/siglip-so400m-patch14-384", "vision_model."),
    "siglip2-512-local": ("file", "hf:google/siglip2-so400m-patch16-512", "vision_model."),
    "siglip2-l-512-local": ("local", "siglip2-l-512", "vision_model."),
    "siglip2-p14-384": ("local", "siglip2-p14-384", "vision_model."),
    "siglip2-g384": ("local", "siglip2-g384", "vision_model."),
    "pe-core": ("file", "hf:timm/vit_pe_core_large_patch14_336.fb", ""),
    "internvit-300m": ("local", "internvit-300m", ""),
    "rice-vit-l": ("local", "rice-vit-l", "vision_model."),
    # other checkpoints, to find a start among them (identify)
    "siglip-224": ("hub", "google/siglip-so400m-patch14-224@main:model.safetensors", "vision_model."),
    "siglip2-256": ("hub", "google/siglip2-so400m-patch16-256@main:model.safetensors", "vision_model."),
    "siglip2-384": ("hub", "google/siglip2-so400m-patch16-384@main:model.safetensors", "vision_model."),
    "siglip2-512": ("hub", "google/siglip2-so400m-patch16-512@main:model.safetensors", "vision_model."),
    "siglip2-naflex": ("hub", "google/siglip2-so400m-patch16-naflex@main:model.safetensors", "vision_model."),
    "siglip2-l-256": ("hub", "google/siglip2-large-patch16-256@main:model.safetensors", "vision_model."),
    "siglip2-l-384": ("hub", "google/siglip2-large-patch16-384@main:model.safetensors", "vision_model."),
    "siglip2-l-512": ("hub", "google/siglip2-large-patch16-512@main:model.safetensors", "vision_model."),
    "pe-spatial": ("file", "hf:timm/vit_pe_spatial_large_patch14_448.fb", ""),
    "moonvit": ("hub", "moonshotai/MoonViT-SO-400M@main:model.safetensors", ""),
    "aimv2-huge-448": ("hub", "apple/aimv2-huge-patch14-448@f723839533d3bbdc969f541c864789f531ec0e5c:model.safetensors", ""),
    "glm-ocr": ("hub", "zai-org/GLM-OCR@2e85a62840ccac27daa451df36c736c4636b8628", "model.visual."),
    "mistral-small31": ("hub", "mistralai/Mistral-Small-3.1-24B-Instruct-2503@main", "vision_tower."),
}


def _retry(fn, *args, label: str = ""):
    """Call fn(*args), retrying on network errors."""
    for attempt in range(10):
        try:
            return fn(*args)
        except (OSError, urllib.error.URLError) as error:
            print(f"  {label}: {error}; retrying", flush=True)
            time.sleep(10 * (attempt + 1))
    raise SystemExit(f"{label}: gave up after 10 attempts")


def _resolve(where: str):
    """A file path, or hf:<repo> for the model.safetensors of a repository in the local Hub cache."""
    from pathlib import Path

    if where.startswith("hf:"):
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(where[3:], "model.safetensors"))
    return Path(where)


class _Lazy:
    """The tensors of a local safetensors file, read one at a time (a whole tower in float32 is up to 4.5 GB)."""

    def __init__(self, path):
        from safetensors import safe_open

        self._handle = safe_open(str(path), "pt")

    def __iter__(self):
        return iter(self._handle.keys())

    def __getitem__(self, name: str) -> torch.Tensor:
        return self._handle.get_tensor(name)


# Names of the four matrices in towers that follow none of the five layouts Tower._style knows by name. Per matrix a list of alternatives; an alternative is one tensor name or several that are stacked.
_GENERIC = {
    "qkv": [
        ("attn.qkv.weight",), ("attn.wqkv.weight",), ("attention.qkv.weight",), ("attn.in_proj_weight",),
        ("self_attn.qkv.weight",),
        ("self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight"),
        ("self_attn.q_proj.linear.weight", "self_attn.k_proj.linear.weight", "self_attn.v_proj.linear.weight"),
        ("attn.q_proj.weight", "attn.k_proj.weight", "attn.v_proj.weight"),
        ("attention.q_proj.weight", "attention.k_proj.weight", "attention.v_proj.weight"),
        ("attention.wq.weight", "attention.wk.weight", "attention.wv.weight"),
        ("attn.wq.weight", "attn.wk.weight", "attn.wv.weight"),
        ("attention.attention.query.weight", "attention.attention.key.weight", "attention.attention.value.weight"),
    ],
    "proj": [
        ("attn.proj.weight",), ("attn.wo.weight",), ("attention.proj.weight",), ("attn.out_proj.weight",),
        ("self_attn.proj.weight",),
        ("self_attn.out_proj.weight",), ("self_attn.o_proj.weight",), ("self_attn.o_proj.linear.weight",),
        ("attn.o_proj.weight",), ("attention.o_proj.weight",), ("attention.wo.weight",),
        ("attention.projection_layer.weight",), ("attention.output.dense.weight",), ("attention.out_proj.weight",),
    ],
    "fc1": [
        ("mlp.fc1.weight", "mlp.fc3.weight"),  # AIMv2's SwiGLU: fc1 is the gate, fc3 the other input, fc2 the output
        ("mlp.fc1.weight",), ("mlp.linear_fc1.weight",), ("mlp.fc0.weight",), ("mlp.c_fc.weight",),
        ("mlp.dense_h_to_4h.weight",), ("mlp.w1.weight",), ("mlp.gate_proj.weight", "mlp.up_proj.weight"),
        ("mlp.gate_proj.linear.weight", "mlp.up_proj.linear.weight"),
        ("feed_forward.gate_proj.weight", "feed_forward.up_proj.weight"), ("feed_forward.w1.weight", "feed_forward.w3.weight"),
        ("feed_forward.w1.weight",),
        ("feed_forward.fc1.weight",), ("ffn.fc1.weight",), ("ffn.gate_proj.weight", "ffn.up_proj.weight"),
        ("mlp.hidden_layers.0.weight",), ("intermediate.dense.weight",), ("mlp.linear_1.weight",),
    ],
    "fc2": [
        ("mlp.fc2.weight",), ("mlp.linear_fc2.weight",), ("mlp.fc1.weight",), ("mlp.c_proj.weight",),
        ("mlp.dense_4h_to_h.weight",), ("mlp.w2.weight",), ("mlp.down_proj.weight",), ("mlp.down_proj.linear.weight",),
        ("feed_forward.down_proj.weight",), ("feed_forward.w2.weight",), ("feed_forward.fc2.weight",),
        ("ffn.fc2.weight",), ("mlp.hidden_layers.1.weight",), ("output.dense.weight",), ("mlp.linear_2.weight",),
        ("ffn.down_proj.weight",),
    ],
}
_PATCH_NAMES = (
    "patch_embed.proj.weight", "embeddings.patch_embedding.weight", "patch_embedder.input_proj.weight",
    "patch_embedding.weight", "patch_conv.weight", "preprocessor.patchifier.proj.weight",
    "embeddings.patch_embeddings.projection.weight", "patch_embed.patchifier.proj.weight",
    "embeddings.patch_embedding.linear.weight", "patch_generator.embedder.weight", "conv1.weight",
)


class Tower:
    """Lazy access to the tensors of one tower by their original names."""

    def __init__(self, key: str):
        self.key = key
        kind, where, self.prefix = SOURCES[key]
        if kind in ("local", "file"):
            path = WEIGHTS / "towers" / f"{where}.safetensors" if kind == "local" else _resolve(where)
            self._local = _Lazy(path)
            self.names = list(self._local)
        else:
            repo, rest = where.split("@")
            revision, filename = rest.split(":") if ":" in rest else (rest, None)
            self._repo, self._revision = repo, revision
            if filename:
                self._shard_of = None
                self._files = {filename: _retry(remote_header, repo, filename, revision, label=key)}
                self.names = [k for k in self._files[filename][2] if k != "__metadata__"]
            else:  # sharded: the index says which file holds each tensor
                from llmenc.weights.fetch import _index

                self._shard_of = _retry(_index, repo, revision, label=key)
                self._files = {}
                self.names = list(self._shard_of)
        self.names = [n for n in self.names if n.startswith(self.prefix)]
        self.style = self._style()

    def _file(self, name: str):
        filename = self._shard_of[name] if self._shard_of else next(iter(self._files))
        if filename not in self._files:
            self._files[filename] = _retry(remote_header, self._repo, filename, self._revision, label=self.key)
        return self._files[filename]

    def _style(self) -> str:
        names = " ".join(self.names)
        if "encoder.layers." in names and "self_attn.q_proj.weight" in names and "mlp.fc1.weight" in names:
            return "siglip"
        if "encoder.layers." not in names and "layers." in names and "mlp.c_fc" in names:
            return "inkling"
        if "encoder.layers." not in names and "attn.qkv" in names and "linear_fc1" in names:
            return "qwen"
        if "encoder.layers." not in names and re.search(r"(^| )blocks\.\d+\.attn\.qkv", names) and "mlp.fc1" in names:
            return "timm"
        if "encoder.blocks." in names and "wqkv" in names:
            return "kimi"
        return self._generic(names)

    def _generic(self, names: str) -> str:
        """Find the block stack and the names of the four matrices in its first block."""
        stacks = {}
        for name in self.names:
            for match in re.finditer(r"(?:^|\.)(layers|blocks|resblocks|layer)\.(\d+)\.", name):
                stem = name[len(self.prefix) : match.start(1)] + match.group(1) + "."
                stacks.setdefault(stem, set()).add(int(match.group(2)))
        if not stacks:
            raise ValueError(f"{self.key}: unknown tensor naming")
        # the stack with most blocks; on a tie the shortest name (the trunk, not a head)
        self._stem = max(stacks, key=lambda k: (len(stacks[k]), -len(k)))
        self._depth = max(stacks[self._stem]) + 1
        first = {n[len(self.prefix) + len(self._stem) + 2 :] for n in self.names if n.startswith(self.prefix + self._stem + "0.")}
        self._names = {}
        for which, options in _GENERIC.items():
            for option in options:
                if which == "fc2" and option == ("mlp.fc1.weight",) and "mlp.fc0.weight" not in first:
                    continue  # fc1 is the second matrix only where the first is called fc0
                if which == "fc1" and option == ("mlp.fc1.weight",) and "mlp.fc0.weight" in first:
                    continue
                if all(o in first for o in option):
                    self._names[which] = option
                    break
            else:
                raise ValueError(f"{self.key}: no {which} matrix among {sorted(first)}")
        return "generic"

    def get(self, name: str) -> torch.Tensor:
        name = self.prefix + name
        if hasattr(self, "_local"):
            return self._local[name].float()
        self._url, self._start, self._header = self._file(name)
        meta = self._header[name]
        dtype, size = _DTYPES[meta["dtype"]]
        a, b = meta["data_offsets"]
        raw = self._bytes(name, a, b)
        return torch.frombuffer(bytearray(raw), dtype=dtype).reshape(meta["shape"]).float()

    def _bytes(self, name: str, a: int, b: int) -> bytes:
        """Bytes [a, b) of the data section. A request has a large fixed cost on the
        Hub, so the first tensor of a block brings the whole block's byte span."""
        cache = getattr(self, "_span", None)
        if cache and cache[3] == self._url and cache[0] <= a and b <= cache[1]:
            return cache[2][a - cache[0] : b - cache[0]]
        group = name.rsplit(".", 2)[0]  # ...layers.N.self_attn -> group by block below
        for marker in ("encoder.layers.", "blocks.", "layers."):
            if marker in name:
                head, tail = name.split(marker, 1)
                group = head + marker + tail.split(".")[0] + "."
                break
        span = [v["data_offsets"] for k, v in self._header.items() if k.startswith(group) and k != "__metadata__"]
        lo, hi = min(s[0] for s in span), max(s[1] for s in span)
        if not (lo <= a and b <= hi) or hi - lo > 400e6:
            lo, hi = a, b
        data = _retry(_read_range, self._url, self._start + lo, self._start + hi - 1, label=self.key)
        self._span = (lo, hi, data, self._url)
        return data[a - lo : b - lo]

    def depth(self) -> int:
        if self.style == "generic":
            return self._depth
        pattern = {"siglip": "encoder.layers.", "qwen": "blocks.", "timm": "blocks.", "kimi": "encoder.blocks.",
                   "inkling": "layers."}[self.style]
        found = {int(n.split(pattern)[1].split(".")[0]) for n in self.names if pattern in n}
        return max(found) + 1

    def matrix(self, block: int, which: str) -> torch.Tensor:
        if self.style == "generic":
            parts = [self.get(f"{self._stem}{block}.{name}") for name in self._names[which]]
            return parts[0] if len(parts) == 1 else torch.cat(parts)
        if self.style == "siglip":
            base = f"encoder.layers.{block}."
            if which == "qkv":
                return torch.cat([self.get(base + f"self_attn.{p}_proj.weight") for p in "qkv"])
            name = {"proj": "self_attn.out_proj", "fc1": "mlp.fc1", "fc2": "mlp.fc2"}[which]
            return self.get(base + name + ".weight")
        if self.style == "qwen":
            name = {"qkv": "attn.qkv", "proj": "attn.proj", "fc1": "mlp.linear_fc1", "fc2": "mlp.linear_fc2"}[which]
            return self.get(f"blocks.{block}.{name}.weight")
        if self.style == "timm":
            name = {"qkv": "attn.qkv", "proj": "attn.proj", "fc1": "mlp.fc1", "fc2": "mlp.fc2"}[which]
            return self.get(f"blocks.{block}.{name}.weight")
        if self.style == "inkling":
            base = f"layers.{block}."
            if which == "qkv":
                return torch.cat([self.get(base + f"self_attn.{p}_proj.weight") for p in "qkv"])
            name = {"proj": "self_attn.out_proj", "fc1": "mlp.c_fc", "fc2": "mlp.c_proj"}[which]
            return self.get(base + name + ".weight")
        name = {"qkv": "wqkv", "proj": "wo", "fc1": "mlp.fc0", "fc2": "mlp.fc1"}[which]
        return self.get(f"encoder.blocks.{block}.{name}.weight")

    def patch(self) -> torch.Tensor:
        """(width, 3, p, p)."""
        if self.style == "generic":
            name = next((n for n in _PATCH_NAMES if self.prefix + n in self.names), None)
            if name is None:
                return torch.zeros(0)
            w = self.get(name)
            if w.dim() == 2:  # Linear over a flattened patch: (3, p, p) unless the tower is listed as (p, p, 3)
                p = int(round((w.shape[1] / 3) ** 0.5))
                if w.shape[1] != 3 * p * p:
                    return torch.zeros(0)
                if self.key.split("-")[0] in _PATCH_CHANNELS_LAST:
                    return w.reshape(w.shape[0], p, p, 3).permute(0, 3, 1, 2)
                return w.reshape(w.shape[0], 3, p, p)
            return w.sum(2) if w.dim() == 5 else w
        if self.style == "siglip":
            w = self.get("embeddings.patch_embedding.weight")
            if w.dim() == 2:  # NaFlex: Linear over patches laid out (p, p, 3)
                p = int(round((w.shape[1] / 3) ** 0.5))
                w = w.reshape(w.shape[0], p, p, 3).permute(0, 3, 1, 2)
            return w
        if self.style == "inkling":
            return self.get("embeddings.patch_embedding.weight")
        w = self.get("patch_embed.proj.weight")
        return w.sum(2) if w.dim() == 5 else w


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    if a.shape != b.shape:  # another architecture (a gated MLP against a plain one): no number
        return float("nan")
    a, b = a.flatten().double(), b.flatten().double()
    return float(a @ b / (a.norm() * b.norm()))


def identify(key: str, candidates: list[str]) -> None:
    tower = Tower(key)
    depth = tower.depth()
    blocks = sorted({0, depth // 4, depth // 2, 3 * depth // 4, depth - 1})
    mine = {(b, m): tower.matrix(b, m) for b in blocks for m in MATRICES}
    mine_patch = tower.patch()
    rows = []
    for cand in candidates:
        other = Tower(cand)
        if other.depth() < max(blocks) + 1:
            print(f"{cand}: {other.depth()} blocks, fewer than {depth}")
            continue
        sims = {m: [cosine(mine[(b, m)], other.matrix(b, m)) for b in blocks] for m in MATRICES}
        patch = other.patch()
        patch_cos = cosine(mine_patch, patch) if patch.shape == mine_patch.shape else float("nan")
        mean = float(np.nanmean([v for s in sims.values() for v in s]))
        rows.append((mean, cand, sims, patch_cos))
        print(f"{key} vs {cand:16s} mean {mean:.4f}  patch {patch_cos:.4f}  "
              + "  ".join(f"{m} " + "/".join(f"{v:.3f}" for v in s) for m, s in sims.items()), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"identify.{key}.json"
    # Several runs compare one key with different candidates: keep the earlier ones.
    known = json.loads(path.read_text())["candidates"] if path.exists() else {}
    known.update({c: {"mean": m, "per_matrix": s, "patch": p} for m, c, s, p in rows})
    path.write_text(json.dumps({"key": key, "blocks": blocks, "candidates": known}, indent=1))
    if rows:
        best = max(rows)
        print(f"closest: {best[1]} ({best[0]:.4f})")


def drift(key: str, base: str) -> None:
    a, b = Tower(key), Tower(base)
    depth = min(a.depth(), b.depth())  # PE-Lang keeps 23 of PE-Core's 24 blocks
    result = {"key": key, "base": base, "depth": depth, "depths": [a.depth(), b.depth()], "cos": {}, "rel": {}}
    for m in MATRICES:
        cos, rel = [], []
        for block in range(depth):
            x, y = a.matrix(block, m), b.matrix(block, m)
            cos.append(cosine(x, y))
            rel.append(float((x - y).norm() / y.norm()))
        result["cos"][m], result["rel"][m] = cos, rel
        print(f"{m:5s} rel " + " ".join(f"{v:.2f}" for v in rel), flush=True)
    pa, pb = a.patch(), b.patch()
    if pa.shape == pb.shape:
        result["patch"] = {"cos": cosine(pa, pb), "rel": float((pa - pb).norm() / pb.norm())}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"drift.{key}.{base}.json").write_text(json.dumps(result, indent=1))


# encoder of the post -> the two names above that its weights are compared under
DRIFT = {
    "qwen3vl-8b": ("qwen3vl-8b", "siglip2-512-local"), "qwen3.8-27b": ("qwen3.8-27b", "siglip2-512-local"),
    "hy4-flash": ("hy4-flash", "siglip2-512-local"), "ovis25-9b": ("ovis25-9b", "siglip2-512-local"),
    "kimi-k25": ("kimi-k25-local", "siglip-384"), "keye-vl15-8b": ("keye-vl15-8b", "siglip-384-local"),
    "pe-lang": ("pe-lang", "pe-core"), "inkling2-patches": ("inkling2", "pe-core"),
    "molmo2-o-7b": ("molmo2-o-7b", "siglip2-p14-384"), "molmo2-4b": ("molmo2-4b", "siglip2-p14-384"),
    "minicpm-v45": ("minicpm-v45", "siglip2-p14-384"), "hy4-patches": ("hy4", "siglip2-g384"),
    "internvl35-1b": ("internvl35-1b", "internvit-300m"), "internvl35-14b": ("internvl35-14b", "internvit-300m"),
    "llava-ov15-8b": ("llava-ov15-8b", "rice-vit-l"), "qwen3vl-2b": ("qwen3vl-2b", "siglip2-l-512-local"),
}


if __name__ == "__main__":
    command, *rest = sys.argv[1:] or [""]
    if command == "identify":
        identify(rest[0], rest[1:])
    elif command == "drift":
        drift(*rest)
    elif command == "post":
        for name, start in DRIFT.values():
            print(f"{name} against {start}", flush=True)
            drift(name, start)
    else:
        raise SystemExit(__doc__)
