"""Fetch only the vision towers of multimodal language models, and the
encoders they started from, with HTTP range requests.

    python -m llmenc.weights.fetch qwen3vl-8b kimi-k25 ...     (no argument: all)
    python -m llmenc.weights.fetch --list

A safetensors file starts with a JSON header that gives the byte range of
every tensor. This reads the headers of the shards named in the repository's
index, keeps the tensors under one prefix, and downloads them as few
contiguous runs as possible into ``weights/towers/<key>.safetensors``, dtypes
unchanged. Every repository is pinned to a commit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from vfm.common import WEIGHTS
from vfm.fetch_weights import _request, _stream, _write_safetensors, remote_header

TOWERS = WEIGHTS / "towers"

# key -> (repository, commit, tensor-name prefix or prefixes)
SOURCES: dict[str, tuple[str, str, str | tuple[str, ...]]] = {
    "qwen3vl-2b": ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203", "model.visual."),
    "qwen3vl-8b": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", "model.visual."),
    "qwen3.8-27b": ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "model.visual."),
    "kimi-k25": ("moonshotai/Kimi-K2.5", "4d01dfe0332d63057c186e0b262165819efb6611", ("vision_tower.", "mm_projector.")),
    "kimi-k3": ("moonshotai/Kimi-K3", "f831ab66814297da540d832a5235f8e904f29d06", ("vision_tower.", "mm_projector.")),
    "hy4-flash": ("tencent/Hy4-flash", "1e3e4005da28b6ef7f53c1298b09c8e00bfc659e", "vit."),
    "deepseek-v41": (
        "deepseek-ai/DeepSeek-V4.1-Flash-1017", "08c8657f02291e11b6f6b63e0e16014f8e748518",
        ("vision.", "aligner.", "image_newline", "image_start", "image_end"),
    ),
    "gemma4-31b": (
        "google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475",
        ("model.vision_tower.", "model.embed_vision."),
    ),
    "glm54": ("zai-org/GLM-5.4", "e123c583d8cea643b7fec941d9b4b925a4ca4c2b", "model.visual."),
    "siglip2-g384": ("google/siglip2-giant-opt-patch16-384", "a713301b217d38485fb2204c808367d10bc3cc40", "vision_model."),
    "siglip2-p14-384": ("google/siglip2-so400m-patch14-384", "e8e487298228002f3d8a82e0cd5c8ea9c567f57f", "vision_model."),
    "siglip2-l-512": ("google/siglip2-large-patch16-512", "49488218e80259885f3be61d7a9455faf833b7a8", "vision_model."),
    "molmo2-4b": ("allenai/Molmo2-4B", "042abfa7a38879a376cec03d949eff0aefaa0600", "model.vision_backbone."),
    "molmo2-o-7b": ("allenai/Molmo2-O-7B", "784410650d12be9bc086118fdefa32d2c3bced86", "model.vision_backbone."),
    "qwen25vl-7b": ("Qwen/Qwen2.5-VL-7B-Instruct", "cc594898137f460bfe9f0759e9844b3ce807cfb5", "visual."),
    "ovis25-9b": ("ATH-MaaS/Ovis2.5-9B", "d73b2283ae2a930b7762f8d7b8b8a3f0f3b5c3bd", "visual_tokenizer.vit."),
    "keye-vl15-8b": ("Kling-Keye-Official/Keye-VL-1_5-8B", "b4d413e4f42a3999af1f5ba0e281c7d51d6b93de", ("visual.", "mlp_AR.")),
    "internvit-300m": (
        "OpenGVLab/InternViT-300M-448px-V2_5", "8f86a5e87697180b439811ca69fabbfccd38d996", ("embeddings.", "encoder."),
    ),
    "internvl35-1b": ("OpenGVLab/InternVL3_5-1B", "2f71cf52542334823e48a46ffba0e2bc9add3446", "vision_model."),
    "internvl35-14b": ("OpenGVLab/InternVL3_5-14B", "a1e37197b393ce9eec9df700fef65c11f4a6ffbd", "vision_model."),
    "mistral-small4": (
        "mistralai/Mistral-Small-4-119B-2603", "7ecb947bde3885a67436a956c76681660eb32456",
        ("vision_tower.", "multi_modal_projector."),
    ),
    "minicpm-v45": ("openbmb/MiniCPM-V-4_5", "14a2004908140699317e2109e90573c1e6323c36", "vpm."),
    "rice-vit-l": ("DeepGlint-AI/rice-vit-large-patch14-560", "25594cb57a72c6a9f11e5540428023e8f6fbc5fc", "vision_model."),
    "llava-ov15-8b": (
        "lmms-lab/LLaVA-OneVision-1.5-8B-Instruct", "e137910552d616eb0f7305147ca054311a90c542", "visual.",
    ),
}

# Small files kept next to a tower when the repository has them (weights/towers/config/<key>.<name>).
CONFIG_FILES = ("config.json", "preprocessor_config.json", "processor_config.json")


def _retrying(fn, *args):
    """fn(*args), tried again when the connection drops (it does with several downloads at once)."""
    import time
    import urllib.error

    for attempt in range(8):
        try:
            return fn(*args)
        except urllib.error.HTTPError:
            raise
        except (OSError, urllib.error.URLError) as error:
            print(f"  {error}; retrying", flush=True)
            time.sleep(5 * (attempt + 1))
    return fn(*args)


def _index(repo: str, revision: str) -> dict[str, str]:
    """tensor name -> shard file, from the index or the single file."""
    url = f"https://huggingface.co/{repo}/resolve/{revision}/model.safetensors.index.json"

    def read():
        with _request(url) as response:
            return json.loads(response.read())["weight_map"]

    try:
        return _retrying(read)
    except Exception:
        _, _, header = _retrying(remote_header, repo, "model.safetensors", revision)
        return {k: "model.safetensors" for k in header if k != "__metadata__"}


def fetch(key: str) -> Path:
    repo, revision, prefix = SOURCES[key]
    out = TOWERS / f"{key}.safetensors"
    if out.exists():
        print(f"{out} already exists")
        return out
    shards = sorted({f for name, f in _index(repo, revision).items() if name.startswith(prefix)})
    if not shards:
        raise SystemExit(f"{key}: no tensors under {prefix!r} in {repo}")
    tensors, writers, position, total = {}, [], 0, 0
    for shard in shards:
        url, data_start, header = _retrying(remote_header, repo, shard, revision)
        wanted = sorted(
            ((k, v) for k, v in header.items() if k.startswith(prefix)), key=lambda kv: kv[1]["data_offsets"][0]
        )
        # group into contiguous runs
        runs: list[list] = []
        for name, meta in wanted:
            begin, end = meta["data_offsets"]
            if runs and runs[-1][1] == begin:
                runs[-1][1] = end
                runs[-1][2].append((name, meta))
            else:
                runs.append([begin, end, [(name, meta)]])
        for begin, end, members in runs:
            for name, meta in members:
                a, b = meta["data_offsets"]
                tensors[name] = {
                    "dtype": meta["dtype"],
                    "shape": meta["shape"],
                    "data_offsets": [position + a - begin, position + b - begin],
                }
            writers.append(
                lambda h, u=url, s=data_start + begin, e=data_start + end - 1, n=shard: _stream(u, s, e, h, f"{key} {n}")
            )
            position += end - begin
            total += end - begin
        print(f"{key}: {shard}: {len(wanted)} tensors in {len(runs)} run(s)", flush=True)
    prefixes = ",".join(prefix) if isinstance(prefix, tuple) else prefix
    tensors["__metadata__"] = {"source": f"{repo}@{revision}", "prefix": prefixes, "format": "pt"}
    print(f"{key}: {len(tensors) - 1} tensors, {total / 1e9:.2f} GB")
    TOWERS.mkdir(parents=True, exist_ok=True)
    _write_safetensors(out, tensors, writers)
    return out


def fetch_config(key: str) -> None:
    """config.json and the processor's settings of the pinned commit, where they exist."""
    repo, revision, _ = SOURCES[key]
    folder = TOWERS / "config"
    folder.mkdir(parents=True, exist_ok=True)
    for name in CONFIG_FILES:
        out = folder / f"{key}.{name}"
        if out.exists():
            continue
        try:
            with _request(f"https://huggingface.co/{repo}/resolve/{revision}/{name}") as response:
                out.write_bytes(response.read())
        except Exception:  # not every repository has every file
            pass


if __name__ == "__main__":
    if "--list" in sys.argv:
        for k, (repo, rev, prefix) in SOURCES.items():
            print(f"{k:16s} {repo}@{rev[:7]} {prefix}")
        raise SystemExit
    for key in sys.argv[1:] or list(SOURCES):
        if key not in SOURCES:
            raise SystemExit(f"unknown {key!r}; choose from {', '.join(SOURCES)}")
        print(fetch(key))
        if not (TOWERS / "config" / f"{key}.config.json").exists():
            fetch_config(key)
