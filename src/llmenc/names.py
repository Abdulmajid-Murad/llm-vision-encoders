"""Display names of the encoders of the post, and which was trained from which.

``START[key]`` is the checkpoint an encoder was initialized from, where that
checkpoint is public and the weights confirm it (llmenc.weights.compare).
``ENCODERS`` is the table behind the post (data/encoders.json): maker, month of
release, start, patch size, blocks, width, millions of weights, how the tokens
are merged for the language model, repository on the Hugging Face Hub, license.
"""

import json
from pathlib import Path

ENCODERS = {row["key"]: row for row in json.loads((Path(__file__).parent / "data" / "encoders.json").read_text())}

NAMES = {
    "dinov3": "DINOv3 L/16",
    "untrained": "Untrained ViT",
    "siglip": "SigLIP So400m/14",
    "siglip2-512": "SigLIP 2 So400m/16",
    "siglip2-p14-384": "SigLIP 2 So400m/14",
    "siglip2-g384": "SigLIP 2 g/16",
    "siglip2-l-512": "SigLIP 2 Large/16",
    "pe-core": "PE-Core L/14",
    "internvit-300m": "InternViT-300M",
    "rice-vit-l": "RICE-ViT L/14",
    "qwen3vl-8b": "Qwen3-VL-8B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "qwen3vl-2b": "Qwen3-VL-2B",
    "qwen25vl-7b": "Qwen2.5-VL-7B",
    "hy4-flash": "Hy4-flash",
    "hy4-patches": "Hy4",
    "ovis25-9b": "Ovis2.5-9B",
    "kimi-k25": "Kimi K2.5",
    "kimi-k3": "Kimi K3",
    "keye-vl15-8b": "Keye-VL 1.5",
    "pe-lang": "PE-Lang L/14",
    "inkling2-patches": "Inkling 2 Small",
    "molmo2-o-7b": "Molmo2-O-7B",
    "molmo2-4b": "Molmo2-4B",
    "minicpm-v45": "MiniCPM-V 4.5",
    "internvl35-1b": "InternVL3.5-1B",
    "internvl35-14b": "InternVL3.5-14B",
    "llava-ov15-8b": "LLaVA-OneVision-1.5",
    "mimo-patches": "MiMo-V2.5",
    "deepseek-v41": "DeepSeek-ViT",
    "gemma4-31b": "Gemma 4",
    "mistral-small4": "Mistral Small 4",
    "glm54": "GLM-5.4",
}

START = {
    "qwen3vl-8b": "siglip2-512",
    "qwen3.8-27b": "qwen3vl-8b",
    "qwen3vl-2b": "siglip2-l-512",
    "hy4-flash": "siglip2-512",
    "ovis25-9b": "siglip2-512",
    "kimi-k25": "siglip",
    "keye-vl15-8b": "siglip",
    "pe-lang": "pe-core",
    "inkling2-patches": "pe-lang",
    "molmo2-o-7b": "siglip2-p14-384",
    "molmo2-4b": "siglip2-p14-384",
    "minicpm-v45": "siglip2-p14-384",
    "hy4-patches": "siglip2-g384",
    "internvl35-1b": "internvit-300m",
    "internvl35-14b": "internvit-300m",
    "llava-ov15-8b": "rice-vit-l",
}

# Trained with a language model and no public start to compare with.
NO_START = ["kimi-k3", "mimo-patches", "deepseek-v41", "gemma4-31b", "qwen25vl-7b", "mistral-small4", "glm54"]


def root(key: str) -> str:
    """The first checkpoint of an encoder's line."""
    while key in START:
        key = START[key]
    return key
