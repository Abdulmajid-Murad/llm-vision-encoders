"""Vision towers of multimodal language models, loaded from the tensors that
``llmenc.weights.fetch`` pulls out of the full checkpoints.

Every builder returns ``(run, model)`` as in ``vfm.encoders``: ``run`` takes
(B, 3, H, W) frames in [0, 1] at the model's input size and returns a
(B, H/p, W/p, C) grid, either the patch tokens before the merger (after the
merger's own norm, which plays the role of a final norm) or, with ``output``
"merged", the tokens that the language model reads, one per 2x2 patches.
``llmenc.registry`` names every builder here. A tower that keeps its tokens
in another order than raster has a function ``model.tap_grid``, with which
``vfm.layers.tap`` puts the tokens of a block back in place.

docs/encoders.md says how each tower was checked.
"""

from __future__ import annotations

import json

import torch
from safetensors.torch import load_file

from vfm.common import CLIP_MEAN, CLIP_STD, WEIGHTS

TOWERS = WEIGHTS / "towers"


def _state(key: str, prefix: str) -> dict[str, torch.Tensor]:
    state = load_file(TOWERS / f"{key}.safetensors")
    return {k.removeprefix(prefix): v for k, v in state.items() if k.startswith(prefix)}


def _block_to_raster(tokens: torch.Tensor, batch: int, rows: int, cols: int, merge: int = 2) -> torch.Tensor:
    """(B*rows*cols, C) in 2x2-block order -> (B, rows, cols, C)."""
    c = tokens.shape[-1]
    t = tokens.reshape(batch, rows // merge, cols // merge, merge, merge, c)
    return t.permute(0, 1, 3, 2, 4, 5).reshape(batch, rows, cols, c)


def _config(key: str) -> dict:
    return json.loads((TOWERS / "config" / f"{key}.config.json").read_text())


def _half(x: torch.Tensor) -> torch.Tensor:
    """[0, 1] -> [-1, 1], the mean and std of 0.5 that most of these processors use."""
    return (x - 0.5) / 0.5


# --------------------------------------------------------------------------
# Qwen3-VL and Qwen3.5 to 3.8 (transformers' Qwen3VLVisionModel, Qwen3_5VisionModel)


def qwen3vl(key: str, output: str):
    """`output` is "patches" (16-pixel tokens after merger.norm) or "merged"."""

    def build(device):
        config = _config(key)["vision_config"]
        if config.get("model_type") == "qwen3_5":  # Qwen3.5 to 3.8: the same tower without DeepStack
            from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig as Config
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel as Model
        else:
            from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig as Config
            from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel as Model
        config = Config(**config)
        config._attn_implementation = "sdpa"
        model = Model(config)
        model.load_state_dict(_state(key, "model.visual."), strict=True)
        model = model.to(device=device, dtype=torch.float32).eval()
        patch, merge, temporal = config.patch_size, config.spatial_merge_size, config.temporal_patch_size
        # the blocks keep (B*rows*cols, C) tokens in 2x2 blocks, as Qwen's processor orders them
        model.tap_grid = lambda tokens, index, rows, cols: _block_to_raster(
            tokens, tokens.shape[0] // (rows * cols), rows, cols, merge)

        def run(x):
            b, c, h, w = x.shape
            rows, cols = h // patch, w // patch
            pixels = (x - 0.5) / 0.5
            p = pixels.reshape(b, c, rows // merge, merge, patch, cols // merge, merge, patch)
            p = p.permute(0, 2, 5, 3, 6, 1, 4, 7)  # b, gh/m, gw/m, m, m, c, P, P
            p = p.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, temporal, -1, -1)
            p = p.reshape(b * rows * cols, c * temporal * patch * patch)
            grid = torch.tensor([[1, rows, cols]] * b, device=x.device)
            out = model(p.to(next(model.parameters()).dtype), grid_thw=grid)
            if output == "merged":
                merged = out.pooler_output  # (b * rows * cols / 4, out_hidden)
                return merged.reshape(b, rows // merge, cols // merge, -1)
            tokens = model.merger.norm(out.last_hidden_state)
            return _block_to_raster(tokens, b, rows, cols, merge)

        return run, model

    return build


# --------------------------------------------------------------------------
# Kimi K2.5 and K3 (llmenc.ports.moonvit)


def moonvit(key: str, output: str = "patches"):
    def build(device):
        from llmenc.ports import moonvit as port

        model = port.load(key, TOWERS / f"{key}.safetensors", device=device)

        def run(x):
            return model(_half(x), output=output)

        return run, model

    return build


# --------------------------------------------------------------------------
# Hy4-flash: the tower of vfm.ports.hy4_vit at SigLIP 2 So400m's size


def hy4_flash(key: str, output: str):
    def build(device):
        from vfm.ports import hy4_vit

        vision = _config(key)["vision_config"]
        config = dict(
            hy4_vit.CONFIG, depth=vision["num_hidden_layers"], width=vision["hidden_size"],
            heads=vision["num_attention_heads"], mlp=vision["intermediate_size"], patch=vision["patch_size"],
            merge=vision["spatial_merge_size"], pos_grid=vision["max_image_size"] // vision["patch_size"],
            out_width=vision["out_hidden_size"], eps=vision["rms_norm_eps"],
        )
        model = hy4_vit.Hy4Vision(config)
        model.load_state_dict(_state(key, "vit."), strict=True)
        model = model.to(device=device, dtype=torch.float32).eval()

        def run(x):
            return model(_half(x), output=output)

        return run, model

    return build


# --------------------------------------------------------------------------
# DeepSeek-ViT (llmenc.ports.deepseek_vit)


def deepseek(key: str, output: str):
    def build(device):
        from llmenc.ports import deepseek_vit

        model = deepseek_vit.load(TOWERS / f"{key}.safetensors", device=device, dtype=torch.float32)

        def run(x):
            return model(_half(x), output=output)

        return run, model

    return build


# --------------------------------------------------------------------------
# Gemma 4 (transformers' Gemma4VisionModel). The encoder has no norm after its last block: the
# model averages 3x3 patches, scales by sqrt(width) and standardizes per channel after that.


def gemma4(key: str, output: str = "patches"):
    def build(device):
        from transformers.models.gemma4.configuration_gemma4 import Gemma4VisionConfig
        from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionModel

        config = Gemma4VisionConfig(**_config(key)["vision_config"])
        config._attn_implementation = "sdpa"
        model = Gemma4VisionModel(config)
        model.load_state_dict(_state(key, "model.vision_tower."), strict=True)
        model = model.to(device=device, dtype=torch.float32).eval()
        patch = config.patch_size

        def run(x):
            b, c, h, w = x.shape
            rows, cols = h // patch, w // patch
            # Patches in raster order, each flattened (patch, patch, channels), pixels in [0, 1]:
            # the model maps them to [-1, 1] itself.
            p = x.reshape(b, c, rows, patch, cols, patch).permute(0, 2, 4, 3, 5, 1).reshape(b, rows * cols, -1)
            ys, xs = torch.meshgrid(torch.arange(rows, device=x.device), torch.arange(cols, device=x.device), indexing="ij")
            positions = torch.stack([xs, ys], dim=-1).reshape(1, rows * cols, 2).expand(b, -1, -1)
            padding = torch.zeros(b, rows * cols, dtype=torch.bool, device=x.device)
            embeds = model.patch_embedder(p, positions, padding)
            tokens = model.encoder(inputs_embeds=embeds, attention_mask=~padding, pixel_position_ids=positions)
            return tokens.last_hidden_state.reshape(b, rows, cols, -1)

        return run, model

    return build


# --------------------------------------------------------------------------
# GLM-5.4 (transformers' Glm5NextVisionModel). Its settings have no swiglu_limit, and vLLM's support for it (pull
# request 77220) states that its vision blocks run without the clamp that GLM-5.3-Flash has at 10. It matters: with
# the clamp the output on photos is 23% off.


def glm(key: str):
    def build(device):
        from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig as Config
        from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel as Model

        vision = _config(key)["vision_config"]
        config = Config(**{k: v for k, v in vision.items() if k != "model_type"} | {"swiglu_limit": float("inf")})
        config._attn_implementation = "sdpa"
        model = Model(config)
        model.load_state_dict(_state(key, "model.visual."), strict=True)
        model = model.to(device=device, dtype=torch.float32).eval()
        patch, merge, temporal = config.patch_size, config.spatial_merge_size, config.temporal_patch_size
        normed: list[torch.Tensor] = []
        # What the encoder gives before it joins 2x2 patches: the last block through post_layernorm.
        model.post_layernorm.register_forward_hook(lambda module, args, output: normed.append(output))
        model.tap_grid = lambda tokens, index, rows, cols: _block_to_raster(
            tokens, tokens.shape[0] // (rows * cols), rows, cols, merge)

        def run(x):
            b, c, h, w = x.shape
            rows, cols = h // patch, w // patch
            mean, std = (torch.tensor(v, device=x.device, dtype=x.dtype).view(1, 3, 1, 1) for v in (CLIP_MEAN, CLIP_STD))
            p = ((x - mean) / std).reshape(b, c, rows // merge, merge, patch, cols // merge, merge, patch)
            p = p.permute(0, 2, 5, 3, 6, 1, 4, 7).unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, temporal, -1, -1)
            normed.clear()
            model(p.reshape(b * rows * cols, c * temporal * patch * patch),
                  grid_thw=torch.tensor([[1, rows, cols]] * b, device=x.device))
            return _block_to_raster(normed.pop(), b, rows, cols, merge)

        return run, model

    return build


# --------------------------------------------------------------------------
# Molmo2 (llmenc.ports.molmo2_vit): 25 blocks of SigLIP 2 So400m/14, no norm after the last


def molmo2(key: str):
    def build(device):
        from llmenc.ports import molmo2_vit

        model = molmo2_vit.load(TOWERS / f"{key}.safetensors", device=device, dtype=torch.float32)

        def run(x):
            return model(_half(x))

        return run, model

    return build


# --------------------------------------------------------------------------
# Qwen2.5-VL (transformers' Qwen2_5_VisionTransformerPretrainedModel). Window attention: the tokens
# travel through the blocks grouped by 112-pixel window, so every tap is put back in raster order.


def qwen25vl(key: str, output: str = "patches"):
    def build(device):
        from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import Qwen2_5_VLVisionConfig
        from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
        from transformers.vision_utils import get_vision_window_index

        config = Qwen2_5_VLVisionConfig(**_config(key)["vision_config"])
        config._attn_implementation = "sdpa"
        model = Qwen2_5_VisionTransformerPretrainedModel(config)
        model.load_state_dict(_state(key, "visual."), strict=True)
        model = model.to(device=device, dtype=torch.float32).eval()
        patch, merge, temporal = config.patch_size, config.spatial_merge_size, config.temporal_patch_size
        pre = json.loads((TOWERS / "config" / f"{key}.preprocessor_config.json").read_text())
        mean, std = pre["image_mean"], pre["image_std"]
        order = {}

        def tap_grid(tokens, index, rows, cols):
            """(B*rows*cols, C) in window order -> (B, rows, cols, C)."""
            units = tokens.reshape(-1, merge * merge, tokens.shape[-1])[order["reverse"].to(tokens.device)]
            return _block_to_raster(units.reshape(-1, tokens.shape[-1]), tokens.shape[0] // (rows * cols), rows, cols, merge)

        model.tap_grid = tap_grid

        def run(x):
            b, c, h, w = x.shape
            rows, cols = h // patch, w // patch
            m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
            s = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
            pixels = (x - m) / s
            p = pixels.reshape(b, c, rows // merge, merge, patch, cols // merge, merge, patch)
            p = p.permute(0, 2, 5, 3, 6, 1, 4, 7)  # b, gh/m, gw/m, m, m, c, P, P
            p = p.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, temporal, -1, -1)  # a still is one frame shown twice
            p = p.reshape(b * rows * cols, c * temporal * patch * patch)
            grid = torch.tensor([[1, rows, cols]] * b, device=x.device)
            window_index, _ = get_vision_window_index(
                grid, spatial_merge_size=merge, window_size=config.window_size, patch_size=patch
            )
            order["reverse"] = torch.argsort(window_index)
            out = model(p.to(next(model.parameters()).dtype), grid_thw=grid)
            if output == "merged":
                return out.pooler_output.reshape(b, rows // merge, cols // merge, -1)
            return tap_grid(model.merger.ln_q(out.last_hidden_state), None, rows, cols)

        return run, model

    return build


# --------------------------------------------------------------------------
# A fixed-resolution SigLIP or SigLIP 2, the start of a line: from the Hub, or from its range-fetched vision tensors


def siglip_hub(repo: str):
    def build(device):
        from transformers import SiglipVisionModel

        model = SiglipVisionModel.from_pretrained(repo).to(device).eval()
        patch = model.config.patch_size

        def run(x):
            out = model(pixel_values=_half(x), interpolate_pos_encoding=True)
            return out.last_hidden_state.reshape(x.shape[0], x.shape[-2] // patch, x.shape[-1] // patch, -1)

        return run, model

    return build


def siglip_local(key: str):
    def build(device):
        from safetensors.torch import load_file as load
        from transformers import SiglipVisionConfig, SiglipVisionModel

        vision = {k: v for k, v in _config(key)["vision_config"].items() if k != "model_type"}
        model = SiglipVisionModel(SiglipVisionConfig(**vision))
        state = load(TOWERS / f"{key}.safetensors")
        wanted = set(model.state_dict())
        if not any(k in wanted for k in state):  # the class keeps its tensors without the checkpoint's prefix
            state = {k.removeprefix("vision_model."): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        model = model.to(device=device, dtype=torch.float32).eval()
        patch = model.config.patch_size

        def run(x):
            out = model(pixel_values=_half(x), interpolate_pos_encoding=True)
            return out.last_hidden_state.reshape(x.shape[0], x.shape[-2] // patch, x.shape[-1] // patch, -1)

        return run, model

    return build


# --------------------------------------------------------------------------
# InternViT-300M (llmenc.ports.intern_vit): the standalone checkpoint and the towers inside InternVL 3.5


def internvit(key: str):
    def build(device):
        from llmenc.ports import intern_vit

        model = intern_vit.load(TOWERS / f"{key}.safetensors", device=device, dtype=torch.float32)
        mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)

        def run(x):
            return model((x - mean.to(x)) / std.to(x))

        return run, model

    return build


# --------------------------------------------------------------------------
# Ovis2.5 and Keye-VL 1.5 (llmenc.ports.siglip_rope_vit): SigLIP So400m with rotary positions added


def siglip_rope(kind: str, key: str, output: str = "patches"):
    def build(device):
        from llmenc.ports import siglip_rope_vit

        model = siglip_rope_vit.load(kind, TOWERS / f"{key}.safetensors", device=device, dtype=torch.float32)

        def run(x):
            return model(_half(x), output=output)

        return run, model

    return build


# --------------------------------------------------------------------------
# Mistral Small 4: the Pixtral ViT (transformers' PixtralVisionModel) and the RMSNorm at the start of the
# projector. The class packs every image of a batch into one sequence with a block mask, which costs
# memory in the square of the batch; its layers are called here on a (B, N, C) batch instead (each image
# attends to itself only, as under the mask).


def pixtral(key: str, output: str = "patches"):
    def build(device):
        from transformers.models.mistral3.modeling_mistral3 import Mistral3RMSNorm
        from transformers.models.pixtral.configuration_pixtral import PixtralVisionConfig
        from transformers.models.pixtral.modeling_pixtral import PixtralVisionModel

        full = _config(key)
        config = PixtralVisionConfig(**{k: v for k, v in full["vision_config"].items() if k != "model_type"})
        config._attn_implementation = "sdpa"
        model = PixtralVisionModel(config)
        model.load_state_dict(_state(key, "vision_tower."), strict=True)
        # the norm the patch merger reads (multi_modal_projector.norm), kept on the model so that vfm.layers.tap finds it
        model.projector_norm = Mistral3RMSNorm(config.hidden_size, eps=full["text_config"].get("rms_norm_eps", 1e-6))
        model.projector_norm.load_state_dict(_state(key, "multi_modal_projector.norm."), strict=True)
        model = model.to(device=device, dtype=torch.float32).eval()
        patch = config.patch_size
        pre = json.loads((TOWERS / "config" / f"{key}.processor_config.json").read_text())["image_processor"]
        mean, std = pre["image_mean"], pre["image_std"]

        def run(x):
            b, c, h, w = x.shape
            rows, cols = h // patch, w // patch
            m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
            s = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
            tokens = model.patch_conv((x - m) / s).flatten(2).transpose(1, 2)  # (B, N, C), raster
            tokens = model.ln_pre(tokens)
            hpos, wpos = torch.meshgrid(torch.arange(rows, device=x.device), torch.arange(cols, device=x.device), indexing="ij")
            position_ids = torch.stack([hpos.flatten(), wpos.flatten()], dim=-1)
            positions = model.patch_positional_embedding(tokens, position_ids)
            for layer in model.transformer.layers:
                tokens = layer(tokens, None, position_embeddings=positions)
                tokens = tokens[0] if isinstance(tokens, (tuple, list)) else tokens
            if output == "raw":
                return tokens.reshape(b, rows, cols, -1)
            return model.projector_norm(tokens).reshape(b, rows, cols, -1)

        return run, model

    return build


# --------------------------------------------------------------------------
# RICE: the ViT inside LLaVA-OneVision-1.5 (llmenc.ports.rice_vit) and the checkpoint it starts from
# (transformers' MLCDVisionModel, DeepGlint-AI/rice-vit-large-patch14-560)


def _clip(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(CLIP_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def rice(key: str, output: str = "patches"):
    def build(device):
        from llmenc.ports import rice_vit

        model = rice_vit.load(TOWERS / f"{key}.safetensors", device=device, dtype=torch.float32)

        def run(x):
            return model(_clip(x), output=output)

        return run, model

    return build


def mlcd(key: str):
    """The public RICE checkpoint. As for CLIP, the library applies the final LayerNorm to the class
    token only; here it is applied to the patch tokens."""

    def build(device):
        from safetensors.torch import load_file as load
        from transformers import MLCDVisionConfig, MLCDVisionModel

        config = {k: v for k, v in _config(key).items() if k not in ("architectures", "model_type", "torch_dtype", "transformers_version")}
        model = MLCDVisionModel(MLCDVisionConfig(**config))
        state = load(TOWERS / f"{key}.safetensors")
        wanted = set(model.state_dict())
        if not any(k in wanted for k in state):
            state = {k.removeprefix("vision_model."): v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        model = model.to(device=device, dtype=torch.float32).eval()
        patch = model.config.patch_size
        norm = model.get_submodule("post_layernorm" if "post_layernorm.weight" in wanted else "vision_model.post_layernorm")

        def run(x):
            out = model(pixel_values=_clip(x)).last_hidden_state[:, 1:]
            return norm(out).reshape(x.shape[0], x.shape[-2] // patch, x.shape[-1] // patch, -1)

        return run, model

    return build
