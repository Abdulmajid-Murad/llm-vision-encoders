"""The encoders this repository adds to those of ``vfm.encoders``.

``pyproject.toml`` names ``encoders`` below in the entry point group ``vfm.encoders``, so once both packages are
installed every command of either one takes these keys: ``python -m vfm.layers.tap qwen3vl-8b`` works like
``python -m vfm.layers.tap dinov3``. The six encoders of the post that the first package already has are ``dinov3``,
``siglip2-512``, ``pe-core``, ``mimo-patches``, ``inkling2-patches`` and ``hy4-patches``.

``blocks`` tells ``vfm.layers.tap`` where an encoder's transformer blocks are: the name of the stack, how many tokens
come before the patch tokens (None: ask the model), and the name of the final normalization, if there is one.
Weights are read by ``llmenc.weights.fetch``; the builders are in ``llmenc.towers``.
"""

from __future__ import annotations


def _tower(name: str, *args):
    """A builder of llmenc.towers, by name, so that nothing is imported until the encoder is built."""

    def build(device):
        from llmenc import towers

        return getattr(towers, name)(*args)(device)

    return build


def encoders() -> list:
    # imported here: vfm.encoders calls this function while it is being imported itself
    from vfm.encoders import HALF_MEAN, HALF_STD, IMAGE_TEXT, IN_LLM, Encoder, _timm_vit

    return [
        Encoder(
            "siglip", "SigLIP So400m/14 (384)", "Google DeepMind", 2023, IMAGE_TEXT,
            "Sigmoid image-text loss on WebLI; the encoder Kimi's towers start from",
            14, "google/siglip-so400m-patch14-384", "Apache-2.0", _tower("siglip_hub", "google/siglip-so400m-patch14-384"),
            blocks=("encoder.layers", 0, "post_layernorm"),
        ),
        Encoder(
            "siglip2-p14-384", "SigLIP 2 So400m/14 (384)", "Google DeepMind", 2025, IMAGE_TEXT,
            "The fixed-resolution SigLIP 2 with 14-pixel patches; the encoder Molmo2 starts from",
            14, "google/siglip2-so400m-patch14-384@e8e4872 (vision_model.* tensors)", "Apache-2.0",
            _tower("siglip_local", "siglip2-p14-384"), amp=False,
            blocks=("encoder.layers", 0, "post_layernorm"),
        ),
        Encoder(
            "siglip2-l-512", "SigLIP 2 Large/16 (512)", "Google DeepMind", 2025, IMAGE_TEXT,
            "The large fixed-resolution SigLIP 2; the encoder Qwen3-VL-2B's tower starts from, by its weights",
            16, "google/siglip2-large-patch16-512@4948821 (vision_model.* tensors)", "Apache-2.0",
            _tower("siglip_local", "siglip2-l-512"), amp=False,
            blocks=("encoder.layers", 0, "post_layernorm"),
        ),
        Encoder(
            "siglip2-g384", "SigLIP 2 g-opt/16 (384)", "Google DeepMind", 2025, IMAGE_TEXT,
            "The giant fixed-resolution SigLIP 2; the encoder Hy4's tower starts from, by its weights",
            16, "google/siglip2-giant-opt-patch16-384@a713301 (vision_model.* tensors)", "Apache-2.0",
            _tower("siglip_local", "siglip2-g384"), amp=False,
            blocks=("encoder.layers", 0, "post_layernorm"),
        ),
        Encoder(
            "internvit-300m", "InternViT-300M (448, V2.5)", "OpenGVLab", 2024, IN_LLM,
            "The encoder released with InternVL 2.5, after its stage of next-token training; InternVL 3 and 3.5 start from it",
            14, "OpenGVLab/InternViT-300M-448px-V2_5@8f86a5e", "MIT", _tower("internvit", "internvit-300m"), amp=False,
            blocks=("encoder.layers", 1, None),
        ),
        Encoder(
            "rice-vit-l", "RICE ViT-L/14 (560)", "DeepGlint", 2025, IMAGE_TEXT,
            "Cluster discrimination on regions (RICE); the encoder LLaVA-OneVision-1.5 starts from",
            14, "DeepGlint-AI/rice-vit-large-patch14-560@25594cb (vision_model.* tensors)", "MIT",
            _tower("mlcd", "rice-vit-l"), amp=False,
            blocks=("encoder.layers", 1, "post_layernorm"),
        ),
        Encoder(
            "pe-lang", "PE-Lang ViT-L/14", "Meta", 2025, IN_LLM,
            "PE-Core L without its last block, trained further with a Llama as a multimodal language model",
            14, "timm/vit_pe_lang_large_patch14_448.fb", "Apache-2.0",
            _timm_vit("vit_pe_lang_large_patch14_448.fb", HALF_MEAN, HALF_STD, 14),
            blocks=("blocks", None, "norm"),
        ),
        Encoder(
            "qwen3vl-2b", "Qwen3-VL-2B vision encoder", "Alibaba Qwen", 2025, IN_LLM,
            "SigLIP 2 Large/16, trained further inside Qwen3-VL-2B",
            16, "Qwen/Qwen3-VL-2B-Instruct@8964489 (model.visual.* tensors)", "Apache-2.0",
            _tower("qwen3vl", "qwen3vl-2b", "patches"), amp=False,
            blocks=("blocks", 0, "merger.norm"),
        ),
        Encoder(
            "qwen3vl-8b", "Qwen3-VL-8B vision encoder", "Alibaba Qwen", 2025, IN_LLM,
            "SigLIP 2 So400m/16, trained further inside Qwen3-VL-8B",
            16, "Qwen/Qwen3-VL-8B-Instruct@0c351dd (model.visual.* tensors)", "Apache-2.0",
            _tower("qwen3vl", "qwen3vl-8b", "patches"), amp=False,
            blocks=("blocks", 0, "merger.norm"),
        ),
        Encoder(
            "qwen3.8-27b", "Qwen3.8-27B vision encoder", "Alibaba Qwen", 2026, IN_LLM,
            "The Qwen3-VL encoder, trained further through Qwen3.5 to Qwen3.8",
            16, "Qwen/Qwen3.8-27B@3756181 (model.visual.* tensors)", "Apache-2.0",
            _tower("qwen3vl", "qwen3.8-27b", "patches"), amp=False,
            blocks=("blocks", 0, "merger.norm"),
        ),
        Encoder(
            "qwen25vl-7b", "Qwen2.5-VL-7B vision encoder", "Alibaba Qwen", 2025, IN_LLM,
            "Trained from scratch with window attention: an image-text stage, then inside Qwen2.5-VL",
            14, "Qwen/Qwen2.5-VL-7B-Instruct@cc59489 (visual.* tensors)", "Apache-2.0",
            _tower("qwen25vl", "qwen25vl-7b"), amp=False,
            blocks=("blocks", 0, "merger.ln_q"),
        ),
        Encoder(
            "hy4-flash", "Hy4-flash vision encoder", "Tencent", 2026, IN_LLM,
            "SigLIP 2 So400m/16 (512), trained further inside Hy4-flash",
            16, "tencent/Hy4-flash@1e3e400 (vit.* tensors)", "Tencent Hy License",
            _tower("hy4_flash", "hy4-flash", "patches"),
            blocks=("layers", 0, "perceive.norm"),
        ),
        Encoder(
            "ovis25-9b", "Ovis2.5-9B vision encoder", "Alibaba AIDC", 2025, IN_LLM,
            "SigLIP 2 So400m/16 (512) with rotary positions added, trained further inside Ovis2.5-9B",
            16, "ATH-MaaS/Ovis2.5-9B@d73b228 (visual_tokenizer.vit.* tensors)", "Apache-2.0",
            _tower("siglip_rope", "ovis25", "ovis25-9b"),
            blocks=("encoder.layers", 0, None),
        ),
        Encoder(
            "kimi-k25", "Kimi K2.5 vision encoder (MoonViT-3D)", "Moonshot AI", 2026, IN_LLM,
            "SigLIP So400m/14, trained further with a caption loss and then inside Kimi K2.5",
            14, "moonshotai/Kimi-K2.5@4d01dfe (vision_tower.* tensors)", "Modified MIT",
            _tower("moonvit", "kimi-k25", "patches"), amp=False,
            blocks=("encoder.blocks", 0, "encoder.final_layernorm"),
        ),
        Encoder(
            "kimi-k3", "Kimi K3 vision encoder (MoonViT-V2)", "Moonshot AI", 2026, IN_LLM,
            "Trained from scratch with next-token prediction, inside Kimi K3",
            14, "moonshotai/Kimi-K3@f831ab6 (vision_tower.* tensors)", "Kimi K3 License",
            _tower("moonvit", "kimi-k3", "patches"), amp=False,
            blocks=("encoder.blocks", 0, "encoder.final_layernorm"),
        ),
        Encoder(
            "keye-vl15-8b", "Keye-VL-1.5-8B vision encoder", "Kuaishou", 2025, IN_LLM,
            "SigLIP So400m/14 (384) with rotary positions added, trained further inside Keye-VL 1.5",
            14, "Kling-Keye-Official/Keye-VL-1_5-8B@b4d413e (visual.vision_model.* tensors)", "Apache-2.0",
            _tower("siglip_rope", "keye15", "keye-vl15-8b"), amp=False,
            blocks=("encoder.layers", 0, "post_layernorm"),
        ),
        Encoder(
            "minicpm-v45", "MiniCPM-V 4.5 vision encoder", "OpenBMB", 2025, IN_LLM,
            "SigLIP 2 So400m/14 by its weights, with a 70x70 table of positions (980 pixels), trained further inside MiniCPM-V",
            14, "openbmb/MiniCPM-V-4_5@14a2004 (vpm.* tensors)", "Apache-2.0",
            _tower("siglip_rope", "minicpmv45", "minicpm-v45"), amp=False,
            blocks=("encoder.layers", 0, "post_layernorm"),
        ),
        Encoder(
            "molmo2-4b", "Molmo2-4B vision encoder", "Allen Institute for AI", 2025, IN_LLM,
            "The first 25 blocks of SigLIP 2 So400m/14 (384), trained further at a low learning rate inside Molmo2-4B",
            14, "allenai/Molmo2-4B@042abfa (model.vision_backbone.image_vit.* tensors)", "Apache-2.0",
            _tower("molmo2", "molmo2-4b"), amp=False,
            blocks=("transformer.resblocks", 0, None),
        ),
        Encoder(
            "molmo2-o-7b", "Molmo2-O-7B vision encoder", "Allen Institute for AI", 2025, IN_LLM,
            "The first 25 blocks of SigLIP 2 So400m/14 (384), trained further at a low learning rate inside Molmo2-O-7B",
            14, "allenai/Molmo2-O-7B@7844106 (model.vision_backbone.image_vit.* tensors)", "Apache-2.0",
            _tower("molmo2", "molmo2-o-7b"), amp=False,
            blocks=("transformer.resblocks", 0, None),
        ),
        Encoder(
            "internvl35-1b", "InternVL3.5-1B vision encoder", "OpenGVLab", 2025, IN_LLM,
            "InternViT-300M, trained further inside InternVL3.5-1B",
            14, "OpenGVLab/InternVL3_5-1B@2f71cf5 (vision_model.* tensors)", "Apache-2.0",
            _tower("internvit", "internvl35-1b"), amp=False,
            blocks=("encoder.layers", 1, None),
        ),
        Encoder(
            "internvl35-14b", "InternVL3.5-14B vision encoder", "OpenGVLab", 2025, IN_LLM,
            "InternViT-300M, trained further inside InternVL3.5-14B",
            14, "OpenGVLab/InternVL3_5-14B@a1e3719 (vision_model.* tensors)", "Apache-2.0",
            _tower("internvit", "internvl35-14b"), amp=False,
            blocks=("encoder.layers", 1, None),
        ),
        Encoder(
            "llava-ov15-8b", "LLaVA-OneVision-1.5-8B vision encoder", "LMMs-Lab", 2025, IN_LLM,
            "RICE ViT-L/14, trained further inside LLaVA-OneVision-1.5-8B",
            14, "lmms-lab/LLaVA-OneVision-1.5-8B-Instruct@e137910 (visual.* tensors)", "Apache-2.0",
            _tower("rice", "llava-ov15-8b"), amp=False,
            blocks=("blocks", 1, "merger.ln_q"),
        ),
        Encoder(
            "deepseek-v41", "DeepSeek-ViT (DeepSeek-V4.1-Flash)", "DeepSeek", 2026, IN_LLM,
            "Trained from scratch: a sigmoid image-text loss, then captions with a small language model, "
            "then inside DeepSeek-V4.1-Flash",
            14, "deepseek-ai/DeepSeek-V4.1-Flash-1017@08c8657 (vision.* tensors)", "MIT",
            _tower("deepseek", "deepseek-v41", "patches"), amp=False,
            blocks=("blocks", 0, "norm"),
        ),
        Encoder(
            "gemma4-31b", "Gemma 4 31B vision encoder", "Google DeepMind", 2026, IN_LLM,
            "The encoder of Gemma 4's larger models, kept frozen while the language model trained",
            16, "google/gemma-4-31B-it@842da37 (model.vision_tower.* tensors)", "Apache-2.0",
            _tower("gemma4", "gemma4-31b"), amp=False,
            blocks=("encoder.layers", 0, None),
        ),
        Encoder(
            "glm54", "GLM-5.4 vision encoder", "Z.ai", 2026, IN_LLM,
            "The encoder inside GLM-5.4, a sibling of the one in GLM-5.3-Flash",
            14, "zai-org/GLM-5.4@e123c58 (model.visual.* tensors)", "GLM-5.4 License",
            _tower("glm", "glm54"), amp=False,
            blocks=("blocks", 0, "post_layernorm"),
        ),
        Encoder(
            "mistral-small4", "Mistral Small 4 vision encoder (Pixtral ViT)", "Mistral AI", 2026, IN_LLM,
            "A ViT of Pixtral's design (rotary positions, no checkpoint to start from); by its weights it continues Mistral Small 3.1's",
            14, "mistralai/Mistral-Small-4-119B-2603@7ecb947 (vision_tower.* tensors)", "Apache-2.0",
            _tower("pixtral", "mistral-small4"), amp=False,
            blocks=("transformer.layers", 0, "projector_norm"),
        ),
    ]
