# Encoders

Every encoder has a key, and one interface: `run` takes RGB images in [0, 1], already at a size the encoder
accepts, and returns its patch tokens as a grid `(B, H, W, C)`, before the merger that joins them for the
language model. `vfm.layers.tap` returns the tokens after every block as well. Six of the 32 encoders of the post are in the
first repository (`dinov3`, `siglip2-512`, `pe-core`, `mimo-patches`, `inkling2-patches`, `hy4-patches`,
[described there](https://github.com/Abdulmajid-Murad/what-vision-models-see/blob/main/docs/encoders.md)). The other 26 are here:
`registry.py` lists them, `towers.py` loads them.

`llmenc.weights.fetch` reads the safetensors headers of a full checkpoint and requests only the byte ranges of its vision
tensors. Every repository it reads is pinned to a commit.

## How each tower was checked

Where transformers has the tower, its own class runs it. The others are standalone modules in `ports/`, adapted from the code each
lab published with its weights. "Difference" is the relative error against that reference on the same input, in float32 on the
CPU, the largest over up to three grid sizes.

| Key | Runs | Checked against | Difference |
| --- | --- | --- | --- |
| `qwen3vl-2b`, `qwen3vl-8b`, `qwen3.8-27b` | transformers | input patches against the model's processor | none |
| `qwen25vl-7b` | transformers, tokens put back from window order | its processor, and its own merged tokens rebuilt from mine | 1.1e-6 |
| `gemma4-31b` | transformers | its processor, and its own pooled output rebuilt from my tokens | 2.0e-6 |
| `glm54` | transformers | its own forward | 3.3e-5 |
| `mistral-small4` | the layers of transformers' Pixtral class, on a batch | its processor and its own forward | 1.2e-6 |
| `hy4-flash` | `vfm.ports.hy4_vit` | `HYV4VLVisionModel` in transformers' main branch | 7.6e-8, every block exact |
| `kimi-k25` | `ports/moonvit.py` | Moonshot AI's `modeling_kimi_k25.py` | 1.4e-6 |
| `kimi-k3` | `ports/moonvit.py` | Moonshot AI's `modeling_kimi_k3.py` | 3.8e-6 |
| `deepseek-v41` | `ports/deepseek_vit.py` | DeepSeek's `inference/vision.py` | 1.8e-6 |
| `molmo2-4b`, `molmo2-o-7b` | `ports/molmo2_vit.py` | Ai2's `modeling_molmo2.py` | 8.9e-7 |
| `ovis25-9b` | `ports/siglip_rope_vit.py` | `modeling_ovis2_5.py` | 2.2e-6 |
| `keye-vl15-8b` | `ports/siglip_rope_vit.py` | `modeling_keye_vl_1_5.py`, with its rotary function retyped from flash-attn | none |
| `minicpm-v45` | `ports/siglip_rope_vit.py` | `modeling_navit_siglip.py` | 3.9e-6 |
| `internvit-300m`, `internvl35-1b`, `internvl35-14b` | `ports/intern_vit.py` | `modeling_intern_vit.py` | 2.1e-5 |
| `llava-ov15-8b` | `ports/rice_vit.py` | `modeling_llavaonevision1_5.py` | 8.7e-7 |
| `siglip`, `siglip2-l-512`, `siglip2-p14-384`, `siglip2-g384`, `rice-vit-l` | transformers | the class is the reference | |
| `pe-lang` | timm | the class is the reference | |

`python -m vfm.layers.tap KEY` repeats the last part of the check on your machine: the last block, passed through the final norm, has to
equal the encoder's output, and the normalization layers must not all be at weight 1 and bias 0, as they are in a network whose
weights were never loaded.

## Which tokens

- **The output** is the last block after the encoder's final norm. In many of these models that norm is the first layer of the
  merger (Qwen, MiMo, LLaVA-OneVision-1.5, Hy4), and it is applied here to the patch tokens before they are joined.
  Gemma 4, Molmo2, InternVL3.5, Ovis2.5 and PE-Lang have none, so their output is the last block as it is.
- **Molmo2** keeps 25 of SigLIP 2's 27 blocks and its language model reads blocks 19 and 25. **PE-Lang** keeps 23 of
  PE-Core's 24.
- **Qwen2.5-VL** runs its blocks on tokens in window order, and the Qwen3-VL and Qwen3.8 towers in blocks of 2x2. `tap_grid` on the
  model puts them back in raster order.
- **Frames.** The Qwen models, MiMo-V2.5, Inkling 2 and GLM-5.4 embed two video frames at once. A still image is given twice, as their
  own code does.
- **Input size.** The sides must be multiples of the patch size, and an even number of patches (a multiple of three for `merged`
  output behind a 3x3 merger). The tests use 32 tokens on the shorter side: 512 pixels for 16-pixel patches, 448 for 14, 640
  for 20.

## Precision

Four of the 26 run under float16 autocast because their tokens hardly change with it: `siglip`, `pe-lang`, `hy4-flash` and
`ovis25-9b`. So do `dinov3`, `siglip2-512` and `pe-core` from the first repository. The others run in float32. Under float16 the output of
Qwen3-VL-8B moves by 6%, with single tokens at a cosine of 0.80 to their float32 version.

## Where an encoder started

`names.START` gives the public checkpoint an encoder was trained from, and `llmenc.weights.compare` checks it. The
query, key and value matrices, the attention output and the two MLP matrices of a block have a cosine similarity of 0.6 to 1
with those of the start, and 0.00 with any unrelated checkpoint. `identify` compares five blocks with a list of candidates. Two
starts are not what one would read: MiniCPM-V 4.5's code names SigLIP but its weights are at 0.91 to SigLIP 2 So400m/14 and
0.00 to SigLIP, and Hy4's model card does not say that its encoder started from SigLIP 2 g/16.

## Adding an encoder

1. If the weights are inside a larger checkpoint: a row in `SOURCES` of `weights/fetch.py` with the repository, the commit and the
   prefix of the vision tensors.
2. A builder in `towers.py` that returns `(run, model)`.
3. An `Encoder(...)` in `registry.py`. `blocks` names the stack of blocks, the number of tokens before the patch tokens, and the final
   norm; everything that reads layers uses it.
4. A name in `names.py`, and its start in `START` if it has one. For the tables of the post, a row in `data/encoders.json`.
5. `python -m vfm.layers.tap KEY`, and a comparison with the original code on the same input.

An encoder of your own needs none of this repository's files. Any installed package can add one through the entry point group
`vfm.encoders`, as `pyproject.toml` here does.
