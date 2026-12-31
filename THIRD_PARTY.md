# Third-party code, weights and data

The code in this repository is under the Apache License 2.0 (`LICENSE`). Some files are adapted from other projects and
keep their terms, and everything the code downloads comes with its own. Nothing below is redistributed here except the
files in the first table.

## Code and pictures in this repository

| File | Origin | License |
| --- | --- | --- |
| `src/llmenc/ports/moonvit.py` | `modeling_kimi_k25.py` in [moonshotai/Kimi-K2.5](https://huggingface.co/moonshotai/Kimi-K2.5) and `modeling_kimi_k3.py` in [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3), Copyright (c) 2026 Moonshot AI | Modified MIT, Kimi K3 License (both at the end of the file, with conditions for large commercial products) |
| `src/llmenc/ports/deepseek_vit.py` | `inference/vision.py` in [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), Copyright (c) 2023 DeepSeek | MIT (at the end of the file) |
| `src/llmenc/ports/intern_vit.py` | `modeling_intern_vit.py` in [OpenGVLab/InternVL3_5-1B](https://huggingface.co/OpenGVLab/InternVL3_5-1B), Copyright (c) 2024 OpenGVLab | MIT (below) |
| `src/llmenc/ports/molmo2_vit.py` | `modeling_molmo2.py` in [allenai/Molmo2-O-7B](https://huggingface.co/allenai/Molmo2-O-7B) | Apache-2.0 |
| `src/llmenc/ports/rice_vit.py` | `modeling_llavaonevision1_5.py` in [lmms-lab/LLaVA-OneVision-1.5-8B-Instruct](https://huggingface.co/lmms-lab/LLaVA-OneVision-1.5-8B-Instruct) | Apache-2.0 |
| `src/llmenc/ports/siglip_rope_vit.py` | `modeling_ovis2_5.py` in [ATH-MaaS/Ovis2.5-9B](https://huggingface.co/ATH-MaaS/Ovis2.5-9B), `modeling_keye_vl_1_5.py` in [Kling-Keye-Official/Keye-VL-1_5-8B](https://huggingface.co/Kling-Keye-Official/Keye-VL-1_5-8B), `modeling_navit_siglip.py` in [openbmb/MiniCPM-V-4_5](https://huggingface.co/openbmb/MiniCPM-V-4_5) | Apache-2.0 |
| `src/llmenc/decoders/pmt.py`, `ade.py`, `train.py` | [tue-mps/pmt](https://github.com/tue-mps/pmt), commit `e1b3828`, Copyright (c) 2025 Mobile Perception Systems Lab at TU/e | MIT (below) |
| `diagrams/data.json` | holds one small frame of [A Group of Flamingos Standing in the Water](https://www.pexels.com/video/a-group-of-flamingos-standing-in-the-water-24812188/) by Magda Ehlers | Pexels License |

Each module says at its top what was changed. How the ports were checked: [docs/encoders.md](docs/encoders.md).

## Code used at run time

[what-vision-models-see](https://github.com/Abdulmajid-Murad/what-vision-models-see) (Apache-2.0) has its own list of third-party
code, which covers the towers of MiMo-V2.5, Inkling 2 Small and Hy4. [SAM 2](https://github.com/facebookresearch/sam2)
(Apache-2.0) is needed only for the masks of the flamingo clip.

## Weights

Downloaded from the Hugging Face Hub on first use, or by `python -m llmenc.weights.fetch KEY` where a commit is given. The license
column is a pointer, not advice: read each license before using the weights for anything.

| Encoder | Repository | How | License |
| --- | --- | --- | --- |
| DINOv3 ViT-L/16 | [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | on first use (gated: accept the license on the Hub) | DINOv3 License |
| SigLIP 2 So400m/16 (512) | [google/siglip2-so400m-patch16-512](https://huggingface.co/google/siglip2-so400m-patch16-512) | on first use | Apache 2.0 |
| SigLIP 2 Large/16 (512) | [google/siglip2-large-patch16-512](https://huggingface.co/google/siglip2-large-patch16-512) | `siglip2-l-512`, commit `4948821` | Apache 2.0 |
| Qwen3-VL-8B | [Qwen/Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | `qwen3vl-8b`, commit `0c351dd` | Apache 2.0 |
| Qwen3.8-27B | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | `qwen3.8-27b`, commit `3756181` | Apache 2.0 |
| Qwen3-VL-2B | [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | `qwen3vl-2b`, commit `8964489` | Apache 2.0 |
| SigLIP So400m/14 (384) | [google/siglip-so400m-patch14-384](https://huggingface.co/google/siglip-so400m-patch14-384) | on first use | Apache 2.0 |
| Kimi K2.5 (MoonViT-3D) | [moonshotai/Kimi-K2.5](https://huggingface.co/moonshotai/Kimi-K2.5) | `kimi-k25`, commit `4d01dfe` | Modified MIT |
| Kimi K3 (MoonViT-V2) | [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) | `kimi-k3`, commit `f831ab6` | Kimi K3 License |
| MiMo-V2.5 | [XiaomiMiMo/MiMo-V2.5](https://huggingface.co/XiaomiMiMo/MiMo-V2.5) | `vfm.fetch_weights mimo` | MIT |
| PE-Core L/14 | [facebook/PE-Core-L14-336](https://huggingface.co/facebook/PE-Core-L14-336) | on first use, timm's copy `timm/vit_pe_core_large_patch14_336.fb` | Apache 2.0 |
| PE-Lang L/14 | [facebook/PE-Lang-L14-448](https://huggingface.co/facebook/PE-Lang-L14-448) | on first use, timm's copy `timm/vit_pe_lang_large_patch14_448.fb` | Apache 2.0 |
| Inkling 2 Small | [thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) | `vfm.fetch_weights inkling2` | Apache 2.0 |
| Hy4 | [tencent/Hy4-base](https://huggingface.co/tencent/Hy4-base) | `vfm.fetch_weights hy4` | Tencent Hy License |
| Hy4-flash | [tencent/Hy4-flash](https://huggingface.co/tencent/Hy4-flash) | `hy4-flash`, commit `1e3e400` | Tencent Hy License |
| DeepSeek-V4.1-Flash (DeepSeek-ViT) | [deepseek-ai/DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | `deepseek-v41`, commit `08c8657` | MIT |
| Gemma 4 31B | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | `gemma4-31b`, commit `842da37` | Apache 2.0 |
| GLM-5.4 | [zai-org/GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) | `glm54`, commit `e123c58` | GLM-5.4 License |
| SigLIP 2 So400m/14 (384) | [google/siglip2-so400m-patch14-384](https://huggingface.co/google/siglip2-so400m-patch14-384) | `siglip2-p14-384`, commit `e8e4872` | Apache 2.0 |
| SigLIP 2 g-opt/16 (384) | [google/siglip2-giant-opt-patch16-384](https://huggingface.co/google/siglip2-giant-opt-patch16-384) | `siglip2-g384`, commit `a713301` | Apache 2.0 |
| Molmo2-O-7B | [allenai/Molmo2-O-7B](https://huggingface.co/allenai/Molmo2-O-7B) | `molmo2-o-7b`, commit `7844106` | Apache 2.0 |
| Molmo2-4B | [allenai/Molmo2-4B](https://huggingface.co/allenai/Molmo2-4B) | `molmo2-4b`, commit `042abfa` | Apache 2.0 |
| Qwen2.5-VL-7B | [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | `qwen25vl-7b`, commit `cc59489` | Apache 2.0 |
| InternViT-300M (448, V2.5) | [OpenGVLab/InternViT-300M-448px-V2_5](https://huggingface.co/OpenGVLab/InternViT-300M-448px-V2_5) | `internvit-300m`, commit `8f86a5e` | MIT |
| InternVL3.5-1B | [OpenGVLab/InternVL3_5-1B](https://huggingface.co/OpenGVLab/InternVL3_5-1B) | `internvl35-1b`, commit `2f71cf5` | Apache 2.0 |
| InternVL3.5-14B | [OpenGVLab/InternVL3_5-14B](https://huggingface.co/OpenGVLab/InternVL3_5-14B) | `internvl35-14b`, commit `a1e3719` | Apache 2.0 |
| Ovis2.5-9B | [ATH-MaaS/Ovis2.5-9B](https://huggingface.co/ATH-MaaS/Ovis2.5-9B) | `ovis25-9b`, commit `d73b228` | Apache 2.0 |
| Keye-VL-1.5-8B | [Kling-Keye-Official/Keye-VL-1_5-8B](https://huggingface.co/Kling-Keye-Official/Keye-VL-1_5-8B) | `keye-vl15-8b`, commit `b4d413e` | Apache 2.0 |
| Mistral Small 4 (Pixtral ViT) | [mistralai/Mistral-Small-4-119B-2603](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603) | `mistral-small4`, commit `7ecb947` | Apache 2.0 |
| MiniCPM-V 4.5 | [openbmb/MiniCPM-V-4_5](https://huggingface.co/openbmb/MiniCPM-V-4_5) | `minicpm-v45`, commit `14a2004` | Apache 2.0 |
| RICE ViT-L/14 (560) | [DeepGlint-AI/rice-vit-large-patch14-560](https://huggingface.co/DeepGlint-AI/rice-vit-large-patch14-560) | `rice-vit-l`, commit `25594cb` | MIT |
| LLaVA-OneVision-1.5-8B | [lmms-lab/LLaVA-OneVision-1.5-8B-Instruct](https://huggingface.co/lmms-lab/LLaVA-OneVision-1.5-8B-Instruct) | `llava-ov15-8b`, commit `e137910` | Apache 2.0 |

`llmenc.language` downloads the full checkpoints of Qwen3-VL-2B, Qwen3-VL-8B, Qwen3.8-27B and Gemma 4 31B from the same repositories.

## Data

Nothing from these datasets is in the repository. `scripts/fetch_datasets.sh` downloads them; the post publishes numbers only.

| Dataset | Used for | Terms |
| --- | --- | --- |
| [ADE20K scene parsing](http://sceneparsing.csail.mit.edu/) | segmentation, scenes, the token tests | research use |
| [NYU Depth v2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), labeled part | depth, surface normals | research use |
| [SPair-71k](https://cvlab.postech.ac.kr/research/SPair-71k/) | semantic correspondence | research use |
| [COCO](https://cocodataset.org/) val2017, panoptic annotations | instance separation, edges | annotations CC BY 4.0; the images have their own licenses on Flickr |
| [Pascal-Part](https://roozbehm.info/pascal-parts/pascal-parts.html) and [PASCAL VOC 2010](http://host.robots.ox.ac.uk/pascal/VOC/voc2010/) | part segmentation | research use |
| [HPatches](https://github.com/hpatches/hpatches-dataset) | geometric correspondence | research use; from the first author's copy on the Hugging Face Hub |
| [DAVIS 2017](https://davischallenge.org) | video object segmentation | CC BY-NC 4.0 |
| [TAP-Vid](https://github.com/google-deepmind/tapnet) DAVIS | point tracking | annotations CC BY 4.0, videos CC BY-NC 4.0 |
| [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad) | anomaly detection | CC BY-NC-SA 4.0 |
| [VisA](https://github.com/amazon-science/spot-diff) | anomaly detection | CC BY 4.0 |

The clips are [A Group of Flamingos Standing in the Water](https://www.pexels.com/video/a-group-of-flamingos-standing-in-the-water-24812188/)
by Magda Ehlers and [Modern House Interior](https://www.pexels.com/video/modern-house-interior-5744424/) by Abdullah, both under the
[Pexels License](https://www.pexels.com/license/). They are not in the repository either ([docs/reproduce.md](docs/reproduce.md), step 8).

## MIT License

For the parts adapted from tue-mps/pmt (Copyright (c) 2025 Mobile Perception Systems Lab at TU/e) and from InternVL (Copyright (c)
2024 OpenGVLab):

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
