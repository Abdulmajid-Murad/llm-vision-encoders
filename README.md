# The vision encoders inside LLMs

Code behind the blog post
[LLMs come with a vision encoder. Can we use it for vision tasks?](https://amurad.com/blog/can-we-use-an-llms-vision-encoder/)

The post takes the vision encoders out of 23 open multimodal LLMs and uses them frozen for segmentation,
depth, surface normals, correspondence, tracking and anomaly detection, next to DINOv3 and SigLIP 2. It then
looks at which layer to read, what training with a language model changed in the encoders, and what happens
to the image tokens inside the language model.

The 23 encoders are those of Qwen2.5-VL, Qwen3-VL (2B and 8B), Qwen3.8, Kimi K2.5, Kimi K3, Molmo2 (4B and
O-7B), InternVL3.5 (1B and 14B), LLaVA-OneVision-1.5, MiniCPM-V 4.5, Ovis2.5, Keye-VL 1.5, PE-Lang, Hy4,
Hy4-flash, MiMo-V2.5, Inkling 2 Small, DeepSeek-V4.1-Flash, Gemma 4, GLM-5.4 and Mistral Small 4. With them come
the eight public checkpoints that sixteen of them started from, and DINOv3.

## Use one of the encoders

```python
import torch
from vfm import encoders

_, encode, _ = encoders.load("qwen3vl-8b")              # the vision tower alone
images = torch.rand(1, 3, 512, 512, device="cuda")      # RGB in [0, 1]; both sides a multiple of 32
tokens = encode(images)                                 # (1, 32, 32, 1152), one token per 16x16 pixels
```

The output is often not the layer to read. `vfm.layers.tap` gives the tokens after any layer:

```python
from vfm.layers import tap

tapped = tap.load("qwen3vl-8b")
layers, output = tapped(images)                         # layers: (1, 27, 32, 32, 1152)
halfway = layers[:, 13]                                 # after layer 14
```

`python -m llmenc.weights.fetch qwen3vl-8b` gets the weights first: 0.6 to 1.9 GB, read out of the full checkpoint
with HTTP range requests, so the language model is not downloaded.

## What you need

- An NVIDIA GPU with a driver for CUDA 13 (the 580 series or later). Nearly everything ran on one RTX 2070
  SUPER with 8 GB and 16 GB of RAM. Two things ran on a rented GPU with 48 GB: the language models larger
  than Qwen3-VL-2B, and the segmentation decoders of the two largest encoders (SigLIP 2 giant and Hy4).
- Python 3.12, `ffmpeg` and `ffprobe` (with libx264), `git`, `curl`, `unzip` and `tar`.
- Disk: about 45 GB for the weights of all encoders, 18 GB of datasets as downloaded and 16 GB more
  once unpacked, and up to 77 GB for the tokens of one encoder while its linear probes are fitted.
- A Hugging Face account that has accepted DINOv3's license, logged in with `hf auth login`. The other
  repositories are open.

No results are included, apart from the measurements drawn in the diagrams (`diagrams/data.json`): the figures and
numbers come from running the code.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock --extra-index-url https://download.pytorch.org/whl/cu132
pip install -e . --no-deps
python -m llmenc.weights.fetch qwen3vl-8b                  # without a name: all 24 towers
python -m vfm.layers.tap qwen3vl-8b siglip2-512            # checks what was loaded
```

This repository builds on [what-vision-models-see](https://github.com/Abdulmajid-Murad/what-vision-models-see),
the code of my two earlier posts. The lock installs it as the package `vfm`: one interface to all
encoders, the taps after every layer, the linear probes and the video and chart code. The package here is
`llmenc`. It adds 26 encoders to those of `vfm`, so every command of either package takes them.

Weights, clips, features, datasets and results go to `lab/` in the current folder (set `VFM_LAB` to put them
elsewhere), figures to `out/` (`VFM_OUT`).

## Reproducing the post

- [docs/reproduce.md](docs/reproduce.md): every step in order, with the command behind each figure and table.
- [docs/encoders.md](docs/encoders.md): the 32 encoders, how each tower is loaded and was checked against
  its lab's own code, and how to add one.

A full run is long. On the 8 GB card an encoder takes one to three hours for the small tests, half an hour or
more for the linear probes, and 4 to 9 hours for its segmentation decoder. Every step takes the encoders you name, so you can run one encoder, or one of your own, next
to DINOv3 and SigLIP 2.

## Layout

```
src/llmenc/
  registry.py       the encoders added to vfm.encoders, and where their blocks are
  names.py          display names, and which encoder was trained from which
  data/             the table of the 32 encoders; clicks and query patches of the clip
  towers.py         a loader per vision tower
  ports/            vision towers that transformers does not have, as standalone modules
  weights/          read a tower out of a full checkpoint; compare weights and tokens with the public checkpoint
  abilities/        ten tests on frozen tokens, and the table of all of them
  tokens/           what is in a token: detail, place in the merger's block, high norms, one direction
  probes/           a control of the linear probes on whitened features
  decoders/         the small decoders for segmentation (PMT) and depth, and a linear segmentation head
  language/         the image tokens inside the language model, layer by layer
  figures/          the charts and videos
  tasks.py          the main table: every task against DINOv3 and SigLIP 2
  facts.py          the other numbers of the text
diagrams/           the diagrams of the encoders (Node, no dependencies)
scripts/            download the datasets
```

## License

The code is under the Apache License 2.0. The weights and the datasets have their own licenses, listed in
[THIRD_PARTY.md](THIRD_PARTY.md); some are for research or non-commercial use only.

If you use this code, please cite it with the metadata in [CITATION.cff](CITATION.cff).
