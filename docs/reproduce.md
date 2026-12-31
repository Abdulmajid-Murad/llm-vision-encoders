# Reproducing the post, step by step

[The post](https://amurad.com/blog/can-we-use-an-llms-vision-encoder/) compares 32 encoders. Every command
below takes the keys of the encoders to run (`python -c "from llmenc.names import NAMES; print(*NAMES)"` lists
them), so start with two or three: an encoder that interests you, the checkpoint it started from
(`llmenc.names.START`) and `dinov3`. Results are files in `lab/`; most commands skip an encoder whose result is
already there, so an interrupted run can be started again. The post says "layer" for one transformer block; the code says
"block".

Times are for one ViT-L or So400m on an RTX 2070 SUPER with 8 GB.

```bash
KEYS="dinov3 siglip2-512 qwen3vl-8b"
```

## 1. Weights

```bash
python -m llmenc.weights.fetch                       # the 24 towers read out of full checkpoints, 27 GB (or name some)
python -m vfm.fetch_weights mimo inkling2 hy4        # three towers of the first repository, 5 GB
python -m vfm.layers.tap $KEYS                       # checks: last block + final norm == output; weights are trained
```

DINOv3 (gated: accept its license on the Hub), SigLIP, SigLIP 2 So400m/16, PE-Core and PE-Lang download on first use.

## 2. Datasets

```bash
bash scripts/fetch_datasets.sh                       # 18 GB of archives; or name some: ade nyu spair coco davis ...
python -m vfm.probes.data ade nyu spair              # fixed images, sampled places and labels of the linear probes
python -m llmenc.abilities.normals prepare           # normals from NYU's depth maps, 3 minutes
python -m llmenc.abilities.instances prepare         # pairs of tokens on COCO
python -m llmenc.abilities.edges prepare
python -m llmenc.abilities.parts prepare             # part labels of Pascal-Part, 10 minutes
python -m llmenc.abilities.video prepare             # unpacks TAP-Vid DAVIS
```

## 3. The eleven tasks

The linear probes for segmentation and depth, and semantic correspondence, after every block. They come first, because the other
tests also read the block with the best segmentation probe:

```bash
python -m vfm.probes.run $KEYS                       # half an hour each; the tokens take 30 to 77 GB, deleted after the fit
python -m llmenc.probes.whitened $KEYS               # control: the same two probes on whitened features
```

The other tests, at six depths, one to three hours in all. Then the three that peak between those depths, at every second
block:

```bash
for k in $KEYS; do
  python -m llmenc.abilities.run $k                  # normals, instances, edges, parts, views, video, scene, anomaly
  python -m llmenc.abilities.views_repaired $k       # geometric correspondence, also with rescaled channels
  python -m llmenc.abilities.views_finer $k
  python -m llmenc.abilities.finer points $k         # point tracking, also with rescaled channels
  python -m llmenc.abilities.finer normals $k
done
python -m llmenc.abilities.run untrained --no-best   # the floor: SigLIP 2's architecture with random weights
```

`llmenc.abilities.rescaled` puts the rescaling in front of the other tests that compare tokens (the post quotes it for
SigLIP 2 and Qwen3-VL-8B).

The names of the tests in the code and in the post:

| Post | Code |
| --- | --- |
| Semantic segmentation, depth, semantic correspondence | `vfm.probes` (`miou`, `depth_rmse`, `spair`) |
| Part segmentation | `abilities.parts` |
| Scene classification | `abilities.scene` |
| Surface normals | `abilities.normals`, `abilities.finer normals` |
| Instance separation | `abilities.instances` |
| Geometric correspondence | `abilities.views`, `views_finer`, `views_repaired` |
| Video object segmentation, point tracking | `abilities.video`, `abilities.finer points` |
| Anomaly detection | `abilities.anomaly` |

## 4. The decoders

```bash
python -m llmenc.decoders.depth depths $KEYS                      # depth, four convolutions, at up to four depths
for k in $KEYS; do
  python -m llmenc.decoders.train $k --steps 5052                 # segmentation: 4 to 9 hours each, then the validation
done
python -m llmenc.decoders.linear dinov3 siglip2-512 molmo2-o-7b ovis25-9b qwen3vl-8b   # the usual linear test
```

`llmenc.decoders.train` saves its state every 500 steps and continues from there. The runs of the post that differ from
the plain command:

- MiMo-V2.5: `--micro 2`, to fit in 8 GB.
- SigLIP 2 giant and Hy4 (`siglip2-g384`, `hy4-patches`): on a GPU with 48 GB, same settings.
- Second seeds: `--seed 1 --tag KEY-seed1` for `siglip2-512`, `qwen3vl-8b` and `pe-core`.
- Reading the first three quarters of the encoder: `--taps 4 9 14 19 --tag KEY-early` for `siglip2-512`, `qwen3vl-8b` and
  `hy4-flash`.
- Without the encoder's final norm: `--no-final-norm --tag KEY-raw` for `qwen3vl-8b` and `kimi-k3`.
- PMT's own decoder for DINOv3, as a check of the evaluation: `python -m llmenc.decoders.train dinov3 --released PATH`, with
  the ADE20K weights from [tue-mps/pmt](https://github.com/tue-mps/pmt).

## 5. What changed since the public checkpoint

```bash
python -m llmenc.weights.compare post                # weights: cosine per block, all sixteen encoders with a start
python -m llmenc.weights.same_layer                  # tokens: the same images through both
python -m llmenc.weights.same_layer --check port     # and two more checks of the method: rice, noise
python -m llmenc.weights.compare identify qwen3vl-8b siglip2-256 siglip2-384 siglip2-512 siglip2-naflex   # finding a start
```

## 6. What is in a token

```bash
python -m llmenc.tokens.detail $KEYS                 # how much of a patch's own pixels a token holds
python -m llmenc.tokens.detail siglip2-p14-384 --middle 12   # for Molmo2, which keeps 25 of its 27 blocks
python -m llmenc.tokens.bank $KEYS                   # tokens halfway and after the last block, for the next two
python -m llmenc.tokens.place $KEYS --normed --device cuda   # the place in the merger's block; the share of one direction
python -m llmenc.tokens.high_norm $KEYS              # what the high-norm tokens hold
```

## 7. Inside the language model

The image tokens after each layer of the language model, read with the same probes. This step downloads the whole model.
Qwen3-VL-2B fits in 8 GB; Qwen3-VL-8B, Qwen3.8-27B and Gemma 4 31B need a larger GPU (I rented one with 48 GB) or `--gpu-gb`,
which leaves part of the model in main memory and is slow.

```bash
python -m llmenc.language.layers qwen3vl-2b --check                            # inputs and output equal the model's own code
LOW_MEMORY="--every 4 --dtype fp16 --free --store lab/llm/tokens"              # for 8 GB on the card and 16 GB of main memory
python -m llmenc.language.layers qwen3vl-2b depth $LOW_MEMORY
python -m llmenc.language.layers qwen3vl-2b ade --small $LOW_MEMORY
python -m llmenc.language.layers qwen3vl-2b depth $LOW_MEMORY --random-lm 0    # random weights
python -m llmenc.language.layers qwen3vl-2b ade --small $LOW_MEMORY --random-lm 0
python -m llmenc.language.layers encoder:qwen3vl-2b ade --every 3 --small      # the encoder, on the same smaller set
python -m llmenc.language.layers qwen3vl-8b depth ade --every 2 --small
python -m llmenc.language.layers qwen3.8-27b depth ade --every 4 --small
python -m llmenc.language.layers gemma4-31b depth --every 4
python -m llmenc.language.context dinov3 siglip2-512 qwen3vl-2b qwen3vl-8b qwen3.8-27b   # simple additions to a token instead of layers
python -m llmenc.decoders.depth lm                                              # the depth decoder on those layers
```

`--no-deepstack`, with and without `--random-lm 0`, gives the two lines "no shortcut" of the last figure. `--free` takes the
model off the card once the tokens are stored, so depth and segmentation (`ade`) are two runs; `--store` keeps the tokens on
disk (about 1 GB per layer) until they are read.

## 8. The clips

Two videos from Pexels (free to use under the [Pexels License](https://www.pexels.com/license/)). Download each in its
original size and cut it:

```bash
# https://www.pexels.com/video/a-group-of-flamingos-standing-in-the-water-24812188/  by Magda Ehlers, 2560x1440
python -m vfm.features.prepare_clip flamingos flamingos.mp4 --start 3 --fps 12 --frames 120
# https://www.pexels.com/video/modern-house-interior-5744424/  by Abdullah, 3840x2160
python -m vfm.features.prepare_clip livingroom livingroom.mp4 --start 3.6 --fps 15 --frames 102
```

The first masks of four birds, the reference that follows them, and the query patches need SAM 2 (`pip install --no-deps
"sam2 @ git+https://github.com/facebookresearch/sam2@2b90b9f5ceec907a1c18123530e92e794ad901a4"` with `hydra-core` and `iopath`;
`SAM2_BUILD_CUDA=0` skips its C++ extension, which is not used here):

```bash
python -m llmenc.figures.first_masks flamingos
python -m llmenc.figures.sweep extract flamingos $KEYS     # every block on every frame
python -m llmenc.figures.masks run flamingos $KEYS         # the masks carried by each encoder's tokens
for k in $KEYS; do python -m llmenc.decoders.clip $k --clip livingroom; done
```

The videos of the post need the encoders in `ENCODERS` of `llmenc/figures/sweep.py`, and `glm54`'s and seven other decoders for the
living room. For your own selection use `sweep blocks`, `sweep similar` and `masks video` with names of your own.

## 9. Tables, figures and numbers

```bash
python -m llmenc.abilities.table                     # every test with bootstrap intervals -> lab/abilities/table.json
python -m llmenc.tasks                               # the main table: DINOv3, SigLIP 2, the best LLM encoder
python -m llmenc.figures.charts                      # every chart of the post as SVG (--preview DIR: on one page)
python -m llmenc.figures.sweep post                  # the videos: features masks similar norms seg cover
python -m llmenc.figures.diagram_data                # measured parts of the diagrams -> diagrams/data.json
node diagrams/build.mjs                              # the diagrams of the encoders
python -m llmenc.facts                               # the other numbers of the text, section by section
python -m llmenc.abilities.views_finer_facts         # paired intervals: also points_facts, normals_facts, views_repaired_facts
python -m llmenc.decoders.depth_facts best           # and for the depth decoder
python -m llmenc.abilities.fixed_depth               # what reading at one fixed place costs; how many got better or worse
```

`diagrams/data.json` is in the repository, so the diagrams can be drawn without running a model. The charts need the results
of all encoders they show.
