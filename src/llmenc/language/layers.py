"""Image tokens inside a language model, layer by layer, read by the linear probes of vfm.probes. Any size of model.

    python -m llmenc.language.layers KEY --check                       inputs equal the model's own processor, last layer = output
    python -m llmenc.language.layers KEY depth [--every 1]             NYU depth after every layer
    python -m llmenc.language.layers KEY ade [--every 2] [--small]     ADE20K classes (--small: 2,000 training, 1,000 validation images)
    python -m llmenc.language.layers encoder:KEY ade --small           the same small protocol on an encoder of the study (patch grid)
    options: --random-lm SEED (the language model with random weights), --gpu-gb N (the rest waits in main memory),
             --batch N, --store DIR (tokens on disk instead of main memory),
             --no-deepstack (Qwen3-VL without the encoder features it adds to its first three layers),
             --free (one part only: the model leaves the card once the tokens are stored, for an 8 GB card)

Same images, tokens, labels, probes and scores as vfm.probes.bank and vfm.probes.fit (whose functions it imports), so the
numbers can stand beside probes/results/<encoder>.json.

stage 0 = what the language model receives (merger or projector output); stage k = the residual stream after layer k.
Written to lab/llm/<key>[-random<seed>].json after every stage: a stage that is there is not computed again.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from vfm.probes import fit as pf
from vfm.common import LAB, PROBES
from vfm.features.extract import resize
from vfm.layers.extract import HEADROOM

OUT = LAB / "llm"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {  # repo, revision, kind, dtype on the card it is meant for
    "qwen3vl-2b": ("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203", "qwen"),
    "qwen3vl-8b": ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b", "qwen"),
    "qwen3.8-27b": ("Qwen/Qwen3.8-27B", "37561816e66b5b9153b1b64c10968c18c1e6f4a0", "qwen"),
    "gemma4-31b": ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475", "gemma"),
}
PATCH = 16
CELL = {"qwen": 2, "gemma": 3}  # patches per side of one image token of the language model


class Reader:
    """frames (B, 3, H, W) in [0, 1] -> {stage: (B, rows * cols, C)} at the image tokens of the language model."""

    def __init__(self, key: str, gpu_gb: float | None, random_lm: int | None, dtype: torch.dtype, weights: bool = True,
                 deepstack: bool = True):
        from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

        repo, revision, self.kind = MODELS[key]
        self.processor = AutoProcessor.from_pretrained(repo, revision=revision)
        config = AutoConfig.from_pretrained(repo, revision=revision)
        self.image_token = config.image_token_id
        self.build_prompt()
        self.model = None
        if not weights:
            return
        extra = {}
        if gpu_gb:
            extra = {"device_map": "auto", "max_memory": {0: f"{gpu_gb}GiB", "cpu": "60GiB"}}
        model = AutoModelForImageTextToText.from_pretrained(repo, revision=revision, dtype=dtype,
                                                            attn_implementation="sdpa", **extra).eval()
        core = model.model
        # The vision tower in float32, as for every encoder of the study whose half-precision output is off.
        for name in ("visual", "vision_tower", "embed_vision"):
            if hasattr(core, name):
                getattr(core, name).float()
        if not deepstack:
            print(f"DeepStack off: blocks {core.visual.deepstack_visual_indexes} no longer feed the first layers", flush=True)
            assert core.visual.deepstack_visual_indexes
            core.visual.deepstack_visual_indexes = []
        self.lm = core.language_model
        if random_lm is not None:
            generator = torch.Generator().manual_seed(random_lm)
            spread = getattr(config.get_text_config(), "initializer_range", 0.02)
            for name, p in self.lm.named_parameters():
                if "embed_tokens" in name:
                    continue
                if p.ndim >= 2:
                    p.data.copy_((torch.randn(p.shape, generator=generator) * spread).to(p.dtype))
                else:
                    p.data.fill_(0.0 if name.endswith("bias") else 1.0)
        if not gpu_gb:
            model = model.to(DEVICE)
        self.model, self.core = model, core
        self.layers = self.lm.layers
        self.depth = len(self.layers) + 1

    def build_prompt(self) -> None:
        """Token ids before and after the image in one user turn, from the model's own chat template."""
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image."}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        ids = self.processor.tokenizer(text, add_special_tokens=False)["input_ids"]
        at = ids.index(self.image_token)
        self.prefix, after = ids[:at], ids[at + 1:]
        if self.kind == "qwen":
            self.suffix = after[:1]  # <|vision_end|>
        else:  # the processor puts <boi> and <eoi> around the image tokens
            self.prefix = self.prefix + [self.processor.tokenizer.convert_tokens_to_ids(self.processor.boi_token)]
            self.suffix = [self.processor.tokenizer.convert_tokens_to_ids(self.processor.eoi_token)]

    def inputs(self, frames: torch.Tensor) -> dict:
        b, c, h, w = frames.shape
        rows, cols, cell = h // PATCH, w // PATCH, CELL[self.kind]
        n = (rows // cell) * (cols // cell)
        ids = torch.tensor(self.prefix + [self.image_token] * n + self.suffix, device=frames.device)[None].expand(b, -1)
        out = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "mm_token_type_ids": (ids == self.image_token).int()}
        if self.kind == "qwen":  # patches in 2x2 blocks, each frame doubled in time, values in [-1, 1]
            p = ((frames - 0.5) / 0.5).reshape(b, c, rows // 2, 2, PATCH, cols // 2, 2, PATCH)
            p = p.permute(0, 2, 5, 3, 6, 1, 4, 7).unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, 2, -1, -1)
            out["pixel_values"] = p.reshape(b * rows * cols, c * 2 * PATCH * PATCH)
            out["image_grid_thw"] = torch.tensor([[1, rows, cols]] * b, device=frames.device)
        else:  # patches in raster order, channels last, values in [0, 1], and their places
            p = frames.reshape(b, c, rows, PATCH, cols, PATCH).permute(0, 2, 4, 3, 5, 1)
            out["pixel_values"] = p.reshape(b, rows * cols, PATCH * PATCH * c)
            ys, xs = torch.meshgrid(torch.arange(rows, device=frames.device), torch.arange(cols, device=frames.device), indexing="ij")
            out["image_position_ids"] = torch.stack([xs, ys], -1).reshape(1, rows * cols, 2).expand(b, -1, -1)
        return out

    def __call__(self, frames: torch.Tensor, stages: list[int]) -> dict[int, torch.Tensor]:
        inputs = self.inputs(frames)
        start, n = len(self.prefix), int((inputs["input_ids"][0] == self.image_token).sum())
        got: dict[int, torch.Tensor] = {}

        def before(stage):
            def hook(module, args, kwargs):
                hidden = args[0] if args else kwargs["hidden_states"]
                got[stage] = hidden[:, start:start + n].detach().clone()
            return hook

        # The input of layer k is stage k; DeepStack adds to it after layer k-1, so it is included.
        modules = {**dict(enumerate(self.layers)), len(self.layers): self.lm.norm}
        handles = [modules[s].register_forward_pre_hook(before(s), with_kwargs=True) for s in stages]
        try:
            with torch.inference_mode():
                self.last = self.core(**inputs, use_cache=False).last_hidden_state[:, start:start + n]
        finally:
            for handle in handles:
                handle.remove()
        return got

    def side(self, cells: int) -> int:
        return cells * CELL[self.kind] * PATCH


class Encoder:
    """An encoder of the study behind the same interface: one token per patch."""

    def __init__(self, key: str):
        from vfm.layers import tap as layers

        self.tapped = layers.load(key, DEVICE)
        self.depth = self.tapped.depth
        self.patch = self.tapped.encoder.patch

    def __call__(self, frames, stages):
        stream, _ = self.tapped(frames)
        return {s: stream[:, s].flatten(1, 2) for s in stages}


def check(key: str, weights: bool, gpu_gb, dtype) -> None:
    """The inputs built here against the model's processor on a real image; then the last stage through the norm against the output."""
    from PIL import Image

    reader = Reader(key, gpu_gb, None, dtype, weights)
    picture = np.load(PROBES / "nyu" / "images.npy", mmap_mode="r")[0]
    frame = torch.from_numpy(np.array(picture)).permute(2, 0, 1)[None].float() / 255
    side = reader.side(15), reader.side(20)
    pil = Image.fromarray((resize(frame, *side)[0].permute(1, 2, 0) * 255).round().byte().numpy())
    exact = torch.from_numpy(np.array(pil)).permute(2, 0, 1)[None].float() / 255
    mine = reader.inputs(exact)
    text = reader.processor.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Describe this image."}]}],
                                                add_generation_prompt=True)
    more = {"do_resize": False} if reader.kind == "qwen" else {"do_resize": False, "max_soft_tokens": 560}
    theirs = reader.processor(text=[text], images=[pil], return_tensors="pt", **more)
    length = mine["input_ids"].shape[1]
    print(f"{key}: ids equal {torch.equal(mine['input_ids'], theirs['input_ids'][:, :length])} ({length} of {theirs['input_ids'].shape[1]}), "
          f"image tokens {int((theirs['input_ids'] == reader.image_token).sum())}")
    pixels = theirs["pixel_values"].reshape(-1, mine["pixel_values"].shape[-1])[: mine["pixel_values"].reshape(-1, mine["pixel_values"].shape[-1]).shape[0]]
    print(f"  pixels: largest difference {float((pixels - mine['pixel_values'].reshape(pixels.shape)).abs().max()):.2e}")
    if "image_position_ids" in mine:
        n = mine["image_position_ids"].shape[1]
        print(f"  places equal {torch.equal(theirs['image_position_ids'][:, :n], mine['image_position_ids'])}, padding after them "
              f"{bool((theirs['image_position_ids'][:, n:] == -1).all())}")
    if "token_type_ids" in theirs or "mm_token_type_ids" in theirs:
        kinds = theirs.get("mm_token_type_ids", theirs.get("token_type_ids"))
        print(f"  token kinds equal {torch.equal(kinds[:, :length].int(), mine['mm_token_type_ids'].cpu())}")
    if not weights:
        return
    stages = list(range(reader.depth))
    got = reader(exact.to(DEVICE), stages)
    norm = reader.lm.norm
    with torch.inference_mode():
        last = norm(got[stages[-1]]).float().to(reader.last.device)  # weights kept in main memory are loaded by the module itself
    finite = all(bool(torch.isfinite(x).all()) for x in got.values())
    print(f"  stages {reader.depth}, width {got[0].shape[-1]}, last through the norm against the output "
          f"{float((last - reader.last.float()).norm() / reader.last.float().norm()):.1e}, finite {finite}, "
          f"largest value {max(float(x.abs().max()) for x in got.values()):.0f}, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


class Store:
    """Sampled tokens of some stages, float16, divided by a power of two per stage where they would overflow."""

    def __init__(self, folder: Path | None):
        self.folder, self.data, self.scale, self.clamped = folder, {}, {}, 0

    def add(self, name: str, stage: int, at: int, total: int, x: torch.Tensor) -> None:
        x = x.float()
        if stage not in self.scale:
            self.scale[stage] = max(1.0, 2.0 ** float(torch.ceil(torch.log2(x.abs().max() / HEADROOM))))
        x = x / self.scale[stage]
        self.clamped += int((x.abs() > 65000).sum())
        if (name, stage) not in self.data:
            shape = (total, x.shape[1])
            if self.folder:
                self.folder.mkdir(parents=True, exist_ok=True)
                self.data[name, stage] = np.lib.format.open_memmap(self.folder / f"{name}.{stage}.npy", mode="w+", dtype=np.float16, shape=shape)
            else:
                self.data[name, stage] = np.empty(shape, dtype=np.float16)
        self.data[name, stage][at:at + len(x)] = x.clamp(-65000, 65000).half().cpu().numpy()

    def get(self, name: str, stage: int) -> torch.Tensor:
        return torch.from_numpy(np.asarray(self.data[name, stage])).to(DEVICE).float()

    def drop(self, stage: int) -> None:
        for name, s in [k for k in self.data if k[1] == stage]:
            del self.data[name, s]
            if self.folder:
                (self.folder / f"{name}.{s}.npy").unlink()


def collect(reader, store: Store, name: str, images, index, tokens: np.ndarray, grid: tuple[int, int], stages, batch: int) -> None:
    """tokens (images, per image): places on `grid` (32x32 or 30x40), as in vfm.probes.bank."""
    rows, cols = grid
    total, began = tokens.size, time.time()
    for start in range(0, len(index), batch):
        some = index[start:start + batch]
        frames = torch.from_numpy(np.ascontiguousarray(images[some] if images.shape[0] != len(index) else images[start:start + batch]))
        frames = frames.to(DEVICE).permute(0, 3, 1, 2).float() / 255.0
        where = torch.from_numpy(tokens[start:start + len(some)].astype(np.int64)).to(DEVICE)
        if isinstance(reader, Encoder):
            frames = resize(frames, rows * reader.patch, cols * reader.patch)
        else:  # one token of the language model covers 2x2 places
            frames = resize(frames, reader.side(rows // 2), reader.side(cols // 2))
            where = (where // cols // 2) * (cols // 2) + (where % cols) // 2
        for stage, x in reader(frames, stages).items():
            x = x.to(DEVICE)
            picked = x.gather(1, where[:, :, None].expand(-1, -1, x.shape[-1])).flatten(0, 1)
            store.add(name, stage, start * tokens.shape[1], total, picked)
        if start // batch in (4, 40):
            done = start + len(some)
            print(f"  {name}: {done} images, {(time.time() - began) / done:.3f} s each", flush=True)


def cells(tokens: np.ndarray, cols: int) -> torch.Tensor:
    """One-hot place of each token on the 15x20 grid: what a probe knows without looking at the image."""
    t = torch.from_numpy(tokens.astype(np.int64)).reshape(-1).to(DEVICE)
    place = (t // cols // 2) * (cols // 2) + (t % cols) // 2
    return torch.nn.functional.one_hot(place, 300).float()


def fit_depth(train: list[torch.Tensor], test: list[torch.Tensor], log_train, log_test, held: int) -> dict:
    stats = [pf.moments(x) for x in train]
    parts = [pf.standardized(x, s) for x, s in zip(train, stats)]
    w, b, ridge, _ = pf.ridge_fit(parts, log_train, held)
    guess = pf.predict([pf.standardized(x, s) for x, s in zip(test, stats)], w, b).squeeze(1)
    return {**{k: round(v, 5) for k, v in pf.depth_scores(guess, log_test.double()).items()}, "ridge": ridge}


def run_depth(reader, out, save, args) -> None:
    folder = PROBES / "nyu"
    images = np.load(folder / "images.npy", mmap_mode="r")
    index = {s: np.load(folder / f"{s}.index.npy") for s in ("train", "test")}
    tokens = {s: np.load(folder / f"{s}.tokens.npy") for s in ("train", "test")}
    log_train = torch.from_numpy(np.load(folder / "train.logdepth.npy")).reshape(-1, 1).to(DEVICE)
    log_test = torch.from_numpy(np.load(folder / "test.logdepth.npy")).reshape(-1).to(DEVICE)
    held = pf.held_start_of(*tokens["train"].shape)
    place = {s: cells(tokens[s], 40) for s in tokens}
    result = out.setdefault("depth", {})
    if "place" not in result:
        result["place"] = fit_depth([place["train"].clone()], [place["test"].clone()], log_train, log_test, held)
        print(f"place alone: {result['place']['depth_rmse']:.3f} m", flush=True)
    todo = [s for s in stages_of(reader, args.every) if str(s) not in result]
    for at in range(0, len(todo), args.group):
        stages, store = todo[at:at + args.group], Store(args.store)
        for s in ("train", "test"):
            collect(reader, store, f"nyu.{s}", images, index[s], tokens[s], (30, 40), stages, args.batch)
        free(reader, args)
        for stage in stages:
            train, test = store.get("nyu.train", stage), store.get("nyu.test", stage)
            row = fit_depth([train.clone()], [test.clone()], log_train, log_test, held)
            row["with_place"] = fit_depth([train, place["train"].clone()], [test, place["test"].clone()], log_train, log_test, held)["depth_rmse"]
            result[str(stage)] = row
            store.drop(stage)
            del train, test
            print(f"stage {stage}: depth RMSE {row['depth_rmse']:.3f} m, with the place {row['with_place']:.3f}, clamped {store.clamped}", flush=True)
            save()


def run_ade(reader, out, save, args) -> None:
    folder = PROBES / "ade"
    count = {"train": 2000, "val": 1000} if args.small else {"train": 8000, "val": 2000}
    tokens = {s: np.load(folder / f"{s}.tokens.npy")[: count[s]] for s in count}
    labels = {}
    for s in count:
        raw = torch.from_numpy(np.load(folder / f"{s}.labels.npy").astype(np.int64))[: count[s]].reshape(-1).to(DEVICE)
        labels[s] = torch.where(raw > 0, raw - 1, torch.full_like(raw, pf.IGNORE))
    held = pf.held_start_of(*tokens["train"].shape)
    result = out.setdefault("ade-small" if args.small else "ade", {})
    todo = [s for s in stages_of(reader, args.every) if str(s) not in result]
    for at in range(0, len(todo), args.group):
        stages, store = todo[at:at + args.group], Store(args.store)
        for s in count:
            images = np.load(folder / f"{s}.images.npy", mmap_mode="r")[: count[s]]
            collect(reader, store, f"ade.{s}", images, np.arange(count[s]), tokens[s], (32, 32), stages, args.batch)
        free(reader, args)
        for stage in stages:
            began = time.time()
            x = store.get("ade.train", stage)
            stats = pf.moments(x)
            parts = [pf.standardized(x, stats)]
            del x
            weight, bias, l2 = pf.softmax_select(parts, labels["train"], held)
            del parts
            val = [pf.standardized(store.get("ade.val", stage), stats)]
            scores, _ = pf.segmentation_scores(pf.softmax_logits(val, weight, bias).argmax(1), labels["val"])
            result[str(stage)] = {"miou": round(scores["miou"], 5), "accuracy": round(scores["accuracy"], 5), "l2": l2}
            store.drop(stage)
            del val
            torch.cuda.empty_cache()
            print(f"stage {stage}: mIoU {scores['miou']:.3f} ({time.time() - began:.0f} s), clamped {store.clamped}", flush=True)
            save()


def stages_of(reader, every: int) -> list[int]:
    """Every `every`-th stage, the first four, and the last."""
    last = reader.depth - 1
    return sorted({*range(0, reader.depth, every), *range(min(4, reader.depth)), last})


def free(reader, args) -> None:
    """With --free all stages are stored in one pass, so the weights are not needed for the fits."""
    if not args.free:
        return
    import gc

    for name in [n for n, v in vars(reader).items() if isinstance(v, torch.nn.Module) or hasattr(v, "encoder")]:
        setattr(reader, name, None)
    gc.collect()
    torch.cuda.empty_cache()
    print(f"model freed, {torch.cuda.memory_allocated() / 2**30:.2f} GiB left on the card", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("key")
    parser.add_argument("part", nargs="*", help="depth, ade")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--no-weights", action="store_true", help="with --check: compare the inputs only")
    parser.add_argument("--every", type=int, default=1)
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--group", type=int, default=1000, help="stages kept at once")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--random-lm", type=int)
    parser.add_argument("--gpu-gb", type=float)
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    parser.add_argument("--store", type=Path)
    parser.add_argument("--free", action="store_true")
    parser.add_argument("--no-deepstack", action="store_true")
    args = parser.parse_args()
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[args.dtype]
    if args.check:
        check(args.key, not args.no_weights, args.gpu_gb, dtype)
        return
    began = time.time()
    reader = Encoder(args.key.split(":")[1]) if args.key.startswith("encoder:") else Reader(
        args.key, args.gpu_gb, args.random_lm, dtype, deepstack=not args.no_deepstack)
    print(f"[{args.key}] loaded in {time.time() - began:.0f} s, {reader.depth} stages", flush=True)
    name = args.key.replace(":", "-") + (f"-random{args.random_lm}" if args.random_lm is not None else "") \
        + ("-nodeepstack" if args.no_deepstack else "")
    path = OUT / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    out = json.loads(path.read_text()) if path.exists() else {"key": args.key, "random_lm": args.random_lm, "dtype": args.dtype,
                                                                       "deepstack": not args.no_deepstack}

    def save():
        fresh = path.with_suffix(".tmp")
        fresh.write_text(json.dumps(out) + "\n")
        fresh.replace(path)

    for part in args.part:
        {"depth": run_depth, "ade": run_ade}[part](reader, out, save, args)
        print(f"[{args.key}] {part} done, {(time.time() - began) / 60:.1f} min in all, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
