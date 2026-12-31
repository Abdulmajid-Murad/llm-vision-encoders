"""The hand-made input of a clip: the queries of the similarity video, first-frame masks, and a reference to score against.

    python -m llmenc.figures.first_masks CLIP [--device cuda]

Reads data/clips.json, which has the four query patches of the flamingo clip and a box and a few clicks for each of four birds
(pixels of frame 0). Writes into ``clips/<CLIP>/``:

    queries.json    for llmenc.figures.sweep (name -> frame, col, row on the 96x54 grid)
    masks.npz       ``labels`` (1080, 1920) uint8: the first frame's masks, 0 = background (SAM 2.1 Large on the boxes and clicks)
    reference.npz   ``labels`` (frames, 540, 960) uint8: the same masks followed through the clip by SAM 2.1 Large, the reference
                    of ``llmenc.figures.masks score``

Needs the sam2 package, which nothing else here does (docs/reproduce.md).
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from vfm.common import CLIPS

DATA = Path(__file__).resolve().parents[1] / "data" / "clips.json"
CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"


def checkpoint() -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download("facebook/sam2.1-hiera-large", "sam2.1_hiera_large.pt")


def draw(clip: str, objects: list[dict]) -> np.ndarray:
    """The masks of the first frame, on the CPU."""
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    model = build_sam2(CONFIG, checkpoint(), device="cpu", apply_postprocessing=False)
    image = np.array(Image.open(sorted((CLIPS / clip / "frames").glob("*.png"))[0]).convert("RGB"))
    labels = np.zeros(image.shape[:2], np.uint8)
    with torch.inference_mode():
        predictor = SAM2ImagePredictor(model)
        predictor.set_image(image)
        for number, thing in enumerate(objects, 1):
            points = np.array(thing["on"] + thing["off"], float)
            mask, score, _ = predictor.predict(point_coords=points, point_labels=np.array([1] * len(thing["on"]) + [0] * len(thing["off"])),
                                               box=np.array(thing["box"], float), multimask_output=False)
            mask = mask[0] > 0
            labels[mask & (labels == 0)] = number
            print(f"object {number}: score {float(score[0]):.2f}, {100 * mask.mean():.2f}% of the frame", flush=True)
    return labels


def track(clip: str, first: np.ndarray, device: str) -> np.ndarray:
    """The first masks followed through the clip."""
    from sam2.build_sam import build_sam2_video_predictor

    frames = sorted((CLIPS / clip / "frames").glob("*.png"))
    model = build_sam2_video_predictor(CONFIG, checkpoint(), device=device)
    out = np.zeros((len(frames), 540, 960), np.uint8)
    with tempfile.TemporaryDirectory() as folder, torch.inference_mode(), torch.autocast(device, dtype=torch.float16):
        for i, path in enumerate(frames):
            Image.open(path).convert("RGB").save(f"{folder}/{i:05d}.jpg", quality=95)
        state = model.init_state(folder, offload_video_to_cpu=True, offload_state_to_cpu=True)
        for number in range(1, int(first.max()) + 1):
            model.add_new_mask(state, 0, number, first == number)
        for index, ids, logits in model.propagate_in_video(state):
            value, which = logits[:, 0].float().max(0)
            label = torch.where(value > 0, torch.tensor(ids, device=which.device)[which], torch.zeros_like(which))
            out[index] = cv2.resize(label.byte().cpu().numpy(), (960, 540), interpolation=cv2.INTER_NEAREST)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clip")
    parser.add_argument("--device", default="cuda", help="for the tracking")
    args = parser.parse_args()
    entry, folder = json.loads(DATA.read_text())[args.clip], CLIPS / args.clip
    (folder / "queries.json").write_text(json.dumps(entry["queries"]) + "\n")
    labels = draw(args.clip, entry["objects"])
    np.savez_compressed(folder / "masks.npz", labels=labels)
    reference = track(args.clip, labels, args.device)
    np.savez_compressed(folder / "reference.npz", labels=reference)
    print(f"{folder}: masks {labels.shape}, reference {reference.shape}")


if __name__ == "__main__":
    main()
