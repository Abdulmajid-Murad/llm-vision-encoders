"""The measured part of the encoder diagrams: writes diagrams/data.json, which diagrams/build.mjs draws.

For each of the 32 encoders its name, maker, month of release, blocks, width and patch size (data/encoders.json),
and per block the cosine similarity of its weights with those of the public checkpoint its line started from
(llmenc.weights.compare, the mean of the four large matrices, as in the post's table). For the exploded view: one frame of the
flamingo clip and the token maps of Qwen3.8-27B at five blocks, as in the post's first video (llmenc.figures.sweep), as
small pictures.

    python -m llmenc.figures.diagram_data
    node diagrams/build.mjs
"""

import base64
import io
import json

import numpy as np
from PIL import Image

from llmenc.facts import cosine
from llmenc.figures.common import CHECKOUT
from llmenc.names import ENCODERS, NAMES, NO_START, START, root
from vfm.common import LAB

VIEW, FRAME, BLOCKS = "qwen3.8-27b", 60, (1, 9, 14, 20, 27)
PUBLIC = ["siglip2-512", "siglip2-l-512", "siglip2-g384", "siglip2-p14-384", "siglip", "pe-core", "internvit-300m", "rice-vit-l", "dinov3"]


def uri(image: Image.Image, kind: str, **options) -> str:
    buffer = io.BytesIO()
    image.save(buffer, kind, **options)
    return f"data:image/{kind.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


def main() -> None:
    encoders = {}
    for key in [*PUBLIC, *START, *NO_START]:
        row, like = ENCODERS[key], cosine(key)
        encoders[key] = {
            "name": NAMES[key], "lab": row["lab"], "released": row["released"], "blocks": row["depth"], "width": row["width"],
            "patch": row["patch"], "millions": row["params_m"], "start": START.get(key), "root": root(key),
            "cosine": None if like is None else [round(float(v), 4) for v in like],
        }
    maps = np.load(LAB / "features" / "flamingos" / "sweep" / f"{VIEW}.colors.npy", mmap_mode="r")
    frames = sorted((LAB / "clips" / "flamingos" / "frames").glob("*.png"))
    pictures = {"photo": uri(Image.open(frames[FRAME]).convert("RGB").resize((352, 198), Image.LANCZOS), "JPEG", quality=72)}
    for block in BLOCKS:
        tokens = Image.fromarray(np.asarray(maps[FRAME, block - 1]))
        pictures[str(block)] = uri(tokens.quantize(96, dither=Image.Dither.NONE), "PNG", optimize=True)
    out = CHECKOUT / "diagrams" / "data.json"
    out.write_text(json.dumps({"encoders": encoders, "view": {"key": VIEW, "blocks": BLOCKS, "grid": [maps.shape[3], maps.shape[2]], "pictures": pictures}}))
    print(f"{out}: {len(encoders)} encoders, {out.stat().st_size / 1000:.0f} kB; pictures " + ", ".join(f"{k} {len(v) / 1000:.0f} kB" for k, v in pictures.items()))


if __name__ == "__main__":
    main()
