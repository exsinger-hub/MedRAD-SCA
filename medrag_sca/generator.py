"""Image model calls (gpt-image-2 through the OpenAI Images API).

`synthesize` is the image-to-image translation from the source slice; `inpaint` regenerates
only the masked pixels (the targeted refinement step). Slices are padded to a square, sent at
`size`, and returned at the original resolution as [0, 1] grayscale arrays.
"""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image


def to_png(image: np.ndarray, size: int, alpha: np.ndarray | None = None) -> bytes:
    """Grayscale [0, 1] array -> square RGBA PNG; transparent pixels (alpha = 0) mark the region to edit."""
    g = Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)
    rgba = Image.merge("RGBA", (g, g, g, Image.new("L", g.size, 255)))
    if alpha is not None:
        a = Image.fromarray(np.where(alpha, 0, 255).astype(np.uint8)).resize((size, size), Image.NEAREST)
        rgba.putalpha(a)
    buf = io.BytesIO()
    rgba.save(buf, format="PNG")
    return buf.getvalue()


def from_b64(data: str, shape: tuple[int, int]) -> np.ndarray:
    img = Image.open(io.BytesIO(base64.b64decode(data))).convert("L").resize(shape[::-1], Image.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


class ImageModel:
    def __init__(self, model: str = "gpt-image-2", size: str = "1024x1024", client=None):
        from openai import OpenAI

        self.client = client or OpenAI()
        self.model, self.size = model, size
        self.side = int(size.split("x")[0])

    def _edit(self, image: np.ndarray, prompt: str, mask: np.ndarray | None) -> np.ndarray:
        kwargs = dict(model=self.model, prompt=prompt, size=self.size,
                      image=("image.png", to_png(image, self.side), "image/png"))
        if mask is not None:
            kwargs["mask"] = ("mask.png", to_png(image, self.side, alpha=mask), "image/png")
        result = self.client.images.edit(**kwargs)
        return from_b64(result.data[0].b64_json, image.shape)

    def synthesize(self, source: np.ndarray, prompt: str) -> np.ndarray:
        return self._edit(source, prompt, None)

    def inpaint(self, image: np.ndarray, mask: np.ndarray, prompt: str) -> np.ndarray:
        """Regenerate the pixels where mask is True; every other pixel is copied back from the input."""
        out = self._edit(image, prompt, mask)
        return np.where(mask, out, image)
