"""Thin wrapper around the Anthropic Messages API (Claude Opus 4.6) returning schema-valid JSON."""
from __future__ import annotations

import base64
import io
import json

import numpy as np


def png_block(image: np.ndarray) -> dict:
    """A [0, 1] grayscale array as a base64 PNG image content block."""
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray((np.clip(image, 0, 1) * 255).astype(np.uint8)).save(buf, format="PNG")
    data = base64.standard_b64encode(buf.getvalue()).decode("utf-8")
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


class ClaudeJSON:
    def __init__(self, model: str = "claude-opus-4-6", effort: str = "medium", client=None):
        import anthropic

        self.anthropic = anthropic
        self.client = client or anthropic.Anthropic()
        self.model, self.effort = model, effort

    def __call__(self, system: str, content: list[dict] | str, schema: dict) -> dict:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=16000,
            system=system,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": schema}},
            messages=[{"role": "user", "content": content}],
        )
        if response.stop_reason == "refusal":
            raise RuntimeError(f"Claude declined the request ({response._request_id})")
        if response.stop_reason == "max_tokens":
            raise RuntimeError(f"Claude response was truncated ({response._request_id})")
        text = next(b.text for b in response.content if b.type == "text")
        return json.loads(text)
