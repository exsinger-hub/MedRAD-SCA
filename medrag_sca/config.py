"""All settings of the Retrieve-Verify-Refine loop, with the values used in the paper."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # API models
    claude_model: str = "claude-opus-4-6"     # protocol consultant and Radiologist critic
    claude_effort: str = "medium"             # low | medium | high | max
    image_model: str = "gpt-image-2"          # image-to-image synthesis and masked inpainting
    image_size: str = "1024x1024"

    # Protocol-aware retrieval (Sec. 2.1)
    knowledge_base: Path | None = None       # guideline statements, one JSON object per line
    lookup_table: Path | None = None         # tissue-pair ratio calibration table (YAML)
    top_k: int = 5
    embedder: str = "tfidf"                   # "tfidf" or "biobert"
    biobert_name: str = "dmis-lab/biobert-base-cased-v1.1"
    evidence_weight: dict = field(default_factory=lambda: {"high": 1.0, "medium": 0.7, "low": 0.4})

    # Tri-critic committee (Sec. 2.2)
    dilation: int = 5                         # 5x5 kernel for error and shield masks
    tau_radiologist: float = 0.85
    tau_feature: float = 0.30
    shield_overlap_stop: float = 0.30
    failsafe_beta: float = 0.7
    failsafe_dice: float = 0.75
    failsafe_patience: int = 2
    radimagenet_weights: str | None = None    # path to RadImageNet ResNet50 weights; ImageNet weights otherwise

    # Targeted refinement controller (Sec. 2.3)
    max_rounds: int = 5
    tau_anatomist: float = 0.90
    sigma0: float = 0.3
    sigma_step: float = 0.1
