"""Source-anchored tri-critic committee and geometric fail-safe (Sec. 2.2)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .claude import png_block
from .protocol import Constraint
from .tissue import dice, dilate, tissue_masks

NORMAL = ("CSF", "WM", "GM")


@dataclass
class AnatomistReport:
    score: float
    error_map: np.ndarray
    ratios: dict = field(default_factory=dict)
    violated: list = field(default_factory=list)


class Anatomist:
    """Checks every tissue-pair ratio of G on the synthesized image, using source-derived masks (Eq. 3)."""

    def __init__(self, weights: dict, dilation: int = 5):
        self.weights, self.dilation = weights, dilation

    def __call__(self, image: np.ndarray, graph: list[Constraint], masks: dict, unstable: set = frozenset()) -> AnatomistReport:
        error = np.zeros(image.shape, bool)
        total = bad = 0.0
        ratios, violated = {}, []
        for c in graph:
            if c.a not in NORMAL or c.b not in NORMAL or {c.a, c.b} & unstable:
                continue
            ma, mb = masks[c.a], masks[c.b]
            if not ma.any() or not mb.any() or image[mb].mean() <= 0:
                continue
            r = float(image[ma].mean() / image[mb].mean())
            w = self.weights[c.level]
            ratios[f"{c.a}/{c.b}"] = r
            total += w
            if not c.ratio_ok(r):
                bad += w
                violated.append(c)
                error |= dilate(ma | mb, self.dilation)
        return AnatomistReport(1.0 - bad / total if total else 1.0, error, ratios, violated)


RADIOLOGIST_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number", "description": "0 to 1"},
        "issues": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["score", "issues"],
    "additionalProperties": False,
}

RADIOLOGIST_SYSTEM = """You are a neuroradiologist auditing a synthesized brain MRI slice.
Judge only global modality fidelity: does the image look like a genuine acquisition of the
requested sequence, with the tissue contrast the protocol describes? Return a score in [0, 1]
(0.9 or above: indistinguishable from a real acquisition of this sequence; around 0.7: the
wrong contrast in some tissues; below 0.5: a different sequence) and list concrete issues."""


class Radiologist:
    """Global modality fidelity scored by Claude Opus 4.6 against the protocol-enhanced description (Eq. 5)."""

    def __init__(self, claude):
        self.claude = claude

    def __call__(self, image: np.ndarray, target_mod: str, description: str) -> tuple[float, list[str]]:
        content = [png_block(image), {"type": "text", "text": f"Requested sequence: {target_mod}\n\n{description}"}]
        out = self.claude(RADIOLOGIST_SYSTEM, content, RADIOLOGIST_SCHEMA)
        return float(np.clip(out["score"], 0.0, 1.0)), list(out["issues"])


class FeatureExtractor:
    """ResNet50 layer-4 features (RadImageNet weights when given, ImageNet otherwise), unit-normalized per position."""

    def __init__(self, weights: str | None = None):
        import torch
        import torchvision

        self.torch = torch
        net = torchvision.models.resnet50(weights=None if weights else "IMAGENET1K_V2")
        if weights:
            state = torch.load(weights, map_location="cpu")
            net.load_state_dict(state.get("state_dict", state), strict=False)
        self.body = torch.nn.Sequential(*list(net.children())[:-2]).eval()

    def __call__(self, image: np.ndarray) -> np.ndarray:
        torch = self.torch
        x = torch.from_numpy(image.astype(np.float32))[None, None].repeat(1, 3, 1, 1)
        with torch.no_grad():
            f = self.body(x)
            f = torch.nn.functional.interpolate(f, size=image.shape, mode="bilinear", align_corners=False)[0]
        f = f / (f.norm(dim=0, keepdim=True) + 1e-8)
        return f.numpy()


class Diagnostician:
    """Pathology shield: dilated tumor masks plus pixels whose deep features moved too far from the source (Eqs. 6-7)."""

    def __init__(self, tau_feature: float = 0.3, dilation: int = 5, weights: str | None = None):
        self.tau, self.dilation = tau_feature, dilation
        try:
            self.features = FeatureExtractor(weights)
        except ImportError:
            self.features = None
        self._source_cache = None

    def feature_drift(self, source: np.ndarray, image: np.ndarray) -> np.ndarray:
        if self.features is None:
            return np.zeros(image.shape, bool)
        if self._source_cache is None or self._source_cache[0] is not source:
            self._source_cache = (source, self.features(source))
        dist = np.linalg.norm(self._source_cache[1] - self.features(image), axis=0)
        return (dist > self.tau) & (source > 1e-3)

    def shield(self, source: np.ndarray, image: np.ndarray, masks: dict) -> np.ndarray:
        return dilate(masks["Core"] | masks["Edema"], self.dilation) | self.feature_drift(source, image)

    @staticmethod
    def overlap(shield: np.ndarray, error: np.ndarray) -> float:
        return float((shield & error).sum() / error.sum()) if error.any() else 0.0


class GeometricFailsafe:
    """Iterative confidence fusion of source and candidate masks (Eq. 4) with a mismatch flag per region."""

    def __init__(self, masks: dict, target_mod: str, seg=None, beta: float = 0.7, min_dice: float = 0.75, patience: int = 2):
        self.soft = {r: masks[r].astype(float) for r in NORMAL}
        self.target_mod, self.seg = target_mod, seg
        self.beta, self.min_dice, self.patience = beta, min_dice, patience
        self.streak = {r: 0 for r in NORMAL}

    def update(self, image: np.ndarray) -> set:
        candidate = tissue_masks(image, self.target_mod, self.seg)
        unstable = set()
        for r in NORMAL:
            old = self.soft[r] > 0.5
            self.soft[r] = self.beta * self.soft[r] + (1 - self.beta) * candidate[r]
            if dice(self.soft[r] > 0.5, old) < self.min_dice:
                unstable.add(r)
                self.streak[r] += 1
            else:
                self.streak[r] = 0
        return unstable

    @property
    def suspended(self) -> bool:
        """True once a region stayed unstable for `patience` rounds: protocol constraints are then suspended."""
        return any(s >= self.patience for s in self.streak.values())

    def masks(self, base: dict) -> dict:
        out = dict(base)
        out.update({r: self.soft[r] > 0.5 for r in NORMAL})
        return out
