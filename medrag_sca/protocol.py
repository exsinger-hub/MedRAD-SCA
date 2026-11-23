"""Protocol-aware guideline consultant (Sec. 2.1).

Claude Opus 4.6 reads the retrieved guideline statements and turns each qualitative
statement into a tissue-pair intensity-ratio range. The ranges are merged with the
lookup table by source credibility (ACR > NIH > MedlinePlus, range intersection),
giving the protocol graph G = {(a, b, tau_lo, tau_hi, c)}.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import yaml

from .knowledge import SOURCE_RANK, Document

TISSUES = ("CSF", "WM", "GM")
LEVEL = {"ACR": "high", "NIH": "medium", "MedlinePlus": "low"}


@dataclass
class Constraint:
    a: str
    b: str
    lo: float
    hi: float
    level: str          # high | medium | low
    source: str
    statement: str

    def ratio_ok(self, r: float) -> bool:
        return self.lo <= r <= self.hi

    def prompt(self) -> str:
        return f"{self.a}/{self.b} mean intensity ratio between {self.lo:g} and {self.hi:g} ({self.statement})"


EXTRACT_SCHEMA = {
    "type": "object",
    "properties": {
        "constraints": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "a": {"type": "string", "enum": list(TISSUES)},
                    "b": {"type": "string", "enum": list(TISSUES)},
                    "lo": {"type": "number"},
                    "hi": {"type": "number"},
                    "statement": {"type": "string"},
                },
                "required": ["doc_id", "a", "b", "lo", "hi", "statement"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["constraints"],
    "additionalProperties": False,
}

EXTRACT_SYSTEM = """You convert MRI protocol guidelines into verifiable pixel-space criteria.
For each guideline statement that describes the relative signal of two normal brain tissues
(CSF, WM, GM) in the target sequence, output the admissible range of the ratio
mean_intensity(a) / mean_intensity(b) on a skull-stripped image normalized to [0, 1].
Use the reference table as the calibration for what words such as "markedly hyperintense"
or "suppressed" mean numerically. Skip statements about pathology, artifacts or acquisition
parameters. Only use tissue pairs that a statement actually supports."""


def load_lookup(path) -> dict:
    if not path:
        return {}
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def merge(candidates: list[Constraint]) -> list[Constraint]:
    """One constraint per tissue pair: intersect ranges in credibility order, keep the stronger source on conflict."""
    merged = {}
    for c in sorted(candidates, key=lambda c: SOURCE_RANK.get(c.source, 3)):
        key = (c.a, c.b)
        if key not in merged:
            merged[key] = Constraint(**vars(c))
            continue
        m = merged[key]
        lo, hi = max(m.lo, c.lo), min(m.hi, c.hi)
        if lo <= hi:
            m.lo, m.hi = lo, hi
    return list(merged.values())


class ProtocolConsultant:
    def __init__(self, retriever, lookup_path, claude=None, top_k: int = 5):
        self.retriever, self.claude, self.top_k = retriever, claude, top_k
        self.lookup = load_lookup(lookup_path)

    def table(self, target_mod: str) -> list[Constraint]:
        rows = self.lookup.get(target_mod, [])
        return [Constraint(r["a"], r["b"], r["lo"], r["hi"], LEVEL[r["source"]], r["source"], r["statement"]) for r in rows]

    def extract(self, docs: list[Document], target_mod: str) -> list[Constraint]:
        if self.claude is None or not docs:
            return []
        table = "\n".join(f"- {c.prompt()}" for c in self.table(target_mod)) or "- (none)"
        listing = "\n".join(f"[{d.id}] ({d.source}) {d.text}" for d in docs)
        out = self.claude(EXTRACT_SYSTEM,
                          f"Target sequence: {target_mod}\n\nReference table:\n{table}\n\nGuidelines:\n{listing}",
                          EXTRACT_SCHEMA)
        by_id = {d.id: d for d in docs}
        result = []
        for c in out["constraints"]:
            doc = by_id.get(c["doc_id"])
            if doc is None or c["a"] == c["b"] or not 0 < c["lo"] <= c["hi"]:
                continue
            result.append(Constraint(c["a"], c["b"], float(c["lo"]), float(c["hi"]), LEVEL.get(doc.source, "low"),
                                     doc.source, c["statement"]))
        return result

    def __call__(self, source_mod: str, target_mod: str, pathology: str) -> tuple[list[Constraint], list[Document]]:
        docs = self.retriever.retrieve(source_mod, target_mod, pathology, self.top_k)
        graph = merge(self.table(target_mod) + self.extract(docs, target_mod))
        return graph, docs


def protocol_prompt(source_mod: str, target_mod: str, pathology: str, graph: list[Constraint]) -> str:
    """Text conditioning for the image model: base prompt plus one line per protocol constraint (Eq. 1)."""
    lines = [f"Translate this axial skull-stripped brain {source_mod} MRI slice into the {target_mod} contrast "
             f"of the same patient ({pathology}). Keep the anatomy, the head outline and every lesion exactly "
             f"where they are; change only the tissue contrast. Grayscale, no text, no annotations."]
    if graph:
        lines.append(f"Protocol requirements for {target_mod}:")
        lines += [f"- {c.prompt()}" for c in graph]
    return "\n".join(lines)


def hinge_loss(graph: list[Constraint], means: dict[str, float]) -> float:
    """Protocol hinge loss of Eq. 2 on region means; zero when every ratio is inside its range."""
    loss = 0.0
    for c in graph:
        if means.get(c.a) is None or not means.get(c.b):
            continue
        r = means[c.a] / means[c.b]
        loss += max(0.0, c.lo - r) + max(0.0, r - c.hi)
    return float(loss)


def region_means(image: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, float | None]:
    return {k: (float(image[m].mean()) if m.any() else None) for k, m in masks.items()}
