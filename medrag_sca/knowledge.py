"""Guideline knowledge base and two-stage retrieval (Sec. 2.1).

Stage 1 keeps documents whose metadata match the query (target modality, pathology).
Stage 2 ranks them by cosine similarity of text embeddings and returns the top k.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SOURCE_RANK = {"ACR": 0, "NIH": 1, "MedlinePlus": 2}


@dataclass
class Document:
    id: str
    text: str
    modality: list[str]
    anatomy: str
    pathology: list[str]
    source: str


def load_documents(path: Path) -> list[Document]:
    with open(path, encoding="utf-8") as f:
        return [Document(**json.loads(line)) for line in f if line.strip()]


class Embedder:
    """TF-IDF by default; BioBERT mean-pooled embeddings when requested."""

    def __init__(self, kind: str = "tfidf", model_name: str = "dmis-lab/biobert-base-cased-v1.1"):
        self.kind, self.model_name = kind, model_name

    def fit(self, texts: list[str]) -> np.ndarray:
        if self.kind == "biobert":
            from transformers import AutoModel, AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name).eval()
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(texts)
        return self.encode(texts)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.kind == "biobert":
            import torch
            batch = self.tok(texts, padding=True, truncation=True, max_length=256, return_tensors="pt")
            with torch.no_grad():
                hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            emb = ((hidden * mask).sum(1) / mask.sum(1)).numpy()
        else:
            emb = self.vec.transform(texts).toarray()
        return emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)


class GuidelineRetriever:
    def __init__(self, path: Path | None, embedder: str = "tfidf", biobert_name: str = "dmis-lab/biobert-base-cased-v1.1"):
        self.docs = load_documents(path) if path else []
        self.embedder = Embedder(embedder, biobert_name)
        self.matrix = self.embedder.fit([d.text for d in self.docs]) if self.docs else None

    def retrieve(self, source_mod: str, target_mod: str, pathology: str, k: int = 5) -> list[Document]:
        """Metadata filter on the target modality and pathology, then top-k by cosine similarity."""
        if not self.docs:
            return []
        target, path = target_mod.lower(), pathology.lower()
        keep = [i for i, d in enumerate(self.docs)
                if target in [m.lower() for m in d.modality]
                and (path in [p.lower() for p in d.pathology] or "any" in d.pathology)]
        if not keep:
            keep = [i for i, d in enumerate(self.docs) if target in [m.lower() for m in d.modality]]
        if not keep:
            return []
        query = f"{target_mod} brain MRI synthesized from {source_mod}, {pathology}: tissue contrast and signal intensity"
        scores = self.matrix[keep] @ self.embedder.encode([query])[0]
        order = np.argsort(-scores, kind="stable")[:k]
        return sorted((self.docs[keep[i]] for i in order), key=lambda d: SOURCE_RANK.get(d.source, 3))
