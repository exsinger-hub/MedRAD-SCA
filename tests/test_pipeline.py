"""Offline test of the full loop on a synthetic phantom, with stand-ins for both APIs."""
import json

import numpy as np

from medrag_sca import Config, MedRAGSCA
from medrag_sca.protocol import Constraint, merge
from medrag_sca.tissue import tissue_masks


def phantom(csf=0.2, gm=0.45, wm=0.6, size=128):
    """Concentric brain: WM core, GM ring, CSF ventricles, and a small tumor."""
    yy, xx = np.mgrid[:size, :size] - size / 2
    r = np.hypot(yy, xx)
    img = np.zeros((size, size), np.float32)
    img[r < 50] = gm
    img[r < 38] = wm
    img[(np.abs(xx) < 6) & (np.abs(yy) < 14)] = csf
    seg = np.zeros((size, size), np.uint8)
    seg[np.hypot(yy - 20, xx - 20) < 5] = 3
    seg[(np.hypot(yy - 20, xx - 20) >= 5) & (np.hypot(yy - 20, xx - 20) < 8)] = 2
    rng = np.random.default_rng(0)
    return np.clip(img + rng.normal(0, 0.01, img.shape) * (img > 0), 0, 1).astype(np.float32), seg


class FakeImageModel:
    """First synthesis violates the T2w CSF/WM range; each inpainting moves the masked pixels to T2w contrast."""

    def synthesize(self, source, prompt):
        out, _ = phantom(csf=0.6, gm=0.35, wm=0.3)
        return out

    def inpaint(self, image, mask, prompt):
        good, _ = phantom(csf=0.95, gm=0.32, wm=0.25)
        return np.where(mask, good, image)


class FakeClaude:
    def __call__(self, system, content, schema):
        if "constraints" in schema["properties"]:
            return {"constraints": [{"doc_id": "acr-t2-01", "a": "CSF", "b": "WM", "lo": 3.0, "hi": 4.5,
                                     "statement": "CSF markedly hyperintense"}]}
        return {"score": 0.9, "issues": []}


class NoFeatures:
    def shield(self, source, image, masks):
        return masks["Core"] | masks["Edema"]

    def feature_drift(self, source, image):
        return np.zeros(image.shape, bool)

    overlap = staticmethod(lambda s, e: float((s & e).sum() / e.sum()) if e.any() else 0.0)


def test_masks_follow_contrast():
    img, seg = phantom()
    m = tissue_masks(img, "t1n", seg)
    assert img[m["CSF"]].mean() < img[m["GM"]].mean() < img[m["WM"]].mean()
    assert m["Core"].any() and m["Edema"].any()


def test_merge_intersects_by_credibility():
    g = merge([Constraint("CSF", "WM", 3.0, 4.5, "medium", "NIH", ""), Constraint("CSF", "WM", 3.5, 4.2, "high", "ACR", ""),
               Constraint("CSF", "WM", 5.0, 6.0, "low", "MedlinePlus", "")])
    assert len(g) == 1 and (g[0].lo, g[0].hi, g[0].source) == (3.5, 4.2, "ACR")


def write_inputs(folder):
    kb = folder / "guidelines.jsonl"
    kb.write_text(json.dumps({"id": "acr-t2-01", "text": "CSF is markedly hyperintense to white matter on T2-weighted images.",
                              "modality": ["t2w"], "anatomy": "brain", "pathology": ["any"], "source": "ACR"}) + "\n")
    table = folder / "constraints.yaml"
    table.write_text("t2w:\n"
                     "  - {a: CSF, b: WM, lo: 3.5, hi: 4.2, source: ACR, statement: CSF markedly hyperintense}\n"
                     "  - {a: GM, b: WM, lo: 1.1, hi: 1.4, source: NIH, statement: GM mildly hyperintense}\n")
    return kb, table


def test_loop_repairs_protocol_violation(tmp_path):
    source, seg = phantom()
    kb, table = write_inputs(tmp_path)
    agent = MedRAGSCA(Config(knowledge_base=kb, lookup_table=table), claude=FakeClaude(), image_model=FakeImageModel(),
                      diagnostician=NoFeatures())
    result = agent(source, "t1n", "t2w", "glioma", seg)
    assert result.history[0]["s_A"] < 0.9
    assert result.stop_reason == "converged" and result.pas >= 0.9
    assert 1 <= len(result.history) <= 6
