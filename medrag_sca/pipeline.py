"""MedRAG-SCA: the Retrieve-Verify-Refine loop (Fig. 1, Sec. 2.3)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from .config import Config
from .critics import Anatomist, Diagnostician, GeometricFailsafe, Radiologist
from .knowledge import Document, GuidelineRetriever
from .protocol import Constraint, ProtocolConsultant, protocol_prompt
from .tissue import tissue_masks


@dataclass
class Result:
    image: np.ndarray
    graph: list[Constraint]
    documents: list[Document]
    pas: float                       # Eq. 3 on the full protocol graph with source masks
    stop_reason: str
    reduced_confidence: bool         # geometric fail-safe suspended the protocol constraints
    history: list[dict] = field(default_factory=list)


class MedRAGSCA:
    def __init__(self, cfg: Config | None = None, claude=None, image_model=None, retriever=None, diagnostician=None):
        from .claude import ClaudeJSON
        from .generator import ImageModel

        self.cfg = cfg = cfg or Config()
        self.claude = claude or ClaudeJSON(cfg.claude_model, cfg.claude_effort)
        self.image_model = image_model or ImageModel(cfg.image_model, cfg.image_size)
        retriever = retriever or GuidelineRetriever(cfg.knowledge_base, cfg.embedder, cfg.biobert_name)
        self.consultant = ProtocolConsultant(retriever, cfg.lookup_table, self.claude, cfg.top_k)
        self.anatomist = Anatomist(cfg.evidence_weight, cfg.dilation)
        self.radiologist = Radiologist(self.claude)
        self.diagnostician = diagnostician or Diagnostician(cfg.tau_feature, cfg.dilation, cfg.radimagenet_weights)

    def refine_prompt(self, target_mod: str, violated: list[Constraint], issues: list[str], k: int) -> str:
        sigma = self.cfg.sigma0 + self.cfg.sigma_step * k / self.cfg.max_rounds
        strength = "gently adjust" if sigma < 0.35 else "clearly correct" if sigma < 0.38 else "firmly correct"
        lines = [f"This is a synthesized {target_mod} brain MRI slice. Inside the transparent region only, "
                 f"{strength} the tissue signal so that it meets the {target_mod} protocol. Keep anatomy, "
                 f"edges and texture continuous with the surrounding image. Grayscale, no text."]
        lines += [f"- required: {c.prompt()}" for c in violated]
        lines += [f"- reviewer: {issue}" for issue in issues[:5]]
        return "\n".join(lines)

    def __call__(self, source: np.ndarray, source_mod: str, target_mod: str, pathology: str = "glioma",
                 seg: np.ndarray | None = None) -> Result:
        cfg = self.cfg
        brain = ndimage.binary_fill_holes(source > 1e-3)

        # Retrieve: protocol graph G from the guideline consultant
        graph, docs = self.consultant(source_mod, target_mod, pathology)
        masks = tissue_masks(source, source_mod, seg)

        image = self.image_model.synthesize(source, protocol_prompt(source_mod, target_mod, pathology, graph)) * brain
        failsafe = GeometricFailsafe(masks, target_mod, seg, cfg.failsafe_beta, cfg.failsafe_dice, cfg.failsafe_patience)
        shield = self.diagnostician.shield(source, image, masks)
        history, stop = [], "max_rounds"

        for k in range(cfg.max_rounds + 1):
            # Verify: tri-critic committee on the current candidate
            unstable = failsafe.update(image)
            active = [] if failsafe.suspended else graph
            anat = self.anatomist(image, active, failsafe.masks(masks), unstable)
            description = f"{target_mod} brain MRI, {pathology}.\n" + "\n".join(f"- {c.prompt()}" for c in active)
            s_r, issues = self.radiologist(image, target_mod, description)
            shield |= self.diagnostician.feature_drift(source, image)        # shield expansion
            s_c = self.diagnostician.overlap(shield, anat.error_map)
            history.append(dict(round=k, s_A=anat.score, s_R=s_r, s_C=s_c, ratios=anat.ratios,
                                violated=[f"{c.a}/{c.b}" for c in anat.violated], unstable=sorted(unstable),
                                suspended=failsafe.suspended, issues=issues))
            if anat.score >= cfg.tau_anatomist and s_r >= cfg.tau_radiologist:
                stop = "converged"
                break
            if s_c > cfg.shield_overlap_stop:
                stop = "pathology_risk"
                break
            target = anat.error_map & ~shield & brain
            if not target.any():
                stop = "nothing_to_refine"
                break
            if k == cfg.max_rounds:
                break

            # Refine: inpaint protocol-violating, non-pathological pixels only
            image = self.image_model.inpaint(image, target, self.refine_prompt(target_mod, anat.violated, issues, k)) * brain

        pas = self.anatomist(image, graph, masks).score
        return Result(image, graph, docs, pas, stop, failsafe.suspended, history)
