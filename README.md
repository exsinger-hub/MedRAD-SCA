# MedRAG-SCA

**A Retrieval-Augmented Self-Correcting Agent for Clinically Compliant Cross-Modality MRI Synthesis** (MICCAI 2026)

MedRAG-SCA synthesizes a missing brain MRI sequence (e.g. T1n → T2w) and enforces the imaging protocol of the target sequence through a **Retrieve → Verify → Refine** loop:

1. **Retrieve.** A protocol-aware guideline consultant retrieves protocol statements for the target sequence. **Claude Opus 4.6** turns them into checkable intensity-ratio ranges, the protocol graph *G*.
2. **Generate.** **gpt-image-2** translates the source slice into the target contrast, conditioned on *G*.
3. **Verify.** A tri-critic committee checks the candidate against masks derived from the source image:
   - the **Anatomist** checks every tissue-pair ratio and localizes violations;
   - the **Radiologist** (Claude Opus 4.6 vision) scores global modality fidelity;
   - the **Diagnostician** builds a shield around the pathology.
4. **Refine.** gpt-image-2 inpaints only the violating, non-pathological pixels. The loop repeats until the critics pass or the pathology would be touched.

A **Geometric Fail-safe** suspends the intensity constraints when the anatomy of the candidate and of the source diverge, for example in large edema. This preserves pathological geometry and flags the result for review.

## Install

```bash
git clone https://github.com/exsinger-hub/MedRAG-SCA.git
cd MedRAG-SCA
pip install -r requirements.txt
export ANTHROPIC_API_KEY=...   # Claude Opus 4.6
export OPENAI_API_KEY=...      # gpt-image-2
```

`torch`/`torchvision` (Diagnostician deep features) and `transformers` (BioBERT retrieval) are optional. Without torch, the pathology shield uses the tumor masks only.

## Quick start

One slice:

```bash
python -m medrag_sca.cli synthesize \
    --source BraTS-GLI-00000-000-t1n.nii.gz --seg BraTS-GLI-00000-000-seg.nii.gz \
    --source-mod t1n --target-mod t2w --pathology glioma --slice 77 \
    --knowledge-base guidelines.jsonl --lookup-table constraints.yaml --out outputs/case0
```

`guidelines.jsonl` and `constraints.yaml` are your knowledge base and calibration table; see [Protocol inputs](#protocol-inputs).

This writes:
- `source.png`
- `synthesized.png` / `.npy`
- `report.json`, which holds the protocol graph, the retrieved documents, the per-round critic scores, the stop reason and PAS.

A folder of BraTS cases, with PSNR, SSIM and PAS against the real target sequence:

```bash
python -m medrag_sca.cli evaluate --data BraTS2024/val --source-mod t2f --target-mod t1c \
    --knowledge-base guidelines.jsonl --lookup-table constraints.yaml --out outputs/eval --limit 20
```

From Python:

```python
from medrag_sca import MedRAGSCA, Config
from medrag_sca.io import load_slice, load_label

source = load_slice("case-t1n.nii.gz", 77)
seg = load_label("case-seg.nii.gz", 77)
agent = MedRAGSCA(Config(claude_model="claude-opus-4-6", image_model="gpt-image-2",
                         knowledge_base="guidelines.jsonl", lookup_table="constraints.yaml"))
result = agent(source, "t1n", "t2w", pathology="glioma", seg=seg)
print(result.pas, result.stop_reason, result.history[-1])
```

Sequences: `t1n`, `t1c`, `t2w`, `t2f` (BraTS naming). Pathology: `glioma`, `meningioma`, `metastasis`.

## Code map

| Paper | Code | What it does |
|:--|:--|:--|
| Sec. 2.1 knowledge base, two-stage retrieval | `knowledge.py` | Metadata filter (target sequence, pathology), then top-k = 5 by cosine similarity. Embeddings are TF-IDF, or BioBERT with `--embedder biobert`. Results are ordered ACR > NIH > MedlinePlus |
| Sec. 2.1 constraint extraction | `protocol.py` | Claude Opus 4.6 maps each statement to a tissue-pair ratio range (JSON schema output), calibrated by the lookup table. Ranges are merged by source credibility (range intersection) into *G* = {(a, b, τ⁻, τ⁺, c)} |
| Eq. 1 protocol conditioning | `protocol.protocol_prompt` | The base prompt plus one line per constraint of *G* |
| Eq. 2 hinge protocol loss | `protocol.hinge_loss` | Σ max(0, τ⁻ − r) + max(0, r − τ⁺) on region means |
| Anatomist, Eq. 3 | `critics.Anatomist` | Ratios r_ab = μ_a/μ_b on the candidate, using source masks of normal tissue. Violated pairs give a 5×5-dilated error map M_error; s_A is weighted by evidence level (1.0 / 0.7 / 0.4) |
| Source masks {CSF, WM, GM, Core, Edema} | `tissue.py` | Three-class Gaussian mixture on brain intensities, named by the contrast order of the source sequence. Core and edema come from BraTS labels. Any MedSAM wrapper with the same output can replace `tissue_masks` |
| Geometric Fail-safe, Eq. 4 | `critics.GeometricFailsafe` | m ← β m + (1 − β) seg(Î) with β = 0.7. A region with Dice < 0.75 is excluded; after 2 consecutive unstable rounds the constraints are suspended (`reduced_confidence`) |
| Radiologist, Eq. 5 | `critics.Radiologist` | Claude Opus 4.6 scores the image against the protocol-enhanced description; threshold τ_R = 0.85 |
| Diagnostician, Eqs. 6–7 | `critics.Diagnostician` | M_shield = Dilate(Core ∪ Edema) ∪ {‖f_src − f_Î‖ > 0.3}, with ResNet50 layer-4 features (`radimagenet_weights` loads RadImageNet weights). s_C = \|M_shield ∩ M_error\| / \|M_error\| |
| Sec. 2.3 refinement controller | `pipeline.MedRAGSCA` | At most 5 rounds. Stops on convergence (s_A ≥ 0.90 and s_R ≥ 0.85) or pathology risk (s_C > 0.30). Inpaints M_target = M_error \ M_shield with an evolved prompt (violated constraints, reviewer issues, strength from σ(k) = 0.3 + 0.1k/K). The shield expands after every round |
| Image model | `generator.ImageModel` | gpt-image-2 `images.edit`: image-to-image for the first synthesis, and a masked edit for refinement, after which unmasked pixels are copied back unchanged |

Each round costs one Claude call (Radiologist) and at most one gpt-image-2 edit; protocol extraction adds one Claude call per slice.

## Configuration

Every setting lives in `medrag_sca/config.py`, with the values from the paper: models, top-k, thresholds, dilation, β, number of rounds and σ schedule. Change the models with `--claude-model` / `--image-model`, or pass a `Config`. Both API clients read their keys from the environment.

## Protocol inputs

**Knowledge base** (`--knowledge-base`, JSON Lines): one guideline statement per line, from ACR, NIH or MedlinePlus documents.

```json
{"id": "acr-t2-01", "text": "On T2-weighted images CSF is markedly hyperintense to white matter.", "modality": ["t2w"], "anatomy": "brain", "pathology": ["any"], "source": "ACR"}
```

- `modality` and `pathology` drive the metadata filter; `"any"` matches every pathology.
- `source` sets the evidence level: ACR is high, NIH medium, MedlinePlus low.

**Lookup table** (`--lookup-table`, YAML): admissible ratios mean(a)/mean(b) of normal tissues per target sequence, on skull-stripped slices scaled to [0, 1]. The table also tells the consultant what words such as "markedly hyperintense" or "suppressed" mean numerically.

```yaml
t2w:
  - {a: CSF, b: WM, lo: 3.5, hi: 4.2, source: ACR, statement: "CSF markedly hyperintense relative to white matter"}
  - {a: GM, b: WM, lo: 1.1, hi: 1.4, source: NIH, statement: "gray matter mildly hyperintense relative to white matter"}
```

- Tissues are `CSF`, `WM` and `GM`.
- Rows in the table and constraints extracted from the knowledge base are merged by source credibility.
- T2w CSF/WM ∈ [3.5, 4.2] is the range used in the paper. Estimate the other rows from protocol-compliant reference scans of your site.

## Data

- [BraTS 2024](https://www.synapse.org/brats2024): 1,251 glioma cases with T1n, T1c, T2w, T2f and expert segmentations. Used for evaluation.
- [IXI](https://brain-development.org/ixi-dataset/): healthy subjects from three hospitals. Used for cross-dataset protocol transfer; IXI has no segmentation, so pass no `--seg`.

## Tests

```bash
pytest tests
```

The tests run the full loop offline, with stand-ins for both APIs: a candidate that violates the T2w protocol is repaired by targeted inpainting until the critics pass.

## Citation

```bibtex
@inproceedings{yuan2026medragsca,
  title     = {MedRAG-SCA: A Retrieval-Augmented Self-Correcting Agent for Clinically Compliant Cross-Modality MRI Synthesis},
  author    = {Yuan, Feng and Gao, Yifan and Li, Haoyue and Gao, Xin},
  booktitle = {Medical Image Computing and Computer Assisted Intervention (MICCAI)},
  year      = {2026}
}
```
