"""Command line: synthesize one slice, or evaluate a folder of BraTS cases.

    python -m medrag_sca.cli synthesize --source BraTS-GLI-00000-000-t1n.nii.gz --seg BraTS-GLI-00000-000-seg.nii.gz \
        --source-mod t1n --target-mod t2w --slice 77 --knowledge-base guidelines.jsonl --lookup-table constraints.yaml \
        --out outputs/case0
    python -m medrag_sca.cli evaluate --data BraTS2024/test --source-mod t1n --target-mod t2w \
        --knowledge-base guidelines.jsonl --lookup-table constraints.yaml --out outputs/eval
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .config import Config
from .io import load_label, load_slice, psnr, save_png, ssim
from .pipeline import MedRAGSCA


def summary(result) -> dict:
    return dict(pas=result.pas, stop_reason=result.stop_reason, reduced_confidence=result.reduced_confidence,
                rounds=len(result.history), protocol=[asdict(c) for c in result.graph],
                documents=[d.id for d in result.documents], history=result.history)


def synthesize(args, agent: MedRAGSCA) -> None:
    source = load_slice(args.source, args.slice)
    seg = load_label(args.seg, args.slice) if args.seg else None
    result = agent(source, args.source_mod, args.target_mod, args.pathology, seg)
    out = Path(args.out)
    save_png(source, out / "source.png")
    save_png(result.image, out / "synthesized.png")
    np.save(out / "synthesized.npy", result.image)
    (out / "report.json").write_text(json.dumps(summary(result), indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PAS {result.pas:.3f}, stopped: {result.stop_reason}, rounds: {len(result.history)} -> {out}")


def evaluate(args, agent: MedRAGSCA) -> None:
    """Each case folder holds <case>-<mod>.nii.gz files (BraTS naming) and <case>-seg.nii.gz."""
    rows = []
    for case in sorted(p for p in Path(args.data).iterdir() if p.is_dir())[: args.limit]:
        find = lambda mod: next(case.glob(f"*-{mod}.nii*"))
        source = load_slice(find(args.source_mod), args.slice)
        target = load_slice(find(args.target_mod), args.slice)
        seg = load_label(find("seg"), args.slice)
        result = agent(source, args.source_mod, args.target_mod, args.pathology, seg)
        rows.append(dict(case=case.name, psnr=psnr(result.image, target), ssim=ssim(result.image, target),
                         pas=result.pas, stop_reason=result.stop_reason, rounds=len(result.history),
                         reduced_confidence=result.reduced_confidence))
        save_png(result.image, Path(args.out) / f"{case.name}.png")
        print(rows[-1])
    means = {k: float(np.mean([r[k] for r in rows])) for k in ("psnr", "ssim", "pas")} if rows else {}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "metrics.json").write_text(json.dumps(dict(mean=means, cases=rows), indent=2), encoding="utf-8")
    print("mean", means)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("synthesize", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("--source-mod", required=True, help="t1n | t1c | t2w | t2f")
        p.add_argument("--target-mod", required=True)
        p.add_argument("--pathology", default="glioma")
        p.add_argument("--slice", type=int, default=None)
        p.add_argument("--out", required=True)
        p.add_argument("--claude-model", default=Config.claude_model)
        p.add_argument("--image-model", default=Config.image_model)
        p.add_argument("--knowledge-base", required=True, help="guideline statements (.jsonl)")
        p.add_argument("--lookup-table", default=None, help="tissue-pair ratio calibration table (.yaml)")
        p.add_argument("--embedder", default="tfidf", choices=["tfidf", "biobert"])
        p.add_argument("--max-rounds", type=int, default=Config.max_rounds)
    s = sub.choices["synthesize"]
    s.add_argument("--source", required=True)
    s.add_argument("--seg", default=None)
    e = sub.choices["evaluate"]
    e.add_argument("--data", required=True)
    e.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg = Config(claude_model=args.claude_model, image_model=args.image_model, embedder=args.embedder,
                 knowledge_base=args.knowledge_base, lookup_table=args.lookup_table, max_rounds=args.max_rounds)
    agent = MedRAGSCA(cfg)
    (synthesize if args.cmd == "synthesize" else evaluate)(args, agent)


if __name__ == "__main__":
    main()
