"""Generate a preliminary and classifier-grounded report for one four-view exam."""

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

from fetch import MODELS, base_path, checkpoint_path, load_weights
from infer import preliminary, restore
from model import enable_fast_kernels, load_decoder
from refine import refine

# Use this checkout's encoder and grounding implementation, independently of PyPI.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from mammofm._assets import AssetStore
from mammofm._reports import (
    GROUNDING_MODELS,
    REPORT_ENCODER,
    VIEW_ORDER,
    _grounding_findings,
    _load_views,
    _release_memory,
    _visual_embeddings,
)


def visual_inputs(views, store, device):
    paths = [Path(views[name]).expanduser().resolve(strict=True) for name in VIEW_ORDER]
    if len(set(paths)) != 4:
        raise ValueError("Supply four distinct image files from one examination.")
    tensors = _load_views(dict(zip(VIEW_ORDER, paths)))
    encoder = store.resolve(REPORT_ENCODER)
    classifiers = {k: store.resolve(v) for k, v in GROUNDING_MODELS.items()}
    maps = _visual_embeddings(tensors, encoder, device)
    _, evidence = _grounding_findings(tensors, classifiers, device)
    return maps, evidence


def report(views, variant, *, model_path=None, checkpoint=None, seed=0, fast_kernels=False):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Use a BF16-capable CUDA GPU for Qwen report generation.")
    device = torch.device("cuda:0")
    maps, evidence = visual_inputs(views, AssetStore(), device)
    path = base_path(variant, model_path)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    ck = load_weights(checkpoint or checkpoint_path(variant), variant, 2)
    decoder = load_decoder(variant, path, device)
    if fast_kernels:
        enable_fast_kernels()
    adapted = restore(decoder, ck)
    del ck, decoder
    draft = preliminary(adapted, tokenizer, maps, device)

    # Restore changed token embeddings and linear layers by reloading the clean decoder.
    del adapted, maps
    _release_memory(device)
    model = load_decoder(variant, path, device).eval()
    torch.manual_seed(seed)
    final = refine(model, tokenizer, draft, evidence)
    return {
        "generated_report": draft,
        "zero_shot_per_image": evidence,
        "final_generated_report_zs": final,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", required=True, choices=MODELS)
    for view in VIEW_ORDER:
        p.add_argument("--" + view, type=Path, required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--model-path", type=Path, help="Local snapshot from fetch.py")
    p.add_argument("--checkpoint", type=Path, help="Optional local Stage 2 file")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fast-kernels", action="store_true")
    args = p.parse_args()
    os.umask(0o077)
    if args.output.exists():
        p.error("Choose a new output file.")
    views = {k: getattr(args, k) for k in VIEW_ORDER}
    result = report(
        views,
        args.variant,
        model_path=args.model_path,
        checkpoint=args.checkpoint,
        seed=args.seed,
        fast_kernels=args.fast_kernels,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("Saved report to", args.output)


if __name__ == "__main__":
    main()
