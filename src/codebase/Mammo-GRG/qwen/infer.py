"""Generate Stage 2 reports from the four cached Mammo-FM feature maps per exam."""

import argparse
import csv
import os
import tempfile
from pathlib import Path

import torch
from transformers import AutoTokenizer

from data import _load_map, embedding_paths, generation_ids
from fetch import MODELS, base_path, checkpoint_path, load_weights
from model import MammoQwen, enable_fast_kernels, load_decoder


@torch.inference_mode()
def restore(lm, ck):
    model = MammoQwen(lm, ck["tokens"]).to(lm.device)
    model.restore(ck["state"])
    # Generated continuation tokens also need the tuned input embedding rows.
    weights = lm.get_input_embeddings().weight
    weights[torch.as_tensor(ck["tokens"], device=weights.device)] = model.token_rows.to(weights.dtype)
    return model.eval()


@torch.inference_mode()
def generate(model, ids, maps, eos, pad, limit=512):
    x, mask, _ = model.fuse(ids, torch.ones_like(ids, dtype=torch.bool), maps)
    return model.lm.generate(
        inputs_embeds=x,
        attention_mask=mask,
        do_sample=False,
        use_cache=True,
        max_new_tokens=limit,
        pad_token_id=pad,
        eos_token_id=eos,
    )


@torch.inference_mode()
def preliminary(model, tokenizer, maps, device, question="Generate a complete mammography report."):
    ids = generation_ids(tokenizer, "<report_generation> " + question)[None].to(device)
    maps = maps.to(device, dtype=torch.bfloat16)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        seq = generate(model, ids, maps, tokenizer.eos_token_id, tokenizer.pad_token_id)
    raw = tokenizer.decode(seq[0], skip_special_tokens=False)
    text = tokenizer.decode(seq[0], skip_special_tokens=True).strip()
    if "<think>" in raw or "</think>" in raw or not text:
        raise ValueError("Empty report or unexpected reasoning tokens.")
    return text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=MODELS)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--model-path", type=Path)
    p.add_argument("--fast-kernels", action="store_true")
    p.add_argument("--input-csv", type=Path, required=True)
    p.add_argument("--output-csv", type=Path, required=True)
    p.add_argument("--question", default="Generate a complete mammography report.")
    args = p.parse_args()
    if args.output_csv.exists():
        raise FileExistsError("Output exists")
    path = base_path(args.variant, args.model_path)
    ck = load_weights(args.checkpoint or checkpoint_path(args.variant), args.variant, 2)
    device = torch.device("cuda", 0)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = restore(load_decoder(args.variant, path, device), ck)
    del ck
    if args.fast_kernels:
        enable_fast_kernels()
    args.output_csv.parent.mkdir(exist_ok=True, parents=True)
    with (
        args.input_csv.open(encoding="utf-8-sig", newline="") as f,
        tempfile.NamedTemporaryFile(
            dir=args.output_csv.parent, mode="w", encoding="utf-8", newline=""
        ) as out,
    ):
        rows = csv.DictReader(f)
        fields = rows.fieldnames or []
        if "embeddings" not in fields or "generated_report" in fields:
            raise ValueError("Expected an embeddings column without generated_report")
        writer = csv.DictWriter(out, fieldnames=fields + ["generated_report"])
        writer.writeheader()
        count = 0
        for count, row in enumerate(rows, 1):
            paths = embedding_paths(row, args.features)
            maps = torch.stack([_load_map(p) for p in paths])[None]
            row["generated_report"] = preliminary(model, tokenizer, maps, device, args.question)
            writer.writerow(row)
        if not count:
            raise ValueError("Empty input")
        out.flush()
        os.link(out.name, args.output_csv)
        print("Reports written", count)


if __name__ == "__main__":
    main()
