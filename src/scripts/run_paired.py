"""Paired BreastMammo and DenseMammo evaluation with the published Mammo-FM encoder."""

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

SRC = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SRC), str(SRC / "codebase")]

from mammofm import MammoFM
from mammofm._registry import ENCODER
from mammofm.api import _prompts
from codebase.downstream_weights import PAIRED_MANIFEST_SHA256, resolve_weight
from paired_mammo.common import file_digest, fingerprint, read_json, save_json, seed_everything
from paired_mammo.data import ImageConfig, fold_rows, load_manifest, prepare
from paired_mammo.evaluate import (
    aggregate, extract_features, linear_probe, predict, predict_probes, save_fold,
)
from paired_mammo.model import ImageClassifier, load_fine_tuned
from paired_mammo.train import TrainConfig, fine_tune


DATASETS = {"breastmammo": "BreastMammo", "densemammo": "DenseMammo"}
WEIGHTS = {"lp": "linear_probe_mammo_FM_image_encoder", "ft": "fullfinetune_mammo_FM_image_encoder"}


def evaluation_weights(args, manifest, store):
    """Use each checkpoint only on the patient split on which it was evaluated."""
    if args.weights is None:
        cohort = {k: manifest[k] for k in ("dataset", "rows", "patient_folds", "endpoints")}
        if fingerprint(cohort) != PAIRED_MANIFEST_SHA256[args.dataset]:
            raise ValueError("The released models require the original patient folds and labels. "
                             "Run prepare with the source workbooks or supply your own --weights.")
    prefix = f"{WEIGHTS[args.mode]}/{DATASETS[args.dataset]}"
    names = ["best.pt"] if args.mode == "ft" else [f"{name}_probe.npz" for name in manifest["endpoints"]]
    weights = {}
    for fold in range(5):
        for name in names:
            relative = f"fold_{fold}/{name}"
            weights[relative] = (args.weights / relative if args.weights is not None
                                 else resolve_weight(store, f"{prefix}/{relative}"))
    return weights


def prompt_sets(manifest):
    prompts = read_json(SRC / "codebase/paired_mammo/prompts.json")
    prompts["mass"] = _prompts()["mass"]
    return {name: prompts[name] for name in manifest["endpoints"]}


@torch.inference_mode()
def zero_shot(client, features, prompts, manifest):
    clip = client._get_clip()
    images = F.normalize(clip.image_projection(torch.from_numpy(features).to(client.device)), dim=1)
    probabilities = {}
    for name, classes in manifest["endpoints"].items():
        labels = ("negative", "positive") if classes == 2 else ("A", "B", "C", "D")
        prototypes = []
        for label in labels:
            text = client.text_embeddings(prompts[name][label])
            prototypes.append(torch.from_numpy(text).to(client.device).mean(dim=0))
        similarities = images @ F.normalize(torch.stack(prototypes), dim=1).T
        values = similarities.softmax(dim=1).cpu().numpy()
        missing = [row["labels"].get(name) is None for row in manifest["rows"]]
        values[missing] = np.nan
        probabilities[name] = values
    return probabilities


def bind_run(output, config):
    output.mkdir(parents=True, exist_ok=True)
    path = output / "config.json"
    if path.exists():
        if read_json(path) != config:
            raise ValueError("Different inputs or settings. Choose a fresh output directory.")
    else:
        if any(output.iterdir()):
            raise ValueError("Use an empty directory for new runs")
        save_json(path, config)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Use prepare once with the original annotation workbooks. Reuse that manifest "
               "for zs, lp and ft, with a separate output directory for each. Evaluation "
               "downloads the selected weights from batmanLab/Mammo-FM by default.",
    )
    parser.add_argument("mode", choices=("prepare", "zs", "lp", "ft"))
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--images", type=Path, required=True, help="PNG folder containing Benign/ and Malign/")
    parser.add_argument("--manifest", type=Path, required=True, help="Portable JSON with patient folds")
    parser.add_argument("--labels", type=Path, help="Folder with Benign_Cases.xlsx and Malign_Cases.xlsx for prepare")
    parser.add_argument("--model-dir", type=Path, help="Local mirror of batmanLab/Mammo-FM")
    parser.add_argument("--weights", type=Path, help="Override LP/FT directory containing fold_0 ... fold_4")
    parser.add_argument("--output", type=Path, help="Directory for predictions and metrics")
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None, help="Default auto-selects CUDA or CPU")
    parser.add_argument("--local-files-only", action="store_true", help="Disable checkpoint downloads")
    parser.add_argument("--train", action="store_true", help="Explicitly train new probes or fine-tune the encoder")
    parser.add_argument("--fold", type=int, choices=range(5), help="One FT training fold. Evaluation uses all five.")
    args = parser.parse_args()
    if args.train and (args.mode not in WEIGHTS or args.weights):
        parser.error("--train requires lp or ft and cannot be combined with --weights")
    if (args.mode == "ft" and args.train) != (args.fold is not None):
        parser.error("--fold is required only for ft --train")
    if args.mode == "prepare":
        if not args.labels:
            parser.error("Specify --labels for prepare")
    elif not args.output:
        parser.error("Specify --output for evaluation or training")
    if args.mode not in WEIGHTS and args.weights:
        parser.error("--weights applies to lp and ft only")
    return args


def main():
    args = parse_args()
    if args.mode == "prepare":
        manifest = prepare(args.dataset, args.images, args.manifest, label_root=args.labels)
        print(args.dataset, len(manifest["patient_folds"]), manifest["endpoints"])
        return

    manifest = load_manifest(args.manifest, args.dataset, args.images)
    images, train = ImageConfig(), TrainConfig()
    output = args.output
    client = MammoFM(device=args.device, model_dir=args.model_dir, local_files_only=args.local_files_only)
    config = dict(mode=args.mode, dataset=args.dataset, manifest_sha256=fingerprint(manifest), images=asdict(images))
    if args.mode != "ft" or args.train:
        config["checkpoint_sha256"] = ENCODER["sha256"]
    if args.mode == "zs":
        config["prompts"] = prompt_sets(manifest)
    elif args.train:
        config["train"] = asdict(train)
    else:
        weights = evaluation_weights(args, manifest, client.store)
        config["weights_sha256"] = {key: file_digest(path) for key, path in weights.items()}

    bind_run(output, config)
    seed_everything(train.seed + (args.fold or 0))
    if args.mode != "ft" or args.train:
        base = client._get_clip() if args.mode == "zs" else client._get_encoder()
        encoder = base.image_encoder
        model = ImageClassifier(encoder, encoder.out_dim, manifest["endpoints"], fine_tune=args.mode == "ft")
        model.to(client.device)
        if args.mode != "ft":
            features = extract_features(model, manifest, images, output)

    if args.train:
        if args.mode == "ft":
            complete = fine_tune(model, manifest, args.fold, images, output, train)
        else:
            complete = linear_probe(features, manifest, output)
        if not complete:
            raise RuntimeError("Training paused before completing the held-out evaluation")
    else:
        if args.mode == "zs":
            scores = zero_shot(client, features, config["prompts"], manifest)
        for fold in range(5):
            indices = fold_rows(manifest["rows"], manifest["patient_folds"], fold)["test"]
            if args.mode == "ft":
                model = load_fine_tuned(weights[f"fold_{fold}/best.pt"], manifest["endpoints"], client.device)
                predictions = predict(model, manifest, indices, images)
            elif args.mode == "lp":
                probes = {name: weights[f"fold_{fold}/{name}_probe.npz"] for name in manifest["endpoints"]}
                predictions = predict_probes(probes, features, manifest, indices)
            else:
                predictions = {name: values[indices] for name, values in scores.items()}
            save_fold(manifest, output, fold, indices, predictions)

    results = aggregate(manifest, output)
    if results is not None:
        print(results, flush=True)
    elif not args.train or args.mode != "ft":
        raise RuntimeError("Missing fold predictions")


if __name__ == "__main__":
    main()
