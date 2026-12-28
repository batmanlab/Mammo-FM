"""Mammo-FM mass localization with VersaMammo-style U-Net or Faster R-CNN/FPN."""
import argparse
import json
import os
from pathlib import Path
import random
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.ops import box_iou, nms

if __package__ in (None, "", "src.codebase.localization"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from codebase.localization.data import (
    SHAPE, LocalizationDataset, artifact_sha256, collate, image_tensor, read_image,
    read_manifest, seed_worker, split_summary,
)
from codebase.localization.models import (
    FREEZE_MODES, REFERENCE_COMMIT, build_detection, build_segmentation, load_localizer,
)
from codebase.downstream_weights import resolve_weight

MASK_THRESHOLD = 127.0 / 255.0


def segmentation_loss(prediction, target):
    intersection = (prediction * target).sum()
    dice = (2 * intersection + 1e-6) / (prediction.sum() + target.sum() + 1e-6)
    return F.binary_cross_entropy(prediction, target) + 1 - dice


def dice_per_image(prediction, target):
    if not torch.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite segmentation predictions")
    predicted, truth = prediction > MASK_THRESHOLD, target > 0.5
    axes = tuple(range(1, predicted.ndim))
    intersection = (predicted & truth).sum(dim=axes).float()
    total = predicted.sum(dim=axes) + truth.sum(dim=axes)
    return torch.where(total > 0, 2 * intersection / total.clamp_min(1), torch.ones_like(intersection))


def select_detections(prediction):
    if not torch.isfinite(prediction["scores"]).all() or not torch.isfinite(prediction["boxes"]).all():
        raise FloatingPointError("Nonfinite detection predictions")
    selected = prediction["scores"] >= 0.5
    boxes, scores = prediction["boxes"][selected], prediction["scores"][selected]
    keep = nms(boxes, scores, 0.5)
    return boxes[keep], scores[keep]


def reference_detection_iou(prediction, target):
    boxes, _ = select_detections(prediction)
    truth = target["boxes"]
    if not len(truth):
        raise ValueError("Mass localization evaluation requires at least one target box")
    if not len(boxes):
        return 0.0
    return float(box_iou(truth, boxes).max(dim=1).values.mean().item())


def to_device(images, targets, device):
    if isinstance(images, list):
        return ([image.to(device) for image in images],
                [{key: value.to(device) for key, value in target.items()} for target in targets])
    return images.to(device), targets.to(device)


@torch.inference_mode()
def evaluate(model, loader, task, device):
    model.eval()
    records = []
    for images, targets, ids in loader:
        images, targets = to_device(images, targets, device)
        output = model(images)
        values = (dice_per_image(output, targets).tolist() if task == "segmentation" else
                  [reference_detection_iou(pred, target) for pred, target in zip(output, targets)])
        records.extend({"image_id": image_id, "value": float(value)} for image_id, value in zip(ids, values))
    if len(records) != len(loader.dataset):
        raise RuntimeError("Evaluation cohort size changed")
    if not records or not all(np.isfinite(row["value"]) for row in records):
        raise FloatingPointError("Empty or nonfinite evaluation metrics")
    return float(np.mean([row["value"] for row in records])), records


def save_checkpoint(path, model, optimizer, step, epoch, best, config):
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "step": step, "epoch": epoch, "best_validation_metric": best,
                "config": config, "torch_rng_state": torch.get_rng_state(),
                "python_rng_state": random.getstate()}, temporary)
    os.replace(temporary, path)


def make_loader(manifest, dataset, split, task, batch_size, workers, seed, augment=False):
    data = LocalizationDataset(manifest, dataset, split, task, augment=augment)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(data, batch_size=batch_size, shuffle=augment, num_workers=workers,
                      collate_fn=collate, worker_init_fn=seed_worker, generator=generator)


@torch.inference_mode()
def predict(model, image_path, task, device, output_dir):
    tensor = image_tensor(read_image(image_path, task)).to(device)
    model.eval()
    if task == "segmentation":
        probabilities = model(tensor.unsqueeze(0))[0, 0]
        if not torch.isfinite(probabilities).all():
            raise FloatingPointError("Nonfinite segmentation predictions")
        mask = (probabilities > MASK_THRESHOLD).cpu().numpy().astype(np.uint8) * 255
        path = output_dir / "mask.png"
        if not cv2.imwrite(str(path), mask):
            raise OSError(f"Could not write {path}")
    else:
        boxes, scores = select_detections(model([tensor])[0])
        path = output_dir / "detections.json"
        path.write_text(json.dumps({"boxes_xyxy": boxes.tolist(), "scores": scores.tolist()}, indent=2) + "\n")
    return path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Manifest rows use dataset, split (train/val/test), image_id and image_path. "
               "Supply mask_paths (one binary PNG per mass) for segmentation or bboxes "
               "([[x1,y1,x2,y2], ...], zero-based, half-open) for detection. Paths may be "
               "relative to the manifest. Images and masks must be 1520 x 912 grayscale PNGs.",
    )
    parser.add_argument("--mode", choices=("preflight", "train", "evaluate", "predict"), default="preflight")
    parser.add_argument("--task", choices=("segmentation", "detection"), required=True)
    parser.add_argument("--dataset", choices=("CBIS-DDSM", "INbreast", "VinDr-Mammo", "VinDr"), required=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path, help="JSONL for preflight, training or evaluation")
    inputs.add_argument("--image", type=Path, help="Single preprocessed PNG for predict")
    parser.add_argument("--backbone", type=Path, help="Mammo-FM CLIP checkpoint for training only")
    parser.add_argument("--freeze-mode", choices=FREEZE_MODES, default="upstream_lp")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--validation-every", type=int, default=500)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=10000000)
    parser.add_argument("--max-epochs", type=int, default=1000000)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--trained-checkpoint", type=Path, help="Override the published mass localization checkpoint")
    parser.add_argument("--model-dir", type=Path, help="Local mirror of batmanLab/Mammo-FM")
    parser.add_argument("--local-files-only", action="store_true", help="Disable checkpoint downloads")
    parser.add_argument("--eval-split", choices=("val", "test"), default="test")
    args = parser.parse_args()
    if args.dataset == "VinDr":
        args.dataset = "VinDr-Mammo"
    if args.dataset == "VinDr-Mammo" and args.task != "detection":
        parser.error("VinDr-Mammo is detection-only; its release does not provide lesion segmentation masks")
    if min(args.batch_size, args.validation_every, args.patience, args.max_steps, args.max_epochs) <= 0 or args.workers < 0:
        parser.error("Counts must be positive; workers may be zero")
    if (args.mode == "predict") != (args.image is not None):
        parser.error("Use --image for predict and --manifest for all other modes")
    if args.mode != "preflight":
        if args.output_dir is None:
            parser.error("--output-dir is required")
        if args.output_dir.exists():
            raise FileExistsError("Use a new output directory to keep prior results")
    if args.trained_checkpoint and args.mode not in ("predict", "evaluate"):
        parser.error("--trained-checkpoint is for prediction or evaluation only")
    if args.backbone and args.mode != "train":
        parser.error("--backbone is for training only")
    if args.mode == "train" and not args.backbone:
        parser.error("Provide --backbone for training")
    if args.mode in ("predict", "evaluate") and not args.trained_checkpoint:
        from mammofm._assets import AssetStore

        dataset = "VinDr" if args.dataset == "VinDr-Mammo" else args.dataset
        store = AssetStore(model_dir=args.model_dir, local_files_only=args.local_files_only)
        args.trained_checkpoint = resolve_weight(store, f"localization/{args.task}/{dataset}/mass.pt")
    cv2.setNumThreads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if args.mode == "predict":
        model = load_localizer(args.trained_checkpoint, args.task, args.dataset).to(device)
        args.output_dir.mkdir(parents=True)
        print(predict(model, args.image, args.task, device, args.output_dir))
        return
    split_provenance = split_summary(read_manifest(args.manifest, args.dataset), args.dataset)
    if args.mode == "preflight":
        counts = {}
        for split in split_provenance["splits"]:
            dataset = LocalizationDataset(args.manifest, args.dataset, split, args.task)
            for index in range(len(dataset)):
                dataset[index]
            counts[split] = len(dataset)
        print(json.dumps({"preflight": "passed", "counts": counts, "shape_hw": SHAPE,
                          "split_provenance": split_provenance}))
        return
    eval_split = "val" if args.mode == "train" else args.eval_split
    valid_loader = make_loader(args.manifest, args.dataset, eval_split, args.task, 1, args.workers, args.seed)
    train_loader = (make_loader(args.manifest, args.dataset, "train", args.task,
                               args.batch_size, args.workers, args.seed, augment=True)
                    if args.mode == "train" else None)
    if args.mode == "evaluate":
        model = load_localizer(args.trained_checkpoint, args.task, args.dataset).to(device)
    else:
        builder = build_segmentation if args.task == "segmentation" else build_detection
        model = builder(args.backbone, freeze_mode=args.freeze_mode).to(device)
    metric_name = "mean_image_dice" if args.task == "segmentation" else "mean_image_best_gt_iou"
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(reference_commit=REFERENCE_COMMIT, manifest_sha256=artifact_sha256(args.manifest),
                  freeze_mode=model.freeze_mode, shape_hw=list(SHAPE), metric_name=metric_name,
                  test_used_for_selection=False,
                  patient_disjoint=(split_provenance["group_disjoint"]
                                    if split_provenance["grouping_column"] == "patient_id" else None),
                  torch_version=str(torch.__version__),
                  normalization="seg: /255 then (.5,.5); det: CLAHE then /255 then (.5,.5), then torchvision ImageNet normalization")
    config["split_provenance"] = split_provenance
    if args.mode == "train":
        config["backbone_sha256"] = artifact_sha256(args.backbone)
    else:
        config["trained_checkpoint_sha256"] = artifact_sha256(args.trained_checkpoint)
    source_names = ["models.py", "data.py", "run.py"]
    config["source_sha256"] = {name: artifact_sha256(Path(__file__).parent / name) for name in source_names}
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    if args.mode == "evaluate":
        value, records = evaluate(model, valid_loader, args.task, device)
        result = {"metric": metric_name, "value": value, "split": eval_split, "images": len(records)}
        (args.output_dir / "per_image.json").write_text(json.dumps(records, indent=2) + "\n")
        (args.output_dir / "evaluation.complete.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        return
    optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad),
                                  lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    step, stale, best, stop = 0, 0, -float("inf"), False
    with (args.output_dir / "validation.jsonl").open("x") as log:
        for epoch in range(args.max_epochs):
            model.train()
            for batch_index, (images, targets, ids) in enumerate(train_loader):
                images, targets = to_device(images, targets, device)
                optimizer.zero_grad(set_to_none=True)
                loss = (segmentation_loss(model(images), targets) if args.task == "segmentation"
                        else sum(model(images, targets).values()))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite training loss")
                loss.backward()
                optimizer.step()
                step += 1
                print(json.dumps({"epoch": epoch + 1, "step": step, "loss": float(loss.detach())}), flush=True)
                final_step = step >= args.max_steps or (epoch + 1 == args.max_epochs and
                                                       batch_index + 1 == len(train_loader))
                if step % args.validation_every == 0 or final_step:
                    value, _ = evaluate(model, valid_loader, args.task, device)
                    improved = value > best
                    best, stale = (value, 0) if improved else (best, stale + 1)
                    record = {"epoch": epoch + 1, "step": step, "metric": metric_name,
                              "validation": value, "best": best, "improved": improved}
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    print(json.dumps(record), flush=True)
                    if improved:
                        save_checkpoint(args.output_dir / "best.pt", model, optimizer, step, epoch, best, config)
                    save_checkpoint(args.output_dir / "last.pt", model, optimizer, step, epoch, best, config)
                    model.train()
                    if stale >= args.patience:
                        stop = True
                if stop or step >= args.max_steps:
                    stop = True
                    break
            save_checkpoint(args.output_dir / "last.pt", model, optimizer, step, epoch, best, config)
            if stop:
                break
    result = {"steps": step, "epochs": epoch + 1, "early_stopped": stale >= args.patience,
              "best_checkpoint_available": (args.output_dir / "best.pt").exists(),
              "test_evaluated": False}
    (args.output_dir / "training.complete.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
