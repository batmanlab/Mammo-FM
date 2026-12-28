"""Mass localization on preprocessed grayscale PNGs with half-open XYXY boxes."""
import hashlib
import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

SHAPE = (1520, 912)

# Sorted (image_id, split) pairs in the original Mammo-FM training manifests.
# The CBIS-DDSM split excludes 30 images with unusable mass targets.
SPLIT_HASHES = {
    "CBIS-DDSM": "b0d232d8f899441f22df1bb741ae8ec23d11d5a734de4c6d4183fde7cd294fbb",
    "INbreast": "28dfafbf8ce4dde5e8c928e6c3b99652c7d35af0740eddf56d674c3433e071a6",
    "VinDr-Mammo": "ae0801b0ddc344c5b2779e3984420b8f6d8cf30c813ea005f36cafc95f0c4b1d",
}


def read_manifest(manifest, dataset):
    rows = [json.loads(line) for line in Path(manifest).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"Expected a non-empty {dataset} manifest")
    ids = set()
    for row in rows:
        if row["dataset"] == "VinDr":
            row["dataset"] = "VinDr-Mammo"
        if row["dataset"] != dataset:
            raise ValueError(f"Expected a {dataset} manifest")
        if row["split"] not in ("train", "val", "test"):
            raise ValueError("Unknown split")
        image_id = row["image_id"]
        if image_id is None or not str(image_id).strip() or str(image_id) in ids:
            raise ValueError(f"Missing or duplicate image identity: {image_id}")
        ids.add(str(image_id))
        if not row.get("ready", True):
            raise ValueError(f"Image is not ready: {image_id}")
        if (row.get("foreground_class", "Mass") != "Mass" or
                row.get("coordinate_convention", "xyxy_zero_based_half_open") != "xyxy_zero_based_half_open"):
            raise ValueError("Expected mass targets in zero-based half-open XYXY coordinates")
    return rows


def split_summary(rows, dataset):
    pairs = sorted((str(r["image_id"]), r["split"]) for r in rows)
    digest = hashlib.sha256(json.dumps(pairs).encode()).hexdigest()
    group = "study_id" if dataset == "VinDr-Mammo" else "patient_id"
    splits = sorted({r["split"] for r in rows})
    summary = {"membership_sha256": digest, "original_membership": digest == SPLIT_HASHES[dataset],
               "splits": splits, "grouping_column": group, "group_disjoint": None}
    if len(splits) > 1 and all(r.get(group) for r in rows):
        groups = {s: {r[group] for r in rows if r["split"] == s} for s in splits}
        overlaps = {a + "_" + b: len(groups[a] & groups[b])
                    for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
                    if a in groups and b in groups}
        summary.update(group_overlaps=overlaps, group_disjoint=not any(overlaps.values()))
    return summary


def artifact_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tight_box(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None


def read_gray(path, mask=False):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.shape != SHAPE or image.dtype != np.uint8:
        raise ValueError(f"Expected uint8 {SHAPE} PNG: {path}")
    if mask:
        values = set(np.unique(image).tolist())
        if not (values <= {0, 1} or values <= {0, 255}):
            raise ValueError(f"Nonbinary mask: {path}")
        return image > 0
    return image


def read_image(path, task):
    image = read_gray(path)
    if task == "detection":
        image = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image)
    return image


def image_tensor(image):
    tensor = torch.from_numpy(image.copy()).float().unsqueeze(0).repeat(3, 1, 1)
    return (tensor / 255.0 - 0.5) / 0.5


def flip_targets(image, masks, boxes, horizontal=False, vertical=False):
    height, width = image.shape
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    if horizontal:
        image = image[:, ::-1]
        masks = [mask[:, ::-1] for mask in masks]
        boxes[:, [0, 2]] = width - boxes[:, [2, 0]]
    if vertical:
        image = image[::-1, :]
        masks = [mask[::-1, :] for mask in masks]
        boxes[:, [1, 3]] = height - boxes[:, [3, 1]]
    return image.copy(), [mask.copy() for mask in masks], boxes


class LocalizationDataset(Dataset):
    def __init__(self, manifest, dataset, split, task, augment=False):
        if split not in ("train", "val", "test") or task not in ("segmentation", "detection"):
            raise ValueError("Unknown split or task")
        if dataset == "VinDr-Mammo" and task != "detection":
            raise ValueError("VinDr-Mammo provides bounding boxes, not segmentation masks; use detection")
        self.task, self.augment = task, augment
        self.manifest = Path(manifest).resolve()
        self.rows = [row for row in read_manifest(manifest, dataset) if row["split"] == split]
        if not self.rows:
            raise ValueError(f"No {dataset}/{split} rows in {manifest}")
        for row in self.rows:
            row["image_path"] = self.manifest.parent / row["image_path"]
            paths = row["mask_paths"] = [self.manifest.parent / p for p in row.get("mask_paths", [])]
            boxes = row.get("bboxes")
            if boxes is None and paths:
                boxes = row["bboxes"] = [tight_box(read_gray(path, mask=True)) for path in paths]
            if not boxes or any(box is None for box in boxes):
                raise ValueError(f"Missing mass instances: {row['image_id']}")
            if "target_instance_ids" in row and len(row["target_instance_ids"]) != len(boxes):
                raise ValueError(f"Missing box instance identities: {row['image_id']}")
            if (task == "segmentation" or paths) and len(paths) != len(boxes):
                raise ValueError(f"Missing mass masks: {row['image_id']}")
            coordinates = np.asarray(boxes, dtype=np.float64)
            if (coordinates.shape != (len(boxes), 4) or not np.isfinite(coordinates).all() or
                    (coordinates[:, :2] < 0).any() or
                    (coordinates[:, 2:] > [SHAPE[1], SHAPE[0]]).any() or
                    (coordinates[:, 2:] <= coordinates[:, :2]).any()):
                raise ValueError(f"Invalid or out-of-bounds boxes: {row['image_id']}")
            for path in [row["image_path"], *paths]:
                if not path.is_file():
                    raise FileNotFoundError(path)
            if "artifact_sha256" not in row:
                continue
            hashes = row["artifact_sha256"]
            mask_hashes = hashes.get("masks", [])
            if not hashes.get("image") or len(mask_hashes) != len(paths) or not all(mask_hashes):
                raise ValueError(f"Missing artifact hashes: {row['image_id']}")
            for path, expected_hash in zip([row["image_path"], *paths], [hashes["image"], *mask_hashes]):
                if artifact_sha256(path) != expected_hash:
                    raise ValueError(f"Artifact changed since manifest generation: {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        image = read_image(row["image_path"], self.task)
        masks = [read_gray(path, mask=True) for path in row["mask_paths"]]
        boxes = np.asarray(row["bboxes"], dtype=np.float32)
        for mask, box in zip(masks, boxes):
            actual = tight_box(mask)
            if actual is None or not np.array_equal(actual, box):
                raise ValueError(f"Empty or misregistered mass annotation: {row['image_id']}")
        if self.augment:
            image, masks, boxes = flip_targets(image, masks, boxes,
                                               horizontal=random.random() >= 0.5,
                                               vertical=random.random() >= 0.5)
        tensor = image_tensor(image)
        if self.task == "segmentation":
            target = torch.from_numpy(np.logical_or.reduce(masks).copy()).float().unsqueeze(0)
        else:
            target = {"boxes": torch.from_numpy(boxes.copy()),
                      "labels": torch.ones(len(boxes), dtype=torch.int64),
                      "image_id": torch.tensor([index], dtype=torch.int64)}
        return tensor, target, row["image_id"]


def collate(batch):
    images, targets, ids = zip(*batch)
    if isinstance(targets[0], dict):
        return list(images), list(targets), list(ids)
    return torch.stack(images), torch.stack(targets), list(ids)


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)
    cv2.setNumThreads(1)
