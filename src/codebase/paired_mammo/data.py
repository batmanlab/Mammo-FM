"""Source labels, genuine CC/MLO pairs, patient folds, and image preparation."""

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from torch.nn import functional as F

from .common import file_digest, read_json, save_json


CLASS_COUNTS = {"density": 4, "mass": 2, "microcalcification": 2, "malignant_vs_benign": 2}


def text(value):
    return "" if value is None else str(value).strip()


def binary(value):
    value = text(value)
    return int(value) if value in ("0", "1") else None


def load_spreadsheets(label_root):
    import openpyxl

    records = []
    for category in ("Benign", "Malign"):
        path = Path(label_root) / f"{category}_Cases.xlsx"
        workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
        try:
            values = workbook.worksheets[0].iter_rows(values_only=True)
            header = next(values)
            for values_row in values:
                row = dict(zip(header, values_row))
                if row.get("ID") is not None:
                    records.append({**row, "category": category})
        finally:
            workbook.close()
    return records


def breastmammo_labels(row):
    labels = {
        "malignant_vs_benign": int(row["category"] == "Malign"),
        "mass": binary(row.get("MASS")),
        "microcalcification": binary(row.get("MICROCALCIFICATION")),
    }
    return labels


def records(dataset, image_root, label_root=None, require_images=True):
    if dataset not in ("breastmammo", "densemammo"):
        raise ValueError(f"Unknown dataset: {dataset}")
    image_root = Path(image_root)
    label_root = Path(label_root) if label_root else image_root
    rows, findings = [], []
    for raw in load_spreadsheets(label_root):
        identifier = text(raw["ID"])
        if identifier.endswith(".0"):
            identifier = identifier[:-2]
        category = raw["category"]
        group = f"{dataset}/{category}/{identifier}"
        side_column = "RIGHT_OR_LEFT" if dataset == "breastmammo" else "RIGHT_and_LEFT"
        side = {"1": "R", "2": "L"}.get(text(raw.get(side_column)))
        sides = [side] if dataset == "breastmammo" else ["L", "R"]
        if None in sides:
            raise ValueError(f"No annotated breast side for {group}")
        pairs = []
        for lateral in sides:
            pair = {"side": lateral}
            for view in ("CC", "MLO"):
                relative = f"{category}/{identifier}{lateral}{view}.png"
                if require_images and not (image_root / relative).is_file():
                    raise FileNotFoundError(image_root / relative)
                pair[view.lower()] = relative
            pairs.append(pair)
        density = int(raw["BREAST COMPOSITION"]) - 1
        if density not in range(4):
            raise ValueError(f"Invalid density label for {group}")
        labels = {"density": density}
        if dataset == "breastmammo":
            labels.update(breastmammo_labels(raw))
        row = {"id": group, "group": group, "pairs": pairs, "labels": labels}
        if dataset == "densemammo":
            row["id"] += "/density"
            finding_labels = {
                "mass": binary(raw.get("MASS")),
                "microcalcification": binary(raw.get("MICROCALCIFICATION")),
            }
            if side and any(value is not None for value in finding_labels.values()):
                findings.append({
                    "id": f"{group}/finding/{side}",
                    "group": group,
                    "pairs": [pair.copy() for pair in pairs if pair["side"] == side],
                    "labels": finding_labels,
                })
        rows.append(row)
    if len({row["group"] for row in rows}) != len(rows):
        raise ValueError("Duplicate patient identifier within a source folder")
    # Bilateral density and annotated finding rows stay in the same patient fold.
    return rows + findings


def fold_rows(rows, folds, fold):
    if fold not in range(5):
        raise ValueError("Fold must be between 0 and 4")
    split = {name: [] for name in ("train", "validation", "test")}
    for index, row in enumerate(rows):
        assigned = folds[row["group"]]
        name = "test" if assigned == fold else (
            "validation" if assigned == (fold + 1) % 5 else "train"
        )
        split[name].append(index)
    return split


def split_patients(rows, dataset, endpoints, seed=42):
    groups = sorted({row["group"] for row in rows})
    target = "malignant_vs_benign" if dataset == "breastmammo" else "density"
    stratification = {
        row["group"]: int(row["labels"][target])
        for row in rows if row["labels"].get(target) is not None
    }
    labels = np.asarray([stratification[group] for group in groups])
    for attempt in range(100):
        splitter = StratifiedKFold(5, shuffle=True, random_state=seed + attempt)
        folds = {}
        for fold, (_, test) in enumerate(splitter.split(groups, labels)):
            folds.update({groups[index]: fold for index in test})
        supported = True
        for fold in range(5):
            indices = fold_rows(rows, folds, fold)["train"]
            for name, count in endpoints.items():
                observed = {
                    rows[index]["labels"][name] for index in indices
                    if rows[index]["labels"].get(name) is not None
                }
                supported &= observed == set(range(count))
        if supported:
            return folds, seed + attempt
    raise ValueError("Insufficient class support for five patient folds; select fewer endpoints")


def prepare(dataset, image_root, output, label_root=None, selected=None, seed=42):
    image_root = Path(image_root).resolve()
    rows = records(dataset, image_root, label_root)
    available = set().union(*(row["labels"] for row in rows))
    names = sorted(available if selected is None else set(selected))
    if not names or not set(names) <= available:
        raise ValueError(f"Select endpoints from {sorted(available)}")
    endpoints = {name: CLASS_COUNTS[name] for name in names}
    folds, split_seed = split_patients(rows, dataset, endpoints, seed)
    for row in rows:
        row["labels"] = {name: row["labels"].get(name) for name in names}
    # Keep density-only rows for split assignment even if density is not selected.
    signatures, owners = {}, {}
    for row in rows:
        for pair in row["pairs"]:
            for view in ("cc", "mlo"):
                relative = pair[view]
                if relative in owners and owners[relative] != row["group"]:
                    raise ValueError("An image belongs to multiple patient groups")
                owners[relative] = row["group"]
                stat = (image_root / relative).stat()
                signatures[relative] = {"bytes": stat.st_size}
    manifest = {
        "dataset": dataset,
        "rows": rows,
        "endpoints": endpoints,
        "patient_folds": folds,
        "split_seed": split_seed,
        "image_signatures": signatures,
    }
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new manifest path: {output}")
    save_json(output, manifest)
    return manifest


def load_manifest(path, dataset, image_root):
    """Bind portable relative paths to local images without regenerating any folds."""
    manifest = read_json(path)
    if manifest["dataset"] != dataset:
        raise ValueError("Dataset and manifest disagree")
    endpoints = dict(CLASS_COUNTS)
    if dataset == "densemammo":
        del endpoints["malignant_vs_benign"]
    if manifest["endpoints"] != endpoints:
        raise ValueError(f"Expected {dataset} endpoints {endpoints}")
    folds = manifest["patient_folds"]
    rows = manifest["rows"]
    if set(folds) != {row["group"] for row in rows} or set(folds.values()) != set(range(5)):
        raise ValueError("Expected patient assignments covering all five folds")
    image_root = Path(image_root).resolve(strict=True)
    owners, signatures = {}, {}
    for row in rows:
        labels = row["labels"]
        for name, value in labels.items():
            if name not in endpoints or (value is not None and value not in range(endpoints[name])):
                raise ValueError(f"Invalid label for {name}")
        if not row["pairs"]:
            raise ValueError("Expected at least one CC/MLO pair")
        for pair in row["pairs"]:
            if pair["cc"] == pair["mlo"]:
                raise ValueError("CC and MLO views must be distinct")
            for view in ("cc", "mlo"):
                relative = pair[view]
                if relative in owners:
                    if owners[relative] != row["group"]:
                        raise ValueError("An image belongs to multiple patient groups")
                    continue
                image = (image_root / relative).resolve(strict=True)
                if Path(relative).is_absolute() or image_root not in image.parents or image.suffix.lower() != ".png":
                    raise ValueError("Expected a relative PNG path inside the image directory")
                owners[relative] = row["group"]
                stat = image.stat()
                expected = manifest.get("image_signatures", {}).get(relative, {})
                if (("bytes" in expected and stat.st_size != expected["bytes"])
                        or ("sha256" in expected and file_digest(image) != expected["sha256"])):
                    raise ValueError(f"Image does not match the manifest: {relative}")
                signatures[relative] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return dict(manifest, image_root=str(image_root), image_signatures=signatures)


def patient_rows(manifest, indices=None, observed_only=False):
    groups = defaultdict(list)
    indices = range(len(manifest["rows"])) if indices is None else indices
    for index in indices:
        row = manifest["rows"][index]
        if observed_only and not any(label is not None for label in row["labels"].values()):
            continue
        groups[row["group"]].append((index, row))
    return dict(groups)


@dataclass(frozen=True)
class ImageConfig:
    height: int = 1520
    width: int = 912


def tensor(relative_path, manifest, config):
    """Preserve 16-bit grayscale intensities and native orientation."""
    path = Path(manifest["image_root"]) / relative_path
    stat = path.stat()
    actual = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    if actual != manifest["image_signatures"][relative_path]:
        raise ValueError(f"Image changed since preparation: {relative_path}")
    with Image.open(path) as image:
        array = np.asarray(image)
    if array.ndim != 2 or array.dtype.kind not in "ui":
        raise ValueError(f"Expected an integer grayscale PNG: {relative_path}")
    array = array.astype(np.float32)
    array -= array.min()
    if not np.isfinite(array).all() or array.max() <= 0:
        raise ValueError(f"Empty or invalid image: {relative_path}")
    array /= array.max()
    image = F.interpolate(
        torch.from_numpy(array)[None, None],
        size=(config.height, config.width), mode="bilinear", align_corners=False,
    ).repeat(1, 3, 1, 1)
    return (image - 0.3089279) / 0.25053555408335154
