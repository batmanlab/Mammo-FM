"""Offline checks for mass localization, using synthetic PNGs only."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from codebase.localization.data import SHAPE, LocalizationDataset, read_manifest
from codebase.localization.models import load_localizer
from codebase.localization.run import dice_per_image, predict, reference_detection_iou
from codebase.downstream_weights import resolve_weight
from mammofm._assets import AssetStore
from mammofm._errors import CheckpointError


class LocalizationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.manifest = self.root / "images.jsonl"
        self.row = {"image_id": "one", "dataset": "INbreast", "split": "test",
                    "image_path": "image.png", "mask_paths": ["mask.png"]}
        image = np.zeros(SHAPE, dtype=np.uint8)
        image[10:20, 30:50] = 255
        for name in ("image.png", "mask.png"):
            self.assertTrue(cv2.imwrite(str(self.root / name), image))

    def test_corrupt_local_mirror_rejected_before_deserialization(self):
        relative = "localization/detection/VinDr/mass.pt"
        path = self.root / relative
        path.parent.mkdir(parents=True)
        path.write_bytes(b"invalid checkpoint")
        store = AssetStore(model_dir=self.root, local_files_only=True)
        with self.assertRaisesRegex(CheckpointError, "SHA-256"):
            resolve_weight(store, relative)

    def test_relative_masks_and_prediction_use_identical_pixels(self):
        self.manifest.write_text(json.dumps(self.row))
        data = LocalizationDataset(self.manifest, "INbreast", "test", "segmentation")
        image, target, _ = data[0]
        self.assertEqual(data.rows[0]["bboxes"], [[30, 10, 50, 20]])
        self.assertEqual(tuple(image.shape), (3, 1520, 912))
        self.assertEqual(float(target.sum()), 200)
        output = predict(torch.nn.Identity(), self.root / "image.png", "segmentation", "cpu", self.root)
        mask = torch.from_numpy(cv2.imread(str(output), cv2.IMREAD_UNCHANGED)) / 255
        self.assertEqual(float(dice_per_image(mask[None, None], target[None])), 1.0)

    def test_box_only_detection_allows_half_open_right_edge(self):
        row = dict(self.row, dataset="VinDr-Mammo", mask_paths=[], bboxes=[[800, 22, 912, 50]])
        self.manifest.write_text(json.dumps(row))
        _, target, _ = LocalizationDataset(self.manifest, "VinDr-Mammo", "test", "detection")[0]
        prediction = {"boxes": target["boxes"], "scores": torch.tensor([0.5])}
        self.assertEqual(reference_detection_iou(prediction, target), 1.0)
        prediction["scores"].zero_()
        self.assertEqual(reference_detection_iou(prediction, target), 0.0)
        row["bboxes"][0][2] = 913
        self.manifest.write_text(json.dumps(row))
        with self.assertRaisesRegex(ValueError, "out-of-bounds"):
            LocalizationDataset(self.manifest, "VinDr-Mammo", "test", "detection")

    def test_duplicate_identity_across_splits_and_bad_masks_rejected(self):
        self.manifest.write_text(json.dumps(self.row) + "\n" + json.dumps(dict(self.row, split="val")))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read_manifest(self.manifest, "INbreast")
        self.manifest.write_text(json.dumps(dict(self.row, bboxes=[[30, 10, 50, 21]])))
        with self.assertRaisesRegex(ValueError, "misregistered"):
            LocalizationDataset(self.manifest, "INbreast", "test", "segmentation")[0]

    def test_checkpoint_for_other_dataset_rejected_before_model_construction(self):
        path = self.root / "mass.pt"
        torch.save({"model": {"x": torch.zeros(1)},
                    "config": {"task": "detection", "dataset": "CBIS-DDSM"}}, path)
        with self.assertRaisesRegex(ValueError, "dataset"):
            load_localizer(path, "detection", "INbreast")


if __name__ == "__main__":
    unittest.main()
