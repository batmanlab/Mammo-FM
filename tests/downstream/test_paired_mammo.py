"""Offline paired-view tests with small synthetic arrays and stored classifier states."""

from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src/scripts"))
import run_paired
from paired_mammo.common import save_json
from paired_mammo.data import ImageConfig, fold_rows, load_manifest, records, split_patients, tensor
from paired_mammo.evaluate import aggregate, predict_probe
from paired_mammo.model import ImageClassifier, masked_patient_loss


class PairedMammoTests(unittest.TestCase):
    def test_public_checkpoints_require_original_folds_before_download(self):
        args = SimpleNamespace(mode="lp", dataset="breastmammo", weights=None)
        manifest = {"dataset": "breastmammo", "endpoints": {"mass": 2},
                    "patient_folds": {"case": 0}, "rows": []}
        with patch("run_paired.resolve_weight") as resolve:
            with self.assertRaisesRegex(ValueError, "original patient folds"):
                run_paired.evaluation_weights(args, manifest, None)
            resolve.assert_not_called()
            with patch.dict(run_paired.PAIRED_MANIFEST_SHA256,
                            {"breastmammo": run_paired.fingerprint(manifest)}):
                weights = run_paired.evaluation_weights(args, manifest, None)
            self.assertEqual(len(weights), 5)
            resolve.assert_any_call(None, "linear_probe_mammo_FM_image_encoder/BreastMammo/fold_4/mass_probe.npz")

    def test_dense_side_and_missing_labels(self):
        cases = [
            {"category": "Benign", "ID": i, "BREAST COMPOSITION": 2,
             "RIGHT_and_LEFT": side, "MASS": 1, "MICROCALCIFICATION": None}
            for i, side in enumerate([None, 1])
        ]
        with patch("paired_mammo.data.load_spreadsheets", return_value=cases):
            rows = records("densemammo", ".", require_images=False)
        self.assertEqual(len(rows), 3)
        self.assertEqual([p["side"] for p in rows[1]["pairs"]], ["L", "R"])
        self.assertEqual([p["side"] for p in rows[2]["pairs"]], ["R"])
        self.assertEqual(rows[1]["group"], rows[2]["group"])
        self.assertIsNone(rows[2]["labels"]["microcalcification"])
        self.assertNotIn("mass", rows[0]["labels"])
        scores = {2: {"mass": torch.tensor([-0.1, 0.2]), "microcalcification": torch.full((2,), float("nan"))}}
        self.assertTrue(torch.isfinite(masked_patient_loss(scores, [(2, rows[2])])))

    def test_disjoint_folds(self):
        rows = [{"group": str(i), "labels": {"density": i % 4, "mass": i % 2}}
                for i in range(40)]
        endpoints = {"density": 4, "mass": 2}
        folds, _ = split_patients(rows, "densemammo", endpoints)
        for fold in range(5):
            split = fold_rows(rows, folds, fold)
            groups = [{rows[i]["group"] for i in ids} for ids in split.values()]
            self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))

    def test_portable_manifest_keeps_patient_folds_and_grayscale(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i in range(5):
                pair = {"cc": f"{i}_CC.png", "mlo": f"{i}_MLO.png"}
                for path in pair.values():
                    Image.fromarray(np.array([[0, 65535]], np.uint16)).save(root / path)
                rows.append({"group": str(i), "pairs": [pair], "labels": {"density": 1}})
            folds = {str(i): 4 - i for i in range(5)}
            manifest = dict(dataset="densemammo", rows=rows, patient_folds=folds,
                            endpoints={"density": 4, "mass": 2, "microcalcification": 2})
            path = root / "manifest.json"
            save_json(path, manifest)
            loaded = load_manifest(path, "densemammo", root)
            self.assertEqual(loaded["patient_folds"], folds)
            result = tensor("0_CC.png", loaded, ImageConfig(1, 2))
            self.assertEqual(result.shape, (1, 3, 1, 2))
            self.assertTrue(torch.allclose(result[0, 0] * 0.25053555408335154 + 0.3089279, torch.tensor([[0., 1.]])))
            rows[-1]["pairs"] = rows[0]["pairs"]
            save_json(path, manifest)
            with self.assertRaisesRegex(ValueError, "multiple patient"):
                load_manifest(path, "densemammo", root)

    def test_probe_parameters(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mass_probe.npz"
            np.savez(path, mean=[1.], scale=[2.], classes=[0, 1], coef=[[2.]], intercept=[-1.])
            y = predict_probe(path, np.array([[2.], [3.]], np.float32), 2)
            np.testing.assert_allclose(y[:, 1], [0.5, 1. / (1. + np.exp(-1.))])
            with self.assertRaises(ValueError):
                predict_probe(path, np.zeros((1, 1)), 4)

    def test_all_modes_predict_without_training(self):
        def encoder():
            net = nn.Linear(4, 4, bias=False)
            net.load_state_dict({"weight": torch.eye(4)})
            net.out_dim = 4
            return net

        rows = [{"group": str(i), "labels": {"density": i % 4, "mass": i % 2},
                 "pairs": [{"cc": i % 4, "mlo": i % 4}]} for i in range(20)]
        rows[0]["labels"]["mass"] = None
        manifest = {"patient_folds": {str(i): i // 4 for i in range(20)},
                    "rows": rows, "endpoints": {"mass": 2, "density": 4}}
        prompts = {"density": {k: [i] for i, k in enumerate("ABCD")},
                   "mass": {"negative": [0, 2], "positive": [1, 3]}}
        with tempfile.TemporaryDirectory() as tmp, patch(
            "paired_mammo.model.tensor", side_effect=lambda i, *_: torch.eye(4)[[i]]
        ), patch("mammofm._model._image_encoder", side_effect=encoder), patch(
            "run_paired.load_manifest", return_value=manifest
        ), patch("run_paired.MammoFM") as client, patch(
            "run_paired.prompt_sets", return_value=prompts
        ), patch("run_paired.linear_probe") as fit_lp, patch("run_paired.fine_tune") as fit_ft:
            root = Path(tmp)
            c = client.return_value
            c.device = "cpu"
            c._get_encoder.return_value.image_encoder = encoder()
            c._get_clip.return_value.image_encoder = encoder()
            c._get_clip.return_value.image_projection = nn.Identity()
            c.text_embeddings.side_effect = lambda indices: np.eye(4, dtype=np.float32)[indices]
            model = ImageClassifier(encoder(), 4, manifest["endpoints"])
            for head in model.heads.values():
                coeff = torch.eye(head.out_features).repeat(1, 4 // head.out_features)
                head.load_state_dict({"weight": coeff, "bias": torch.zeros(head.out_features)})
            for i in range(5):
                directory = root / f"fold_{i}"
                directory.mkdir()
                torch.save({"model": model.state_dict()}, directory / "best.pt")
                for name, count in manifest["endpoints"].items():
                    coef = np.eye(4) if count == 4 else np.array([[-1., 1., -1., 1.]])
                    np.savez(directory / f"{name}_probe.npz", mean=np.zeros(4), scale=np.ones(4),
                             coef=coef, intercept=np.zeros(len(coef)), classes=np.arange(count))
            for mode in ("zs", "lp", "ft"):
                cmd = ["run_paired.py", mode, "--dataset", "densemammo", "--images", tmp,
                       "--manifest", "unused.json", "--output", str(root / mode)]
                if mode != "zs":
                    cmd.extend(["--weights", tmp])
                with patch.object(sys, "argv", cmd):
                    run_paired.main()
                metrics = aggregate(manifest, root / mode)
                self.assertEqual(metrics["density"]["value"], 1.0)
                self.assertEqual(metrics["mass"]["n"], 19)
                self.assertEqual(metrics["mass"]["value"], 1.0)
                self.assertEqual(metrics["mass"]["AUPRC"], 1.0)
                self.assertEqual(metrics["density"]["macro_F1"], 1.0)
            fit_lp.assert_not_called()
            fit_ft.assert_not_called()


if __name__ == "__main__":
    unittest.main()
