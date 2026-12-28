"""Frozen feature extraction, validation-selected probes, and held-out scoring."""

import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .common import fingerprint, save_arrays, save_json
from .data import fold_rows, patient_rows


def predict_probe(path, features, classes):
    """Apply the saved StandardScaler and logistic regression without fitting."""
    from scipy.special import expit, softmax

    with np.load(path, allow_pickle=False) as saved:
        mean, scale = saved["mean"], saved["scale"]
        coef, intercept = saved["coef"], saved["intercept"]
        outputs = 1 if classes == 2 else classes
        if (not np.array_equal(saved["classes"], np.arange(classes))
                or mean.shape != (features.shape[1],) or scale.shape != mean.shape
                or coef.shape != (outputs, features.shape[1]) or intercept.shape != (outputs,)
                or not all(np.isfinite(x).all() for x in (mean, scale, coef, intercept))
                or (scale <= 0).any()):
            raise ValueError(f"Incompatible linear probe: {path}")
    # Match StandardScaler.transform's intermediate float32 rounding.
    x = features.copy()
    x -= mean
    x /= scale
    logits = x @ coef.T + intercept
    if classes == 2:
        positive = expit(logits[:, 0])
        return np.column_stack((1 - positive, positive))
    return softmax(logits, axis=1)


def predict_probes(probes, features, manifest, indices):
    result = {}
    for name, count in manifest["endpoints"].items():
        positions = np.asarray([
            i for i, index in enumerate(indices)
            if manifest["rows"][index]["labels"].get(name) is not None
        ], dtype=int)
        values = np.full((len(indices), count), np.nan, dtype=np.float32)
        observed = features[np.asarray(indices)[positions]]
        values[positions] = predict_probe(probes[name], observed, count)
        result[name] = values
    return result


def save_fold(manifest, output, fold, indices, probabilities):
    directory = Path(output) / f"fold_{fold}"
    scores = score_predictions(manifest, indices, probabilities)
    save_arrays(directory / "predictions.npz", indices=np.asarray(indices), **probabilities)
    save_json(directory / "metrics.json", scores)
    save_json(directory / "complete.json", {"status": "complete", "test_used_for_selection": False})


def metric(labels, probabilities, classes):
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    if not len(labels):
        return None
    if classes == 2:
        if len(np.unique(labels)) < 2:
            return None
        return float(roc_auc_score(labels, probabilities[:, 1]))
    return float(accuracy_score(labels, probabilities.argmax(axis=1)))


def score_predictions(manifest, indices, probabilities):
    results = {}
    for name, classes in manifest["endpoints"].items():
        observed = [
            position for position, index in enumerate(indices)
            if manifest["rows"][index]["labels"].get(name) is not None
        ]
        labels = np.asarray([
            manifest["rows"][indices[position]]["labels"][name]
            for position in observed
        ], dtype=int)
        predictions = np.asarray(probabilities[name])[observed]
        if len(observed) and (
            not np.isfinite(predictions).all()
            or not np.allclose(predictions.sum(axis=1), 1, atol=1e-5)
        ):
            raise ValueError(f"Missing or invalid predictions for {name}")
        results[name] = {
            "metric": "AUROC" if classes == 2 else "accuracy",
            "value": metric(labels, predictions, classes),
            "n": len(labels),
            "patients": len({manifest["rows"][indices[p]]["group"] for p in observed}),
            "class_counts": {str(c): int((labels == c).sum()) for c in range(classes)},
        }
    return results


def predict(model, manifest, indices, image_config, stop=lambda: False):
    model.eval()
    position = {index: offset for offset, index in enumerate(indices)}
    probabilities = {
        name: np.full((len(indices), count), np.nan, dtype=np.float32)
        for name, count in manifest["endpoints"].items()
    }
    with torch.inference_mode():
        for rows in patient_rows(manifest, indices).values():
            if stop():
                raise InterruptedError("Prediction paused between patients")
            outputs = model.forward_patient(rows, manifest, image_config)
            for index, heads in outputs.items():
                for name, logits in heads.items():
                    probabilities[name][position[index]] = torch.softmax(
                        logits.float(), dim=-1
                    ).cpu().numpy()
    return probabilities


def validation_score(model, manifest, indices, image_config, stop=lambda: False):
    probabilities = predict(model, manifest, indices, image_config, stop)
    metrics = score_predictions(manifest, indices, probabilities)
    valid = [item["value"] for item in metrics.values() if item["value"] is not None]
    if not valid:
        raise ValueError("No observed validation endpoint can select a checkpoint")
    return float(np.mean(valid)), metrics


def extract_features(model, manifest, image_config, output, stop=lambda: False):
    """Cache one patient at a time so an interrupted allocation can resume."""
    output = Path(output)
    cache = output / "feature_cache"
    model.eval()
    before = {name: value.detach().cpu().clone() for name, value in model.encoder.state_dict().items()}
    features = np.full((len(manifest["rows"]), model.feature_dim), np.nan, dtype=np.float32)
    if any(parameter.requires_grad for parameter in model.encoder.parameters()):
        raise ValueError("Feature extraction requires a frozen encoder")
    for group, rows in patient_rows(manifest).items():
        if stop():
            return None
        path = cache / f"{fingerprint(group)}.npz"
        indices = np.asarray([index for index, _ in rows], dtype=int)
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if not np.array_equal(saved["indices"], indices):
                    raise ValueError("Cached feature rows differ from the manifest")
                values = saved["features"].copy()
        else:
            with torch.inference_mode():
                vectors = model.patient_features(rows, manifest, image_config)
            values = np.stack([vectors[index].cpu().numpy() for index in indices])
            save_arrays(path, indices=indices, features=values)
        features[indices] = values
    if not np.isfinite(features).all():
        raise ValueError("Feature extraction did not cover every source row")
    for name, value in model.encoder.state_dict().items():
        if not torch.equal(before[name], value.cpu()):
            raise ValueError("Frozen encoder parameters or buffers changed")
    save_arrays(output / "features.npz", features=features)
    return features


def linear_probe(features, manifest, output, folds=range(5), stop=lambda: False):
    output = Path(output)
    rows = manifest["rows"]
    for fold in folds:
        directory = output / f"fold_{fold}"
        if (directory / "complete.json").exists():
            continue
        split = fold_rows(rows, manifest["patient_folds"], fold)
        test_indices = split["test"]
        position = {index: offset for offset, index in enumerate(test_indices)}
        predictions, selected = {}, {}
        for name, classes in manifest["endpoints"].items():
            if stop():
                return False
            observed = {
                part: np.asarray([
                    index for index in indices if rows[index]["labels"].get(name) is not None
                ], dtype=int)
                for part, indices in split.items()
            }
            train, valid, test = (observed[part] for part in ("train", "validation", "test"))
            labels = lambda indices: np.asarray([rows[i]["labels"][name] for i in indices])
            if not len(valid):
                raise ValueError(f"No validation observations for {name}, fold {fold}")
            best = None
            for regularization in (0.01, 0.1, 1.0, 10.0, 100.0):
                if stop():
                    return False
                estimator = make_pipeline(
                    StandardScaler(),
                    LogisticRegression(C=regularization, max_iter=5000, tol=1e-8, solver="lbfgs"),
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("error", ConvergenceWarning)
                    estimator.fit(features[train], labels(train))
                valid_probabilities = estimator.predict_proba(features[valid])
                score = metric(labels(valid), valid_probabilities, classes)
                if score is None:
                    score = -float(log_loss(labels(valid), valid_probabilities, labels=range(classes)))
                if best is None or score > best[0]:
                    best = (score, regularization, estimator)
            probabilities = np.full((len(test_indices), classes), np.nan, dtype=np.float32)
            if len(test):
                probabilities[[position[index] for index in test]] = best[2].predict_proba(features[test])
            predictions[name] = probabilities
            selected[name] = {"C": best[1], "validation_score": best[0]}
            scaler, head = best[2].steps[0][1], best[2].steps[1][1]
            save_arrays(directory / f"{name}_probe.npz", mean=scaler.mean_, scale=scaler.scale_,
                        coef=head.coef_, intercept=head.intercept_, classes=head.classes_)
        save_json(directory / "selection.json", selected)
        save_fold(manifest, output, fold, test_indices, predictions)
    return True


def aggregate(manifest, output):
    output = Path(output)
    complete = all((output / f"fold_{fold}/complete.json").exists() for fold in range(5))
    if not complete:
        return None
    probabilities = {
        name: np.full((len(manifest["rows"]), count), np.nan)
        for name, count in manifest["endpoints"].items()
    }
    seen = []
    for fold in range(5):
        with np.load(output / f"fold_{fold}/predictions.npz", allow_pickle=False) as saved:
            indices = saved["indices"].astype(int)
            expected = fold_rows(manifest["rows"], manifest["patient_folds"], fold)["test"]
            if sorted(indices.tolist()) != sorted(expected):
                raise ValueError("Fold predictions do not match held-out patients")
            seen.extend(indices.tolist())
            for name in probabilities:
                probabilities[name][indices] = saved[name]
    if sorted(seen) != list(range(len(manifest["rows"]))):
        raise ValueError("Each row must be predicted exactly once out of fold")
    results = score_predictions(manifest, list(range(len(seen))), probabilities)
    for name, count in manifest["endpoints"].items():
        observed = [i for i, row in enumerate(manifest["rows"]) if row["labels"].get(name) is not None]
        labels = [manifest["rows"][i]["labels"][name] for i in observed]
        scores = probabilities[name][observed]
        if count == 2:
            results[name]["AUPRC"] = (
                float(average_precision_score(labels, scores[:, 1])) if len(set(labels)) == 2 else None
            )
        else:
            results[name]["macro_F1"] = float(f1_score(
                labels, scores.argmax(axis=1), labels=range(count), average="macro", zero_division=0,
            )) if labels else None
    save_json(output / "metrics.json", results)
    return results
