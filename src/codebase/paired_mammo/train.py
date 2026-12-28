"""Patient-based fine-tuning with validation selection and resumable training."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .common import read_json, restore_rng, rng_state, save_arrays, save_checkpoint, save_json
from .data import fold_rows, patient_rows
from .evaluate import predict, score_predictions, validation_score
from .model import masked_patient_loss


@dataclass(frozen=True)
class TrainConfig:
    learning_rate: float = 5e-5
    weight_decay: float = 1e-4
    batch_patients: int = 8
    minimum_epochs: int = 12
    patience: int = 8
    minimum_improvement: float = 1e-4
    seed: int = 42


def save_test_predictions(model, manifest, indices, image_config, directory, stop):
    """The selected checkpoint is fixed before any test predictions are computed."""
    from .common import fingerprint

    probabilities = {
        name: np.full((len(indices), count), np.nan, dtype=np.float32)
        for name, count in manifest["endpoints"].items()
    }
    positions = {index: offset for offset, index in enumerate(indices)}
    for group, rows in patient_rows(manifest, indices).items():
        if stop():
            return False
        path = directory / "test_cache" / f"{fingerprint(group)}.npz"
        patient_indices = [index for index, _ in rows]
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                if saved["indices"].tolist() != patient_indices:
                    raise ValueError("Cached test rows changed")
                values = {name: saved[name].copy() for name in probabilities}
        else:
            values = predict(model, manifest, patient_indices, image_config)
            save_arrays(path, indices=np.asarray(patient_indices), **values)
        for name in probabilities:
            probabilities[name][[positions[index] for index in patient_indices]] = values[name]
    metrics = score_predictions(manifest, indices, probabilities)
    save_arrays(directory / "predictions.npz", indices=np.asarray(indices), **probabilities)
    save_json(directory / "metrics.json", metrics)
    save_json(directory / "complete.json", {
        "status": "complete",
        "stopping_rule_met": True,
        "selected_epoch": read_json(directory / "selection.json")["epoch"],
        "test_used_for_selection": False,
    })
    return True


def fine_tune(model, manifest, fold, image_config, output, config,
              stop=lambda: False, max_epochs=None):
    directory = Path(output) / f"fold_{fold}"
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "complete.json").exists():
        return True
    if not model.fine_tune or not any(p.requires_grad for p in model.encoder.parameters()):
        raise ValueError("Fine-tuning requires trainable encoder parameters")
    split = fold_rows(manifest["rows"], manifest["patient_folds"], fold)
    groups = patient_rows(manifest, split["train"], observed_only=True)
    ordered = sorted(groups)
    if not ordered:
        raise ValueError("No training patients have observed labels")
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config.learning_rate, weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-7,
    )
    state = {
        "epoch": 1, "cursor": 0, "best_score": -float("inf"),
        "bad_epochs": 0, "loss_sum": 0.0, "seen": 0,
        "history": [], "stopping_rule_met": False,
    }
    latest = directory / "latest.pt"
    if latest.exists():
        # Resume only checkpoints produced in this run's output directory.
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        state = saved["state"]
        restore_rng(saved["rng"])

    def checkpoint():
        save_checkpoint(latest, {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "state": state, "rng": rng_state(),
        })

    def pause(reason):
        checkpoint()
        save_json(directory / "status.json", {
            "status": reason, "epoch": state["epoch"], "cursor": state["cursor"],
            "stopping_rule_met": state["stopping_rule_met"],
        })
        return False

    while not state["stopping_rule_met"]:
        if stop():
            return pause("resumable_pause")
        if max_epochs is not None and state["epoch"] > max_epochs:
            return pause("epoch_budget_exhausted")
        epoch = state["epoch"]
        model.train()
        permutation = np.random.RandomState(config.seed + fold + epoch).permutation(len(ordered))
        batches_since_save = 0
        while state["cursor"] < len(ordered):
            if stop():
                return pause("resumable_pause")
            end = min(len(ordered), state["cursor"] + config.batch_patients)
            batch = permutation[state["cursor"]:end]
            optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            for index in batch:
                rows = groups[ordered[int(index)]]
                outputs = model.forward_patient(rows, manifest, image_config)
                loss = masked_patient_loss(outputs, rows)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite training loss")
                # Equal patient weights, with observed tasks averaged per patient.
                (loss / len(batch)).backward()
                total_loss += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                max_norm=1.0, error_if_nonfinite=True,
            )
            optimizer.step()
            state["cursor"] = end
            state["loss_sum"] += total_loss
            state["seen"] += len(batch)
            batches_since_save += 1
            if batches_since_save == 8:
                checkpoint()
                batches_since_save = 0
        if stop():
            return pause("resumable_pause")
        try:
            score, metrics = validation_score(
                model, manifest, split["validation"], image_config, stop,
            )
        except InterruptedError:
            return pause("validation_pause")
        scheduler.step(score)
        improved = score > state["best_score"] + config.minimum_improvement
        if improved:
            state["best_score"] = score
            state["bad_epochs"] = 0
            save_checkpoint(directory / "best.pt", {"model": model.state_dict(), "epoch": epoch})
            save_json(directory / "selection.json", {
                "epoch": epoch, "validation_score": score, "metrics": metrics,
                "test_used_for_selection": False,
            })
        else:
            state["bad_epochs"] += 1
        state["history"].append({
            "epoch": epoch, "loss": state["loss_sum"] / state["seen"],
            "validation_score": score, "validation_metrics": metrics,
            "learning_rate": optimizer.param_groups[0]["lr"], "improved": improved,
        })
        save_json(directory / "history.json", state["history"])
        print(f"fold={fold} epoch={epoch} validation={score:.4f} best={state['best_score']:.4f}", flush=True)
        state["stopping_rule_met"] = (
            epoch >= config.minimum_epochs and state["bad_epochs"] >= config.patience
        )
        state.update(epoch=epoch + 1, cursor=0, loss_sum=0.0, seen=0)
        checkpoint()

    best = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model"], strict=True)
    complete = save_test_predictions(
        model, manifest, split["test"], image_config, directory, stop,
    )
    save_json(directory / "status.json", {
        "status": "complete" if complete else "test_prediction_pause",
        "stopping_rule_met": True,
    })
    return complete
