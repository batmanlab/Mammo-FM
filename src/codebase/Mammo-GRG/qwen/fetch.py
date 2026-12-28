"""Resolve the exact Qwen decoder and the Mammo-GRG trainable tensors."""

import argparse
import hashlib
import json
from pathlib import Path

RELEASE = json.loads(Path(__file__).with_name("releases.json").read_text(encoding="utf-8"))
MODELS = {
    v: (entry["base_model"].split("/")[-1], entry["base_revision"])
    for v, entry in RELEASE["models"].items()
}


def base_path(variant, local=None):
    if local is not None:
        path = Path(local).expanduser().resolve()
    else:
        from huggingface_hub import snapshot_download

        entry = RELEASE["models"][variant]
        path = Path(
            snapshot_download(
                repo_id=entry["base_model"],
                revision=entry["base_revision"],
                allow_patterns=["*.json", "*.jinja", "*.txt", "*.safetensors", "LICENSE"],
                token=False,
            )
        )
    _, revision = MODELS[variant]
    marker = path / "VERIFIED"
    if path.name != revision and not (marker.is_file() and marker.read_text().strip() == revision):
        raise ValueError("Use the matching snapshot directory returned by fetch.py.")
    if not (path / "config.json").is_file():
        raise FileNotFoundError(path / "config.json")
    return path


def checkpoint_path(variant, stage=2):
    from huggingface_hub import hf_hub_download

    spec = RELEASE["models"][variant][f"stage{stage}"]
    return Path(
        hf_hub_download(
            repo_id=RELEASE["repo_id"],
            filename=spec["filename"],
            revision=RELEASE["revision"],
            token=False,
        )
    )


def load_weights(path, variant, stage):
    """Load a verified release or a local training checkpoint without optimizer state."""
    import torch
    from safetensors import safe_open

    path = Path(path)
    revision = MODELS[variant][1]
    if path.suffix == ".pt":
        ck = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        info = ck["info"]
        if (info["stage"], info["variant"], info["base"]) != (stage, variant, revision):
            raise ValueError("Checkpoint does not match the requested training stage and base decoder.")
        if "optimizer" in ck:
            raise ValueError("Use epoch1.pt or epoch2.pt, not a training resume file.")
        return ck
    entry = RELEASE["models"][variant]
    spec = entry[f"stage{stage}"]
    if path.stat().st_size != spec["bytes"]:
        raise ValueError("Wrong variant, training stage or incomplete file.")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError("Checkpoint checksum mismatch.")
    with safe_open(str(path), framework="pt", device="cpu") as f:
        info = f.metadata()
        if (info["format"], info["base_model"], info["base_revision"], int(info["stage"])) != (
            "mammo-grg-qwen-v1",
            entry["base_model"],
            revision,
            stage,
        ) or len(f.keys()) != spec["tensors"]:
            raise ValueError("Unexpected Mammo-GRG metadata.")
        state = {k: f.get_tensor(k) for k in f.keys()}
    tokens = state.pop("token_ids").tolist() if stage == 2 else None
    if stage == 2 and (tokens != sorted(set(tokens)) or len(tokens) != len(state["token_rows"])):
        raise ValueError("Invalid input embedding rows.")
    return {
        "info": {"variant": variant, "stage": stage, "base": revision},
        "state": state,
        "tokens": tokens,
        "step": int(info["step"]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=MODELS, required=True)
    parser.add_argument("--stage", type=int, choices=(1, 2))
    args = parser.parse_args()
    if args.stage:
        file = checkpoint_path(args.variant, args.stage)
        load_weights(file, args.variant, args.stage)
    else:
        file = base_path(args.variant)
    print(file)
