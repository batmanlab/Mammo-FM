"""Four-view Mammo-GRG alignment and instruction data for Qwen text decoders."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

VIEW_ORDER = ("LMLO", "LCC", "RMLO", "RCC")
IMAGE_TOKEN_INDEX = -200
IGNORE_INDEX = -100
VIEW_PREFIX = " ".join(f"<{view}><image>" for view in VIEW_ORDER)
SYSTEM = (
    "You are Mammo-CHAT, an assistant specializing in screening mammography. "
    "The four views are left MLO, left CC, right MLO and right CC, in that order. "
    "Use concise, factual radiology language. For <report_generation> provide "
    "Findings and Impression. For <long_answer> give a detailed paragraph. "
    "For <multiple_choice> list the options and select the best answer."
)


def embedding_paths(sample, embedding_root, old_root=None):
    """Resolve four feature paths in the order expected by the trained projector."""
    values = sample.get("embeddings", sample.get("image"))
    if isinstance(values, str):
        try:
            values = ast.literal_eval(values)
        except (SyntaxError, ValueError):
            raise ValueError("Invalid serialized four-view path list") from None
    if isinstance(values, dict):
        if len(values) != 4 or {k.upper() for k in values} != set(VIEW_ORDER):
            raise ValueError("Expected exactly LMLO, LCC, RMLO, RCC")
        by_view = {k.upper(): v for k, v in values.items()}
        values = [by_view[k] for k in VIEW_ORDER]
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise ValueError("Expected four embedding paths")

    root = Path(embedding_root).resolve() if embedding_root is not None else None
    paths = []
    for view, value in zip(VIEW_ORDER, values):
        path = Path(value)
        if path.is_absolute() and old_root is not None:
            path = path.relative_to(old_root)
        if path.suffix.lower() == ".png":
            path = path.with_suffix(".pt")
        if path.suffix.lower() not in (".pt", ".npy") or ".." in path.parts:
            raise ValueError("Expected a .pt or .npy embedding")
        marker = re.search(r"(?<![A-Z])(LMLO|LCC|RMLO|RCC)(?![A-Z])", path.stem.upper())
        if marker and marker.group() != view:
            raise ValueError("Embedding view order must be LMLO, LCC, RMLO, RCC")
        if root is not None:
            path = (root / path).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Embedding outside configured root")
        paths.append(path)
    if len(set(paths)) != 4:
        raise ValueError("Duplicate embedding paths")
    return paths


def _load_map(path):
    if path.suffix.lower() == ".npy":
        value = torch.from_numpy(np.load(path, allow_pickle=False))
    else:
        value = torch.load(path, map_location="cpu", weights_only=True)
    if not torch.is_tensor(value) or not value.is_floating_point():
        raise ValueError("Expected a floating-point feature map")
    if value.shape == (2048, 48, 29):
        value = value.unsqueeze(0)
    if value.shape != (1, 2048, 48, 29):
        raise ValueError("Expected feature geometry [1,2048,48,29]")
    if not torch.isfinite(value).all():
        raise ValueError("Non-finite image features")
    return value


def _encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def _visual_ids(tokenizer, text):
    chunks = text.split("<image>")
    if len(chunks) != 5 or VIEW_PREFIX not in text:
        raise ValueError("Expected one ordered four-view prefix")
    ids = _encode(tokenizer, chunks[0])
    for chunk in chunks[1:]:
        ids.append(IMAGE_TOKEN_INDEX)
        ids.extend(_encode(tokenizer, chunk))
    return ids


def _prompt(tokenizer, messages, stage):
    if stage == 1:
        return VIEW_PREFIX
    if stage != 2:
        raise ValueError("Expected stage 1 or 2")
    first = messages[0]["content"].replace("<image>", "").strip()
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": VIEW_PREFIX + "\n" + first},
        *messages[1:],
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def generation_ids(tokenizer, user_prompt, stage=2):
    """Unbatched generation input with one image sentinel after each view name."""
    messages = [{"role": "user", "content": user_prompt}]
    return torch.tensor(_visual_ids(tokenizer, _prompt(tokenizer, messages, stage)), dtype=torch.long)


def encode_prompt(tokenizer, question):
    return generation_ids(tokenizer, question)


def tokenize_conversations(tokenizer, conversations, stage, max_length=8192):
    if not conversations or len(conversations) % 2 or (stage == 1 and len(conversations) != 2):
        raise ValueError("Expected complete question-answer pairs")
    messages = []
    for i, turn in enumerate(conversations):
        if turn["from"] != ("gpt" if i % 2 else "human"):
            raise ValueError("Expected alternating human/gpt roles")
        text = turn["value"].strip()
        if not text or "<|" in text or "<think>" in text or "</think>" in text:
            raise ValueError("Missing message or reserved control token")
        if text.count("<image>") > (0 if i else 1):
            raise ValueError("Only the first user turn may include an image marker")
        messages.append({"role": "assistant" if i % 2 else "user", "content": text})

    prompt = _prompt(tokenizer, messages[:-1], stage)
    answers = [m["content"] for m in messages[1::2]]
    # Earlier answers may have different template prefixes from the final one.
    # Keep the native chat formatting, supervising only answer tokens plus EOS.
    header = "<|im_start|>assistant\n"
    chunks = prompt.split(header)
    if stage == 2 and len(chunks) != len(answers) + 1:
        raise ValueError("Qwen template did not preserve all assistant turns")
    ids = _visual_ids(tokenizer, chunks[0])
    labels = [IGNORE_INDEX] * len(ids)
    for index, answer in enumerate(answers):
        tail = ""
        if stage == 2:
            prefix = chunks[index + 1]
            if index < len(answers) - 1:
                body, eos, tail = prefix.partition(tokenizer.eos_token)
                if not eos or not body.endswith(answer):
                    raise ValueError("Template changed an assistant response")
                prefix = body[: -len(answer)]
            masked = _encode(tokenizer, header + prefix)
            ids.extend(masked)
            labels.extend([IGNORE_INDEX] * len(masked))
        target = _encode(tokenizer, answer) + [tokenizer.eos_token_id]
        ids.extend(target)
        labels.extend(target)
        if tail:
            masked = _encode(tokenizer, tail)
            ids.extend(masked)
            labels.extend([IGNORE_INDEX] * len(masked))
    if len(ids) + 4 * (512 - 1) > max_length:
        raise ValueError("Visual tokens and full response exceed the context limit")
    return torch.tensor(ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


class MammoGRGDataset(Dataset):
    def __init__(self, data_path, embedding_root, tokenizer, stage, *, max_length=8192, old_root=None):
        self.samples = json.loads(Path(data_path).read_text(encoding="utf-8"))
        if not isinstance(self.samples, list) or not self.samples:
            raise ValueError("Expected a nonempty JSON array")
        self.embedding_root = embedding_root
        self.old_root = old_root
        self.tokenizer = tokenizer
        self.stage = stage
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        try:
            ids, labels = tokenize_conversations(
                self.tokenizer, row["conversations"], self.stage, self.max_length
            )
            paths = embedding_paths(row, self.embedding_root, self.old_root)
            images = torch.stack([_load_map(path) for path in paths])
        except Exception as exc:
            raise ValueError(f"Invalid training row {index} ({type(exc).__name__})") from None
        return {"input_ids": ids, "labels": labels, "images": images}


class MammoGRGCollator:
    def __init__(self, tokenizer):
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            raise ValueError("A Qwen padding token is required")

    def __call__(self, instances):
        def pad(name, value):
            return torch.nn.utils.rnn.pad_sequence(
                [row[name] for row in instances], batch_first=True, padding_value=value
            )

        ids = pad("input_ids", self.pad_id)
        lengths = torch.tensor([len(row["input_ids"]) for row in instances])
        return {
            "input_ids": ids,
            "labels": pad("labels", IGNORE_INDEX),
            "attention_mask": torch.arange(ids.shape[1])[None, :] < lengths[:, None],
            "images": torch.stack([row["images"] for row in instances]),
        }
