"""Resolve the released downstream checkpoints through the Mammo-FM asset store."""

import json
from pathlib import Path

_RELEASE = json.loads(Path(__file__).with_suffix(".json").read_text())
PAIRED_MANIFEST_SHA256 = _RELEASE["paired_manifest_sha256"]


def resolve_weight(store, filename):
    """Resolve one local or Hub file and verify its pinned SHA-256 before loading."""
    return store.resolve({
        "filename": filename,
        "revision": _RELEASE["revision"],
        "sha256": _RELEASE["sha256"][filename],
    })
