# SPDX-License-Identifier: Apache-2.0
"""Headless backbone validation and preservation of independent checkpoint files."""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
from contextlib import contextmanager
from pathlib import Path

from fitq.format.header import HxFormatError, SOURCE_FILES

EXTENSION = "headless_backbone"
CALIBRATION = "causal-input-statistics-only"
INDEX = "model.safetensors.index.json"


def _validate_sidecar_name(name: str) -> None:
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name) or name.endswith("."):
        raise ValueError(f"invalid sidecar basename: {name!r}")
    lower = name.casefold()
    if (lower in {n.casefold() for n in SOURCE_FILES} or lower in {"model.safetensors", "vision", "extensions"}
            or lower.startswith("fitq_") or lower.endswith((".fitq", ".fitq.shard", ".safetensors.index.json", ".tmp", ".partial"))
            or re.fullmatch(r"model-\d+-of-\d+\.safetensors", lower)):
        raise ValueError(f"reserved sidecar basename: {name!r}")


@contextmanager
def _open_sidecar(path: Path):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"{path}: sidecar must be a regular file, not a symlink")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    with os.fdopen(os.open(path, flags), "rb") as src:
        if not stat.S_ISREG(os.fstat(src.fileno()).st_mode):
            raise ValueError(f"{path}: sidecar must be a regular file")
        yield src


def _digest(src, dest=None) -> str:
    digest = hashlib.sha256()
    while data := src.read(1 << 20):
        digest.update(data)
        if dest is not None:
            dest.write(data)
    return digest.hexdigest()


def _validate_names(names) -> None:
    seen = set()
    for name in names:
        _validate_sidecar_name(name)
        key = name.casefold()
        if key in seen:
            raise ValueError(f"duplicate sidecar basename: {name!r}")
        seen.add(key)


def describe_source(folder: Path, sidecars=(), *, settings=None) -> dict:
    """Describe a local indexed backbone whose external files are not part of its weights."""
    if not (folder / "config.json").is_file() or not (folder / INDEX).is_file():
        raise ValueError(f"{folder}: --headless-backbone requires a local checkpoint with config.json and {INDEX}")
    config = json.loads((folder / "config.json").read_bytes())
    if not isinstance(config, dict) or not isinstance(config.get("text_config", {}), dict):
        raise ValueError(f"{folder}: invalid backbone configuration")
    if settings is None:
        from fitq.convert.settings import for_model

        settings = for_model(folder)
    if not settings.arch.get("supports_headless_backbone"):
        raise ValueError(f"{folder}: {settings.name} does not support --headless-backbone")
    if (config.get("quantization_config") is not None or config.get("tie_word_embeddings")
            or config.get("text_config", {}).get("tie_word_embeddings")):
        raise ValueError(f"{folder}: --headless-backbone requires an unquantized checkpoint with untied embeddings")
    index = json.loads((folder / INDEX).read_bytes())
    weight_map = index.get("weight_map") if isinstance(index, dict) else None
    if (not isinstance(weight_map, dict) or not weight_map
            or not all(isinstance(name, str) for name in weight_map.values())):
        raise ValueError(f"{folder}: invalid checkpoint weight map")
    if settings.head_name in weight_map:
        raise ValueError(f"{folder}: --headless-backbone requires no {settings.head_name}")
    shards = {Path(name).name.casefold() for name in weight_map.values()}
    _validate_names(sidecars)
    hashes = {}
    for name in sorted(sidecars):
        if name.casefold() in shards:
            raise ValueError(f"{name!r}: sidecar collides with a checkpoint shard")
        with _open_sidecar(folder / name) as src:
            hashes[name] = _digest(src)
    return {"calibration": CALIBRATION, "sidecars": hashes}


def verify_sidecars(folder: Path | None, desc: dict, *, reserved=()) -> None:
    if not isinstance(desc, dict) or not isinstance(hashes := desc.get("sidecars"), dict):
        raise HxFormatError("invalid headless backbone sidecar map in FITQ manifest")
    try:
        _validate_names(hashes)
        for name, expected in hashes.items():
            if name.casefold() in reserved:
                raise ValueError(f"{name!r}: sidecar collides with a checkpoint file")
            if not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
                raise ValueError(f"{name!r}: invalid sidecar SHA-256 in FITQ manifest")
            if folder is not None:
                with _open_sidecar(folder / name) as src:
                    actual = _digest(src)
                if actual != expected:
                    raise ValueError(f"{folder / name}: sidecar SHA-256 mismatch")
    except (OSError, ValueError) as exc:
        raise HxFormatError(str(exc)) from exc


def publish_sidecars(source: Path, dest: Path, desc: dict) -> None:
    """Copy and hash the same bytes, publishing each file only after its hash matches."""
    for name, expected in desc["sidecars"].items():
        with _open_sidecar(source / name) as src:
            with tempfile.NamedTemporaryFile(dir=dest, prefix=".fitq-sidecar-", delete=False) as out:
                temp = Path(out.name)
                try:
                    if _digest(src, out) != expected:
                        raise HxFormatError(f"{source / name}: sidecar changed during conversion")
                    out.flush()
                    os.fsync(out.fileno())
                    out.close()
                    os.replace(temp, dest / name)
                finally:
                    temp.unlink(missing_ok=True)
