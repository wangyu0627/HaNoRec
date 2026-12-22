"""Fingerprint and atomic-write helpers for derived HaNoRec artifacts."""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 2


class StaleArtifactError(ValueError):
    """Raised when a derived artifact does not match its current inputs."""


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_fingerprint(path: str | Path) -> dict[str, Any]:
    source = Path(path).resolve()
    stat = source.stat()
    return {
        "path": source.as_posix(),
        "size": stat.st_size,
        "sha256": _file_digest(source),
    }


def directory_fingerprint(path: str | Path) -> dict[str, Any]:
    root = Path(path).resolve()
    if not root.is_dir():
        raise ValueError(f"Input directory does not exist: {root}")
    digest = hashlib.sha256()
    count = 0
    for file_path in sorted(path for path in root.rglob("*") if path.is_file()):
        relative = file_path.relative_to(root).as_posix()
        if relative.startswith((".git/", ".cache/")):
            continue
        digest.update(f"{relative}\0{_file_digest(file_path)}\n".encode("utf-8"))
        count += 1
    return {
        "path": root.as_posix(),
        "files": count,
        "sha256": digest.hexdigest(),
    }


def build_embedding_manifest(
    *,
    dataset: str,
    model_id: str,
    title_path: str | Path,
    image_dir: str | Path | None,
    extra_item_ids: Iterable[int] = (),
    text_only: bool = False,
    revision: str | None = None,
) -> dict[str, Any]:
    if not text_only and image_dir is None:
        raise ValueError("image_dir is required unless text_only is enabled")
    model_path = Path(model_id)
    if model_path.is_dir():
        model = directory_fingerprint(model_path)
    elif model_path.is_file():
        model = file_fingerprint(model_path)
    else:
        # Remote callers resolve a mutable model name to the exact commit before encoding.
        model = {"repo_id": model_id, "revision": revision}
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact_type": "catalog_embeddings",
        "dataset": dataset,
        "model": model,
        "text_only": text_only,
        "title": file_fingerprint(title_path),
        "images": None if text_only else directory_fingerprint(image_dir),
        "extra_item_ids": sorted(set(int(item_id) for item_id in extra_item_ids)),
    }


def build_manifest(
    *,
    dataset: str,
    model_id: str,
    input_files: list[str | Path],
    top_k: int,
    seed: int,
    missing_images: int,
) -> dict[str, Any]:
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if missing_images < 0:
        raise ValueError("missing_images must be non-negative")
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset": dataset,
        "model_id": model_id,
        "top_k": int(top_k),
        "seed": int(seed),
        "missing_images": int(missing_images),
        "inputs": [file_fingerprint(path) for path in input_files],
    }


def validate_manifest(cached: dict[str, Any], expected: dict[str, Any]) -> None:
    if cached == expected:
        return

    def differences(left: dict, right: dict, prefix: str = "") -> Iterable[str]:
        for key in sorted(set(left) | set(right)):
            name = prefix + key
            if key not in left or key not in right:
                yield name
            elif isinstance(left[key], dict) and isinstance(right[key], dict):
                yield from differences(left[key], right[key], name + ".")
            elif left[key] != right[key]:
                yield name

    raise StaleArtifactError(
        "HaNoRec artifact is stale; changed manifest fields: " + ", ".join(differences(cached, expected))
        + ". Rebuild with --force (or --force-prepare)."
    )


def artifact_key(inputs: dict[str, Any]) -> str:
    """Keep filenames short while still validating the full manifest at read time."""
    encoded = json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def validate_artifact(path: Path, inputs: dict[str, Any]) -> None:
    manifest = path.with_suffix(".manifest.json")
    if not path.is_file() or not manifest.is_file():
        raise StaleArtifactError(f"Missing {path} or its manifest. Rebuild with --force.")
    cached = load_json(manifest)
    if not isinstance(cached, dict):
        raise StaleArtifactError(f"Invalid manifest: {manifest}")
    validate_manifest(cached, {"inputs": inputs, "output": file_fingerprint(path)})


def record_artifact(path: Path, inputs: dict[str, Any]) -> None:
    atomic_json_dump(
        {"inputs": inputs, "output": file_fingerprint(path)},
        path.with_suffix(".manifest.json"),
    )


def atomic_json_dump(data: Any, output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary_name, output)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)


def atomic_npz_dump(output_path: str | Path, **arrays: Any) -> None:
    import numpy as np

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent,
            prefix=f".{output.name}.",
            suffix=".npz",
            delete=False,
        ) as handle:
            temporary_name = handle.name
        np.savez_compressed(temporary_name, **arrays)
        os.replace(temporary_name, output)
    finally:
        if temporary_name and os.path.exists(temporary_name):
            os.unlink(temporary_name)


def load_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)
