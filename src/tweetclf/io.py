"""Model files, hashes and metadata. Shared by training (which writes) and inference (which loads).

The loader reads the model file once, hashes those bytes, compares the hash with the metadata (and with a pinned
hash when one is given), and only then unpickles the SAME bytes. A model whose hash or schema version does not
match is refused. Pickle files can run code when loaded, so the hash is a safety check, not only a bookkeeping one.
"""

from __future__ import annotations

import hashlib
import importlib.metadata as importlib_metadata
import io
import json
import os
import platform
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib

SCHEMA_VERSION = "1.0"
METADATA_NAME = "metadata.json"
REQUIRED_METADATA_KEYS = (
    "schema_version",
    "model_version",
    "model_sha256",
    "artifact_file",
    "artifact_sha256",
    "library_versions",
    "seed",
    "data_hash",
    "threshold",
    "uncertain_band",
    "metrics",
    "training_rows",
    "source",
)
TRACKED_LIBRARIES = ("numpy", "scipy", "scikit-learn", "joblib")


class ModelIntegrityError(RuntimeError):
    """The model file is missing, altered, or does not match its metadata."""


class SchemaVersionError(RuntimeError):
    """The model file or its metadata was written with a schema this code does not read."""


class VersionMismatchError(RuntimeError):
    """A library version differs from the one the model was exported with (strict mode only)."""


@dataclass(frozen=True)
class LoadedModel:
    """What a successful load returns."""

    payload: dict[str, Any]
    metadata: dict[str, Any]
    warnings: tuple[str, ...] = field(default_factory=tuple)


def sha256_bytes(data: bytes) -> str:
    """SHA-256 of a byte string, as lower-case hexadecimal."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def library_versions() -> dict[str, str]:
    """Versions of Python and of the libraries the pickled model depends on."""
    versions = {"python": platform.python_version()}
    for name in TRACKED_LIBRARIES:
        versions[name] = importlib_metadata.version(name)
    return versions


def version_mismatches(recorded: dict[str, str]) -> list[str]:
    """Differences between the recorded versions and the running ones (Python is compared on major.minor)."""
    now, problems = library_versions(), []
    for name, old in recorded.items():
        new = now.get(name)
        if new is None:
            continue
        if name == "python":
            old, new = ".".join(old.split(".")[:2]), ".".join(new.split(".")[:2])
        if old != new:
            problems.append(f"{name}: model exported with {old}, running {new}")
    return problems


def write_json(path: str | Path, document: dict[str, Any]) -> None:
    """Write a JSON file with sorted keys, no timestamps and a final newline; the file is replaced atomically."""
    target = Path(path)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, target)


def read_json(path: str | Path) -> dict[str, Any]:
    """Read a JSON object from a file."""
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return document


def save_model(payload: dict[str, Any], metadata: dict[str, Any], directory: str | Path, filename: str) -> dict[str, Any]:
    """Write the model file and its metadata.json into ``directory``; returns the completed metadata."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / filename
    temporary = target.with_name(target.name + ".tmp")
    joblib.dump(payload, temporary, compress=0)
    os.replace(temporary, target)
    completed = {**metadata, "schema_version": SCHEMA_VERSION, "artifact_file": filename, "artifact_sha256": sha256_file(target), "library_versions": library_versions()}
    missing = [key for key in REQUIRED_METADATA_KEYS if key not in completed]
    if missing:
        raise ValueError(f"metadata is incomplete: {missing}")
    write_json(folder / METADATA_NAME, completed)
    return completed


def load_model(directory: str | Path, *, expected_sha256: str | None = None, strict_versions: bool = False) -> LoadedModel:
    """Load and verify the model in ``directory``; raise rather than return a model that cannot be trusted."""
    folder = Path(directory)
    metadata_path = folder / METADATA_NAME
    if not metadata_path.is_file():
        raise ModelIntegrityError(f"{metadata_path} not found")
    metadata = read_json(metadata_path)
    missing = [key for key in REQUIRED_METADATA_KEYS if key not in metadata]
    if missing:
        raise ModelIntegrityError(f"metadata.json is incomplete: {missing}")
    if metadata["schema_version"] != SCHEMA_VERSION:
        raise SchemaVersionError(f"metadata schema {metadata['schema_version']!r}, this code reads {SCHEMA_VERSION!r}")
    name = str(metadata["artifact_file"])
    if Path(name).name != name:
        raise ModelIntegrityError("artifact_file must be a plain file name")
    model_path = folder / name
    if not model_path.is_file():
        raise ModelIntegrityError(f"{model_path} not found")
    data = model_path.read_bytes()
    digest = sha256_bytes(data)
    if digest != metadata["artifact_sha256"]:
        raise ModelIntegrityError("the model file does not match the hash in metadata.json")
    if expected_sha256 is not None and digest != expected_sha256:
        raise ModelIntegrityError("the model file does not match the pinned hash")
    payload = joblib.load(io.BytesIO(data))
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise SchemaVersionError("the model file was written with a different schema version")
    if payload.get("model_sha256") != metadata["model_sha256"]:
        raise ModelIntegrityError("the model identity inside the file differs from metadata.json")
    problems = version_mismatches(metadata["library_versions"])
    if problems and strict_versions:
        raise VersionMismatchError("; ".join(problems))
    return LoadedModel(payload=payload, metadata=metadata, warnings=tuple(problems))


def read_results_identity(path: str | Path) -> dict[str, Any]:
    """The identity block of results.json plus the hash of the file itself (used by /health and the audits)."""
    document = read_json(path)
    identity = dict(document["identity"])
    identity["results_sha256"] = sha256_file(path)
    identity["threshold"] = document["threshold"]["threshold"]
    return identity
