"""Model version tracking for HemoScan.

Tracks every trained model file that enters the system so that predictions can
be attributed to a specific model version (file path + content hash + metrics).

All records live under ``models/versions.json`` — nothing is written to
``data/raw/``. No patient-identifying information is stored here; only model
metadata and file hashes.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
VERSIONS_PATH = MODELS_DIR / "versions.json"


@dataclass
class ModelVersion:
    """Metadata for a single trained model version."""

    version_id: str
    model_path: str
    model_hash: str  # SHA-256 of the .keras file
    created_at: str  # ISO-8601 UTC
    source: str = "train_from_splits"  # how the model was produced
    metrics: dict = field(default_factory=dict)
    is_active: bool = False
    notes: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelVersion":
        return cls(**d)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_file_hash(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of a file's contents (streaming, memory-friendly)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_versions() -> list[dict]:
    if not VERSIONS_PATH.exists():
        return []
    try:
        data = json.loads(VERSIONS_PATH.read_text())
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_versions(versions: list[dict]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    VERSIONS_PATH.write_text(json.dumps(versions, indent=2))


def register_model_version(
    model_path: str | Path,
    *,
    source: str = "train_from_splits",
    metrics: Optional[dict] = None,
    notes: str = "",
    set_active: bool = True,
) -> ModelVersion:
    """Register a trained model file as a new version.

    Parameters
    ----------
    model_path:
        Path to the saved ``.keras`` model file.
    source:
        How the model was produced (e.g. ``train_from_splits``, ``manual``).
    metrics:
        Optional evaluation metrics to store with the version.
    notes:
        Free-form notes.
    set_active:
        If True, marks this version active and deactivates all others.

    Returns
    -------
    The registered :class:`ModelVersion`.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model_hash = compute_file_hash(model_path)
    version_id = f"v{_now_iso()[:13].replace(':', '-').replace('.', '-')}-{model_hash[:8]}"

    versions = _load_versions()

    # Deactivate existing versions if this one becomes active.
    if set_active:
        for v in versions:
            v["is_active"] = False

    version = ModelVersion(
        version_id=version_id,
        model_path=str(model_path.resolve()),
        model_hash=model_hash,
        created_at=_now_iso(),
        source=source,
        metrics=metrics or {},
        is_active=set_active,
        notes=notes,
    )
    versions.append(version.to_dict())
    _save_versions(versions)
    return version


def list_versions() -> list[ModelVersion]:
    """Return all registered model versions, newest first."""
    return [ModelVersion.from_dict(v) for v in _load_versions()][::-1]


def get_active_version() -> Optional[ModelVersion]:
    """Return the currently active model version, or None."""
    for v in _load_versions():
        if v.get("is_active"):
            return ModelVersion.from_dict(v)
    return None


def set_active_version(version_id: str) -> Optional[ModelVersion]:
    """Mark the given version as active; deactivate all others."""
    versions = _load_versions()
    found = None
    for v in versions:
        if v["version_id"] == version_id:
            v["is_active"] = True
            found = ModelVersion.from_dict(v)
        else:
            v["is_active"] = False
    if found is None:
        return None
    _save_versions(versions)
    return found


def get_version_by_hash(model_hash: str) -> Optional[ModelVersion]:
    """Look up a registered version by its content hash."""
    for v in _load_versions():
        if v.get("model_hash") == model_hash:
            return ModelVersion.from_dict(v)
    return None


def ensure_version_for_path(
    model_path: str | Path,
    *,
    source: str = "load",
    set_active: bool = True,
) -> ModelVersion:
    """Ensure a version record exists for ``model_path``.

    If a version with the same content hash already exists, returns it
    (optionally activating it). Otherwise registers a new version. This is the
    entry point used when loading a model for inference so every prediction
    can be attributed to a known version.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model_hash = compute_file_hash(model_path)
    existing = get_version_by_hash(model_hash)
    if existing is not None:
        if set_active:
            set_active_version(existing.version_id)
        return existing

    return register_model_version(
        model_path,
        source=source,
        set_active=set_active,
    )
