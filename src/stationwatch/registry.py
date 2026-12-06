"""Versioned model storage: ``registry/v0001/``, ``v0002/`` and so on.

Each version holds ``model.joblib``, ``metadata.json`` (with the SHA-256 of the
model file) and ``MODEL_CARD.md``. A save never overwrites a version, and a
load refuses a model file whose hash does not match.

joblib files are pickles: loading one can run code. Only load files this
project saved itself.
"""

from __future__ import annotations

import hashlib
import json
import platform
import re
from pathlib import Path
from typing import Any

import joblib

from .card import render_card

VERSION_RE = re.compile(r"^v(\d{4})$")
MODEL_FILE = "model.joblib"


class VersionNotFoundError(LookupError):
    pass


class IntegrityError(RuntimeError):
    pass


def library_versions() -> dict[str, str]:
    import gradio
    import numpy
    import pandas
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "gradio": gradio.__version__,
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def list_versions(root: str | Path) -> list[str]:
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if VERSION_RE.match(p.name))


def save_version(model, metadata: dict[str, Any], root: str | Path) -> str:
    """Save a new version and return its name. Never overwrites."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    existing = list_versions(root)
    number = int(existing[-1][1:]) + 1 if existing else 1
    while True:
        name = f"v{number:04d}"
        folder = root / name
        try:
            folder.mkdir()  # fails if it exists, so nothing is overwritten
            break
        except FileExistsError:
            number += 1
    model_path = folder / MODEL_FILE
    joblib.dump(model, model_path)
    meta = {
        "version": name,
        **metadata,
        "libraries": library_versions(),
        "model_file": MODEL_FILE,
        "model_sha256": file_sha256(model_path),
    }
    (folder / "metadata.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf-8"
    )
    (folder / "MODEL_CARD.md").write_text(render_card(meta), encoding="utf-8")
    return name


def resolve(root: str | Path, version: str = "latest") -> Path:
    available = list_versions(root)
    if version == "latest":
        if not available:
            raise VersionNotFoundError(f"No model versions in {root!s}.")
        version = available[-1]
    if version not in available:
        listed = ", ".join(available) if available else "none"
        raise VersionNotFoundError(
            f"Model version {version!r} not found in {root!s}. Available: {listed}."
        )
    return Path(root) / version


def load_metadata(root: str | Path, version: str = "latest") -> dict[str, Any]:
    folder = resolve(root, version)
    return json.loads((folder / "metadata.json").read_text(encoding="utf-8"))


def load_version(root: str | Path, version: str = "latest"):
    """Return (model, metadata). Refuses a file whose hash does not match."""
    folder = resolve(root, version)
    meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    model_path = folder / meta["model_file"]
    actual = file_sha256(model_path)
    if actual != meta["model_sha256"]:
        raise IntegrityError(
            f"Refusing to load {model_path}: its SHA-256 is {actual[:12]}..., "
            f"but metadata.json expects {meta['model_sha256'][:12]}.... "
            "The file was changed or damaged."
        )
    return joblib.load(model_path), meta
