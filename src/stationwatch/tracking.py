"""An append-only run log in ``runs/runs.jsonl``."""

from __future__ import annotations

import json
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def git_commit() -> str:
    """The current Git commit, with ``-dirty`` if files changed, or unknown."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return f"{commit}-dirty" if dirty else commit


class RunLog:
    def __init__(self, runs_dir: str | Path):
        self.path = Path(runs_dir) / "runs.jsonl"

    def log(
        self,
        name: str,
        params: dict[str, Any],
        fingerprint: str,
        metrics: dict[str, Any],
        stage: str = "sweep",
    ) -> dict[str, Any]:
        """Write one run as soon as it finishes. Validation metrics only."""
        record = {
            "run_id": uuid.uuid4().hex[:12],
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "name": name,
            "stage": stage,
            "params": params,
            "data_fingerprint": fingerprint,
            "code_version": git_commit(),
            "val": metrics,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return record

    def read(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]

    def best(self, metric: str, stage: str | None = "sweep") -> dict[str, Any]:
        runs = [r for r in self.read() if stage is None or r["stage"] == stage]
        if not runs:
            raise LookupError(f"No runs in {self.path}")
        return max(runs, key=lambda r: r["val"][metric])
