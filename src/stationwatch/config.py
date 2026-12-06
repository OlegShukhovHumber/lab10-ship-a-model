"""Settings for stationwatch.

One frozen ``Config`` holds every setting. It is built in this order, weakest
first: defaults in this file, a YAML file, ``STATIONWATCH_*`` environment
variables, then overrides from the command line. A misspelled or invalid
setting stops the run with a ``ConfigError`` that says what is wrong.
"""

from __future__ import annotations

import difflib
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import yaml

ENV_PREFIX = "STATIONWATCH_"
MODEL_TYPES = ("logreg", "forest")


class ConfigError(ValueError):
    """A setting is unknown or has a value that cannot be used."""


@dataclass(frozen=True)
class Config:
    seed: int = 42
    split_seed: int = 2026
    model_type: str = "logreg"
    logreg_c: float = 1.0
    forest_n_estimators: int = 200
    forest_max_depth: int | None = None
    forest_min_samples_leaf: int = 1
    threshold: float = 0.5
    runs_dir: str = "runs"
    registry_dir: str = "registry"
    reports_dir: str = "reports"

    def __post_init__(self) -> None:
        problems = []
        if self.model_type not in MODEL_TYPES:
            problems.append(
                f"model_type must be one of {MODEL_TYPES}, got {self.model_type!r}"
            )
        if self.seed < 0 or self.split_seed < 0:
            problems.append("seed and split_seed must be 0 or more")
        if not self.logreg_c > 0:
            problems.append(f"logreg_c must be above 0, got {self.logreg_c}")
        if self.forest_n_estimators < 1:
            problems.append("forest_n_estimators must be at least 1")
        if self.forest_max_depth is not None and self.forest_max_depth < 1:
            problems.append("forest_max_depth must be at least 1 or null")
        if self.forest_min_samples_leaf < 1:
            problems.append("forest_min_samples_leaf must be at least 1")
        if not 0 < self.threshold < 1:
            problems.append(f"threshold must be between 0 and 1, got {self.threshold}")
        for name in ("runs_dir", "registry_dir", "reports_dir"):
            if not str(getattr(self, name)).strip():
                problems.append(f"{name} must not be empty")
        if problems:
            raise ConfigError("Invalid configuration: " + "; ".join(problems))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def model_params(self) -> dict[str, Any]:
        """The settings that define the model (no folders)."""
        keys = ["seed", "split_seed", "model_type", "threshold"]
        prefix = "logreg_" if self.model_type == "logreg" else "forest_"
        keys += [k for k in self.to_dict() if k.startswith(prefix)]
        return {k: getattr(self, k) for k in keys}


FIELD_TYPES = {f.name: f.type for f in fields(Config)}


def _unknown(name: str, source: str) -> ConfigError:
    close = difflib.get_close_matches(name, FIELD_TYPES, n=1)
    hint = f" Did you mean {close[0]!r}?" if close else ""
    return ConfigError(f"Unknown setting {name!r} in {source}.{hint}")


def _coerce(name: str, value: Any, source: str) -> Any:
    """Turn a value (often a string from the environment) into the field type."""
    kind = FIELD_TYPES[name]
    if value is None or (isinstance(value, str) and value.lower() in ("none", "null")):
        if "None" in kind:
            return None
        raise ConfigError(f"Setting {name!r} in {source} must not be empty")
    try:
        if kind.startswith("int"):
            if isinstance(value, bool) or (isinstance(value, float) and value % 1):
                raise ValueError
            return int(value)
        if kind == "float":
            if isinstance(value, bool):
                raise ValueError
            return float(value)
        return str(value)
    except (TypeError, ValueError):
        raise ConfigError(
            f"Setting {name!r} in {source} must be {kind}, got {value!r}"
        ) from None


def _layer(values: Mapping[str, Any], source: str) -> dict[str, Any]:
    out = {}
    for name, value in values.items():
        if name not in FIELD_TYPES:
            raise _unknown(name, source)
        out[name] = _coerce(name, value, source)
    return out


def read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"Config file {path} must hold a mapping of settings")
    return data


def from_env(env: Mapping[str, str]) -> dict[str, Any]:
    values = {}
    for key, value in env.items():
        if key.startswith(ENV_PREFIX):
            values[key[len(ENV_PREFIX) :].lower()] = value
    return values


def parse_overrides(items: list[str] | None) -> dict[str, str]:
    """Turn ``["seed=7", "threshold=0.3"]`` into a dict."""
    out = {}
    for item in items or []:
        if "=" not in item:
            raise ConfigError(f"Override {item!r} must look like name=value")
        name, value = item.split("=", 1)
        out[name.strip()] = value.strip()
    return out


def with_values(cfg: Config, values: Mapping[str, Any], source: str) -> Config:
    """A copy of cfg with some settings changed, checked like any other layer."""
    return Config(**{**cfg.to_dict(), **_layer(values, source)})


def load_config(
    path: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """Build a Config: defaults < YAML file < environment < overrides."""
    env = os.environ if env is None else env
    values: dict[str, Any] = {}
    if path is not None:
        values.update(_layer(read_yaml(path), f"file {path}"))
    values.update(_layer(from_env(env), "environment (STATIONWATCH_*)"))
    values.update(_layer(overrides or {}, "command-line overrides"))
    return Config(**values)
