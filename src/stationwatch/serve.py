"""Gradio app: the chance that a station runs out of bikes in the next hour.

Start it from the repository root:

    MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve
"""

from __future__ import annotations

import os
import sys
from typing import Any

import pandas as pd

from bike_data import FEATURES

from .registry import IntegrityError, VersionNotFoundError, load_version

LABELS = {
    "hour": "Hour of day",
    "weekday": "Weekday (0 = Monday, 6 = Sunday)",
    "temp_c": "Temperature (°C)",
    "rain_mm": "Rain (mm in the hour)",
    "capacity": "Docks at the station",
    "bikes_now": "Bikes at the station now",
    "event_nearby": "Event nearby (0 or 1)",
    "minutes_since_restock": "Minutes since last restock",
}
WHOLE_NUMBERS = {"hour", "weekday", "capacity", "bikes_now", "event_nearby"}


class InputError(ValueError):
    """An input is missing or outside what the model has seen."""


def check_inputs(values: dict[str, Any], ranges: dict[str, list[float]]) -> dict:
    """Return clean inputs, or raise InputError with a message for a person."""
    missing = [LABELS[f] for f in FEATURES if values.get(f) is None]
    if missing:
        raise InputError("Please fill in: " + ", ".join(missing) + ".")
    clean = {}
    for f in FEATURES:
        try:
            v = float(values[f])
        except (TypeError, ValueError):
            raise InputError(f"{LABELS[f]} must be a number.") from None
        lo, hi = ranges[f]
        if not lo <= v <= hi:
            raise InputError(
                f"{LABELS[f]} = {v:g} is outside the range the model was trained "
                f"on ({lo:g} to {hi:g}), so it cannot give a trustworthy answer."
            )
        if f in WHOLE_NUMBERS and v != int(v):
            raise InputError(f"{LABELS[f]} must be a whole number.")
        clean[f] = int(v) if f in WHOLE_NUMBERS else v
    if clean["bikes_now"] > clean["capacity"]:
        raise InputError("Bikes at the station now cannot be more than its docks.")
    return clean


def predict(model, meta: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    clean = check_inputs(values, meta["data"]["ranges"])
    proba = float(model.predict_proba(pd.DataFrame([clean])[FEATURES])[0, 1])
    threshold = meta["params"]["threshold"]
    return {
        "probability": round(proba, 3),
        "warning": proba >= threshold,
        "threshold": threshold,
        "version": meta["version"],
    }


def describe(result: dict[str, Any]) -> str:
    verdict = (
        "WARNING: likely to run empty, consider sending a van."
        if result["warning"]
        else "No warning."
    )
    return (
        f"Chance of running empty in the next hour: {result['probability']:.1%}\n"
        f"{verdict} (warning threshold {result['threshold']}, "
        f"model {result['version']})"
    )


def build_app(model, meta: dict[str, Any]):
    import gradio as gr

    def answer(*args):
        try:
            return describe(
                predict(model, meta, dict(zip(FEATURES, args, strict=True)))
            )
        except InputError as err:
            return f"Cannot predict: {err}"

    ranges = meta["data"]["ranges"]
    with gr.Blocks(title="StationWatch") as app:
        gr.Markdown(
            f"# StationWatch {meta['version']}\n"
            "Chance that a Lakeshore Bike Share station runs out of bikes "
            "in the next hour. Invented training data: a decision aid only."
        )
        inputs = [
            gr.Number(label=f"{LABELS[f]} [{ranges[f][0]:g} to {ranges[f][1]:g}]")
            for f in FEATURES
        ]
        output = gr.Textbox(label="Result", lines=2)
        gr.Button("Predict").click(answer, inputs, output, api_name="predict")
    return app


def main() -> int:
    root = os.environ.get("MODEL_ROOT", "registry")
    version = os.environ.get("MODEL_VERSION", "")
    if not version:
        print(
            "MODEL_VERSION is not set. Set it to the version to serve, e.g. v0002.",
            file=sys.stderr,
        )
        return 1
    try:
        model, meta = load_version(root, version)
    except (VersionNotFoundError, IntegrityError) as err:
        print(f"Cannot start StationWatch: {err}", file=sys.stderr)
        return 1
    port = int(os.environ.get("PORT", "7860"))
    host = os.environ.get("HOST", "127.0.0.1")
    print(
        f"StationWatch serving model {meta['version']} from {root} "
        f"(sha256 {meta['model_sha256'][:12]}) on http://{host}:{port}",
        flush=True,
    )
    build_app(model, meta).launch(server_name=host, server_port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
