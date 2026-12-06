"""Write MODEL_CARD.md from a version's saved metadata."""

from __future__ import annotations

from typing import Any

ROWS = [
    ("Average precision (chosen on)", "average_precision"),
    ("ROC AUC", "roc_auc"),
    ("Accuracy", "accuracy"),
    ("Recall (empty stations caught)", "recall"),
    ("Precision (warnings that were right)", "precision"),
    ("Missed empty stations", "fn"),
    ("False alarms", "fp"),
]


def _table(columns: dict[str, dict[str, Any]]) -> str:
    head = "| Measure | " + " | ".join(columns) + " |"
    rule = "|---|" + "---:|" * len(columns)
    lines = [head, rule]
    for label, key in ROWS:
        cells = [str(m.get(key, "")) for m in columns.values()]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _model_text(params: dict[str, Any]) -> str:
    if params["model_type"] == "logreg":
        return (
            "Logistic regression on standardised features "
            f"(C = {params['logreg_c']}, seed {params['seed']})."
        )
    return (
        f"Random forest of {params['forest_n_estimators']} trees "
        f"(max_depth = {params['forest_max_depth']}, "
        f"min_samples_leaf = {params['forest_min_samples_leaf']}, "
        f"seed {params['seed']})."
    )


def _weak_spot(metrics: dict[str, Any], rows: str) -> str:
    positives = metrics["tp"] + metrics["fn"]
    warnings = metrics["tp"] + metrics["fp"]
    return (
        f"On the {rows} rows, at threshold {metrics['threshold']}, the model "
        f"missed {metrics['fn']} of {positives} stations that ran empty, and "
        f"{metrics['fp']} of its {warnings} warnings were false alarms."
    )


def render_card(meta: dict[str, Any]) -> str:
    params = meta["params"]
    data = meta["data"]
    val = meta["metrics"]["val"]
    test = meta["metrics"].get("test")
    base_val = meta["baseline"]["val"]
    base_test = meta["baseline"].get("test")

    columns = {"Baseline (val)": base_val, "Model (val)": val}
    if test is not None:
        columns |= {"Baseline (test)": base_test, "Model (test)": test}
        test_note = (
            "The test rows were scored once, for this chosen model only, after "
            "the choice was made on the validation rows."
        )
        weak = _weak_spot(test, "test")
    else:
        test_note = (
            "The test rows were not scored for this version: it was not the "
            "chosen model, and the test rows are kept for the chosen model only."
        )
        weak = _weak_spot(val, "validation")

    ranges = ", ".join(
        f"{k} {lo:g} to {hi:g}" for k, (lo, hi) in data["ranges"].items()
    )
    seeds = meta.get("seed_summary")
    seed_line = (
        f"Over seeds {seeds['seeds']}, validation average precision was "
        f"{seeds['mean']} on average (range {seeds['min']} to {seeds['max']})."
        if seeds
        else ""
    )
    if seeds and seeds["min"] == seeds["max"]:
        seed_line += " The seed does not change this model: its fit is deterministic."

    return f"""# Model card: stationwatch {meta["version"]}

## Intended use

Warns the Lakeshore Bike Share operations team, one hour ahead, that a station
is likely to run out of bikes, so a van can be sent early. The output is a
probability; the app raises a warning at {params["threshold"]} or above. It
supports a person deciding where to send a van. It is not meant to run the
vans on its own, to price trips, or to judge staff.

## Model

{_model_text(params)} Saved as `{meta["model_file"]}` (SHA-256
`{meta["model_sha256"]}`). {meta.get("note", "")}

## Data

{data["n_rows"]} invented station-hour records from `bike_data.py`
(`make_station_hours()` with default arguments). Stratified 60/20/20 split
with seed {params["split_seed"]}: {data["n_train"]} training,
{data["n_val"]} validation and {data["n_test"]} test rows. About
{data["positive_rate"]:.0%} of rows ran empty. Training-row fingerprint
(SHA-256): `{data["fingerprint"]}`.

## Results

The baseline always answers "will not run empty". It is right about three
times in four and catches no empty stations at all, which is why the choice
was made on average precision and not on accuracy.

{_table(columns)}

{test_note} {seed_line}

Where it does worst: {weak}

## Limits

- Trained and tested only on invented data. It has not seen a single real
  station-hour, so its numbers say nothing yet about real stations.
- It has only seen these input ranges: {ranges}. The app refuses inputs
  outside them.
- It has not seen holidays, snow, closures, station outages, or stations
  with other dock counts than those listed.
- It looks one hour ahead only, one station at a time, and knows nothing
  about nearby stations or bikes already on the way.
- The rate of empty stations may change over time; the threshold and scores
  must be checked again on real, recent data before it is trusted.
"""
