"""Command line for stationwatch. Run from the repository root.

python -m stationwatch.cli sweep --config configs/base.yaml
python -m stationwatch.cli final --config configs/ship.yaml
python -m stationwatch.cli save --config configs/logreg.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from . import data as data_mod
from . import train as tr
from .config import (
    Config,
    ConfigError,
    load_config,
    parse_overrides,
    read_yaml,
    with_values,
)
from .registry import save_version
from .tracking import RunLog

CSV_METRICS = [
    "average_precision",
    "roc_auc",
    "brier",
    "accuracy",
    "recall",
    "precision",
    "f1",
    "fn",
    "fp",
]


def _prepare(cfg: Config):
    df = data_mod.load_data()
    split = data_mod.split_data(df, cfg.split_seed)
    return df, split, data_mod.fingerprint(split.train)


def _fit_score(cfg: Config, split, part: str = "val"):
    model = tr.fit(tr.build_model(cfg), *split.xy("train"))
    X, y = split.xy(part)
    proba = tr.positive_proba(model, X)
    return model, proba, tr.score(y, proba, cfg.threshold)


def _baseline(cfg: Config, split, parts: tuple[str, ...]) -> dict[str, Any]:
    model = tr.fit(tr.build_baseline(), *split.xy("train"))
    out = {}
    for part in parts:
        X, y = split.xy(part)
        out[part] = tr.score(y, tr.positive_proba(model, X), cfg.threshold)
    return out


def _csv_row(name: str, stage: str, params: dict, fp: str, m: dict) -> dict:
    row = {"name": name, "stage": stage}
    row["model_type"] = params.get("model_type", "baseline")
    for key in (
        "seed",
        "logreg_c",
        "forest_n_estimators",
        "forest_max_depth",
        "forest_min_samples_leaf",
    ):
        row[key] = params.get(key, "")
    row["data_fingerprint"] = fp[:16]
    row |= {f"val_{k}": m[k] for k in CSV_METRICS}
    return row


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def cmd_sweep(cfg: Config, sweep_path: str) -> None:
    plan = read_sweep(sweep_path)
    _, split, fp = _prepare(cfg)
    runlog = RunLog(cfg.runs_dir)
    _, y_val = split.xy("val")
    rows, probas, configs = [], {}, {}

    base = _baseline(cfg, split, ("val",))["val"]
    runlog.log("baseline", {"model_type": "most_frequent"}, fp, base, "baseline")
    rows.append(_csv_row("baseline", "baseline", {}, fp, base))
    print(f"baseline           AP={base['average_precision']}  acc={base['accuracy']}")

    for run in plan["runs"]:
        name = run["name"]
        run_cfg = with_values(cfg, run["settings"], f"sweep run {name!r}")
        _, proba, m = _fit_score(run_cfg, split)
        runlog.log(name, run_cfg.model_params(), fp, m)
        rows.append(_csv_row(name, "sweep", run_cfg.model_params(), fp, m))
        probas[name], configs[name] = proba, run_cfg
        print(f"{name:18} AP={m['average_precision']}  acc={m['accuracy']}")

    ap = {
        n: tr.score(y_val, p, cfg.threshold)[tr.SELECTION_METRIC]
        for n, p in probas.items()
    }
    best = max(ap, key=ap.get)

    # Which candidates are effectively tied with the best? Paired bootstrap of
    # the AP difference on the same validation rows.
    ties = {}
    for name in probas:
        if name == best:
            continue
        low, high = tr.bootstrap_ap_difference(
            y_val, probas[best], probas[name], seed=cfg.seed
        )
        ties[name] = {"diff_ci95": [low, high], "tied": bool(low <= 0)}

    # Repeat the best run of each model type over several seeds.
    finalists = {}
    for kind in ("logreg", "forest"):
        of_kind = [n for n in ap if configs[n].model_type == kind]
        if of_kind:
            finalists[kind] = max(of_kind, key=ap.get)
    seed_summary = {}
    for kind, name in finalists.items():
        scores = []
        for s in plan["seeds"]:
            s_cfg = with_values(configs[name], {"seed": s}, "seed repeat")
            _, _, m = _fit_score(s_cfg, split)
            runlog.log(f"{name}@seed{s}", s_cfg.model_params(), fp, m, "seeds")
            rows.append(
                _csv_row(f"{name}@seed{s}", "seeds", s_cfg.model_params(), fp, m)
            )
            scores.append(m["average_precision"])
        seed_summary[name] = {
            "model_type": kind,
            "settings": _model_identity(configs[name]),
            "seeds": plan["seeds"],
            "average_precision": scores,
            "mean": round(float(np.mean(scores)), 4),
            "min": round(float(min(scores)), 4),
            "max": round(float(max(scores)), 4),
        }
        print(f"{name:18} seeds {plan['seeds']}: {scores}")

    chosen = best
    threshold = tr.threshold_for_recall(y_val, probas[chosen], plan["target_recall"])
    at_threshold = tr.score(y_val, probas[chosen], threshold)

    reports = Path(cfg.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    with (reports / "results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _write_json(
        reports / "selection.json",
        {
            "selection_metric": tr.SELECTION_METRIC,
            "data_fingerprint": fp,
            "baseline_val": base,
            "best": chosen,
            "best_settings": configs[chosen].model_params(),
            "val_average_precision": ap,
            "ties_with_best": ties,
            "seed_summary": seed_summary,
            "target_recall": plan["target_recall"],
            "suggested_threshold": threshold,
            "val_at_suggested_threshold": at_threshold,
        },
    )
    print(f"best on validation: {chosen} (AP={ap[chosen]})")
    print(f"threshold for recall >= {plan['target_recall']}: {threshold}")
    print(f"wrote {reports / 'results.csv'} and {reports / 'selection.json'}")


def read_sweep(path: str) -> dict[str, Any]:
    plan = read_yaml(path)
    for key in ("runs", "seeds", "target_recall"):
        if key not in plan:
            raise ConfigError(f"Sweep file {path} needs a {key!r} entry")
    if len(plan["seeds"]) < 3:
        raise ConfigError("Sweep file needs at least three seeds")
    return plan


def _metadata(cfg: Config, df, split, fp: str, metrics, baseline, note: str):
    meta = {
        "params": cfg.model_params(),
        "selection_metric": tr.SELECTION_METRIC,
        "data": {
            "source": "bike_data.make_station_hours() with default arguments",
            "n_rows": len(df),
            "n_train": len(split.train),
            "n_val": len(split.val),
            "n_test": len(split.test),
            "positive_rate": round(float(df["runs_empty"].mean()), 4),
            "fingerprint": fp,
            "ranges": data_mod.feature_ranges(split.train),
        },
        "metrics": metrics,
        "baseline": baseline,
        "note": note,
    }
    sel = Path(cfg.reports_dir) / "selection.json"
    if sel.is_file():
        summary = json.loads(sel.read_text(encoding="utf-8"))["seed_summary"]
        for s in summary.values():
            if s["settings"] == _model_identity(cfg) and cfg.seed in s["seeds"]:
                keep = ("seeds", "mean", "min", "max")
                meta["seed_summary"] = {k: s[k] for k in keep}
    return meta


def _model_identity(cfg: Config) -> dict[str, Any]:
    """The model settings without the seed and the threshold."""
    params = cfg.model_params()
    return {k: v for k, v in params.items() if k not in ("seed", "threshold")}


def cmd_final(cfg: Config, save: bool, note: str) -> None:
    """Score the test rows once for the chosen model and save the scores."""
    df, split, fp = _prepare(cfg)
    model, _, val = _fit_score(cfg, split, "val")
    X_test, y_test = split.xy("test")
    test = tr.score(y_test, tr.positive_proba(model, X_test), cfg.threshold)
    baseline = _baseline(cfg, split, ("val", "test"))
    final = {
        "settings": cfg.model_params(),
        "data_fingerprint": fp,
        "note": "Test rows scored once, for the chosen model, after the choice.",
        "val": val,
        "test": test,
        "baseline": baseline,
    }
    _write_json(Path(cfg.reports_dir) / "final.json", final)
    print(json.dumps({"val": val, "test": test}, indent=2))
    if save:
        meta = _metadata(cfg, df, split, fp, {"val": val, "test": test}, baseline, note)
        print("saved", save_version(model, meta, cfg.registry_dir))


def cmd_save(cfg: Config, note: str) -> None:
    """Save a version scored on validation rows only (no test scores)."""
    df, split, fp = _prepare(cfg)
    model, _, val = _fit_score(cfg, split, "val")
    baseline = _baseline(cfg, split, ("val",))
    meta = _metadata(cfg, df, split, fp, {"val": val}, baseline, note)
    print("saved", save_version(model, meta, cfg.registry_dir))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m stationwatch.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("sweep", "final", "save"):
        p = sub.add_parser(name)
        p.add_argument("--config", default="configs/base.yaml")
        p.add_argument(
            "--set", action="append", metavar="NAME=VALUE", help="override a setting"
        )
        if name == "sweep":
            p.add_argument("--sweep", default="configs/sweep.yaml")
        if name == "final":
            p.add_argument("--save", action="store_true", help="also save a version")
        if name in ("final", "save"):
            p.add_argument("--note", default="")
    args = parser.parse_args(argv)
    try:
        cfg = load_config(args.config, overrides=parse_overrides(args.set))
        if args.command == "sweep":
            cmd_sweep(cfg, args.sweep)
        elif args.command == "final":
            cmd_final(cfg, args.save, args.note)
        else:
            cmd_save(cfg, args.note)
    except ConfigError as err:
        print(f"Configuration error: {err}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
