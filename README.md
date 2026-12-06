# stationwatch: will this station run out of bikes?

Model card: [registry/v0002/MODEL_CARD.md](registry/v0002/MODEL_CARD.md)

Run: `MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve`
(PowerShell: `$env:MODEL_ROOT = "registry"; $env:MODEL_VERSION = "v0002"; python -m stationwatch.serve`)

## What it does

Estimates the chance that a Lakeshore Bike Share station runs out of bikes in
the next hour, from eight inputs (hour, weekday, temperature, rain, docks,
bikes now, nearby event, minutes since the last restock). At 0.26 or above the
app raises a warning, so the operations team can send a van early. The data is
invented (`bike_data.py`, given and unchanged).

## How to run it (conda, the sweep, the app, pytest)

Run every command from the repository root (`bike_data.py` lives there).

```bash
conda env create -f environment.yml
conda activate lab10-ship-a-model

# 1. the sweep: baseline + 8 runs + seed repeats -> reports/results.csv, selection.json
python -m stationwatch.cli sweep --config configs/base.yaml --sweep configs/sweep.yaml

# 2. score the test rows once for the chosen model -> reports/final.json
python -m stationwatch.cli final --config configs/ship.yaml

# 3. the app
MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve

# checks
python -m ruff format --check .
python -m ruff check .
python -m pytest
```

Steps 1 and 2 recreate every file in `reports/` except `app_check.txt` with
the same numbers (checked: two runs give identical files).

**Platform note.** The numbers in `reports/` come from an Apple Silicon Mac
(macOS arm64). On an x86 Linux machine the random-forest scores differ in the
fourth decimal (e.g. 0.7420 instead of 0.7417 for depth 8, leaf 5), because
floating-point sums in tree building are not identical across CPU types.
The logistic regressions, the choice, the threshold and every test score are
identical on both. `registry/v0001` (a forest) was saved on x86 Linux, so its
card shows 0.742 (mean 0.7436 over seeds) rather than 0.7417 (0.7435). They do not touch
`registry/`. To save a new version, add `--save` to `final`, or use
`python -m stationwatch.cli save --config <file>` (validation scores only).

## Configuration (the order of precedence, and .env.example)

All settings live in one frozen `Config` dataclass (`src/stationwatch/config.py`),
checked when it is built. Weakest first:

1. defaults in the code
2. a YAML file (`--config configs/base.yaml`, `forest.yaml`, `ship.yaml`)
3. `STATIONWATCH_*` environment variables, e.g. `STATIONWATCH_SEED=7`
4. command-line overrides, e.g. `--set threshold=0.3`

Settings: `seed`, `split_seed`, `model_type` (`logreg` or `forest`),
`logreg_c`, `forest_n_estimators`, `forest_max_depth`, `forest_min_samples_leaf`,
`threshold`, `runs_dir`, `registry_dir`, `reports_dir`. A misspelled setting
stops the run and suggests the right name (`Unknown setting 'treshold' ... Did
you mean 'threshold'?`); an invalid value stops it with what is allowed.

`.env.example` names the app's settings (`MODEL_ROOT`, `MODEL_VERSION`, `HOST`,
`PORT`). Copy it to `.env` for local use; `.env` is ignored by Git. There are
no secrets in this project.

## Data and split

6,000 invented station-hours from `make_station_hours()` with default
arguments. About 25% are labelled 1 (ran empty). One stratified 60/20/20 split
(3,600 / 1,200 / 1,200 rows) with `split_seed` 2026, made before anything is
fitted. The SHA-256 fingerprint of the training rows
(`ca7424f21aea...`) is stored with every run and every version.

## Experiments (what you tried, how you chose, the seeds)

Chosen on **average precision** (area under the precision-recall curve) on the
validation rows: a model that always says "no" has 75% accuracy but finds no
empty station, and average precision does not reward that. The most-common-label
baseline scores 0.252.

| Run | Validation AP |
|---|---:|
| baseline (always "no") | 0.2517 |
| logreg C=0.01 / 0.1 / 1 / 10 | 0.7518 / **0.7529** / 0.7523 / 0.7523 |
| forest depth 4 | 0.7286 |
| forest depth 8, leaf 5 | 0.7417 |
| forest full depth, leaf 10 | 0.7301 |
| forest full depth, leaf 1 | 0.7155 |

Every run is logged as it happens in `runs/runs.jsonl` (settings, data
fingerprint, Git commit, validation metrics) and summarised in
`reports/results.csv`. The best run of each kind was repeated on seeds 42, 43
and 44: logistic regression C=0.1 scored 0.7529 every time (its fit is
deterministic), the forest 0.7435 on average (range 0.7417 to 0.7448).

A paired bootstrap of the AP difference on the validation rows
(`reports/selection.json`) shows the other three logistic regressions and two
forests (depth 8 leaf 5, full depth leaf 10) are **effectively tied** with the
best. Tie broken in favour of logistic regression C=0.1: highest AP, no seed
variance, smaller and easier to explain. The warning threshold 0.26 is the
highest one with validation recall of at least 0.80. Test rows were scored
once, afterwards (`reports/final.json`).

## Versions (what each version is, and the pickle warning)

| Version | What it is | Shipped |
|---|---|---|
| `v0001` | Random forest (300 trees, depth 8, leaf 5), threshold 0.5. Runner-up, tied on validation; kept for comparison. Test rows not scored. | no |
| `v0002` | Logistic regression C=0.1, threshold 0.26. The chosen model. | **yes** |

Each version folder holds `model.joblib`, `metadata.json` (settings, metrics,
data fingerprint, library versions, SHA-256 of the model file) and
`MODEL_CARD.md`, written by `card.py` from the metadata. A save creates the
next free folder and never overwrites. Loading refuses a model file whose hash
does not match.

**Pickle warning:** `model.joblib` files are pickles. Loading a pickle can run
any code that was put in it, so only load files this project saved itself.
Never load a model file someone else sent you; the hash check catches damage,
not a file that was replaced together with its metadata.

## Running the app (environment variables, which version you ship)

The app reads `MODEL_ROOT` (default `registry`) and `MODEL_VERSION` (required)
and listens on `HOST:PORT` (default `127.0.0.1:7860`). **We ship `v0002`.** If
you save a new version, the app keeps serving whatever `MODEL_VERSION` says;
change it on purpose. A version that does not exist stops the app with a
message that lists the available ones. Missing inputs, inputs outside the
ranges seen in training, and more bikes than docks get a plain message instead
of a prediction. Evidence: `reports/app_check.txt`.

## Tests

`python -m pytest` runs 29 tests (under 5 seconds) in `tests/`:
configuration precedence (parametrized), invalid and misspelled settings, split
sizes and overlap, fingerprint repeat/change, identical metrics for identical
settings, model beats the baseline, the run log, versioning without overwrite
and loading by name and as latest, a damaged model file refused, model card
headings and baseline, and app inputs (good, missing, out of range, unknown
version).

## Limitations

- Invented data only: no claim is made about real stations.
- Misses about 1 in 6 stations that run empty (50 of 302 on the test rows) and
  about 4 in 10 warnings are false alarms (176 of 428).
- Has not seen holidays, snow, outages, other dock counts, or inputs outside
  the training ranges (the app refuses those).
- One station and one hour ahead at a time; it ignores nearby stations.
