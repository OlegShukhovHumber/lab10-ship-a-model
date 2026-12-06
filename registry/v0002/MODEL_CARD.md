# Model card: stationwatch v0002

## Intended use

Warns the Lakeshore Bike Share operations team, one hour ahead, that a station
is likely to run out of bikes, so a van can be sent early. The output is a
probability; the app raises a warning at 0.26 or above. It
supports a person deciding where to send a van. It is not meant to run the
vans on its own, to price trips, or to judge staff.

## Model

Logistic regression on standardised features (C = 0.1, seed 42). Saved as `model.joblib` (SHA-256
`eed2b4813eec21b9e3f249ad0e7e714e1d1369a21dea0eaffd267adee8ac62ff`). Shipped version. Warning threshold set on validation rows for recall of at least 0.80.

## Data

6000 invented station-hour records from `bike_data.py`
(`make_station_hours()` with default arguments). Stratified 60/20/20 split
with seed 2026: 3600 training,
1200 validation and 1200 test rows. About
25% of rows ran empty. Training-row fingerprint
(SHA-256): `ca7424f21aeabc7fbb4be7d47b4c0900480ebc22ffcbf423baac608abaf94fc7`.

## Results

The baseline always answers "will not run empty". It is right about three
times in four and catches no empty stations at all, which is why the choice
was made on average precision and not on accuracy.

| Measure | Baseline (val) | Model (val) | Baseline (test) | Model (test) |
|---|---:|---:|---:|---:|
| Average precision (chosen on) | 0.2517 | 0.7529 | 0.2517 | 0.7497 |
| ROC AUC | 0.5 | 0.8929 | 0.5 | 0.9037 |
| Accuracy | 0.7483 | 0.7983 | 0.7483 | 0.8117 |
| Recall (empty stations caught) | 0.0 | 0.8013 | 0.0 | 0.8344 |
| Precision (warnings that were right) | 0.0 | 0.5708 | 0.0 | 0.5888 |
| Missed empty stations | 302 | 60 | 302 | 50 |
| False alarms | 0 | 182 | 0 | 176 |

The test rows were scored once, for this chosen model only, after the choice was made on the validation rows. Over seeds [42, 43, 44], validation average precision was 0.7529 on average (range 0.7529 to 0.7529). The seed does not change this model: its fit is deterministic.

Where it does worst: On the test rows, at threshold 0.26, the model missed 50 of 302 stations that ran empty, and 176 of its 428 warnings were false alarms.

## Limits

- Trained and tested only on invented data. It has not seen a single real
  station-hour, so its numbers say nothing yet about real stations.
- It has only seen these input ranges: hour 5 to 22, weekday 0 to 6, temp_c -16.3 to 49.5, rain_mm 0 to 3.9, capacity 15 to 35, bikes_now 0 to 34, event_nearby 0 to 1, minutes_since_restock 0 to 719. The app refuses inputs
  outside them.
- It has not seen holidays, snow, closures, station outages, or stations
  with other dock counts than those listed.
- It looks one hour ahead only, one station at a time, and knows nothing
  about nearby stations or bikes already on the way.
- The rate of empty stations may change over time; the threshold and scores
  must be checked again on real, recent data before it is trusted.
