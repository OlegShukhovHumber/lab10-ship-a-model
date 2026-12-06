# Model card: stationwatch v0001

## Intended use

Warns the Lakeshore Bike Share operations team, one hour ahead, that a station
is likely to run out of bikes, so a van can be sent early. The output is a
probability; the app raises a warning at 0.5 or above. It
supports a person deciding where to send a van. It is not meant to run the
vans on its own, to price trips, or to judge staff.

## Model

Random forest of 300 trees (max_depth = 8, min_samples_leaf = 5, seed 42). Saved as `model.joblib` (SHA-256
`6b3cf2e155dfb91acc70df8747af925bb3b687c54446eef5fa5f5ab395b42186`). Runner-up kept for comparison: a random forest effectively tied with the chosen model on validation. Not shipped.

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

| Measure | Baseline (val) | Model (val) |
|---|---:|---:|
| Average precision (chosen on) | 0.2517 | 0.742 |
| ROC AUC | 0.5 | 0.8842 |
| Accuracy | 0.7483 | 0.845 |
| Recall (empty stations caught) | 0.0 | 0.596 |
| Precision (warnings that were right) | 0.0 | 0.7377 |
| Missed empty stations | 302 | 122 |
| False alarms | 0 | 64 |

The test rows were not scored for this version: it was not the chosen model, and the test rows are kept for the chosen model only. Over seeds [42, 43, 44], validation average precision was 0.7436 on average (range 0.742 to 0.7448).

Where it does worst: On the validation rows, at threshold 0.5, the model missed 122 of 302 stations that ran empty, and 64 of its 244 warnings were false alarms.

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
