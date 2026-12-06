# Hand-over note: StationWatch v0002

**What it is.** StationWatch gives the chance that a station runs out of bikes
in the next hour. We ship `registry/v0002`: a logistic regression (C = 0.1)
that raises a warning at 0.26 or above. Start it from the repository root with
`MODEL_ROOT=registry MODEL_VERSION=v0002 python -m stationwatch.serve`.

**How we chose it.** Only about one station-hour in four runs empty, so a model
that always says "no" is 75% accurate and catches nothing. We therefore chose
on average precision, which rewards ranking the empty stations first. The
always-"no" baseline scores 0.252 on the validation rows. Of eight runs (four
logistic regressions, four random forests) the best was logistic regression
C = 0.1 at 0.753. A bootstrap of the differences on the same
validation rows shows the other logistic regressions and two forests (0.742
and 0.730) are effectively tied with it, so we cannot claim it is better than
them. We broke the tie in favour of the logistic regression: it does not change
with the seed and is easier to explain. The
threshold was then set on validation rows to catch at least 80% of empty
stations.

**What it scores.** Over seeds 42, 43 and 44 the validation average precision
was 0.7529 each time (range 0); the tied forest ranged 0.742 to 0.745. The
test rows were scored once, after the choice: average precision 0.750, recall
0.83, precision 0.59. A figure accuracy hides: the forest at threshold 0.5 has
higher validation accuracy (84.5% against 79.8%) but misses 122 of 302 empty
stations, against 60 for the shipped model.

**How to trace and repeat it.** Settings are in `configs/` and in each
version's `metadata.json`, together with the training-row fingerprint
(`ca7424f21aea...`), library versions and the model file's hash. Every run is
in `runs/runs.jsonl` and `reports/results.csv`. Recreate `reports/` with
`python -m stationwatch.cli sweep` then
`python -m stationwatch.cli final --config configs/ship.yaml`.

**Where it fails.** On the test rows it missed 50 of 302 stations that ran
empty, and 176 of its 428 warnings were false alarms: expect roughly two wasted
van trips for every five warnings. It was trained on invented data, so none of
these numbers is known for real stations yet. It has not seen holidays, snow,
outages or unusual station sizes, and it refuses inputs outside its training
ranges. It ignores nearby stations and vans already on the way.
Check it on real records before relying on it.
