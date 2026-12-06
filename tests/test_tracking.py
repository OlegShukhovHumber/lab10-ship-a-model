from stationwatch.tracking import RunLog


def test_run_log_records_runs_and_finds_the_best(tmp_path):
    log = RunLog(tmp_path / "runs")
    log.log("a", {"model_type": "logreg"}, "fp123", {"average_precision": 0.6})
    log.log("b", {"model_type": "forest"}, "fp123", {"average_precision": 0.7})
    log.log("c", {}, "fp123", {"average_precision": 0.9}, stage="seeds")

    runs = log.read()
    assert [r["name"] for r in runs] == ["a", "b", "c"]
    assert {"params", "data_fingerprint", "code_version", "val"} <= set(runs[0])
    assert runs[0]["data_fingerprint"] == "fp123"
    assert log.best("average_precision")["name"] == "b"  # sweep runs only
    assert log.best("average_precision", stage=None)["name"] == "c"
