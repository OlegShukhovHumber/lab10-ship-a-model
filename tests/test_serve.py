import pytest

from stationwatch import serve
from stationwatch.registry import save_version


def test_good_input_gives_a_probability(trained, good_input):
    model, meta = trained
    meta = {**meta, "version": "v0001"}
    result = serve.predict(model, meta, good_input)
    assert 0.0 <= result["probability"] <= 1.0
    assert "Chance of running empty" in serve.describe(result)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"hour": None}, "Please fill in: Hour of day"),
        ({"rain_mm": None, "capacity": None}, "Please fill in"),
        ({"hour": 3}, "outside the range"),
        ({"temp_c": 80}, "outside the range"),
        ({"weekday": 2.5}, "whole number"),
        ({"bikes_now": 30, "capacity": 15}, "cannot be more than its docks"),
    ],
)
def test_bad_input_gives_a_clear_message(trained, good_input, changes, message):
    model, meta = trained
    with pytest.raises(serve.InputError, match=message):
        serve.predict(model, meta, {**good_input, **changes})


def test_app_refuses_to_start_with_unknown_version(
    tmp_path, trained, monkeypatch, capsys
):
    model, meta = trained
    save_version(model, meta, tmp_path)
    monkeypatch.setenv("MODEL_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_VERSION", "v9999")
    assert serve.main() == 1
    err = capsys.readouterr().err
    assert "'v9999' not found" in err and "Available: v0001" in err
    assert "Traceback" not in err
