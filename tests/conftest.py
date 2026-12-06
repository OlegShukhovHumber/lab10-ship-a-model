import pytest

from stationwatch import data as data_mod
from stationwatch.cli import _baseline, _fit_score, _metadata
from stationwatch.config import Config


@pytest.fixture(scope="session")
def frame():
    return data_mod.load_data()


@pytest.fixture(scope="session")
def split(frame):
    return data_mod.split_data(frame, seed=2026)


@pytest.fixture
def cfg(tmp_path):
    return Config(
        model_type="logreg",
        logreg_c=0.1,
        runs_dir=str(tmp_path / "runs"),
        registry_dir=str(tmp_path / "registry"),
        reports_dir=str(tmp_path / "reports"),
    )


@pytest.fixture
def trained(cfg, frame, split):
    """A fitted model and the metadata a version would store."""
    model, _, val = _fit_score(cfg, split)
    fp = data_mod.fingerprint(split.train)
    baseline = _baseline(cfg, split, ("val",))
    meta = _metadata(cfg, frame, split, fp, {"val": val}, baseline, "test fixture")
    return model, meta


@pytest.fixture
def ranges(split):
    return data_mod.feature_ranges(split.train)


@pytest.fixture
def good_input():
    """A weekday-morning station with few bikes left."""
    return {
        "hour": 8,
        "weekday": 1,
        "temp_c": 18.0,
        "rain_mm": 0.0,
        "capacity": 23,
        "bikes_now": 2,
        "event_nearby": 0,
        "minutes_since_restock": 300,
    }
