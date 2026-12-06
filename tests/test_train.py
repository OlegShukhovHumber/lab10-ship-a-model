from stationwatch import train as tr
from stationwatch.cli import _baseline, _fit_score
from stationwatch.config import Config


def test_same_settings_give_identical_metrics(split):
    cfg = Config(model_type="forest", forest_n_estimators=30, forest_max_depth=6)
    _, proba_a, first = _fit_score(cfg, split)
    _, proba_b, second = _fit_score(cfg, split)
    assert first == second
    assert (proba_a == proba_b).all()
    other = Config(**{**cfg.to_dict(), "seed": 7})
    _, proba_c, _ = _fit_score(other, split)
    assert not (proba_a == proba_c).all()  # the seed is really used


def test_chosen_model_beats_baseline(cfg, split):
    _, _, model = _fit_score(cfg, split)
    base = _baseline(cfg, split, ("val",))["val"]
    assert base["recall"] == 0  # the baseline finds no empty stations
    assert model[tr.SELECTION_METRIC] > base[tr.SELECTION_METRIC] + 0.3
