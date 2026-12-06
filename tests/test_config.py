import pytest

from stationwatch.config import Config, ConfigError, load_config, parse_overrides


@pytest.fixture
def yaml_file(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("seed: 1\nthreshold: 0.4\n", encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("use_file", "env", "overrides", "expected_seed", "expected_threshold"),
    [
        (False, {}, {}, 42, 0.5),  # defaults in the code
        (True, {}, {}, 1, 0.4),  # the file beats the defaults
        (True, {"STATIONWATCH_SEED": "2"}, {}, 2, 0.4),  # env beats the file
        (True, {"STATIONWATCH_SEED": "2"}, {"seed": "3"}, 3, 0.4),  # override wins
        (False, {"STATIONWATCH_THRESHOLD": "0.3"}, {}, 42, 0.3),
    ],
)
def test_precedence(
    yaml_file, use_file, env, overrides, expected_seed, expected_threshold
):
    cfg = load_config(yaml_file if use_file else None, env=env, overrides=overrides)
    assert cfg.seed == expected_seed
    assert cfg.threshold == expected_threshold


@pytest.mark.parametrize(
    "values",
    [
        {"threshold": 1.5},
        {"model_type": "xgboost"},
        {"logreg_c": 0},
        {"forest_n_estimators": 0},
        {"seed": "abc"},
    ],
)
def test_invalid_values_stop_with_clear_message(values):
    with pytest.raises(ConfigError, match="must|Invalid"):
        load_config(None, env={}, overrides=values)


def test_misspelled_setting_is_named_with_a_suggestion(tmp_path):
    path = tmp_path / "typo.yaml"
    path.write_text("treshold: 0.3\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="Unknown setting 'treshold'.*'threshold'"):
        load_config(path, env={})
    with pytest.raises(ConfigError, match="Unknown setting 'sed'"):
        load_config(None, env={"STATIONWATCH_SED": "1"})


def test_config_is_frozen_and_overrides_parse():
    cfg = Config()
    with pytest.raises(AttributeError):
        cfg.seed = 7
    assert parse_overrides(["seed=7", "threshold=0.3"]) == {
        "seed": "7",
        "threshold": "0.3",
    }
    with pytest.raises(ConfigError):
        parse_overrides(["seed"])
