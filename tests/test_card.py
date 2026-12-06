from stationwatch.registry import save_version


def test_model_card_has_headings_and_baseline(tmp_path, trained):
    model, meta = trained
    save_version(model, meta, tmp_path)
    card = (tmp_path / "v0001" / "MODEL_CARD.md").read_text(encoding="utf-8")
    for heading in ("Intended use", "Model", "Data", "Results", "Limits"):
        assert f"## {heading}\n" in card
    assert "Baseline (val)" in card
    assert str(meta["baseline"]["val"]["average_precision"]) in card
    assert "False alarms" in card and "Missed empty stations" in card
    assert "not scored for this version" in card  # no test scores in this fixture
