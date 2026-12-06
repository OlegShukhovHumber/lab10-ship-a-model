from stationwatch import data as data_mod


def test_split_sizes_and_no_overlap(frame, split):
    assert (len(split.train), len(split.val), len(split.test)) == (3600, 1200, 1200)
    train, val, test = (set(p.index) for p in (split.train, split.val, split.test))
    assert not train & val and not train & test and not val & test
    assert len(train | val | test) == len(frame)
    rate = frame["runs_empty"].mean()
    for part in (split.train, split.val, split.test):
        assert abs(part["runs_empty"].mean() - rate) < 0.01  # stratified


def test_fingerprint_repeats_and_changes_with_seed(frame, split):
    again = data_mod.split_data(data_mod.load_data(), seed=2026)
    other = data_mod.split_data(frame, seed=7)
    assert data_mod.fingerprint(again.train) == data_mod.fingerprint(split.train)
    assert data_mod.fingerprint(other.train) != data_mod.fingerprint(split.train)
