import pytest

from stationwatch.registry import (
    IntegrityError,
    VersionNotFoundError,
    list_versions,
    load_version,
    save_version,
)


def test_two_saves_make_two_versions_and_load(tmp_path, trained):
    model, meta = trained
    root = tmp_path / "registry"
    assert save_version(model, meta, root) == "v0001"
    first_bytes = (root / "v0001" / "model.joblib").read_bytes()
    assert save_version(model, meta, root) == "v0002"
    assert list_versions(root) == ["v0001", "v0002"]
    assert (root / "v0001" / "model.joblib").read_bytes() == first_bytes

    _, by_name = load_version(root, "v0001")
    _, latest = load_version(root, "latest")
    assert by_name["version"] == "v0001" and latest["version"] == "v0002"
    for name in ("model.joblib", "metadata.json", "MODEL_CARD.md"):
        assert (root / "v0002" / name).is_file()


def test_damaged_model_file_is_refused(tmp_path, trained):
    model, meta = trained
    root = tmp_path / "registry"
    save_version(model, meta, root)
    path = root / "v0001" / "model.joblib"
    data = bytearray(path.read_bytes())
    data[-10] ^= 0xFF  # flip one byte
    path.write_bytes(bytes(data))
    with pytest.raises(IntegrityError, match="Refusing to load"):
        load_version(root, "v0001")


def test_missing_version_names_the_available_ones(tmp_path, trained):
    model, meta = trained
    save_version(model, meta, tmp_path)
    with pytest.raises(VersionNotFoundError, match="'v9999'.*Available: v0001"):
        load_version(tmp_path, "v9999")
