"""Load the station-hours, split them once, and fingerprint the training rows."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from bike_data import FEATURES, TARGET, make_station_hours


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def xy(self, part: str) -> tuple[pd.DataFrame, pd.Series]:
        frame = getattr(self, part)
        return frame[FEATURES], frame[TARGET]


def load_data() -> pd.DataFrame:
    """The 6,000 invented rows, always with the default arguments."""
    return make_station_hours()


def split_data(df: pd.DataFrame, seed: int) -> Split:
    """Stratified 60/20/20 split into train, validation and test rows."""
    train, rest = train_test_split(
        df, test_size=0.4, stratify=df[TARGET], random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=0.5, stratify=rest[TARGET], random_state=seed
    )
    return Split(train=train, val=val, test=test)


def fingerprint(df: pd.DataFrame) -> str:
    """A SHA-256 hash of the rows, their order, index and columns."""
    h = hashlib.sha256()
    h.update(",".join(map(str, df.columns)).encode())
    h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    return h.hexdigest()


def feature_ranges(df: pd.DataFrame) -> dict[str, list[float]]:
    """Smallest and largest value of each feature in the given rows."""
    return {c: [float(df[c].min()), float(df[c].max())] for c in FEATURES}
