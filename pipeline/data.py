"""Read-side access to the processed dataset (used by the Dash app / API layer)."""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from . import config


@lru_cache(maxsize=1)
def _laps() -> pd.DataFrame:
    if not config.LAPS_PATH.exists():
        raise FileNotFoundError(f"{config.LAPS_PATH} not found; run `python -m pipeline.build` first")
    return pd.read_parquet(config.LAPS_PATH)


def load_laps(clean_only: bool = False) -> pd.DataFrame:
    """All laps, or only representative ones (``is_clean``). Returns a shared frame: don't mutate."""
    df = _laps()
    return df[df["is_clean"]] if clean_only else df


@lru_cache(maxsize=1)
def load_sessions() -> pd.DataFrame:
    return pd.read_parquet(config.SESSIONS_PATH)
