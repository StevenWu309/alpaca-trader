"""Future labels only: never include these columns in model predictors."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from feature_engineering import validate_session_coverage


@dataclass(frozen=True)
class TargetSpec:
    horizon: int
    kind: str


TARGET_SPECS = {
    "direction_1d": TargetSpec(1, "close"),
    "direction_5d": TargetSpec(5, "close"),
    "direction_10d": TargetSpec(10, "close"),
    "direction_20d": TargetSpec(20, "close"),
    "excess_5d": TargetSpec(5, "excess"),
    "excess_20d": TargetSpec(20, "excess"),
    "next_open_1d": TargetSpec(1, "next_open"),
    "next_open_5d": TargetSpec(5, "next_open"),
    "next_open_10d": TargetSpec(10, "next_open"),
    "next_open_20d": TargetSpec(20, "next_open"),
}

DEFAULT_CONTINUOUS_TARGETS = (
    "next_open_1d", "next_open_5d", "next_open_10d", "next_open_20d"
)


def build_target_frames(featured_df, spy_df, names, feature_columns,
                        holdout_start="2025-01-01"):
    """Return one frame per target with identical pre-holdout eligible rows.

    Features are known after today's close. Horizon h ends at the close
    h market sessions later. Next-open labels enter at t+1 open, not t close.
    Excess labels subtract SPY's close-to-close price return over the same dates.
    """
    names = list(names)
    if not names or len(set(names)) != len(names) or any(
        name not in TARGET_SPECS for name in names
    ):
        raise ValueError("Select unique, known target names")
    holdout = pd.to_datetime(holdout_start, utc=True)
    if pd.isna(holdout):
        raise ValueError("Invalid holdout date")
    frame = featured_df.loc[featured_df["timestamp"] < holdout].copy()
    frame = frame.sort_values(["symbol", "timestamp"]).reset_index(drop=True)
    spy = spy_df.loc[spy_df["timestamp"] < holdout].sort_values("timestamp")
    if frame.empty or spy.empty:
        raise ValueError("No pre-holdout bars")
    if frame.duplicated(["symbol", "timestamp"]).any():
        raise ValueError("Duplicate stock sessions")
    validate_session_coverage(frame, spy)
    benchmark = spy.set_index("timestamp")["close"]
    grouped = frame.groupby("symbol", sort=False)
    eligible = frame[list(feature_columns)].replace(
        [np.inf, -np.inf], np.nan
    ).notna().all(axis=1)
    labels = {}
    for name in names:
        spec = TARGET_SPECS[name]
        end = grouped["timestamp"].shift(-spec.horizon)
        end_price = grouped["close"].shift(-spec.horizon)
        entry = grouped["open"].shift(-1) if spec.kind == "next_open" else frame["close"]
        future_return = end_price / entry - 1
        if spec.kind == "excess":
            spy_start = frame["timestamp"].map(benchmark)
            spy_end = end.map(benchmark)
            future_return = future_return - (spy_end / spy_start - 1)
        future_return = future_return.replace([np.inf, -np.inf], np.nan)
        labels[name] = (future_return, end)
        # All annual folds share the same rows, including boundary purges
        # for the longest selected horizon. No 2025 prices enter labels.
        eligible &= future_return.notna() & end.notna()
        eligible &= end.dt.year.eq(frame["timestamp"].dt.year)
    if not eligible.any():
        raise ValueError("No common eligible rows for selected targets")
    frames = {}
    for name, (future_return, end) in labels.items():
        result = frame.loc[eligible].copy()
        result["future_return"] = future_return.loc[eligible]
        result["target_timestamp"] = end.loc[eligible]
        result["target"] = (result["future_return"] > 0).astype(int)
        frames[name] = result.sort_values(["timestamp", "symbol"]).reset_index(drop=True)
    return frames
