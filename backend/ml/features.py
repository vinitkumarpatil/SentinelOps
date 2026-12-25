"""Deterministic, strictly causal rolling-window feature engineering pipeline."""

from __future__ import annotations

import pandas as pd

from backend.ml.schemas import FeatureConfig

RAW_METRIC_COLUMNS: tuple[str, ...] = (
    "cpu_pct",
    "memory_pct",
    "p95_latency_ms",
    "error_rate_pct",
    "db_conn_pool_pct",
)

REQUIRED_INPUT_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "service_name",
    *RAW_METRIC_COLUMNS,
)


def get_feature_columns(config: FeatureConfig | None = None) -> tuple[str, ...]:
    """Return the exact ordered tuple of engineered numeric feature column names."""
    cfg = config if config is not None else FeatureConfig()
    cols: list[str] = list(RAW_METRIC_COLUMNS)
    for col in RAW_METRIC_COLUMNS:
        cols.append(f"{col}_roll_mean_{cfg.window_size}")
        cols.append(f"{col}_roll_std_{cfg.window_size}")
        cols.append(f"{col}_lag_delta_{cfg.lag_steps}")
    cols.append("latency_to_error_ratio")
    return tuple(cols)


def build_feature_frame(
    df: pd.DataFrame,
    config: FeatureConfig | None = None,
) -> pd.DataFrame:
    """Compute strictly causal per-service rolling features without future leakage.

    All rolling windows are backward-looking (`center=False`), lag deltas reference
    strictly past steps (`shift(lag_steps)`), and initial warm-up rows with NaN
    history are dropped rather than backfilled.
    """
    cfg = config if config is not None else FeatureConfig()
    missing = [col for col in REQUIRED_INPUT_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required telemetry columns: {missing}")

    feature_columns = list(get_feature_columns(cfg))
    passthrough_cols = ["timestamp", "service_name"]
    for optional_col in ("is_anomaly", "fault_type"):
        if optional_col in df.columns:
            passthrough_cols.append(optional_col)

    if df.empty:
        return pd.DataFrame(columns=[*passthrough_cols, *feature_columns])

    working = df.copy()
    working["timestamp"] = pd.to_datetime(working["timestamp"], utc=True)
    working = working.sort_values(["service_name", "timestamp"], kind="mergesort").reset_index(
        drop=True
    )

    service_frames: list[pd.DataFrame] = []
    for _, group in working.groupby("service_name", sort=False):
        frame = group[passthrough_cols + list(RAW_METRIC_COLUMNS)].copy()

        for col in RAW_METRIC_COLUMNS:
            series = frame[col].astype(float)
            rolling = series.rolling(
                window=cfg.window_size,
                min_periods=cfg.window_size,
                center=False,
            )
            frame[f"{col}_roll_mean_{cfg.window_size}"] = rolling.mean()
            frame[f"{col}_roll_std_{cfg.window_size}"] = rolling.std(ddof=1)
            frame[f"{col}_lag_delta_{cfg.lag_steps}"] = series - series.shift(cfg.lag_steps)

        frame["latency_to_error_ratio"] = frame["p95_latency_ms"].astype(float) / (
            frame["error_rate_pct"].astype(float) + cfg.latency_error_epsilon
        )

        # Drop warm-up rows strictly (never backfill, which would leak future values).
        frame = frame.dropna(subset=feature_columns)
        service_frames.append(frame)

    if not service_frames:
        return pd.DataFrame(columns=[*passthrough_cols, *feature_columns])

    combined = pd.concat(service_frames, ignore_index=True)
    combined = combined.sort_values(["timestamp", "service_name"], kind="mergesort").reset_index(
        drop=True
    )
    return combined[[*passthrough_cols, *feature_columns]]
