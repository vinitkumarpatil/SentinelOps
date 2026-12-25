"""Chronological, zero-leakage training pipeline for IsolationForest anomaly detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.ml.config import get_ml_settings
from backend.ml.features import build_feature_frame, get_feature_columns
from backend.ml.schemas import (
    ArtifactMetadata,
    ConfusionMatrix,
    EvaluationMetrics,
    FeatureConfig,
    SplitSummary,
    TrainingMetrics,
)
from backend.ml.simulator import load_telemetry_from_sqlite

logger = logging.getLogger(__name__)

MODEL_VERSION = "1.0.0"
BASELINE_STD_FLOOR = 1e-6


@dataclass(frozen=True)
class ChronologicalSplits:
    """Strictly non-overlapping chronological train/validation/test DataFrames."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame


def chronological_split(
    df: pd.DataFrame,
    *,
    train_fraction: float = 0.50,
    val_fraction: float = 0.25,
) -> ChronologicalSplits:
    """Split telemetry chronologically on unique timestamps with zero leakage.

    Enforces that the training split contains exclusively normal baseline rows.
    """
    if df.empty:
        raise ValueError("Cannot split an empty feature DataFrame")
    if not (0.0 < train_fraction < 1.0) or not (0.0 < val_fraction < 1.0):
        raise ValueError("Split fractions must lie strictly in (0, 1)")
    if train_fraction + val_fraction >= 1.0:
        raise ValueError("train_fraction + val_fraction must be strictly less than 1.0")
    if "is_anomaly" not in df.columns:
        raise ValueError("Feature DataFrame must include 'is_anomaly' column for training")

    timestamps = pd.to_datetime(df["timestamp"], utc=True)
    unique_ts = sorted(timestamps.unique())
    if len(unique_ts) < 6:
        raise ValueError(f"Need at least 6 unique timestamps to split; got {len(unique_ts)}")

    train_end_idx = int(len(unique_ts) * train_fraction)
    val_end_idx = int(len(unique_ts) * (train_fraction + val_fraction))
    train_end_idx = max(1, min(train_end_idx, len(unique_ts) - 2))
    val_end_idx = max(train_end_idx + 1, min(val_end_idx, len(unique_ts) - 1))

    train_cutoff = unique_ts[train_end_idx - 1]
    val_cutoff = unique_ts[val_end_idx - 1]

    ordered = df.copy()
    ordered["timestamp"] = timestamps
    ordered = ordered.sort_values(["timestamp", "service_name"], kind="mergesort")

    train_df = ordered[ordered["timestamp"] <= train_cutoff].reset_index(drop=True)
    val_df = ordered[
        (ordered["timestamp"] > train_cutoff) & (ordered["timestamp"] <= val_cutoff)
    ].reset_index(drop=True)
    test_df = ordered[ordered["timestamp"] > val_cutoff].reset_index(drop=True)

    train_anomalies = int(train_df["is_anomaly"].astype(bool).sum())
    if train_anomalies > 0:
        raise ValueError(
            f"Training split must contain only normal baseline rows, found {train_anomalies} "
            "anomalies"
        )
    if int(val_df["is_anomaly"].astype(bool).sum()) == 0:
        raise ValueError("Validation split must contain at least one anomaly for threshold tuning")
    if int(test_df["is_anomaly"].astype(bool).sum()) == 0:
        raise ValueError("Test split must contain at least one anomaly for evaluation")

    return ChronologicalSplits(train=train_df, val=val_df, test=test_df)


def compute_anomaly_scores(pipeline: Pipeline, features: pd.DataFrame) -> NDArray[np.float64]:
    """Compute higher-is-more-anomalous scores from a fitted IsolationForest pipeline."""
    raw_decision: NDArray[np.float64] = np.asarray(
        pipeline.decision_function(features),
        dtype=np.float64,
    )
    return -raw_decision


def tune_threshold_for_f1(
    y_true: NDArray[np.int_],
    scores: NDArray[np.float64],
) -> tuple[float, float]:
    """Select the anomaly score threshold maximizing F1 on the validation split.

    When multiple adjacent thresholds tie for the best F1, picks the midpoint of
    the plateau for smoother generalization to unseen windows.
    """
    if len(y_true) == 0 or len(y_true) != len(scores):
        raise ValueError("y_true and scores must be non-empty arrays of identical length")
    if int(np.sum(y_true == 1)) == 0 or int(np.sum(y_true == 0)) == 0:
        raise ValueError("Validation labels must include both normal (0) and anomaly (1) classes")

    unique_scores = np.unique(np.sort(scores))
    if len(unique_scores) == 1:
        candidates = unique_scores
    else:
        midpoints = (unique_scores[:-1] + unique_scores[1:]) / 2.0
        candidates = np.concatenate([unique_scores[:1], midpoints, unique_scores[-1:]])

    best_f1 = -1.0
    best_thresholds: list[float] = []

    for candidate in candidates:
        preds = (scores >= candidate).astype(np.int_)
        score_f1 = float(f1_score(y_true, preds, zero_division=0))
        if score_f1 > best_f1 + 1e-12:
            best_f1 = score_f1
            best_thresholds = [float(candidate)]
        elif abs(score_f1 - best_f1) <= 1e-12:
            best_thresholds.append(float(candidate))

    chosen_threshold = float(best_thresholds[len(best_thresholds) // 2])
    return chosen_threshold, best_f1


def compute_evaluation_metrics(
    y_true: NDArray[np.int_],
    y_pred: NDArray[np.int_],
) -> EvaluationMetrics:
    """Compute precision, recall, F1, and binary confusion matrix."""
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    return EvaluationMetrics(
        precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        recall=round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        f1=round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        confusion_matrix=ConfusionMatrix(tn=tn, fp=fp, fn=fn, tp=tp),
    )


def compute_per_fault_recall(df: pd.DataFrame, y_pred: NDArray[np.int_]) -> dict[str, float]:
    """Compute detection recall broken down by injected `fault_type`."""
    if "fault_type" not in df.columns:
        return {}

    per_fault: dict[str, float] = {}
    fault_series = df["fault_type"]
    for fault_name in sorted(f for f in fault_series.dropna().unique()):
        mask = (fault_series == fault_name).to_numpy()
        total = int(np.sum(mask))
        if total > 0:
            detected = int(np.sum(y_pred[mask] == 1))
            per_fault[str(fault_name)] = round(detected / total, 6)
    return per_fault


def train_and_evaluate(
    raw_df: pd.DataFrame,
    *,
    feature_config: FeatureConfig | None = None,
    seed: int = 42,
    n_estimators: int = 200,
    train_fraction: float = 0.50,
    val_fraction: float = 0.25,
    model_output_path: Path | str | None = None,
    metrics_output_path: Path | str | None = None,
) -> TrainingMetrics:
    """Train IsolationForest strictly on normal baseline and persist artifacts."""
    cfg = feature_config if feature_config is not None else FeatureConfig()
    feature_columns = list(get_feature_columns(cfg))

    feature_df = build_feature_frame(raw_df, config=cfg)
    splits = chronological_split(
        feature_df,
        train_fraction=train_fraction,
        val_fraction=val_fraction,
    )

    x_train = splits.train[feature_columns]
    x_val = splits.val[feature_columns]
    x_test = splits.test[feature_columns]
    y_val = splits.val["is_anomaly"].astype(np.int_).to_numpy()
    y_test = splits.test["is_anomaly"].astype(np.int_).to_numpy()

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                IsolationForest(
                    n_estimators=n_estimators,
                    contamination="auto",
                    random_state=seed,
                    n_jobs=1,
                ),
            ),
        ]
    )
    pipeline.fit(x_train)

    # Fit attribution baseline statistics strictly on the normal training window.
    baseline_means: dict[str, float] = {col: float(x_train[col].mean()) for col in feature_columns}
    baseline_stds: dict[str, float] = {
        col: max(float(x_train[col].std(ddof=0)), BASELINE_STD_FLOOR) for col in feature_columns
    }

    val_scores = compute_anomaly_scores(pipeline, x_val)
    threshold, _ = tune_threshold_for_f1(y_val, val_scores)
    val_preds = (val_scores >= threshold).astype(np.int_)
    val_metrics = compute_evaluation_metrics(y_val, val_preds)

    test_scores = compute_anomaly_scores(pipeline, x_test)
    test_preds = (test_scores >= threshold).astype(np.int_)
    test_metrics = compute_evaluation_metrics(y_test, test_preds)
    per_fault = compute_per_fault_recall(splits.test, test_preds)

    trained_at = datetime.now(tz=UTC)
    split_summary = SplitSummary(
        train_rows=len(splits.train),
        val_rows=len(splits.val),
        test_rows=len(splits.test),
        train_anomalies=int(splits.train["is_anomaly"].astype(bool).sum()),
        val_anomalies=int(splits.val["is_anomaly"].astype(bool).sum()),
        test_anomalies=int(splits.test["is_anomaly"].astype(bool).sum()),
        train_start=splits.train["timestamp"].min().to_pydatetime(),
        train_end=splits.train["timestamp"].max().to_pydatetime(),
        val_start=splits.val["timestamp"].min().to_pydatetime(),
        val_end=splits.val["timestamp"].max().to_pydatetime(),
        test_start=splits.test["timestamp"].min().to_pydatetime(),
        test_end=splits.test["timestamp"].max().to_pydatetime(),
    )

    metrics = TrainingMetrics(
        model_version=MODEL_VERSION,
        trained_at=trained_at,
        random_seed=seed,
        feature_count=len(feature_columns),
        feature_columns=feature_columns,
        threshold=round(threshold, 6),
        precision=test_metrics.precision,
        recall=test_metrics.recall,
        f1=test_metrics.f1,
        confusion_matrix=test_metrics.confusion_matrix,
        validation_metrics=val_metrics,
        test_metrics=test_metrics,
        per_fault_recall=per_fault,
        split_summary=split_summary,
    )

    metadata = ArtifactMetadata(
        model_version=MODEL_VERSION,
        trained_at=trained_at,
        feature_columns=feature_columns,
        feature_config=cfg,
        threshold=threshold,
        baseline_means=baseline_means,
        baseline_stds=baseline_stds,
    )

    if model_output_path is not None:
        model_target = Path(model_output_path)
        model_target.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "pipeline": pipeline,
                "metadata": metadata.model_dump(mode="json"),
            },
            model_target,
        )

    if metrics_output_path is not None:
        metrics_target = Path(metrics_output_path)
        metrics_target.parent.mkdir(parents=True, exist_ok=True)
        metrics_target.write_text(metrics.model_dump_json(indent=2) + "\n", encoding="utf-8")

    return metrics


def main() -> None:
    """CLI entrypoint to train and persist the anomaly detector from SQLite telemetry."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_ml_settings()
    raw_df = load_telemetry_from_sqlite(settings.telemetry_db_path)
    metrics = train_and_evaluate(
        raw_df,
        seed=settings.telemetry_seed,
        model_output_path=settings.model_artifact_path,
        metrics_output_path=settings.model_metrics_path,
    )
    logger.info(
        "Trained model v%s | threshold=%.4f | test precision=%.4f recall=%.4f f1=%.4f | cm=%s",
        metrics.model_version,
        metrics.threshold,
        metrics.precision,
        metrics.recall,
        metrics.f1,
        metrics.confusion_matrix.model_dump(),
    )
    logger.info("Per-fault test recall: %s", metrics.per_fault_recall)


if __name__ == "__main__":
    main()
