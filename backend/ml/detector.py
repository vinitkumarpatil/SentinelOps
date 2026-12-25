"""Inference wrapper exposing typed `IncidentAlert` outputs with z-score attribution."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import cast

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from backend.ml.config import get_ml_settings
from backend.ml.features import build_feature_frame
from backend.ml.schemas import (
    ArtifactMetadata,
    DetectionResult,
    FeatureContribution,
    IncidentAlert,
    ServiceName,
    Severity,
    TelemetryRecord,
)
from backend.ml.simulator import telemetry_to_dataframe
from backend.ml.train import BASELINE_STD_FLOOR, compute_anomaly_scores


def classify_severity(anomaly_score: float, threshold: float, max_abs_z: float) -> Severity:
    """Map anomaly score margin and peak z-score deviation to alert severity."""
    margin = anomaly_score - threshold
    if margin >= 0.12 or max_abs_z >= 10.0:
        return "critical"
    if margin >= 0.06 or max_abs_z >= 6.0:
        return "high"
    if margin >= 0.02 or max_abs_z >= 3.5:
        return "medium"
    return "low"


class AnomalyDetector:
    """Production anomaly detector emitting typed Pydantic `IncidentAlert` models."""

    def __init__(
        self,
        *,
        pipeline: Pipeline,
        metadata: ArtifactMetadata,
        threshold_override: float | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._metadata = metadata
        self._threshold = (
            float(threshold_override) if threshold_override is not None else metadata.threshold
        )

    @property
    def threshold(self) -> float:
        """Decision threshold applied to higher-is-more-anomalous scores."""
        return self._threshold

    @property
    def metadata(self) -> ArtifactMetadata:
        """Validated artifact metadata loaded alongside the model pipeline."""
        return self._metadata

    @classmethod
    def from_artifact(
        cls,
        model_path: Path | str | None = None,
        *,
        threshold_override: float | None = None,
    ) -> AnomalyDetector:
        """Load a persisted joblib bundle and validate its schema."""
        target = (
            Path(model_path) if model_path is not None else get_ml_settings().model_artifact_path
        )
        if not target.is_file():
            raise FileNotFoundError(f"Anomaly detector artifact not found: {target}")

        bundle = joblib.load(target)
        if not isinstance(bundle, dict) or "pipeline" not in bundle or "metadata" not in bundle:
            raise ValueError("Invalid anomaly detector artifact structure")

        pipeline = bundle["pipeline"]
        if not isinstance(pipeline, Pipeline):
            raise ValueError("Artifact 'pipeline' entry is not a scikit-learn Pipeline")

        metadata = ArtifactMetadata.model_validate(bundle["metadata"])
        return cls(
            pipeline=pipeline,
            metadata=metadata,
            threshold_override=threshold_override,
        )

    def _attribute_features(self, row: pd.Series, *, top_k: int) -> list[FeatureContribution]:
        """Rank features by absolute z-score deviation from the normal training baseline."""
        contributions: list[FeatureContribution] = []
        for col in self._metadata.feature_columns:
            value = float(row[col])
            mean = self._metadata.baseline_means[col]
            std = max(self._metadata.baseline_stds[col], BASELINE_STD_FLOOR)
            z_score = (value - mean) / std
            contributions.append(
                FeatureContribution(
                    feature_name=col,
                    value=round(value, 4),
                    baseline_mean=round(mean, 4),
                    z_score=round(z_score, 4),
                    abs_z_score=round(abs(z_score), 4),
                )
            )
        contributions.sort(key=lambda item: item.abs_z_score, reverse=True)
        return contributions[:top_k]

    def score_dataframe(
        self,
        df: pd.DataFrame,
        *,
        top_k: int = 5,
    ) -> list[DetectionResult]:
        """Score a raw telemetry DataFrame and emit alerts for detected anomalies."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if df.empty:
            return []

        feature_df = build_feature_frame(df, config=self._metadata.feature_config)
        if feature_df.empty:
            return []

        feature_matrix = feature_df[self._metadata.feature_columns]
        scores = compute_anomaly_scores(self._pipeline, feature_matrix)
        flags = scores >= self._threshold

        results: list[DetectionResult] = []
        for idx, is_anom_raw in enumerate(flags):
            row = feature_df.iloc[idx]
            ts = pd.Timestamp(row["timestamp"]).to_pydatetime()
            service = cast(ServiceName, str(row["service_name"]))
            score = round(float(np.asarray(scores[idx]).item()), 6)
            is_anomaly = bool(is_anom_raw)

            alert: IncidentAlert | None = None
            if is_anomaly:
                top_features = self._attribute_features(row, top_k=top_k)
                max_abs_z = top_features[0].abs_z_score
                severity = classify_severity(score, self._threshold, max_abs_z)
                alert = IncidentAlert(
                    timestamp=ts,
                    affected_service=service,
                    severity=severity,
                    anomaly_score=score,
                    threshold=round(self._threshold, 6),
                    is_anomaly=True,
                    top_contributing_features=top_features,
                )

            results.append(
                DetectionResult(
                    timestamp=ts,
                    service_name=service,
                    anomaly_score=score,
                    is_anomaly=is_anomaly,
                    alert=alert,
                )
            )
        return results

    def score_records(
        self,
        records: Sequence[TelemetryRecord],
        *,
        top_k: int = 5,
    ) -> list[DetectionResult]:
        """Score typed `TelemetryRecord` objects and return row-level results."""
        if not records:
            return []
        return self.score_dataframe(telemetry_to_dataframe(records), top_k=top_k)

    def detect(
        self,
        records: Sequence[TelemetryRecord],
        *,
        top_k: int = 5,
    ) -> list[IncidentAlert]:
        """Return typed `IncidentAlert` instances for all detected anomalies."""
        return [
            result.alert
            for result in self.score_records(records, top_k=top_k)
            if result.alert is not None
        ]
