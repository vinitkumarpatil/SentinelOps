"""Unit and integration tests for Stage 1 SentinelOps ML anomaly detection pipeline."""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from backend.ml.config import MLSettings
from backend.ml.detector import AnomalyDetector, classify_severity
from backend.ml.features import (
    RAW_METRIC_COLUMNS,
    build_feature_frame,
    get_feature_columns,
)
from backend.ml.schemas import (
    FAULT_TYPES,
    SERVICE_NAMES,
    FaultWindow,
    FeatureConfig,
    IncidentAlert,
    StructuredLogEntry,
    TelemetryRecord,
    TrainingMetrics,
)
from backend.ml.simulator import (
    generate_telemetry,
    load_telemetry_from_sqlite,
    save_to_sqlite,
    telemetry_to_dataframe,
)
from backend.ml.train import (
    chronological_split,
    compute_anomaly_scores,
    train_and_evaluate,
    tune_threshold_for_f1,
)


def _make_record(
    minute_offset: int,
    *,
    service: str = "checkout-api",
    cpu: float = 30.0,
    memory: float = 45.0,
    latency: float = 120.0,
    error_rate: float = 0.5,
    pool: float = 35.0,
    is_anomaly: bool = False,
    fault_type: str | None = None,
) -> TelemetryRecord:
    base = datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC)
    return TelemetryRecord.model_validate(
        {
            "timestamp": base + timedelta(minutes=minute_offset),
            "service_name": service,
            "cpu_pct": cpu,
            "memory_pct": memory,
            "p95_latency_ms": latency,
            "error_rate_pct": error_rate,
            "db_conn_pool_pct": pool,
            "is_anomaly": is_anomaly,
            "fault_type": fault_type,
        }
    )


def test_ml_settings_reads_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify MLSettings loads configuration from environment variables."""
    monkeypatch.setenv("TELEMETRY_SEED", "99")
    monkeypatch.setenv("TELEMETRY_DB_PATH", "custom/telemetry.db")
    monkeypatch.setenv("MODEL_ARTIFACT_PATH", "custom/model.joblib")
    settings = MLSettings(_env_file=None)
    assert settings.telemetry_seed == 99
    assert settings.telemetry_db_path == Path("custom/telemetry.db")
    assert settings.model_artifact_path == Path("custom/model.joblib")


def test_schema_validation_rejects_invalid_payloads() -> None:
    """Verify Pydantic validators enforce metric bounds and fault label consistency."""
    with pytest.raises(ValidationError):
        _make_record(0, cpu=120.0)
    with pytest.raises(ValidationError):
        _make_record(0, latency=-5.0)
    with pytest.raises(ValidationError):
        _make_record(0, is_anomaly=True, fault_type=None)
    with pytest.raises(ValidationError):
        _make_record(0, is_anomaly=False, fault_type="memory_leak")
    with pytest.raises(ValidationError):
        FaultWindow(
            service_name="inventory-db",
            fault_type="cache_stampede",
            start_step=10,
            end_step=10,
        )
    with pytest.raises(ValidationError):
        FeatureConfig(window_size=1)
    with pytest.raises(ValidationError):
        FeatureConfig(lag_steps=0)
    with pytest.raises(ValidationError):
        FeatureConfig(latency_error_epsilon=0.0)


def test_simulator_determinism_scenarios_and_sqlite_persistence(tmp_path: Path) -> None:
    """Verify simulator determinism, 4 fault types, correlated JSON logs, and SQLite I/O."""
    out_a = generate_telemetry(seed=42)
    out_b = generate_telemetry(seed=42)
    out_c = generate_telemetry(seed=7)

    assert out_a.telemetry == out_b.telemetry
    assert out_a.logs == out_b.logs
    assert out_a.telemetry != out_c.telemetry

    services_seen = {r.service_name for r in out_a.telemetry}
    faults_seen = {r.fault_type for r in out_a.telemetry if r.fault_type is not None}
    assert services_seen == set(SERVICE_NAMES)
    assert faults_seen == set(FAULT_TYPES)
    assert len(out_a.telemetry) == 3 * 1200

    # First 600 steps must be strictly normal baseline (zero anomalies).
    baseline_end = out_a.telemetry[0].timestamp + timedelta(minutes=600)
    baseline_anomalies = [r for r in out_a.telemetry if r.timestamp < baseline_end and r.is_anomaly]
    assert baseline_anomalies == []

    # Persist to SQLite and round-trip telemetry + JSON logs.
    db_path = tmp_path / "telemetry.db"
    save_to_sqlite(out_a, db_path)
    loaded_df = load_telemetry_from_sqlite(db_path)
    assert len(loaded_df) == len(out_a.telemetry)
    assert int(loaded_df["is_anomaly"].sum()) == sum(1 for r in out_a.telemetry if r.is_anomaly)

    with sqlite3.connect(db_path) as conn:
        log_rows = conn.execute("SELECT level, log_json FROM logs").fetchall()
    assert len(log_rows) == len(out_a.logs)
    parsed_logs = [StructuredLogEntry.model_validate(json.loads(raw)) for _, raw in log_rows]
    error_timestamps = {entry.timestamp for entry in parsed_logs if entry.level == "ERROR"}
    fault_timestamps = {r.timestamp for r in out_a.telemetry if r.is_anomaly}
    assert error_timestamps
    assert error_timestamps.issubset(fault_timestamps)

    with pytest.raises(FileNotFoundError):
        load_telemetry_from_sqlite(tmp_path / "missing.db")


def test_simulator_validation_errors() -> None:
    """Verify invalid simulation parameters and overlapping fault windows fail cleanly."""
    with pytest.raises(ValueError, match="steps_per_service"):
        generate_telemetry(steps_per_service=0)
    with pytest.raises(ValueError, match="step_seconds"):
        generate_telemetry(step_seconds=0)
    with pytest.raises(ValueError, match="exceeding steps_per_service"):
        generate_telemetry(
            steps_per_service=50,
            fault_schedule=[
                FaultWindow(
                    service_name="checkout-api",
                    fault_type="cache_stampede",
                    start_step=40,
                    end_step=60,
                )
            ],
        )
    with pytest.raises(ValueError, match="Overlapping fault windows"):
        generate_telemetry(
            steps_per_service=100,
            fault_schedule=[
                FaultWindow(
                    service_name="checkout-api",
                    fault_type="cache_stampede",
                    start_step=10,
                    end_step=30,
                ),
                FaultWindow(
                    service_name="checkout-api",
                    fault_type="upstream_gateway_502_spike",
                    start_step=25,
                    end_step=45,
                ),
            ],
        )


def test_feature_engineering_values_causality_and_isolation() -> None:
    """Verify rolling features are exact, deterministic, causal, and service-isolated."""
    output = generate_telemetry(steps_per_service=40, fault_schedule=[], seed=123)
    df = telemetry_to_dataframe(output.telemetry)
    cfg = FeatureConfig(window_size=5, lag_steps=5, latency_error_epsilon=0.1)
    expected_cols = list(get_feature_columns(cfg))

    features_a = build_feature_frame(df, config=cfg)
    features_b = build_feature_frame(df, config=cfg)
    pd.testing.assert_frame_equal(features_a, features_b)
    assert len(expected_cols) == 21
    assert not features_a[expected_cols].isna().any().any()
    # 5 warm-up rows dropped per service (40 - 5 = 35 rows x 3 services).
    assert len(features_a) == 3 * 35

    # Exact manual spot-check on checkout-api step 5 (first engineered row).
    svc_raw = (
        df[df["service_name"] == "checkout-api"].sort_values("timestamp").reset_index(drop=True)
    )
    svc_feat = (
        features_a[features_a["service_name"] == "checkout-api"]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    first_row = svc_feat.iloc[0]
    window_slice = svc_raw.loc[1:5, "cpu_pct"]
    assert first_row["cpu_pct_roll_mean_5"] == pytest.approx(float(window_slice.mean()))
    assert first_row["cpu_pct_roll_std_5"] == pytest.approx(float(window_slice.std(ddof=1)))
    assert first_row["cpu_pct_lag_delta_5"] == pytest.approx(
        float(svc_raw.loc[5, "cpu_pct"] - svc_raw.loc[0, "cpu_pct"])
    )
    expected_ratio = float(svc_raw.loc[5, "p95_latency_ms"]) / (
        float(svc_raw.loc[5, "error_rate_pct"]) + 0.1
    )
    assert first_row["latency_to_error_ratio"] == pytest.approx(expected_ratio)

    # Zero future leakage: corrupt rows strictly after cutoff_ts; rows <= cutoff_ts stay exact.
    cutoff_ts = sorted(df["timestamp"].unique())[20]
    perturbed_future = df.copy()
    future_mask = perturbed_future["timestamp"] > cutoff_ts
    for col in RAW_METRIC_COLUMNS:
        perturbed_future.loc[future_mask, col] = 999.0
    feat_perturbed = build_feature_frame(perturbed_future, config=cfg)
    pd.testing.assert_frame_equal(
        features_a[features_a["timestamp"] <= cutoff_ts].reset_index(drop=True),
        feat_perturbed[feat_perturbed["timestamp"] <= cutoff_ts].reset_index(drop=True),
    )

    # Cross-service isolation: corrupt checkout-api; other services remain bit-identical.
    perturbed_svc = df.copy()
    svc_mask = perturbed_svc["service_name"] == "checkout-api"
    for col in RAW_METRIC_COLUMNS:
        perturbed_svc.loc[svc_mask, col] = 888.0
    feat_svc = build_feature_frame(perturbed_svc, config=cfg)
    for other in ("payment-worker", "inventory-db"):
        pd.testing.assert_frame_equal(
            features_a[features_a["service_name"] == other].reset_index(drop=True),
            feat_svc[feat_svc["service_name"] == other].reset_index(drop=True),
        )


def test_feature_engineering_edge_and_error_paths() -> None:
    """Verify empty and malformed DataFrames are handled cleanly."""
    empty_df = telemetry_to_dataframe([])
    result = build_feature_frame(empty_df)
    assert result.empty
    assert "latency_to_error_ratio" in result.columns

    bad_df = pd.DataFrame({"timestamp": [], "service_name": []})
    with pytest.raises(ValueError, match="Missing required telemetry columns"):
        build_feature_frame(bad_df)


def test_chronological_split_and_zero_leakage_guards() -> None:
    """Verify chronological splitting enforces monotonic timestamps and clean baseline train."""
    output = generate_telemetry(seed=42)
    raw_df = telemetry_to_dataframe(output.telemetry)
    feat_df = build_feature_frame(raw_df)
    splits = chronological_split(feat_df, train_fraction=0.50, val_fraction=0.25)

    assert int(splits.train["is_anomaly"].sum()) == 0
    assert int(splits.val["is_anomaly"].sum()) > 0
    assert int(splits.test["is_anomaly"].sum()) > 0
    assert splits.train["timestamp"].max() < splits.val["timestamp"].min()
    assert splits.val["timestamp"].max() < splits.test["timestamp"].min()

    # Corrupting training window with an anomaly must raise ValueError.
    dirty = feat_df.copy()
    dirty.loc[0, "is_anomaly"] = True
    with pytest.raises(ValueError, match="only normal baseline rows"):
        chronological_split(dirty)

    with pytest.raises(ValueError, match="empty"):
        chronological_split(pd.DataFrame())
    with pytest.raises(ValueError, match=r"strictly less than 1\.0"):
        chronological_split(feat_df, train_fraction=0.6, val_fraction=0.5)


def test_tune_threshold_for_f1() -> None:
    """Verify threshold tuning finds optimal separation and validates inputs."""
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int_)
    scores = np.array([0.1, 0.15, 0.2, 0.25, 0.75, 0.8, 0.85, 0.9], dtype=np.float64)
    threshold, best_f1 = tune_threshold_for_f1(y_true, scores)
    assert best_f1 == pytest.approx(1.0)
    assert 0.25 < threshold < 0.75

    with pytest.raises(ValueError, match="both normal"):
        tune_threshold_for_f1(np.zeros(4, dtype=np.int_), np.arange(4, dtype=np.float64))
    with pytest.raises(ValueError, match="identical length"):
        tune_threshold_for_f1(np.array([0, 1], dtype=np.int_), np.array([0.2], dtype=np.float64))


def test_training_serialization_recall_and_detector_attribution(tmp_path: Path) -> None:
    """End-to-end test: zero leakage, joblib persistence, recall >= 0.80, typed alerts."""
    output = generate_telemetry(seed=42)
    raw_df = telemetry_to_dataframe(output.telemetry)
    model_path = tmp_path / "models" / "anomaly_detector.joblib"
    metrics_path = tmp_path / "models" / "metrics.json"

    metrics = train_and_evaluate(
        raw_df,
        seed=42,
        model_output_path=model_path,
        metrics_output_path=metrics_path,
    )

    assert model_path.is_file()
    assert metrics_path.is_file()

    # Validate metrics JSON adheres strictly to Pydantic TrainingMetrics schema.
    loaded_metrics = TrainingMetrics.model_validate_json(metrics_path.read_text(encoding="utf-8"))
    assert loaded_metrics.split_summary.train_anomalies == 0
    assert loaded_metrics.split_summary.train_end < loaded_metrics.split_summary.val_start
    assert loaded_metrics.split_summary.val_end < loaded_metrics.split_summary.test_start
    cm = loaded_metrics.confusion_matrix
    assert cm.tn + cm.fp + cm.fn + cm.tp == loaded_metrics.split_summary.test_rows
    assert loaded_metrics.recall >= 0.80, (
        f"Expected holdout recall >= 0.80, got {loaded_metrics.recall:.4f} "
        f"(per-fault={loaded_metrics.per_fault_recall})"
    )
    assert loaded_metrics.precision >= 0.70, (
        f"Expected holdout precision >= 0.70, got {loaded_metrics.precision:.4f}"
    )

    # Confirm StandardScaler was fitted exclusively on the normal training split.
    bundle = joblib.load(model_path)
    scaler = bundle["pipeline"].named_steps["scaler"]
    assert int(scaler.n_samples_seen_) == loaded_metrics.split_summary.train_rows

    # Load AnomalyDetector and verify faithful reproduction of holdout predictions.
    detector = AnomalyDetector.from_artifact(model_path)
    feat_df = build_feature_frame(raw_df, config=detector.metadata.feature_config)
    test_cutoff = loaded_metrics.split_summary.test_start
    test_raw = raw_df[raw_df["timestamp"] >= test_cutoff - timedelta(minutes=5)].reset_index(
        drop=True
    )
    results = detector.score_dataframe(test_raw, top_k=5)
    test_results = [r for r in results if r.timestamp >= test_cutoff]
    assert len(test_results) == loaded_metrics.split_summary.test_rows

    alerts = [r.alert for r in test_results if r.alert is not None]
    assert len(alerts) == cm.tp + cm.fp
    for alert in alerts:
        assert isinstance(alert, IncidentAlert)
        assert alert.is_anomaly is True
        assert alert.anomaly_score >= alert.threshold
        assert len(alert.top_contributing_features) == 5
        z_vals = [f.abs_z_score for f in alert.top_contributing_features]
        assert z_vals == sorted(z_vals, reverse=True)

    # Verify raw score helper aligns with detector output.
    test_features = feat_df[feat_df["timestamp"] >= test_cutoff][detector.metadata.feature_columns]
    raw_scores = compute_anomaly_scores(bundle["pipeline"], test_features)
    assert int(np.sum(raw_scores >= detector.threshold)) == len(alerts)

    # Verify fault-type attribution highlights relevant metrics.
    test_alerts_by_key = {(a.affected_service, a.timestamp): a for a in alerts}
    fault_rows = raw_df[(raw_df["timestamp"] >= test_cutoff) & (raw_df["is_anomaly"])]
    mem_leak_features: set[str] = set()
    pool_exhaust_features: set[str] = set()
    for row in fault_rows.itertuples(index=False):
        matched = test_alerts_by_key.get((row.service_name, row.timestamp.to_pydatetime()))
        if matched is None:
            continue
        names = {f.feature_name for f in matched.top_contributing_features}
        if row.fault_type == "memory_leak":
            mem_leak_features |= names
        elif row.fault_type == "db_conn_pool_exhaustion":
            pool_exhaust_features |= names

    assert any("memory_pct" in name for name in mem_leak_features)
    assert any("db_conn_pool_pct" in name for name in pool_exhaust_features)

    # Validate edge & error cases on AnomalyDetector.
    assert detector.detect([]) == []
    assert detector.score_dataframe(telemetry_to_dataframe([])) == []
    with pytest.raises(ValueError, match="top_k"):
        detector.detect(output.telemetry[:10], top_k=0)
    with pytest.raises(FileNotFoundError):
        AnomalyDetector.from_artifact(tmp_path / "does_not_exist.joblib")
    corrupt_path = tmp_path / "corrupt.joblib"
    joblib.dump({"bad": "payload"}, corrupt_path)
    with pytest.raises(ValueError, match="Invalid anomaly detector artifact"):
        AnomalyDetector.from_artifact(corrupt_path)

    # Severity tiers behave monotonically.
    assert classify_severity(0.50, 0.50, 1.0) == "low"
    assert classify_severity(0.53, 0.50, 4.0) == "medium"
    assert classify_severity(0.58, 0.50, 6.5) == "high"
    assert classify_severity(0.70, 0.50, 12.0) == "critical"
    assert metrics.recall == loaded_metrics.recall
