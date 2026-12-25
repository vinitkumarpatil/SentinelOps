"""Synthetic microservice telemetry and correlated structured JSON log simulator."""

from __future__ import annotations

import itertools
import logging
import math
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from backend.ml.config import get_ml_settings
from backend.ml.schemas import (
    SERVICE_NAMES,
    FaultType,
    FaultWindow,
    LogAttributeValue,
    ServiceName,
    SimulationOutput,
    StructuredLogEntry,
    TelemetryRecord,
)

logger = logging.getLogger(__name__)

DEFAULT_START_TIME = datetime(2026, 12, 1, 0, 0, 0, tzinfo=UTC)
DEFAULT_STEPS_PER_SERVICE = 1200


@dataclass(frozen=True)
class ServiceBaseline:
    """Normal operating telemetry baseline for a microservice."""

    cpu_pct: float
    cpu_std: float
    memory_pct: float
    memory_std: float
    p95_latency_ms: float
    latency_std: float
    error_rate_pct: float
    error_std: float
    db_conn_pool_pct: float
    pool_std: float
    diurnal_amplitude: float


SERVICE_BASELINES: dict[ServiceName, ServiceBaseline] = {
    "checkout-api": ServiceBaseline(
        cpu_pct=32.0,
        cpu_std=2.5,
        memory_pct=45.0,
        memory_std=1.8,
        p95_latency_ms=120.0,
        latency_std=9.0,
        error_rate_pct=0.35,
        error_std=0.10,
        db_conn_pool_pct=35.0,
        pool_std=2.5,
        diurnal_amplitude=5.0,
    ),
    "payment-worker": ServiceBaseline(
        cpu_pct=28.0,
        cpu_std=2.2,
        memory_pct=42.0,
        memory_std=1.6,
        p95_latency_ms=180.0,
        latency_std=12.0,
        error_rate_pct=0.25,
        error_std=0.08,
        db_conn_pool_pct=30.0,
        pool_std=2.2,
        diurnal_amplitude=4.0,
    ),
    "inventory-db": ServiceBaseline(
        cpu_pct=40.0,
        cpu_std=2.8,
        memory_pct=55.0,
        memory_std=1.5,
        p95_latency_ms=45.0,
        latency_std=4.0,
        error_rate_pct=0.10,
        error_std=0.04,
        db_conn_pool_pct=48.0,
        pool_std=2.8,
        diurnal_amplitude=6.0,
    ),
}

# Steps [0, 600) are strictly normal baseline (zero anomalies) for zero-leakage training.
# Steps [600, 900) contain all 4 fault scenarios for validation / threshold tuning.
# Steps [900, 1200) contain all 4 fault scenarios for unbiased chronological holdout testing.
DEFAULT_FAULT_SCHEDULE: tuple[FaultWindow, ...] = (
    # Validation window [600, 900)
    FaultWindow(
        service_name="inventory-db",
        fault_type="db_conn_pool_exhaustion",
        start_step=620,
        end_step=645,
    ),
    FaultWindow(
        service_name="payment-worker",
        fault_type="memory_leak",
        start_step=690,
        end_step=715,
    ),
    FaultWindow(
        service_name="checkout-api",
        fault_type="upstream_gateway_502_spike",
        start_step=760,
        end_step=785,
    ),
    FaultWindow(
        service_name="checkout-api",
        fault_type="cache_stampede",
        start_step=830,
        end_step=855,
    ),
    # Test window [900, 1200)
    FaultWindow(
        service_name="inventory-db",
        fault_type="db_conn_pool_exhaustion",
        start_step=920,
        end_step=945,
    ),
    FaultWindow(
        service_name="payment-worker",
        fault_type="memory_leak",
        start_step=990,
        end_step=1015,
    ),
    FaultWindow(
        service_name="checkout-api",
        fault_type="upstream_gateway_502_spike",
        start_step=1060,
        end_step=1085,
    ),
    FaultWindow(
        service_name="inventory-db",
        fault_type="cache_stampede",
        start_step=1130,
        end_step=1155,
    ),
)


def _validate_fault_schedule(
    fault_schedule: Sequence[FaultWindow],
    steps_per_service: int,
) -> None:
    """Validate fault intervals fit within simulation horizon without overlaps."""
    by_service: dict[ServiceName, list[FaultWindow]] = {}
    for window in fault_schedule:
        if window.end_step > steps_per_service:
            raise ValueError(
                f"Fault window {window.fault_type} ends at {window.end_step}, "
                f"exceeding steps_per_service={steps_per_service}"
            )
        by_service.setdefault(window.service_name, []).append(window)

    for service, windows in by_service.items():
        ordered = sorted(windows, key=lambda w: w.start_step)
        for prev, curr in itertools.pairwise(ordered):
            if curr.start_step < prev.end_step:
                raise ValueError(
                    f"Overlapping fault windows on service '{service}': "
                    f"[{prev.start_step}, {prev.end_step}) and [{curr.start_step}, {curr.end_step})"
                )


def _build_fault_lookup(
    fault_schedule: Sequence[FaultWindow],
) -> dict[tuple[ServiceName, int], tuple[FaultType, float]]:
    """Map `(service_name, step)` to `(fault_type, normalized_progress)`."""
    lookup: dict[tuple[ServiceName, int], tuple[FaultType, float]] = {}
    for window in fault_schedule:
        duration = max(window.end_step - window.start_step - 1, 1)
        for step in range(window.start_step, window.end_step):
            progress = (step - window.start_step) / duration
            lookup[(window.service_name, step)] = (window.fault_type, progress)
    return lookup


def _apply_fault_signature(
    *,
    cpu: float,
    memory: float,
    latency: float,
    error_rate: float,
    pool: float,
    fault_type: FaultType,
    progress: float,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, float]:
    """Perturb baseline metrics according to a realistic fault scenario."""
    if fault_type == "db_conn_pool_exhaustion":
        # Pool saturates rapidly, queueing drives p95 latency and acquisition timeouts.
        ramp = 0.65 + 0.35 * min(progress * 2.5, 1.0)
        pool = max(pool, 88.0 + 10.5 * ramp + float(rng.normal(0.0, 1.2)))
        latency = latency * (4.5 + 3.0 * ramp) + float(rng.normal(0.0, 15.0))
        error_rate = error_rate + 12.0 * ramp + float(rng.normal(0.0, 1.4))
        cpu = cpu + 18.0 * ramp + float(rng.normal(0.0, 2.0))
        memory = memory + 6.0 * ramp + float(rng.normal(0.0, 1.0))
    elif fault_type == "memory_leak":
        # Heap climbs steadily toward OOM with escalating GC pauses and CPU thrash.
        ramp = 0.35 + 0.65 * progress
        memory = memory + 42.0 * ramp + float(rng.normal(0.0, 1.2))
        cpu = cpu + 26.0 * ramp + float(rng.normal(0.0, 2.0))
        latency = latency * (2.3 + 2.2 * ramp) + float(rng.normal(0.0, 12.0))
        error_rate = error_rate + (2.5 + 8.5 * progress) + float(rng.normal(0.0, 0.8))
        pool = pool + 8.0 * ramp + float(rng.normal(0.0, 1.5))
    elif fault_type == "upstream_gateway_502_spike":
        # Burst of HTTP 502 responses from upstream gateway plus retry storm latency.
        burst = 0.8 + 0.2 * math.sin(progress * math.pi)
        error_rate = error_rate + 26.0 * burst + float(rng.normal(0.0, 2.2))
        latency = latency * (3.8 + 1.8 * burst) + float(rng.normal(0.0, 20.0))
        cpu = cpu + 16.0 * burst + float(rng.normal(0.0, 2.0))
        pool = pool + 12.0 * burst + float(rng.normal(0.0, 1.8))
        memory = memory + 4.0 * burst + float(rng.normal(0.0, 0.8))
    elif fault_type == "cache_stampede":
        # Thundering herd saturates CPU and DB pool while p95 latency collapses.
        wave = 0.75 + 0.25 * math.sin(progress * math.pi)
        cpu = cpu + 48.0 * wave + float(rng.normal(0.0, 2.2))
        pool = pool + 38.0 * wave + float(rng.normal(0.0, 2.0))
        latency = latency * (5.0 + 3.0 * wave) + float(rng.normal(0.0, 18.0))
        error_rate = error_rate + 10.5 * wave + float(rng.normal(0.0, 1.3))
        memory = memory + 16.0 * wave + float(rng.normal(0.0, 1.5))

    return (
        float(np.clip(cpu, 0.0, 100.0)),
        float(np.clip(memory, 0.0, 100.0)),
        float(max(latency, 1.0)),
        float(np.clip(error_rate, 0.0, 100.0)),
        float(np.clip(pool, 0.0, 100.0)),
    )


def _trace_id(rng: np.random.Generator) -> str:
    """Generate a deterministic hex trace identifier."""
    high = int(rng.integers(0, 2**32))
    low = int(rng.integers(0, 2**32))
    return f"{high:08x}{low:08x}"


def _build_fault_log(
    record: TelemetryRecord,
    fault_type: FaultType,
    rng: np.random.Generator,
) -> StructuredLogEntry:
    """Create a realistic structured JSON log correlated with a fault sample."""
    trace = _trace_id(rng)
    if fault_type == "db_conn_pool_exhaustion":
        attrs: dict[str, LogAttributeValue] = {
            "error_code": "POOL_TIMEOUT",
            "active_connections": round(record.db_conn_pool_pct),
            "max_connections": 100,
            "wait_ms": round(record.p95_latency_ms, 1),
        }
        return StructuredLogEntry(
            timestamp=record.timestamp,
            service=record.service_name,
            level="ERROR",
            trace_id=trace,
            component="pg-pool",
            event="db_pool_exhausted",
            message=(
                f"Connection pool saturated at {record.db_conn_pool_pct:.1f}%; "
                f"acquisition timed out after {record.p95_latency_ms:.1f}ms"
            ),
            attributes=attrs,
        )
    if fault_type == "memory_leak":
        level = "ERROR" if record.memory_pct >= 75.0 else "WARN"
        attrs = {
            "error_code": "HEAP_PRESSURE",
            "heap_used_pct": round(record.memory_pct, 1),
            "gc_pause_ms": round(record.p95_latency_ms * 0.45, 1),
            "oom_risk": record.memory_pct >= 80.0,
        }
        return StructuredLogEntry(
            timestamp=record.timestamp,
            service=record.service_name,
            level=level,
            trace_id=trace,
            component="runtime-gc",
            event="gc_overhead_exceeded",
            message=(
                f"Sustained heap growth detected at {record.memory_pct:.1f}%; "
                "GC pauses degrading worker throughput"
            ),
            attributes=attrs,
        )
    if fault_type == "upstream_gateway_502_spike":
        attrs = {
            "http_status": 502,
            "upstream": "payment-gateway",
            "error_rate_pct": round(record.error_rate_pct, 2),
            "retry_attempt": int(rng.integers(1, 5)),
        }
        return StructuredLogEntry(
            timestamp=record.timestamp,
            service=record.service_name,
            level="ERROR",
            trace_id=trace,
            component="http-client",
            event="upstream_bad_gateway",
            message=(
                f"Received HTTP 502 Bad Gateway from payment-gateway; "
                f"error rate reached {record.error_rate_pct:.2f}%"
            ),
            attributes=attrs,
        )

    attrs = {
        "cache_hit_ratio": round(float(rng.uniform(0.05, 0.18)), 3),
        "key_prefix": "catalog:sku:",
        "concurrent_recomputes": int(rng.integers(80, 240)),
        "db_conn_pool_pct": round(record.db_conn_pool_pct, 1),
    }
    return StructuredLogEntry(
        timestamp=record.timestamp,
        service=record.service_name,
        level="ERROR",
        trace_id=trace,
        component="redis-cache",
        event="cache_miss_burst",
        message=(
            f"Hot-key expiration triggered cache miss burst; CPU at {record.cpu_pct:.1f}% "
            f"and DB pool at {record.db_conn_pool_pct:.1f}%"
        ),
        attributes=attrs,
    )


def _build_normal_log(
    record: TelemetryRecord,
    rng: np.random.Generator,
) -> StructuredLogEntry:
    """Create a routine INFO log entry during healthy operation."""
    return StructuredLogEntry(
        timestamp=record.timestamp,
        service=record.service_name,
        level="INFO",
        trace_id=_trace_id(rng),
        component="health-monitor",
        event="service_metrics_snapshot",
        message="Service operating within nominal SLO thresholds",
        attributes={
            "cpu_pct": round(record.cpu_pct, 1),
            "memory_pct": round(record.memory_pct, 1),
            "p95_latency_ms": round(record.p95_latency_ms, 1),
            "error_rate_pct": round(record.error_rate_pct, 2),
        },
    )


def generate_telemetry(
    *,
    steps_per_service: int = DEFAULT_STEPS_PER_SERVICE,
    step_seconds: int = 60,
    seed: int = 42,
    start_time: datetime = DEFAULT_START_TIME,
    fault_schedule: Sequence[FaultWindow] | None = None,
) -> SimulationOutput:
    """Generate deterministic microservice telemetry and correlated structured logs."""
    if steps_per_service <= 0:
        raise ValueError("steps_per_service must be strictly positive")
    if step_seconds <= 0:
        raise ValueError("step_seconds must be strictly positive")

    schedule = DEFAULT_FAULT_SCHEDULE if fault_schedule is None else tuple(fault_schedule)
    _validate_fault_schedule(schedule, steps_per_service)
    fault_lookup = _build_fault_lookup(schedule)

    base_start = start_time.replace(tzinfo=UTC) if start_time.tzinfo is None else start_time
    rng = np.random.default_rng(seed)

    telemetry: list[TelemetryRecord] = []
    logs: list[StructuredLogEntry] = []

    for step in range(steps_per_service):
        ts = base_start + timedelta(seconds=step * step_seconds)
        diurnal = math.sin(2.0 * math.pi * step / 360.0)

        for service in SERVICE_NAMES:
            baseline = SERVICE_BASELINES[service]
            cpu = (
                baseline.cpu_pct
                + baseline.diurnal_amplitude * diurnal
                + rng.normal(0.0, baseline.cpu_std)
            )
            memory = (
                baseline.memory_pct
                + 0.4 * baseline.diurnal_amplitude * diurnal
                + rng.normal(0.0, baseline.memory_std)
            )
            latency = baseline.p95_latency_ms * (1.0 + 0.08 * diurnal) + rng.normal(
                0.0, baseline.latency_std
            )
            error_rate = baseline.error_rate_pct + rng.normal(0.0, baseline.error_std)
            pool = (
                baseline.db_conn_pool_pct
                + 0.5 * baseline.diurnal_amplitude * diurnal
                + (rng.normal(0.0, baseline.pool_std))
            )

            fault_entry = fault_lookup.get((service, step))
            if fault_entry is not None:
                fault_type, progress = fault_entry
                cpu, memory, latency, error_rate, pool = _apply_fault_signature(
                    cpu=float(cpu),
                    memory=float(memory),
                    latency=float(latency),
                    error_rate=float(error_rate),
                    pool=float(pool),
                    fault_type=fault_type,
                    progress=progress,
                    rng=rng,
                )
                is_anomaly = True
            else:
                cpu = float(np.clip(cpu, 0.0, 100.0))
                memory = float(np.clip(memory, 0.0, 100.0))
                latency = float(max(latency, 1.0))
                error_rate = float(np.clip(error_rate, 0.0, 100.0))
                pool = float(np.clip(pool, 0.0, 100.0))
                fault_type = None
                is_anomaly = False

            record = TelemetryRecord(
                timestamp=ts,
                service_name=service,
                cpu_pct=round(cpu, 3),
                memory_pct=round(memory, 3),
                p95_latency_ms=round(latency, 3),
                error_rate_pct=round(error_rate, 4),
                db_conn_pool_pct=round(pool, 3),
                is_anomaly=is_anomaly,
                fault_type=fault_type,
            )
            telemetry.append(record)

            if fault_type is not None:
                logs.append(_build_fault_log(record, fault_type, rng))
            elif step % 15 == 0:
                logs.append(_build_normal_log(record, rng))

    return SimulationOutput(telemetry=telemetry, logs=logs)


def telemetry_to_dataframe(records: Sequence[TelemetryRecord]) -> pd.DataFrame:
    """Convert typed telemetry records into a chronologically ordered DataFrame."""
    if not records:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "service_name",
                "cpu_pct",
                "memory_pct",
                "p95_latency_ms",
                "error_rate_pct",
                "db_conn_pool_pct",
                "is_anomaly",
                "fault_type",
            ]
        )
    df = pd.DataFrame([record.model_dump() for record in records])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values(["timestamp", "service_name"]).reset_index(drop=True)


def save_to_sqlite(output: SimulationOutput, db_path: Path | str) -> Path:
    """Persist simulated telemetry rows and JSON log entries into SQLite."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(target) as conn:
        conn.execute("DROP TABLE IF EXISTS telemetry")
        conn.execute("DROP TABLE IF EXISTS logs")
        conn.execute(
            """
            CREATE TABLE telemetry (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                service_name TEXT NOT NULL,
                cpu_pct REAL NOT NULL,
                memory_pct REAL NOT NULL,
                p95_latency_ms REAL NOT NULL,
                error_rate_pct REAL NOT NULL,
                db_conn_pool_pct REAL NOT NULL,
                is_anomaly INTEGER NOT NULL,
                fault_type TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX idx_telemetry_service_ts
            ON telemetry (service_name, timestamp)
            """
        )
        conn.execute(
            """
            CREATE TABLE logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                service_name TEXT NOT NULL,
                level TEXT NOT NULL,
                log_json TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX idx_logs_service_ts
            ON logs (service_name, timestamp)
            """
        )

        conn.executemany(
            """
            INSERT INTO telemetry (
                timestamp,
                service_name,
                cpu_pct,
                memory_pct,
                p95_latency_ms,
                error_rate_pct,
                db_conn_pool_pct,
                is_anomaly,
                fault_type
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.timestamp.isoformat(),
                    r.service_name,
                    r.cpu_pct,
                    r.memory_pct,
                    r.p95_latency_ms,
                    r.error_rate_pct,
                    r.db_conn_pool_pct,
                    int(r.is_anomaly),
                    r.fault_type,
                )
                for r in output.telemetry
            ],
        )
        conn.executemany(
            """
            INSERT INTO logs (timestamp, service_name, level, log_json)
            VALUES (?, ?, ?, ?)
            """,
            [
                (
                    entry.timestamp.isoformat(),
                    entry.service,
                    entry.level,
                    entry.model_dump_json(),
                )
                for entry in output.logs
            ],
        )
        conn.commit()

    return target


def load_telemetry_from_sqlite(db_path: Path | str) -> pd.DataFrame:
    """Load telemetry rows from SQLite into a chronologically sorted DataFrame."""
    target = Path(db_path)
    if not target.is_file():
        raise FileNotFoundError(f"Telemetry database not found: {target}")

    with sqlite3.connect(target) as conn:
        df = pd.read_sql_query(
            """
            SELECT
                timestamp,
                service_name,
                cpu_pct,
                memory_pct,
                p95_latency_ms,
                error_rate_pct,
                db_conn_pool_pct,
                is_anomaly,
                fault_type
            FROM telemetry
            ORDER BY timestamp ASC, service_name ASC
            """,
            conn,
        )

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["is_anomaly"] = df["is_anomaly"].astype(bool)
    return df


def main() -> None:
    """CLI entrypoint to generate synthetic telemetry into SQLite."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    settings = get_ml_settings()
    output = generate_telemetry(seed=settings.telemetry_seed)
    db_path = save_to_sqlite(output, settings.telemetry_db_path)
    anomaly_count = sum(1 for r in output.telemetry if r.is_anomaly)
    logger.info(
        "Generated %d telemetry rows (%d anomalies) and %d structured logs -> %s",
        len(output.telemetry),
        anomaly_count,
        len(output.logs),
        db_path,
    )


if __name__ == "__main__":
    main()
