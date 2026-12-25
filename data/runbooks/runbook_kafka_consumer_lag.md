---
title: Kafka Consumer Group Lag and Rebalance Loop Runbook
doc_type: runbook
services:
  - payment-worker
  - settlement-svc
severity: high
error_codes:
  - KAFKA_REBALANCE_LOOP
  - OFFSET_OUT_OF_RANGE
  - COMMIT_FAILED_REBALANCE
last_updated: 2026-10-21
---

# Kafka Consumer Group Lag and Rebalance Loop Runbook

## Symptoms and Telemetry Signatures

Use this runbook when asynchronous settlement pipelines fall behind due to growing Kafka consumer lag or continuous consumer group rebalance storms.

- **Key signals:** `kafka_consumer_group_lag` climbs linearly on `settlement.events` partitions while throughput drops near zero.
- **Correlated log signature:** `KAFKA_REBALANCE_LOOP`, `COMMIT_FAILED_REBALANCE`, `OFFSET_OUT_OF_RANGE`, repeated `Revoking previously assigned partitions` messages.
- **Distinguishing note:** host `memory_pct` and `db_conn_pool_pct` typically stay within normal bounds; the bottleneck is poll-interval timeout (`max.poll.interval.ms`) causing coordinator eviction.

## Quick Diagnostics

Inspect consumer group membership, partition assignment skew, and end-offset lag:

```bash
kafka-consumer-groups.sh --bootstrap-server kafka-prod.internal:9092 \
  --group settlement-workers-v2 --describe
```

Check whether a single hot partition holds >40% of total lag or whether all consumers are constantly rotating generation IDs.

## Immediate Mitigation

1. **Reduce `max.poll.records`** (e.g., from `500` to `50`) so each batch finishes well inside `max.poll.interval.ms` (`300000`).
2. **Switch to CooperativeStickyAssignor** and enable static group membership (`group.instance.id`) to stop stop-the-world rebalances.
3. **If `OFFSET_OUT_OF_RANGE` occurred** after expired retention, pause alerting on the broken partition, record the dead-letter range, and reset only the affected consumer offset with `--dry-run` verified first:
   ```bash
   kafka-consumer-groups.sh --bootstrap-server kafka-prod.internal:9092 \
     --group settlement-workers-v2 --topic settlement.events --reset-offsets --to-earliest --dry-run
   ```
4. **Scale consumer replicas up to partition count** (never beyond partition count, as extra replicas remain idle).

## Prevention Checklist

- Alert when `kafka_consumer_group_lag` grows continuously for 10 minutes or rebalance rate exceeds 2 per hour.
- Ensure poison-pill records route to `settlement.events.dlq` after 3 attempts instead of blocking partition commits indefinitely.
