---
title: Payment Worker Memory Leak Runbook
doc_type: runbook
services:
  - payment-worker
severity: high
error_codes:
  - HEAP_PRESSURE
  - gc_overhead_exceeded
  - OOM_KILLED_137
last_updated: 2026-11-22
---

# Payment Worker Memory Leak Runbook

## Symptoms and Telemetry Signatures

Use this runbook when `payment-worker` exhibits monotonic heap growth leading to garbage-collection thrashing and imminent out-of-memory termination.

- **Primary metric anomaly:** `memory_pct` ramps steadily upward from ~42% toward 85–97% without dropping after GC cycles.
- **Secondary metrics:** `cpu_pct` climbs gradually (+20–35% from full-GC thrashing); `p95_latency_ms` rises 2.5x to 5x baseline; `error_rate_pct` escalates to 3–12% as worker timeouts and pod restarts begin.
- **Correlated log signature:** component `runtime-gc`, event `gc_overhead_exceeded`, error code `HEAP_PRESSURE`, `oom_risk: true`, and elevated `gc_pause_ms`.

## Quick Diagnostics

Confirm whether memory is growing monotonically across all replicas or isolated to pods processing a specific shard/tenant.

```bash
kubectl top pods -n payments -l app=payment-worker --sort-by=memory
kubectl describe pod -n payments <pod-name> | grep -A 8 "Last State"
```

Capture a live heap profile and GC stats from the most degraded pod **before** recycling it:

```bash
kubectl exec -n payments <pod-name> -- curl -sf http://127.0.0.1:9091/debug/heap > /tmp/payment-worker-heap.prof
kubectl logs -n payments <pod-name> --since=30m | grep "gc_overhead_exceeded" | tail -n 20
```

Common culprits in `payment-worker`: unbounded in-process idempotency cache maps, unclosed HTTP response bodies during gateway timeouts, and retained Kafka batch payloads on retry queues.

## Immediate Mitigation

1. **Perform a rolling canary recycle** (`maxUnavailable=1`, `maxSurge=1`) to shed leaked heap without dropping in-flight settlements:
   ```bash
   kubectl rollout restart deployment/payment-worker -n payments
   kubectl rollout status deployment/payment-worker -n payments --timeout=180s
   ```
2. **Pin rollback if triggered by a recent release:** if heap growth began within 2 hours of a deploy, roll back immediately:
   ```bash
   kubectl rollout undo deployment/payment-worker -n payments
   ```
3. **Temporarily raise memory limit only as a stopgap** (e.g., +25% for up to 2 hours) to prevent cascading `OOM_KILLED_137` exits while engineering isolates the retaining reference.
4. **Pause non-urgent batch reconciliation jobs** so live checkout settlement queues retain headroom.

## Rollback and Safety Notes

Never delete all `payment-worker` pods simultaneously; doing so interrupts distributed settlement locks and spikes duplicate-charge retries in `checkout-api`. Ensure graceful shutdown (`terminationGracePeriodSeconds: 60`) finishes active transactions before pod termination.

## Post-Incident Verification and Prevention

- Confirm `memory_pct` stabilizes near 40–50% with sawtooth GC recovery over a 30-minute observation window.
- Verify `p95_latency_ms` returns below 200ms and `error_rate_pct` falls under 0.4%.
- Diff the captured heap snapshot against the baseline image, add bounded LRU eviction with explicit TTLs on idempotency caches, and track heap slope (`deriv(memory_pct[15m])`) in CI canary gates.
