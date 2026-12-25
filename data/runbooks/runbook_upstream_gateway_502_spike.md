---
title: Upstream Gateway 502 Spike Runbook
doc_type: runbook
services:
  - checkout-api
  - payment-worker
severity: critical
error_codes:
  - upstream_bad_gateway
  - HTTP_502
  - ECONNRESET_UPSTREAM
last_updated: 2026-11-29
---

# Upstream Gateway 502 Spike Runbook

## Symptoms and Telemetry Signatures

Follow this runbook when `checkout-api` logs a sudden surge of HTTP 502 Bad Gateway failures from the external `payment-gateway` upstream.

- **Primary metric anomaly:** `error_rate_pct` jumps sharply to 18–45% (sharp vertical step change rather than a gradual drift).
- **Secondary metrics:** `p95_latency_ms` spikes 3x to 6x above baseline due to retry loops and read timeouts; `cpu_pct` increases +10–25%; `db_conn_pool_pct` rises modestly (+8–18%) as HTTP workers hold DB sessions open during upstream retries.
- **Correlated log signature:** component `http-client`, event `upstream_bad_gateway`, `http_status: 502`, `upstream: payment-gateway`, elevated `retry_attempt`.

## Quick Diagnostics

Distinguish between an external payment-gateway outage, an ingress TLS/mTLS mismatch, and a retry storm amplified by our own clients.

```bash
kubectl logs -n checkout -l app=checkout-api --since=10m | grep "upstream_bad_gateway" | head -n 25
curl -sS -o /dev/null -w "status=%{http_code} connect=%{time_connect}s ttfb=%{time_starttransfer}s\n" \
  https://status.payment-gateway.example/api/v2/health
```

Check retry amplification factor (`upstream_requests / checkout_requests`). If the ratio exceeds `1.8`, client retries are amplifying upstream degradation and consuming connection pools.

## Immediate Mitigation

1. **Trip the payment-gateway circuit breaker to `half-open` / fail-fast** via runtime config:
   ```bash
   kubectl patch configmap checkout-resilience -n checkout \
     -p '{"data":{"GATEWAY_CIRCUIT_MODE":"fail_fast","GATEWAY_MAX_RETRIES":"1"}}'
   ```
2. **Release held database connections** by ensuring upstream HTTP calls execute outside open SQL transactions.
3. **Shift traffic to the secondary acquirer** (`backup-processor`) if the upstream gateway status page confirms regional degradation:
   ```bash
   kubectl patch configmap checkout-routing -n checkout \
     -p '{"data":{"PAYMENT_PRIMARY_WEIGHT":"10","PAYMENT_SECONDARY_WEIGHT":"90"}}'
   ```
4. **Enable graceful async checkout fallback** for eligible merchants (`checkout.async_auth_queue=true`) so carts are queued rather than dropped.

## Rollback and Safety Notes

When `payment-gateway` recovers, ramp traffic back gradually (`10% -> 25% -> 50% -> 100%` over 20 minutes). Restoring 100% immediately or re-enabling aggressive synchronous retries without jitter causes secondary 502 waves.

## Post-Incident Verification and Prevention

- Verify `error_rate_pct < 0.5%`, `retry_attempt` returns to baseline `<= 1`, and `p95_latency_ms` settles near 120ms on `checkout-api`.
- Enforce exponential backoff with full jitter, strict per-attempt timeouts (`1500ms`), and retry budgets capped at 10% of request volume.
- Notify vendor support with exact UTC timestamps and sample `trace_id` values from `upstream_bad_gateway` logs.
