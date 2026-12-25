---
title: Cache Stampede and Hot-Key Expiration Runbook
doc_type: runbook
services:
  - checkout-api
  - inventory-db
severity: critical
error_codes:
  - cache_miss_burst
  - HOT_KEY_EXPIRED
  - SINGLEFLIGHT_SATURATED
last_updated: 2026-12-03
---

# Cache Stampede and Hot-Key Expiration Runbook

## Symptoms and Telemetry Signatures

This runbook handles thundering-herd cache stampedes triggered when popular Redis keys (such as `catalog:sku:*`) expire simultaneously under high concurrency and bypass the cache straight into `inventory-db`.

- **Primary metric anomaly:** synchronized spike across `cpu_pct` (80–97%), `db_conn_pool_pct` (+30–48%), and `p95_latency_ms` (4x to 9x baseline).
- **Secondary metrics:** `error_rate_pct` climbs to 6–20%; `memory_pct` bumps +12–22% from concurrent serialization buffers.
- **Correlated log signature:** component `redis-cache`, event `cache_miss_burst`, `cache_hit_ratio` collapsing from `>0.95` to `0.05–0.18`, `key_prefix: catalog:sku:`, high `concurrent_recomputes`.

Note: Unlike a `REDIS_MAXMEMORY_EXCEEDED` OOM incident, Redis itself remains healthy and accepts writes; the failure is simultaneous TTL expiration driving recomputation load onto PostgreSQL.

## Quick Diagnostics

Inspect hot keys and confirm Redis memory is healthy (not evicting due to OOM):

```bash
redis-cli -h redis-catalog.internal INFO stats | grep -E "keyspace_hits|keyspace_misses|evicted_keys"
redis-cli -h redis-catalog.internal --hotkeys
```

Calculate live hit ratio (`hits / (hits + misses)`). If `evicted_keys` delta is ~0 while `keyspace_misses` jumps 20x and `concurrent_recomputes` exceeds 80, you have a classic TTL stampede.

## Immediate Mitigation

1. **Enable request coalescing (singleflight) and stale-while-revalidate** immediately in `checkout-api`:
   ```bash
   kubectl patch configmap checkout-cache-cfg -n checkout \
     -p '{"data":{"CACHE_SINGLEFLIGHT":"true","CACHE_STALE_WHILE_REVALIDATE_SEC":"120"}}'
   ```
2. **Pre-warm hot `catalog:sku:*` entries** using the throttled warmer job (rate-limited to protect `inventory-db`):
   ```bash
   kubectl create job --from=cronjob/catalog-cache-warmer emergency-warm-$(date +%s) -n checkout
   ```
3. **Apply temporary edge rate-limit** on bursty anonymous catalog read endpoints if `inventory-db` CPU exceeds 90%.
4. **Extend TTLs for active flash-sale SKUs** by 30 minutes with randomized jitter (`+/- 20%`).

## Rollback and Safety Notes

Do **not** run `FLUSHALL` or `FLUSHDB` to "reset" cache state — flushing converts a partial hot-key stampede into a fleet-wide outage. Disable rate limiting incrementally once `cache_hit_ratio` climbs back above `0.90`.

## Post-Incident Verification and Prevention

- Verify `cache_hit_ratio > 0.92`, `cpu_pct < 45%`, `db_conn_pool_pct < 55%`, and `p95_latency_ms` returns to normal baseline.
- Enforce probabilistic early expiration (XFetch) and mandatory TTL jitter (`base_ttl * uniform(0.8, 1.2)`) on all `catalog:sku:*` writes.
- Maintain a shadow L1 in-process cache (5s TTL) in `checkout-api` to absorb sudden Redis misses.
