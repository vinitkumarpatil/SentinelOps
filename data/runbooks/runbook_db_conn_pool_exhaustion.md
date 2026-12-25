---
title: Database Connection Pool Exhaustion Runbook
doc_type: runbook
services:
  - inventory-db
  - checkout-api
severity: critical
error_codes:
  - POOL_TIMEOUT
  - db_pool_exhausted
  - PG_53300
last_updated: 2026-11-18
---

# Database Connection Pool Exhaustion Runbook

## Symptoms and Telemetry Signatures

This runbook applies when `inventory-db` or downstream callers experience saturated PostgreSQL / PgBouncer connection pools.

- **Primary metric anomaly:** `db_conn_pool_pct` surges past 88% and pins near 98–100%.
- **Secondary metrics:** `p95_latency_ms` rises 4x to 8x above baseline due to pool queue wait time; `error_rate_pct` climbs to 8–25%; CPU rises moderately (+15–25%) from lock contention.
- **Correlated log signature:** component `pg-pool`, event `db_pool_exhausted`, error code `POOL_TIMEOUT`, messages showing `active_connections` equal to `max_connections`.

## Quick Diagnostics

Run these read-only checks before altering connection limits or terminating sessions.

```sql
SELECT state, wait_event_type, wait_event, count(*)
FROM pg_stat_activity
WHERE datname = 'inventory'
GROUP BY 1, 2, 3
ORDER BY 4 DESC;

SELECT pid, usename, application_name, state, now() - query_start AS duration, left(query, 120) AS query
FROM pg_stat_activity
WHERE state IN ('active', 'idle in transaction')
ORDER BY duration DESC
LIMIT 20;
```

Check PgBouncer pool queueing from the admin console:

```bash
psql -h pgbouncer-inventory.internal -p 6432 pgbouncer -c "SHOW POOLS;"
psql -h pgbouncer-inventory.internal -p 6432 pgbouncer -c "SHOW CLIENTS;"
```

If `cl_waiting` is non-zero and growing while `sv_active` equals `pool_size`, connections are stalled on slow queries, lock waits, or leaked `idle in transaction` sessions.

## Immediate Mitigation

1. **Terminate orphaned idle transactions** older than 60 seconds (never terminate replication or migration sessions):
   ```sql
   SELECT pg_terminate_backend(pid)
   FROM pg_stat_activity
   WHERE state = 'idle in transaction'
     AND now() - state_change > interval '60 seconds'
     AND application_name NOT IN ('flyway', 'walreceiver');
   ```
2. **Enable emergency statement timeout** on the `inventory_app` role (`5s`) so runaway queries release slots quickly:
   ```sql
   ALTER ROLE inventory_app SET statement_timeout = '5000ms';
   ```
3. **Shed non-critical read traffic** by toggling the `checkout-api` feature flag `inventory.prefetch_recommendations=false`.
4. **Scale PgBouncer safely** only if PostgreSQL CPU is below 70% and `max_connections` headroom exists (`DEFAULT_POOL_SIZE` step increase of at most +20%).

## Rollback and Safety Notes

Do **not** blindly restart `inventory-db` primary while `checkout-api` pods hold active retry loops; a restart triggers a thundering herd on recovery. Revert `statement_timeout` only after `db_conn_pool_pct` remains below 60% for 15 consecutive minutes and `cl_waiting` returns to 0.

## Post-Incident Verification and Prevention

- Verify `db_conn_pool_pct < 60%`, `error_rate_pct < 0.5%`, and `p95_latency_ms` returns to ~45ms on `inventory-db`.
- Enforce client-side pool checkout timeouts (`acquire_timeout_ms=2000`) and circuit breakers in `checkout-api`.
- Add `idle_in_transaction_session_timeout = '30000ms'` and alert at `db_conn_pool_pct > 75%` for 3 minutes.
