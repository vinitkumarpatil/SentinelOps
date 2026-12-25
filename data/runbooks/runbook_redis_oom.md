---
title: Redis Maxmemory OOM and Eviction Failure Runbook
doc_type: runbook
services:
  - inventory-db
  - session-store
severity: critical
error_codes:
  - OOM_COMMAND_NOT_ALLOWED
  - REDIS_MAXMEMORY_EXCEEDED
  - BGSAVE_FORK_ENOMEM
last_updated: 2026-11-09
---

# Redis Maxmemory OOM and Eviction Failure Runbook

## Symptoms and Telemetry Signatures

Follow this runbook when the Redis cluster itself rejects write commands due to hitting its configured `maxmemory` ceiling or failing copy-on-write fork during RDB/AOF snapshots.

- **Correlated log signature:** `OOM_COMMAND_NOT_ALLOWED: command not allowed when used memory > 'maxmemory'`, `REDIS_MAXMEMORY_EXCEEDED`, or `BGSAVE_FORK_ENOMEM`.
- **Redis telemetry:** `used_memory >= maxmemory`, `mem_fragmentation_ratio > 1.6`, or rapid `evicted_keys` churn on `session-store`.
- **Distinguishing note:** Unlike a cache stampede caused by expiring hot keys (`cache_miss_burst`), Redis memory itself is full and write operations (`SET`, `HSET`, `XADD`) fail directly inside Redis.

## Quick Diagnostics

```bash
redis-cli -h redis-sessions.internal INFO memory | grep -E "used_memory_human|maxmemory_human|maxmemory_policy|mem_fragmentation_ratio"
redis-cli -h redis-sessions.internal MEMORY STATS
redis-cli -h redis-sessions.internal --bigkeys
```

Check whether `maxmemory_policy` is erroneously set to `noeviction` on a cache instance or whether an unexpiring key prefix accumulated without TTLs.

## Immediate Mitigation

1. **If the instance stores ephemeral cache or sessions only**, switch policy temporarily to `allkeys-lru` to restore write availability:
   ```bash
   redis-cli -h redis-sessions.internal CONFIG SET maxmemory-policy allkeys-lru
   ```
2. **Raise `maxmemory` safely** only if host RAM has at least 35% free headroom for copy-on-write `BGSAVE` forks.
3. **Disable concurrent AOF rewrite** (`CONFIG SET auto-aof-rewrite-percentage 0`) if `BGSAVE_FORK_ENOMEM` threatens node stability, and re-enable once memory falls below 65%.
4. **Reclaim leaked prefix keys asynchronously** using `SCAN` + `UNLINK` (never `KEYS *` or blocking `DEL` on large collections).

## Rollback and Safety Notes

Do **not** switch `maxmemory-policy` to `allkeys-lru` on Redis instances holding authoritative distributed locks or durable queues. Persist approved config changes via Terraform/Helm rather than leaving runtime `CONFIG SET` overrides drifted.

## Post-Incident Verification and Prevention

- Verify `used_memory / maxmemory < 0.70`, zero `OOM_COMMAND_NOT_ALLOWED` errors for 15 minutes, and healthy replica sync offset.
- Enforce mandatory TTL audits via weekly `--bigkeys` scans and alert at `redis_memory_used_ratio > 0.80`.
