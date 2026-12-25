---
title: Postmortem - CoreDNS Resolution Timeouts and ndots Amplification
doc_type: postmortem
services:
  - checkout-api
  - payment-worker
severity: high
error_codes:
  - EAI_AGAIN
  - DNS_SERVFAIL
  - RESOLV_TIMEOUT_5000MS
last_updated: 2026-10-05
---

# Postmortem: CoreDNS Resolution Timeouts and ndots Amplification

## Incident Summary

On October 3, 2026, intermittent service-to-service RPC failures surfaced across `checkout-api` and `payment-worker` with `EAI_AGAIN` and `DNS_SERVFAIL` errors lasting 41 minutes. Conntrack UDP drops occurred on worker nodes running high DNS lookup rates.

## Root Cause Analysis

A Kubernetes deployment manifest omitted explicit `dnsConfig.options` overrides, defaulting to `ndots:5`. Every external hostname lookup generated up to 5 futile cluster-domain search suffix queries (`*.svc.cluster.local`, `*.cluster.local`) before resolving the absolute FQDN. Combined with a traffic burst, CoreDNS pods hit CPU throttling, causing 5-second `RESOLV_TIMEOUT_5000MS` stalls and kernel `nf_conntrack_table_full` drops.

## Diagnostics and Verification

```bash
kubectl logs -n kube-system -l k8s-app=kube-dns --since=15m | grep -E "SERVFAIL|timeout" | head -n 20
kubectl exec -n checkout <pod-name> -- cat /etc/resolv.conf
dig +time=2 +tries=1 payment-gateway.example @10.96.0.10
```

## Remediation and Preventive Controls

1. Rolled out **NodeLocal DNSCache** over TCP to eliminate UDP conntrack table race conditions.
2. Configured `ndots:2` in Pod specs and appended trailing dots on static external gateway hostnames.
3. Scaled CoreDNS horizontally with an HPA targeting 50% CPU utilization and enabled PodDisruptionBudget (`minAvailable: 2`).
4. Added Prometheus alerts on `coredns_dns_responses_total{rcode="SERVFAIL"}` rate > 1% and node `conntrack_entries_ratio > 0.75`.
