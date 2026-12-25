---
title: Postmortem - Edge Ingress TLS Certificate Expiry
doc_type: postmortem
services:
  - checkout-api
  - edge-proxy
severity: critical
error_codes:
  - ERR_TLS_CERT_EXPIRED
  - X509_CERT_NOT_AFTER
  - ACME_HTTP01_FAILED
last_updated: 2026-09-14
---

# Postmortem: Edge Ingress TLS Certificate Expiry

## Incident Summary

On September 12, 2026, the public TLS certificate terminated by `edge-proxy` for `api.sentinelops.example` expired at 04:00 UTC, causing browsers and mobile clients to reject handshakes with `ERR_TLS_CERT_EXPIRED` and `X509_CERT_NOT_AFTER` errors for 27 minutes.

Backend `checkout-api` CPU, memory, and database pool metrics remained completely flat (~30% CPU, 0.2% internal error rate) because client requests failed during the TLS handshake before reaching application pods.

## Root Cause Analysis

`cert-manager` attempted ACME HTTP-01 renewal 30 days prior to expiration, but a WAF rule deployed in August blocked `/.well-known/acme-challenge/*` requests originating from Let's Encrypt validation IPs, returning HTTP 403 (`ACME_HTTP01_FAILED`). Alerting watched only `cert_manager_certificate_ready_status` without paging on days-to-expiry thresholds.

## Remediation Executed

1. Switched the `ClusterIssuer` challenge solver from HTTP-01 to DNS-01 via Route53 IAM role.
2. Deleted the stale `CertificateRequest` and forced immediate renewal:
   ```bash
   kubectl delete certificaterequest -n ingress -l cert=api-sentinelops-tls
   cmctl renew -n ingress api-sentinelops-tls
   openssl s_client -connect api.sentinelops.example:443 -servername api.sentinelops.example </dev/null 2>/dev/null \
     | openssl x509 -noout -dates
   ```
3. Confirmed zero remaining `ERR_TLS_CERT_EXPIRED` handshake failures across edge POPs.

## Follow-Up Action Items

- Page on-call at `cert_expiry_seconds < 14 days` (warning) and `< 7 days` (critical).
- Add synthetic external TLS probe checks every 60 seconds across 3 regions.
- Maintain dual-challenge policy tests in CI whenever WAF ACL rules are updated.
