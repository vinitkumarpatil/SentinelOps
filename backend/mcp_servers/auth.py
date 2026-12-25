"""HMAC-SHA256 signed approval token minting and verification for remediations."""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import time

from pydantic import BaseModel, ConfigDict, Field, ValidationError

TOKEN_PREFIX = "apr"


class SignedApprovalClaims(BaseModel):
    """Scoped, expiring claims embedded in a signed remediation approval token."""

    model_config = ConfigDict(frozen=True)

    incident_id: str = Field(min_length=1)
    action_type: str = Field(min_length=1)
    target_service: str = Field(min_length=1)
    exp: int = Field(gt=0)


def _sign(secret: str, payload_b64: str) -> str:
    return hmac.new(
        secret.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).hexdigest()


def mint_signed_approval_token(
    *,
    secret: str,
    incident_id: str,
    action_type: str,
    target_service: str,
    ttl_seconds: int = 300,
) -> str:
    """Mint a short-lived HMAC-SHA256 token scoped to one remediation action and service."""
    cleaned_secret = secret.strip()
    if not cleaned_secret:
        raise ValueError("Cannot mint approval token without a configured secret")
    if ttl_seconds < 1:
        raise ValueError("ttl_seconds must be at least 1")

    claims = SignedApprovalClaims(
        incident_id=incident_id,
        action_type=action_type.strip().lower(),
        target_service=target_service.strip().lower(),
        exp=int(time.time()) + ttl_seconds,
    )
    raw_bytes = json.dumps(claims.model_dump(), separators=(",", ":"), sort_keys=True).encode(
        "utf-8"
    )
    payload_b64 = base64.urlsafe_b64encode(raw_bytes).decode("ascii")
    signature = _sign(cleaned_secret, payload_b64)
    return f"{TOKEN_PREFIX}.{payload_b64}.{signature}"


def verify_approval_token(
    *,
    provided: str,
    secret: str,
    action_type: str,
    target_service: str,
    now_epoch: int | None = None,
) -> bool:
    """Verify either a direct operator approval token or a scoped HMAC-signed token."""
    cleaned_provided = provided.strip()
    if not secret or not cleaned_provided:
        return False

    if hmac.compare_digest(cleaned_provided, secret):
        return True

    parts = cleaned_provided.split(".")
    if len(parts) != 3 or parts[0] != TOKEN_PREFIX:
        return False

    _, payload_b64, sig_hex = parts
    expected_sig = _sign(secret, payload_b64)
    if not hmac.compare_digest(sig_hex, expected_sig):
        return False

    try:
        decoded = base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8")
        claims = SignedApprovalClaims.model_validate_json(decoded)
    except (binascii.Error, UnicodeDecodeError, ValidationError, ValueError):
        return False

    current_ts = now_epoch if now_epoch is not None else int(time.time())
    return (
        claims.exp >= current_ts
        and claims.action_type == action_type.strip().lower()
        and claims.target_service == target_service.strip().lower()
    )
