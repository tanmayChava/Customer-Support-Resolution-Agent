import re
import uuid
from collections.abc import Mapping
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.audit import AuditEvent

_SENSITIVE_KEY_EXACT = frozenset(
    {
        "authorization",
        "cookie",
        "set-cookie",
        "x-api-key",
        "x-customer-subject",
        "x-reviewer-subject",
        "x-reviewer-role",
        "x-auth-token",
        "email",
        "user_email",
        "customer_email",
        "password",
        "passwd",
        "secret",
        "api_key",
        "apikey",
        "access_token",
        "refresh_token",
        "token",
        "credential",
        "credentials",
        "private_key",
        "bearer",
        "database_url",
        "checkpoint_database_url",
    }
)

_SENSITIVE_KEY_SUBSTRINGS = (
    "authorization",
    "secret",
    "password",
    "api_key",
    "apikey",
    "access_token",
    "refresh_token",
    "private_key",
    "cookie",
    "credential",
    "email",
)

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*")
_API_KEY_RE = re.compile(r"\b(?:gsk_[A-Za-z0-9]+|sk-[A-Za-z0-9\-_]{8,})")
_DB_URL_CREDS_RE = re.compile(
    r"(postgres(?:ql)?(?:\+[a-z0-9]+)?://)[^:@/\s]+:[^@/\s]+@"
)


def _is_sensitive_key(key: str) -> bool:
    normalized = key.strip().lower()
    if normalized in _SENSITIVE_KEY_EXACT:
        return True
    return any(part in normalized for part in _SENSITIVE_KEY_SUBSTRINGS)


def _redact_string(value: str) -> str:
    redacted = _DB_URL_CREDS_RE.sub(r"\1[REDACTED]@", value)
    redacted = _BEARER_RE.sub("Bearer [REDACTED]", redacted)
    redacted = _API_KEY_RE.sub("[REDACTED_SECRET]", redacted)
    redacted = _EMAIL_RE.sub("[REDACTED_EMAIL]", redacted)
    return redacted


def redact_payload(value: Any) -> Any:
    """Recursively redact emails, auth headers, and secrets from audit payloads."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return _redact_string(value)
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for raw_key, raw_val in value.items():
            key = str(raw_key)
            if _is_sensitive_key(key):
                result[key] = "[REDACTED]"
            else:
                result[key] = redact_payload(raw_val)
        return result
    if isinstance(value, (list, tuple, set)):
        return [redact_payload(item) for item in value]
    return _redact_string(str(value))


async def record_audit_event(
    db: AsyncSession,
    *,
    actor: str,
    event_type: str,
    payload: dict[str, Any] | None = None,
    run_id: uuid.UUID | None = None,
    commit: bool = True,
) -> AuditEvent:
    """Redact sensitive data and persist an AuditEvent row."""
    redacted = redact_payload(payload or {})
    event = AuditEvent(
        run_id=run_id,
        actor=actor.strip() or "system",
        event_type=event_type.strip(),
        redacted_payload=redacted if isinstance(redacted, dict) else {"value": redacted},
    )
    db.add(event)
    if commit:
        await db.commit()
        await db.refresh(event)
    else:
        await db.flush()
    return event
