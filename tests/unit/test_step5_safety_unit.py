import asyncio
import uuid

import httpx
import pytest

from app.services.audit import redact_payload
from mock_services.main import app as mock_app, reset_mock_state


def test_redact_payload_strips_emails_auth_headers_and_secrets() -> None:
    """redact_payload recursively scrubs emails, auth headers, bearer tokens, and secrets."""
    raw = {
        "customer_email": "alice@example.com",
        "message": "Contact bob.smith@company.org with Bearer eyJhbGciOiJIUzI1NiJ9.abc",
        "headers": {
            "Authorization": "Bearer super-secret-token",
            "X-Customer-Subject": "11111111-1111-1111-1111-111111111111",
            "X-Reviewer-Subject": "reviewer@support.local",
            "Cookie": "session=xyz",
        },
        "nested": [
            {"api_key": "gsk_1234567890abcdef", "safe": "ok"},
            "postgresql://admin:s3cret@db.example.com/app",
            "token leak gsk_abcdef123456 and sk-1234567890abcdef",
        ],
        "amount_minor": 4999,
    }
    redacted = redact_payload(raw)
    serialized = str(redacted)

    assert "alice@example.com" not in serialized
    assert "bob.smith@company.org" not in serialized
    assert "super-secret-token" not in serialized
    assert "eyJhbGciOiJIUzI1NiJ9" not in serialized
    assert "gsk_1234567890abcdef" not in serialized
    assert "gsk_abcdef123456" not in serialized
    assert "sk-1234567890abcdef" not in serialized
    assert "s3cret" not in serialized
    assert "session=xyz" not in serialized
    assert redacted["amount_minor"] == 4999
    assert redacted["nested"][0]["safe"] == "ok"


async def test_mock_strict_idempotency_and_by_key_lookup() -> None:
    """Same key+payload returns existing record; mismatched payload returns 409; GET returns 404/200."""
    reset_mock_state()
    order_id = str(uuid.uuid4())
    key = f"idem-{uuid.uuid4()}"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_app), base_url="http://mock-services"
    ) as client:
        missing = await client.get(f"/payments/refunds/by-key/{key}")
        assert missing.status_code == 404

        payload = {
            "order_id": order_id,
            "amount_minor": 2500,
            "currency": "USD",
            "idempotency_key": key,
        }
        first = await client.post("/payments/refunds", json=payload)
        assert first.status_code == 200
        first_body = first.json()
        assert first_body["status"] == "succeeded"

        # Identical retry returns exact same refund_id
        second = await client.post("/payments/refunds", json=payload)
        assert second.status_code == 200
        assert second.json()["refund_id"] == first_body["refund_id"]

        # Mismatched payload with same idempotency_key returns 409 Conflict
        mismatched = await client.post(
            "/payments/refunds",
            json={**payload, "amount_minor": 9999},
        )
        assert mismatched.status_code == 409

        # GET by key returns the stored operation
        found = await client.get(f"/payments/refunds/by-key/{key}")
        assert found.status_code == 200
        assert found.json()["refund_id"] == first_body["refund_id"]


async def test_mock_fault_injection_temporary_503_and_shipping_timeout() -> None:
    """Mock fault modes support temporary_503 (N failures then success) and shipping_timeout."""
    reset_mock_state()
    order_id = str(uuid.uuid4())

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_app), base_url="http://mock-services"
    ) as client:
        cfg = await client.post(
            "/admin/faults",
            json={"mode": "temporary_503", "fail_count": 2, "sleep_seconds": 0.3},
        )
        assert cfg.status_code == 200

        payload = {
            "order_id": order_id,
            "amount_minor": 1000,
            "currency": "USD",
            "idempotency_key": f"retry-{uuid.uuid4()}",
        }
        r1 = await client.post("/payments/refunds", json=payload)
        r2 = await client.post("/payments/refunds", json=payload)
        r3 = await client.post("/payments/refunds", json=payload)
        assert r1.status_code == 503
        assert r2.status_code == 503
        assert r3.status_code == 200
        assert r3.json()["status"] == "succeeded"

        # shipping_timeout sleeps longer than short client wait_for
        await client.post(
            "/admin/faults",
            json={"mode": "shipping_timeout", "sleep_seconds": 0.4},
        )
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(
                client.get(f"/shipping/{order_id}"), timeout=0.05
            )
    reset_mock_state()
