from pathlib import Path
from typing import Literal

import httpx
from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import get_settings

router = APIRouter()

_UI_FILE = Path(__file__).resolve().parent.parent.parent / "ui" / "index.html"


class DemoFaultToggleRequest(BaseModel):
    """Toggle payload forwarded to mock_services /admin/faults for Demo C."""

    mode: Literal["normal", "timeout_after_accept", "temporary_503", "shipping_timeout"] = "normal"
    fail_count: int = Field(default=1, ge=0, le=10)
    sleep_seconds: float = Field(default=5.0, ge=0.0, le=30.0)


@router.get("/ui", include_in_schema=False)
async def serve_demo_ui() -> FileResponse:
    """Serve the minimal 5-panel debug/demo console."""
    if not _UI_FILE.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Demo UI file not found",
        )
    return FileResponse(_UI_FILE)


@router.get("/demo/faults")
async def get_demo_faults() -> dict[str, object]:
    """Read current fault-injection mode from mock_services."""
    settings = get_settings()
    try:
        async with httpx.AsyncClient(
            base_url=settings.MOCK_SERVICES_URL, timeout=2.0
        ) as client:
            resp = await client.get("/admin/faults")
            resp.raise_for_status()
            return dict(resp.json())
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Mock services unreachable: {exc}",
        ) from exc


@router.post("/demo/faults")
async def set_demo_faults(payload: DemoFaultToggleRequest) -> dict[str, object]:
    """Configure mock_services fault mode (e.g. timeout_after_accept for Demo C)."""
    settings = get_settings()
    try:
        async with httpx.AsyncClient(
            base_url=settings.MOCK_SERVICES_URL, timeout=2.0
        ) as client:
            resp = await client.post("/admin/faults", json=payload.model_dump())
            resp.raise_for_status()
            return dict(resp.json())
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Mock services unreachable: {exc}",
        ) from exc
