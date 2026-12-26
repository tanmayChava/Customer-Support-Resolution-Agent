from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.approvals import router as approvals_router
from app.api.demo import router as demo_router
from app.api.routes import router as api_router
from app.api.runs import router as runs_router
from app.config import get_settings
from app.db.checkpointer import checkpointer_lifespan
from app.db.session import engine, get_db
from app.services.exceptions import (
    ConflictError,
    ForbiddenError,
    NotFoundError,
    ServiceError,
    UpstreamServiceError,
    ValidationError,
)
from app.services.runner import reconcile_unfinished_operations

settings = get_settings()


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
    """Initialize Postgres checkpointer, reconcile unfinished refunds, and dispose on shutdown."""
    try:
        async with checkpointer_lifespan(fastapi_app):
            await reconcile_unfinished_operations()
            yield
    finally:
        await engine.dispose()


app = FastAPI(
    title=settings.APP_NAME,
    debug=settings.DEBUG,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_EXCEPTION_STATUS_MAP: dict[type[ServiceError], int] = {
    NotFoundError: status.HTTP_404_NOT_FOUND,
    ForbiddenError: status.HTTP_403_FORBIDDEN,
    ConflictError: status.HTTP_409_CONFLICT,
    ValidationError: status.HTTP_422_UNPROCESSABLE_CONTENT,
    UpstreamServiceError: status.HTTP_502_BAD_GATEWAY,
}


@app.exception_handler(ServiceError)
async def service_error_handler(_: Request, exc: ServiceError) -> JSONResponse:
    """Map service-layer exceptions to HTTP status codes."""
    status_code = _EXCEPTION_STATUS_MAP.get(
        type(exc), status.HTTP_400_BAD_REQUEST
    )
    return JSONResponse(status_code=status_code, content={"detail": exc.message})


app.include_router(api_router)
app.include_router(runs_router)
app.include_router(approvals_router)
app.include_router(demo_router)


@app.get("/health")
async def health_check(db: AsyncSession = Depends(get_db)) -> dict[str, str]:
    """Verify database connectivity by executing SELECT 1."""
    try:
        await db.execute(text("SELECT 1"))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connection failed",
        ) from exc
    return {"status": "ok", "db": "connected"}
