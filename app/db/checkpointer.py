import asyncio
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config import get_settings


def ensure_windows_selector_event_loop() -> None:
    """Configure SelectorEventLoop policy on Windows for psycopg3 async compatibility."""
    if sys.platform == "win32":
        policy = asyncio.get_event_loop_policy()
        selector_cls = getattr(asyncio, "WindowsSelectorEventLoopPolicy", None)
        if selector_cls is not None and not isinstance(policy, selector_cls):
            asyncio.set_event_loop_policy(selector_cls())


ensure_windows_selector_event_loop()


def create_checkpointer_pool(
    conninfo: str | None = None,
    *,
    min_size: int = 1,
    max_size: int = 10,
) -> AsyncConnectionPool:
    """Create a configured psycopg AsyncConnectionPool for AsyncPostgresSaver."""
    resolved_conninfo = conninfo or get_settings().checkpoint_database_url
    return AsyncConnectionPool(
        conninfo=resolved_conninfo,
        min_size=min_size,
        max_size=max_size,
        open=False,
        check=AsyncConnectionPool.check_connection,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
        },
    )


@asynccontextmanager
async def checkpointer_lifespan(
    fastapi_app: FastAPI,
    *,
    conninfo: str | None = None,
) -> AsyncIterator[AsyncPostgresSaver]:
    """Open the checkpoint pool, run checkpointer.setup(), and close cleanly on shutdown."""
    ensure_windows_selector_event_loop()
    pool = create_checkpointer_pool(conninfo=conninfo)
    await pool.open(wait=True)
    checkpointer = AsyncPostgresSaver(pool)
    try:
        await checkpointer.setup()
        fastapi_app.state.checkpoint_pool = pool
        fastapi_app.state.checkpointer = checkpointer
        yield checkpointer
    finally:
        fastapi_app.state.checkpointer = None
        fastapi_app.state.checkpoint_pool = None
        await pool.close()


def get_checkpointer(request: Request) -> AsyncPostgresSaver:
    """FastAPI dependency returning the app-scoped AsyncPostgresSaver."""
    checkpointer = getattr(request.app.state, "checkpointer", None)
    if checkpointer is None:
        raise RuntimeError(
            "LangGraph AsyncPostgresSaver is not initialized on app.state.checkpointer"
        )
    return checkpointer
