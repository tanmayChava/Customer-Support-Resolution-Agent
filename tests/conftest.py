from app.db.checkpointer import ensure_windows_selector_event_loop

# Ensure SelectorEventLoop is selected on Windows before pytest-asyncio creates its loop
# so psycopg3 AsyncConnectionPool / AsyncPostgresSaver can run in async tests.
ensure_windows_selector_event_loop()
