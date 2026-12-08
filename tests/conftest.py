"""Shared pytest fixtures for foundation and integration tests."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from compliance_copilot.db.models import Base
from compliance_copilot.db.session import create_async_engine_from_url, create_session_factory


async def _try_connect_postgres(url: str) -> AsyncEngine | None:
    engine = create_async_engine_from_url(url)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        return engine
    except Exception:
        await engine.dispose()
        return None


@pytest.fixture
async def db_session_factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Provide a dialect-portable async session factory.

    Mode A (Live PostgreSQL): Uses TEST_DATABASE_URL when set and reachable, or fails hard
    if REQUIRE_POSTGRES=1 and PostgreSQL is unavailable.
    Mode B (Zero-Infra Fallback): Falls back to sqlite+aiosqlite:///:memory: with
    PRAGMA foreign_keys=ON when TEST_DATABASE_URL is unset/unreachable and REQUIRE_POSTGRES != "1".
    """
    test_db_url = os.getenv("TEST_DATABASE_URL")
    require_postgres = os.getenv("REQUIRE_POSTGRES") == "1"

    engine: AsyncEngine | None = None
    is_postgres = False

    if test_db_url:
        engine = await _try_connect_postgres(test_db_url)
        if engine is not None:
            is_postgres = True
        elif require_postgres:
            pytest.fail(
                f"REQUIRE_POSTGRES=1 is set, but PostgreSQL at {test_db_url!r} is unreachable."
            )
    elif require_postgres:
        default_pg = "postgresql+asyncpg://compliance:compliance@localhost:5432/compliance"
        engine = await _try_connect_postgres(default_pg)
        if engine is not None:
            is_postgres = True
        else:
            pytest.fail(
                "REQUIRE_POSTGRES=1 is set, but TEST_DATABASE_URL is unset and default "
                "PostgreSQL is unreachable."
            )

    if engine is None:
        engine = create_async_engine_from_url("sqlite+aiosqlite:///:memory:")

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    if is_postgres:
        table_names = ", ".join(f'"{t.name}"' for t in Base.metadata.sorted_tables)
        if table_names:
            async with engine.begin() as conn:
                await conn.execute(text(f"TRUNCATE TABLE {table_names} RESTART IDENTITY CASCADE"))

    session_factory = create_session_factory(engine)
    try:
        yield session_factory
    finally:
        if is_postgres:
            table_names = ", ".join(f'"{t.name}"' for t in Base.metadata.sorted_tables)
            if table_names:
                async with engine.begin() as conn:
                    await conn.execute(
                        text(f"TRUNCATE TABLE {table_names} RESTART IDENTITY CASCADE")
                    )
        await engine.dispose()
