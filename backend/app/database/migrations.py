"""
Programmatic database initialization — creates all tables from ORM models.
Used for local dev (SQLite) and initial setup.
Alembic handles versioned migrations for production.
"""
import asyncio
from app.database.base import get_engine, Base
# Import all models so SQLAlchemy registers them
from app.models import db_models  # noqa: F401


async def init_db() -> None:
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def drop_db() -> None:
    """Drop all tables — for testing only."""
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)


if __name__ == "__main__":
    asyncio.run(init_db())
    print("Database initialized.")
