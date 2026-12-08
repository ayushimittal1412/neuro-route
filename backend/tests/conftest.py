"""Pytest configuration and shared fixtures."""
import pytest
import asyncio
import os

# Use SQLite for tests
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///./test_neuroroute.db"
os.environ["GEMINI_API_KEY"] = ""
os.environ["DEBUG"] = "false"


@pytest.fixture(scope="session")
def event_loop():
    """Create an event loop for the entire test session."""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()
