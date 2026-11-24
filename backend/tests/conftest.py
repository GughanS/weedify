import pytest_asyncio
from httpx import ASGITransport, AsyncClient

from backend.app.db.base import Base
from backend.app.db.session import engine
from backend.app.main import app


@pytest_asyncio.fixture(autouse=True)
async def setup_test_database():
    """Ensure all database tables exist for tests."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield


@pytest_asyncio.fixture
async def async_client():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
