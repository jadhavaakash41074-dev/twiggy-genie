import ssl
from collections.abc import AsyncGenerator
from urllib.parse import parse_qs, urlparse

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase

from app.config import settings


def _build_connect_args(database_url: str) -> dict[str, object]:
    parsed = urlparse(database_url)
    host = (parsed.hostname or "").lower()
    if not host or host in {"localhost", "127.0.0.1", "::1"}:
        return {}
    if "ssl" in parse_qs(parsed.query):
        return {}
    ctx = ssl.create_default_context()
    if host.endswith(".pooler.supabase.com"):
        # Supabase Session Pooler presents a self-signed certificate chain that
        # Python's default CA bundle rejects. Encryption stays enabled, while
        # peer identity verification is disabled (acceptable for hackathon;
        # production should pin the Supabase CA certificate instead).
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    return {"ssl": ctx}


engine = create_async_engine(
    settings.DATABASE_URL,
    echo=False,
    future=True,
    pool_pre_ping=True,
    connect_args=_build_connect_args(settings.DATABASE_URL),
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    pass


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with AsyncSessionLocal() as session:
        yield session
