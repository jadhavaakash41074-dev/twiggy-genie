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


DB_POOL_SIZE = 5
DB_MAX_OVERFLOW = 5
DB_POOL_TIMEOUT_SECONDS = 10
DB_POOL_RECYCLE_SECONDS = 1800
DB_CONNECT_TIMEOUT_SECONDS = 10
DB_COMMAND_TIMEOUT_SECONDS = 15


def _build_connect_args(database_url: str) -> dict[str, object]:
    parsed = urlparse(database_url)
    host = (parsed.hostname or "").lower()
    args: dict[str, object] = {
        "timeout": DB_CONNECT_TIMEOUT_SECONDS,
        "command_timeout": DB_COMMAND_TIMEOUT_SECONDS,
    }
    if not host or host in {"localhost", "127.0.0.1", "::1"}:
        return args
    if "ssl" in parse_qs(parsed.query):
        return args
    ctx = ssl.create_default_context()
    if host.endswith(".pooler.supabase.com"):
        # Supabase Session Pooler presents a self-signed certificate chain that
        # Python's default CA bundle rejects. Encryption stays enabled, while
        # peer identity verification is disabled (acceptable for hackathon;
        # production should pin the Supabase CA certificate instead).
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    args["ssl"] = ctx
    return args


engine = create_async_engine(
    settings.DATABASE_URL,
    echo=False,
    future=True,
    pool_pre_ping=True,
    pool_size=DB_POOL_SIZE,
    max_overflow=DB_MAX_OVERFLOW,
    pool_timeout=DB_POOL_TIMEOUT_SECONDS,
    pool_recycle=DB_POOL_RECYCLE_SECONDS,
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
