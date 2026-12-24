import asyncio
import ctypes
import getpass
import os
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

POOLER_HOST_SUFFIX = ".pooler.supabase.com"
EXPECTED_PORT = 5432
CF_UNICODETEXT = 13


class ClipboardReadError(RuntimeError):
    """Raised when reading the OS clipboard fails technically."""


def read_clipboard_text() -> str:
    """Read Unicode text from the Windows clipboard using ctypes."""
    if sys.platform != "win32":
        raise ClipboardReadError("Clipboard mode is only supported on Windows.")

    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32

    user32.OpenClipboard.argtypes = [ctypes.c_void_p]
    user32.OpenClipboard.restype = ctypes.c_int
    user32.CloseClipboard.argtypes = []
    user32.CloseClipboard.restype = ctypes.c_int
    user32.IsClipboardFormatAvailable.argtypes = [ctypes.c_uint]
    user32.IsClipboardFormatAvailable.restype = ctypes.c_int
    user32.GetClipboardData.argtypes = [ctypes.c_uint]
    user32.GetClipboardData.restype = ctypes.c_void_p

    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalUnlock.restype = ctypes.c_int

    if not user32.OpenClipboard(None):
        raise ClipboardReadError("Could not open Windows clipboard.")

    try:
        if not user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
            return ""
        handle = user32.GetClipboardData(CF_UNICODETEXT)
        if not handle:
            return ""
        ptr = kernel32.GlobalLock(handle)
        if not ptr:
            raise ClipboardReadError("Could not lock clipboard memory.")
        try:
            text = ctypes.wstring_at(ptr)
        finally:
            kernel32.GlobalUnlock(handle)
        return text
    finally:
        user32.CloseClipboard()


def read_url_from_clipboard_or_prompt() -> str:
    """Default to Windows clipboard; fall back to getpass only on technical failure."""
    try:
        clip = read_clipboard_text().strip()
    except ClipboardReadError as exc:
        print(f"Clipboard unavailable ({exc}); falling back to hidden prompt.")
        return getpass.getpass("Paste Supabase Session Pooler DATABASE_URL: ")

    if not clip:
        raise ValueError(
            "Clipboard is empty. Copy the Supabase Session Pooler connection string first, then re-run."
        )
    if not (
        clip.startswith("postgresql://")
        or clip.startswith("postgresql+asyncpg://")
    ):
        raise ValueError(
            "Clipboard does not contain a postgresql:// or postgresql+asyncpg:// URL. "
            "Copy the Supabase Session Pooler connection string first, then re-run."
        )
    return clip


def validate_and_normalize_url(raw_url: str) -> tuple[str, str, int]:
    """Validate Supabase Session Pooler URL and normalize driver to asyncpg.

    Never includes the raw URL, username, or password in error messages.
    """
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("Empty DATABASE_URL provided.")

    if cleaned.startswith("postgresql://"):
        normalized = "postgresql+asyncpg://" + cleaned[len("postgresql://") :]
    elif cleaned.startswith("postgresql+asyncpg://"):
        normalized = cleaned
    else:
        raise ValueError(
            "URL must start with postgresql:// or postgresql+asyncpg://."
        )

    if "[" in normalized or "]" in normalized:
        raise ValueError(
            "Password/URL still contains '[' or ']' placeholder characters."
        )

    try:
        parsed = urlparse(normalized)
    except Exception:
        raise ValueError("Could not parse DATABASE_URL.") from None

    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("Missing hostname in DATABASE_URL.")

    if host in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError(
            "Refusing to run remote seed against localhost/127.0.0.1."
        )

    if not host.endswith(POOLER_HOST_SUFFIX):
        raise ValueError(
            f"Host must end with '{POOLER_HOST_SUFFIX}' (Supabase Session Pooler). "
            f"Got host='{host}'."
        )

    try:
        port = parsed.port
    except ValueError:
        raise ValueError("Invalid port in DATABASE_URL.") from None

    if port != EXPECTED_PORT:
        raise ValueError(
            f"Port must be {EXPECTED_PORT} (Session Pooler). Got port={port}."
        )

    raw_password = parsed.password
    if not raw_password:
        raise ValueError("Missing password in DATABASE_URL.")

    decoded_password = unquote(raw_password)
    if (
        "[" in raw_password
        or "]" in raw_password
        or "[" in decoded_password
        or "]" in decoded_password
    ):
        raise ValueError(
            "Password still contains '[' or ']' placeholder characters."
        )

    return normalized, host, port


def _sanitize_error(exc: Exception, secrets: list[str]) -> str:
    msg = f"{type(exc).__name__}: {exc}"
    for secret in secrets:
        if secret:
            msg = msg.replace(secret, "[REDACTED]")
    return msg


async def _seed_remote(normalized_url: str, secrets: list[str]) -> None:
    # Ensure app.config / app.database never bind to local .env settings.
    os.environ["DATABASE_URL"] = normalized_url
    os.environ.setdefault("JWT_SECRET", "seed-remote-unused-dummy")

    from sqlalchemy import func, select
    from sqlalchemy.ext.asyncio import (
        AsyncSession,
        async_sessionmaker,
        create_async_engine,
    )

    import app.models  # noqa: F401
    from app.database import _build_connect_args
    from app.models import Dish, Restaurant
    from app.seed.load_dataset import load_dataset_with_engine

    remote_engine = create_async_engine(
        normalized_url,
        echo=False,
        future=True,
        pool_pre_ping=True,
        connect_args=_build_connect_args(normalized_url),
    )
    remote_sessionmaker = async_sessionmaker(
        bind=remote_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    try:
        loaded_r, loaded_d = await load_dataset_with_engine(
            remote_engine,
            remote_sessionmaker,
        )
        print(f"Upserted {loaded_r} restaurants and {loaded_d} dishes.")

        async with remote_sessionmaker() as session:
            restaurant_count = await session.scalar(
                select(func.count()).select_from(Restaurant)
            )
            dish_count = await session.scalar(
                select(func.count()).select_from(Dish)
            )
            per_city = (
                await session.execute(
                    select(Restaurant.city, func.count())
                    .group_by(Restaurant.city)
                    .order_by(Restaurant.city.asc())
                )
            ).all()

        print(f"Remote restaurants count: {restaurant_count}")
        print(f"Remote dishes count:      {dish_count}")
        print("Restaurants per city:")
        for city, count in per_city:
            print(f"  {city}: {count}")

        if restaurant_count != 120 or dish_count != 3000:
            raise RuntimeError(
                f"Unexpected final counts: restaurants={restaurant_count}, "
                f"dishes={dish_count} (expected 120 and 3000)."
            )
    except Exception as exc:
        raise RuntimeError(_sanitize_error(exc, secrets)) from None
    finally:
        await remote_engine.dispose()


def main() -> int:
    raw_url = ""
    try:
        raw_url = read_url_from_clipboard_or_prompt()
        normalized_url, host, port = validate_and_normalize_url(raw_url)
    except ValueError as exc:
        print(f"ABORTED: {exc}", file=sys.stderr)
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nABORTED by user.", file=sys.stderr)
        return 1

    print(f"Validated target: host={host}, port={port}")
    try:
        confirm = input("Type SEED to continue: ")
    except (KeyboardInterrupt, EOFError):
        print("\nABORTED by user.", file=sys.stderr)
        return 1

    if confirm != "SEED":
        print("ABORTED: confirmation did not match 'SEED'.", file=sys.stderr)
        return 1

    parsed = urlparse(normalized_url)
    secrets = [raw_url.strip(), normalized_url]
    if parsed.password:
        secrets.append(parsed.password)
        secrets.append(unquote(parsed.password))
    if parsed.username:
        secrets.append(parsed.username)

    try:
        asyncio.run(_seed_remote(normalized_url, secrets))
    except Exception as exc:
        print(f"FAILED: {_sanitize_error(exc, secrets)}", file=sys.stderr)
        return 1

    print("SUCCESS: Supabase database seeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
