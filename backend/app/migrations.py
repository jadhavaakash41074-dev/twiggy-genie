import logging
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.database import Base
from app.models.order import Order
from app.services.order_service import generate_order_code

logger = logging.getLogger(__name__)


async def _ensure_order_code_column(conn: Any, dialect: str) -> None:
    if dialect == "postgresql":
        await conn.execute(
            text("ALTER TABLE orders ADD COLUMN IF NOT EXISTS order_code VARCHAR(16)")
        )
        await conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS ix_orders_order_code "
                "ON orders (order_code)"
            )
        )
    elif dialect == "sqlite":
        cols = (await conn.execute(text("PRAGMA table_info(orders)"))).all()
        col_names = {row[1] for row in cols}
        if "order_code" not in col_names:
            await conn.execute(
                text("ALTER TABLE orders ADD COLUMN order_code VARCHAR(16)")
            )
        await conn.execute(
            text(
                "CREATE UNIQUE INDEX IF NOT EXISTS ix_orders_order_code "
                "ON orders (order_code)"
            )
        )


async def _ensure_payment_method_column(conn: Any, dialect: str) -> None:
    if dialect == "postgresql":
        await conn.execute(
            text(
                "ALTER TABLE orders ADD COLUMN IF NOT EXISTS "
                "payment_method VARCHAR(16) NOT NULL DEFAULT 'cod'"
            )
        )
        await conn.execute(
            text("UPDATE orders SET payment_method = 'cod' WHERE payment_method IS NULL")
        )
    elif dialect == "sqlite":
        cols = (await conn.execute(text("PRAGMA table_info(orders)"))).all()
        col_names = {row[1] for row in cols}
        if "payment_method" not in col_names:
            await conn.execute(
                text(
                    "ALTER TABLE orders ADD COLUMN "
                    "payment_method VARCHAR(16) NOT NULL DEFAULT 'cod'"
                )
            )
        await conn.execute(
            text("UPDATE orders SET payment_method = 'cod' WHERE payment_method IS NULL")
        )


async def _ensure_budget_nullable(conn: Any, dialect: str) -> bool:
    if dialect != "postgresql":
        return False
    exists = (
        await conn.execute(
            text(
                "SELECT 1 FROM information_schema.columns "
                "WHERE table_name = 'users' AND column_name = 'budget' "
                "LIMIT 1"
            )
        )
    ).first()
    if exists is None:
        return False
    await conn.execute(text("ALTER TABLE users ALTER COLUMN budget DROP NOT NULL"))
    return True


async def _backfill_order_codes(
    target_engine: AsyncEngine,
) -> int:
    session_factory = async_sessionmaker(
        bind=target_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    async with session_factory() as session:
        existing_codes = set(
            (
                await session.execute(
                    select(Order.order_code).where(Order.order_code.is_not(None))
                )
            ).scalars().all()
        )
        missing = (
            await session.execute(
                select(Order).where(Order.order_code.is_(None)).order_by(Order.id.asc())
            )
        ).scalars().all()
        if not missing:
            return 0
        for order in missing:
            code = generate_order_code()
            while code in existing_codes:
                code = generate_order_code()
            existing_codes.add(code)
            order.order_code = code
        await session.commit()
        return len(missing)


async def run_startup_migrations(target_engine: AsyncEngine) -> dict[str, Any]:
    """Run safe, additive, idempotent DB migrations on app startup."""
    import app.models  # noqa: F401

    dialect = target_engine.dialect.name
    async with target_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await _ensure_order_code_column(conn, dialect)
        await _ensure_payment_method_column(conn, dialect)
        budget_updated = await _ensure_budget_nullable(conn, dialect)

    backfilled = await _backfill_order_codes(target_engine)
    summary_line = (
        f"Startup DB migration complete "
        f"(dialect={dialect}, budget_nullable_checked={budget_updated}, "
        f"backfilled_orders={backfilled})"
    )
    logger.info(summary_line)
    print(summary_line, flush=True)
    return {
        "dialect": dialect,
        "budget_nullable_checked": budget_updated,
        "backfilled_orders": backfilled,
    }
