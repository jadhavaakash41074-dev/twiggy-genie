import asyncio
import csv
import json
from pathlib import Path
from typing import Any

from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.models import Dish, Restaurant

DATA_DIR = Path(__file__).resolve().parent / "data"
UPSERT_CHUNK_SIZE = 500


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _parse_allergens(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if not value:
        return []
    text = str(value).strip()
    if not text:
        return []
    return [item.strip() for item in text.split(";") if item.strip()]


def _find_dataset_file(stem: str) -> Path:
    for ext in (".json", ".csv"):
        matches = sorted(DATA_DIR.rglob(f"{stem}{ext}"))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"Could not find {stem}.json or {stem}.csv under {DATA_DIR}"
    )


def _read_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON array in {path}")
        return data
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    raise ValueError(f"Unsupported dataset format: {path.suffix}")


def _build_restaurant(row: dict[str, Any]) -> Restaurant:
    return Restaurant(
        id=str(row["id"]),
        name=str(row["name"]),
        city=str(row["city"]),
        cuisine=str(row["cuisine"]),
        description=str(row["description"]),
        lat=float(row["lat"]),
        lng=float(row["lng"]),
        rating=float(row["rating"]),
        open_hours=str(row["open_hours"]),
        is_open=_parse_bool(row["is_open"]),
        price_band=int(row["price_band"]),
    )


def _build_dish(row: dict[str, Any]) -> Dish:
    return Dish(
        id=str(row["id"]),
        restaurant_id=str(row["restaurant_id"]),
        name=str(row["name"]),
        veg_type=str(row["veg_type"]),
        jain_friendly=_parse_bool(row["jain_friendly"]),
        spice_level=int(row["spice_level"]),
        allergens=_parse_allergens(row["allergens"]),
        price=float(row["price"]),
        prep_minutes=int(row["prep_minutes"]),
        rating=float(row["rating"]),
    )


def _restaurant_dict(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(row["id"]),
        "name": str(row["name"]),
        "city": str(row["city"]),
        "cuisine": str(row["cuisine"]),
        "description": str(row["description"]),
        "lat": float(row["lat"]),
        "lng": float(row["lng"]),
        "rating": float(row["rating"]),
        "open_hours": str(row["open_hours"]),
        "is_open": _parse_bool(row["is_open"]),
        "price_band": int(row["price_band"]),
    }


def _dish_dict(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": str(row["id"]),
        "restaurant_id": str(row["restaurant_id"]),
        "name": str(row["name"]),
        "veg_type": str(row["veg_type"]),
        "jain_friendly": _parse_bool(row["jain_friendly"]),
        "spice_level": int(row["spice_level"]),
        "allergens": _parse_allergens(row["allergens"]),
        "price": float(row["price"]),
        "prep_minutes": int(row["prep_minutes"]),
        "rating": float(row["rating"]),
    }


async def _upsert_rows(
    session: AsyncSession,
    model: type[Restaurant] | type[Dish],
    rows: list[dict[str, Any]],
) -> None:
    if not rows:
        return
    update_cols = [col.name for col in model.__table__.columns if col.name != "id"]
    for i in range(0, len(rows), UPSERT_CHUNK_SIZE):
        chunk = rows[i : i + UPSERT_CHUNK_SIZE]
        stmt = pg_insert(model).values(chunk)
        stmt = stmt.on_conflict_do_update(
            index_elements=[model.id],
            set_={col: stmt.excluded[col] for col in update_cols},
        )
        await session.execute(stmt)


async def load_dataset_with_engine(
    target_engine: AsyncEngine,
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[int, int]:
    from app.database import Base

    restaurants_path = _find_dataset_file("restaurants")
    dishes_path = _find_dataset_file("dishes")

    restaurant_rows = [_restaurant_dict(row) for row in _read_records(restaurants_path)]
    dish_rows = [_dish_dict(row) for row in _read_records(dishes_path)]

    async with target_engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with session_factory() as session:
        # Upsert restaurants first, then dishes (preserves users/orders/carts).
        await _upsert_rows(session, Restaurant, restaurant_rows)
        await _upsert_rows(session, Dish, dish_rows)
        await session.commit()

    return len(restaurant_rows), len(dish_rows)


async def load_dataset() -> tuple[int, int]:
    from app.database import AsyncSessionLocal, engine

    counts = await load_dataset_with_engine(engine, AsyncSessionLocal)
    await engine.dispose()
    return counts


async def main() -> None:
    restaurant_count, dish_count = await load_dataset()
    print(f"Loaded {restaurant_count} restaurants, {dish_count} dishes")


if __name__ == "__main__":
    asyncio.run(main())
