import os
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://u:p@localhost:5432/unused")
os.environ.setdefault("JWT_SECRET", "test-secret-for-unit-tests-only")

import httpx
import pytest
from fastapi import HTTPException

from app.database import get_db
from app.main import app
from app.models.group import GroupItem, GroupMember, GroupOrder
from app.models.order import Order, OrderItem
from app.models.restaurant import Dish, Restaurant
from app.models.user import User
from app.routers.auth import get_current_user
from app.services import group_service
from app.services.agent_service import GENIE_SYSTEM_PROMPT
from app.services.auth_service import create_access_token


class _FakeGroupDB:
    """In-memory async DB double for testing group_service end-to-end."""

    def __init__(self, restaurants: dict[str, Restaurant], dishes: dict[str, Dish]):
        self.restaurants = restaurants
        self.dishes = dishes
        self.groups: list[GroupOrder] = []
        self.members: list[GroupMember] = []
        self.items: list[GroupItem] = []
        self.orders: list[Order] = []
        self.order_items: list[OrderItem] = []
        self._seq = 1

    def _next_id(self) -> int:
        v = self._seq
        self._seq += 1
        return v

    def add(self, obj: Any) -> None:
        if isinstance(obj, GroupOrder):
            if obj.id is None:
                obj.id = self._next_id()
            if getattr(obj, "created_at", None) is None:
                obj.created_at = datetime.now(timezone.utc)
            self.groups.append(obj)
        elif isinstance(obj, GroupMember):
            if obj.id is None:
                obj.id = self._next_id()
            if getattr(obj, "joined_at", None) is None:
                obj.joined_at = datetime.now(timezone.utc)
            self.members.append(obj)
        elif isinstance(obj, GroupItem):
            if obj.id is None:
                obj.id = self._next_id()
            self.items.append(obj)
        elif isinstance(obj, Order):
            if obj.id is None:
                obj.id = self._next_id()
            self.orders.append(obj)
        elif isinstance(obj, OrderItem):
            if obj.id is None:
                obj.id = self._next_id()
            self.order_items.append(obj)

    async def flush(self) -> None:
        pass

    async def commit(self) -> None:
        pass

    async def refresh(self, obj: Any) -> None:
        pass

    async def delete(self, obj: Any) -> None:
        if isinstance(obj, GroupItem):
            self.items = [i for i in self.items if i is not obj]

    async def get(self, model: Any, pk: Any) -> Any:
        name = getattr(model, "__name__", "")
        if name == "Restaurant":
            return self.restaurants.get(pk)
        if name == "Dish":
            return self.dishes.get(pk)
        if name == "User":
            return getattr(self, "users", {}).get(pk)
        if name == "GroupItem":
            return next((i for i in self.items if i.id == pk), None)
        if name == "Order":
            return next((o for o in self.orders if o.id == pk), None)
        return None

    async def scalar(self, stmt: Any) -> Any:
        sql = str(stmt)
        params = stmt.compile().params
        if "count(group_members.id)" in sql.lower():
            gid = next(iter(params.values()), None)
            return sum(1 for m in self.members if m.group_id == gid)
        if "SELECT group_orders.id" in sql:
            code = next(iter(params.values()), None)
            found = next((g.id for g in self.groups if g.code == code), None)
            return found
        if "SELECT orders.id" in sql:
            code = next(iter(params.values()), None)
            found = next((o.id for o in self.orders if o.order_code == code), None)
            return found
        return None

    async def execute(self, stmt: Any) -> Any:
        sql = str(stmt)
        params = stmt.compile().params

        if "FROM group_orders" in sql:
            code = next((str(v).upper() for v in params.values() if isinstance(v, str)), "")
            found = next((g for g in self.groups if g.code.upper() == code), None)
            return SimpleNamespace(scalar_one_or_none=lambda: found)

        if "FROM group_items JOIN dishes" in sql:
            gid = next((v for v in params.values() if isinstance(v, int)), None)
            rows = [
                (gi, self.dishes[gi.dish_id])
                for gi in self.items
                if gi.group_id == gid
            ]
            return SimpleNamespace(all=lambda: rows)

        if "FROM group_items" in sql:
            vals = list(params.values())
            found = next(
                (
                    gi
                    for gi in self.items
                    if gi.group_id == vals[0]
                    and gi.member_id == vals[1]
                    and gi.dish_id == vals[2]
                ),
                None,
            )
            return SimpleNamespace(scalar_one_or_none=lambda: found)

        if "FROM group_members" in sql:
            if "AND group_members.is_host" in sql:
                gid = next((v for v in params.values() if isinstance(v, int)), None)
                found = next((m for m in self.members if m.group_id == gid and m.is_host), None)
                return SimpleNamespace(scalar_one_or_none=lambda: found)
            if "AND group_members.guest_token" in sql:
                gid = next((v for v in params.values() if isinstance(v, int)), None)
                tok = next((v for v in params.values() if isinstance(v, str)), None)
                found = next(
                    (m for m in self.members if m.group_id == gid and m.guest_token == tok),
                    None,
                )
                return SimpleNamespace(scalar_one_or_none=lambda: found)
            gid = next((v for v in params.values() if isinstance(v, int)), None)
            rows = [m for m in self.members if m.group_id == gid]
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: rows))

        if "FROM order_items" in sql:
            oid = next((v for v in params.values() if isinstance(v, int)), None)
            rows = [oi for oi in self.order_items if oi.order_id == oid]
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: rows))

        raise AssertionError(f"Unexpected SQL in _FakeGroupDB: {sql}")


def _seed_fixture():
    r1 = Restaurant(
        id="R001",
        name="Spice Garden",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.97,
        lng=77.59,
        rating=4.6,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )
    r2 = Restaurant(
        id="R002",
        name="Other Kitchen",
        city="Bengaluru",
        cuisine="North Indian",
        description="Fresh.",
        lat=12.98,
        lng=77.60,
        rating=4.4,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )
    d1 = Dish(
        id="D001",
        restaurant_id="R001",
        name="Masala Dosa",
        veg_type="veg",
        jain_friendly=False,
        spice_level=2,
        allergens=[],
        price=150.0,
        prep_minutes=12,
        rating=4.5,
    )
    d2 = Dish(
        id="D002",
        restaurant_id="R001",
        name="Peanut Chutney Idli",
        veg_type="veg",
        jain_friendly=True,
        spice_level=1,
        allergens=["peanut"],
        price=120.0,
        prep_minutes=10,
        rating=4.2,
    )
    d_other = Dish(
        id="D999",
        restaurant_id="R002",
        name="Paneer Tikka",
        veg_type="veg",
        jain_friendly=False,
        spice_level=3,
        allergens=["dairy"],
        price=220.0,
        prep_minutes=18,
        rating=4.6,
    )
    host = User(
        id=1,
        email="host-secret@example.com",
        hashed_password="h",
        name="Aarav",
        city="Bengaluru",
        diet="veg",
        allergens=["peanut"],
        budget=400,
        address="Indiranagar, Bengaluru",
        mobile="9876543210",
    )
    other_user = User(
        id=2,
        email="other@example.com",
        hashed_password="h",
        name="Riya",
        city="Bengaluru",
        diet="veg",
        allergens=[],
        budget=500,
        address="HSR, Bengaluru",
        mobile="9123456789",
    )
    db = _FakeGroupDB(
        restaurants={"R001": r1, "R002": r2},
        dishes={"D001": d1, "D002": d2, "D999": d_other},
    )
    db.users = {host.id: host, other_user.id: other_user}
    return db, host, other_user


@pytest.mark.asyncio
async def test_group_order_full_lifecycle_and_guardrails():
    from app.schemas.group import GroupPlaceRequest

    db, host, other_user = _seed_fixture()

    # 1. Host creates group
    created = await group_service.create_group(db, host, "R001")
    code = created.code
    assert code.startswith("GRP-")
    assert created.join_path == f"/?group={code}"

    # 2. Guests join
    guest1 = await group_service.join_group(db, code, "Kabir")
    guest2 = await group_service.join_group(db, code, "Maya")

    # 3. Host adds safe veg dish (150); blocked on peanut dish!
    await group_service.add_group_item(db, code, "D001", 1, host_user=host)
    with pytest.raises(HTTPException) as exc_alg:
        await group_service.add_group_item(db, code, "D002", 1, host_user=host)
    assert exc_alg.value.status_code == 400
    assert "peanut" in str(exc_alg.value.detail).lower()

    # 4. Guest 1 adds peanut dish (allowed for guest, allergen info returned!)
    g1_add = await group_service.add_group_item(
        db, code, "D002", 1, guest_token=guest1.guest_token
    )
    assert g1_add.allergens == ["peanut"]

    # Same dish by same guest merges quantity (1 + 1 = 2)
    g1_merge = await group_service.add_group_item(
        db, code, "D002", 1, guest_token=guest1.guest_token
    )
    assert g1_merge.item.quantity == 2
    assert g1_merge.item.line_total == 240

    # Guest 2 adds safe dish (150)
    g2_add = await group_service.add_group_item(
        db, code, "D001", 1, guest_token=guest2.guest_token
    )

    # 5. Dish from another restaurant rejected
    with pytest.raises(HTTPException) as exc_rest:
        await group_service.add_group_item(
            db, code, "D999", 1, guest_token=guest1.guest_token
        )
    assert exc_rest.value.status_code == 400
    assert "restaurant" in str(exc_rest.value.detail).lower()

    # 6. Guest 2 cannot delete Guest 1's item
    with pytest.raises(HTTPException) as exc_del:
        await group_service.delete_group_item(
            db, code, g1_merge.item.id, guest_token=guest2.guest_token
        )
    assert exc_del.value.status_code == 403

    # 7. Group view: subtotals, delivery fee split, no host PII
    view = await group_service.get_group_view(db, code)
    assert view.items_total == 150 + 240 + 150  # 540
    assert view.delivery_fee == 40
    assert view.grand_total == 580
    assert view.delivery_fee_per_person == 14  # ceil(40 / 3)
    serialized = view.model_dump_json()
    assert "host-secret@example.com" not in serialized
    assert "9876543210" not in serialized
    assert "Indiranagar" not in serialized

    # 8. Non-host cannot place order
    with pytest.raises(HTTPException) as exc_nonhost:
        await group_service.place_group_order(db, code, other_user, GroupPlaceRequest())
    assert exc_nonhost.value.status_code == 403

    # 9. Host previews -> gets confirmation_id + budget warning (580 > 400)
    preview = await group_service.place_group_order(db, code, host, GroupPlaceRequest())
    assert preview.mode == "preview"
    assert preview.over_budget is True
    assert preview.budget_warning is not None
    assert preview.grand_total == 580

    # 10. Host confirms -> ONE order created with all aggregated items, status PLACED
    placed = await group_service.place_group_order(
        db,
        code,
        host,
        GroupPlaceRequest(confirmation_id=preview.confirmation_id),
    )
    assert placed.mode == "placed"
    assert placed.status == "PLACED"
    assert len(db.orders) == 1
    assert db.orders[0].total == 580
    assert sum(oi.quantity for oi in db.order_items) == 4  # 1+1 D001 + 2 D002

    # 11. Second place attempt rejected
    with pytest.raises(HTTPException) as exc_place2:
        await group_service.place_group_order(db, code, host, GroupPlaceRequest())
    assert exc_place2.value.status_code == 400

    # 12. Joining placed group rejected
    with pytest.raises(HTTPException) as exc_join_closed:
        await group_service.join_group(db, code, "Late Guest")
    assert exc_join_closed.value.status_code == 400

    # 13. Agent prompt mentions group order flow
    assert "Group order" in GENIE_SYSTEM_PROMPT
    assert "restaurant card" in GENIE_SYSTEM_PROMPT.lower()


@pytest.mark.asyncio
async def test_group_per_member_guardrails_soft_warning_and_error_codes():
    from app.schemas.group import GroupPlaceRequest

    db, host, _ = _seed_fixture()
    # Add a chicken + peanut dish at R001 for guest
    db.dishes["D003"] = Dish(
        id="D003",
        restaurant_id="R001",
        name="Kung Pao Chicken",
        veg_type="nonveg",
        jain_friendly=False,
        spice_level=3,
        allergens=["peanut"],
        price=260.0,
        prep_minutes=18,
        rating=4.5,
    )

    created = await group_service.create_group(db, host, "R001")
    code = created.code
    guest = await group_service.join_group(db, code, "akash")

    # Host veg item allowed; host peanut item still blocked
    await group_service.add_group_item(db, code, "D001", 1, host_user=host)
    with pytest.raises(HTTPException) as exc_host_alg:
        await group_service.add_group_item(db, code, "D003", 1, host_user=host)
    assert exc_host_alg.value.status_code == 400

    # Guest adds Kung Pao Chicken (nonveg + peanut) -> ALLOWED, returns labels
    g_res = await group_service.add_group_item(
        db, code, "D003", 1, guest_token=guest.guest_token
    )
    assert g_res.is_veg is False
    assert g_res.veg_type == "nonveg"
    assert g_res.allergens == ["peanut"]

    # Guest group view includes host_name & delivery_city, NO host PII
    view = await group_service.get_group_view(db, code)
    assert view.host_name == "Aarav"
    assert view.delivery_city == "Bengaluru"
    raw = view.model_dump_json()
    assert "host-secret@example.com" not in raw
    assert "9876543210" not in raw
    assert "Indiranagar" not in raw

    # City mismatch -> CITY_MISMATCH, no order created
    host.city = "Delhi"
    with pytest.raises(HTTPException) as exc_city:
        await group_service.place_group_order(db, code, host, GroupPlaceRequest())
    assert exc_city.value.status_code == 400
    assert exc_city.value.detail["code"] == "CITY_MISMATCH"
    assert len(db.orders) == 0
    host.city = "Bengaluru"

    # Missing address -> preview flags address_missing, confirm raises ADDRESS_REQUIRED
    saved_addr = host.address
    host.address = None
    prev_no_addr = await group_service.place_group_order(db, code, host, GroupPlaceRequest())
    assert prev_no_addr.address_missing is True
    # Soft allergen warning for guest's Kung Pao Chicken!
    assert len(prev_no_addr.allergen_warnings) == 1
    assert "Kung Pao Chicken (akash)" in prev_no_addr.allergen_warnings[0]
    assert "peanut" in prev_no_addr.allergen_warnings[0].lower()
    assert "packed separately" in prev_no_addr.allergen_warnings[0].lower()
    assert len(prev_no_addr.per_person_totals) == 2

    with pytest.raises(HTTPException) as exc_addr:
        await group_service.place_group_order(
            db, code, host, GroupPlaceRequest(confirmation_id=prev_no_addr.confirmation_id)
        )
    assert exc_addr.value.status_code == 400
    assert exc_addr.value.detail["code"] == "ADDRESS_REQUIRED"
    assert len(db.orders) == 0

    # Restore address -> veg + peanut-allergy host can place group order with guest's chicken!
    host.address = saved_addr
    placed = await group_service.place_group_order(
        db, code, host, GroupPlaceRequest(confirmation_id=prev_no_addr.confirmation_id)
    )
    assert placed.mode == "placed"
    assert placed.status == "PLACED"
    assert len(db.orders) == 1
    assert db.orders[0].total == 150 + 260 + 40


@pytest.mark.asyncio
async def test_place_group_order_locks_row_and_rejects_second_concurrent_place():
    import asyncio

    from app.schemas.group import GroupPlaceRequest

    db, host, _ = _seed_fixture()
    host.budget = 2000
    host.address = "Koramangala, Bengaluru"
    host.mobile = "9876543210"
    created = await group_service.create_group(db, host, "R001")
    code = created.code
    await group_service.add_group_item(db, code, "D001", 1, host_user=host)
    preview = await group_service.place_group_order(db, code, host, GroupPlaceRequest())
    conf_id = preview.confirmation_id

    # Track FOR UPDATE lock usage on GroupOrder
    saw_for_update = False
    orig_execute = db.execute

    async def _tracking_execute(stmt):
        nonlocal saw_for_update
        sql = str(stmt)
        if "FROM group_orders" in sql and "FOR UPDATE" in sql.upper():
            saw_for_update = True
        return await orig_execute(stmt)

    db.execute = _tracking_execute

    # Simulate two serialized concurrent place attempts (as Postgres FOR UPDATE enforces)
    req = GroupPlaceRequest(confirmation_id=conf_id)
    lock = asyncio.Lock()

    async def _locked_place():
        async with lock:
            return await group_service.place_group_order(db, code, host, req)

    results = await asyncio.gather(_locked_place(), _locked_place(), return_exceptions=True)
    successes = [r for r in results if not isinstance(r, BaseException)]
    failures = [r for r in results if isinstance(r, HTTPException)]

    assert saw_for_update is True
    assert len(successes) == 1
    assert len(failures) == 1
    assert failures[0].status_code == 400
    assert len(db.orders) == 1
