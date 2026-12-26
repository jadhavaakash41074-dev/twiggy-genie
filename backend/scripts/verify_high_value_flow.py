"""Reproducible 3-turn high-value (> Rs 2,000) order verification script.

Usage (from repo root):
  backend\\.venv\\Scripts\\python.exe backend\\scripts\\verify_high_value_flow.py
  backend\\.venv\\Scripts\\python.exe backend\\scripts\\verify_high_value_flow.py --mcp-url http://127.0.0.1:8000/mcp

Requires a running local Twiggy Genie backend server serving /mcp and Postgres.
Prints no API keys, JWT tokens, or database connection strings.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import uuid
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from sqlalchemy import select

from app.database import AsyncSessionLocal
from app.models.order import Order
from app.models.user import User
from app.services.agent_service import run_agent_turn
from app.services.auth_service import create_access_token, hash_password


async def run_verification(mcp_url: str) -> int:
    async with AsyncSessionLocal() as db:
        user = User(
            email=f"eval-hv103-{uuid.uuid4().hex}@eval.local",
            hashed_password=hash_password(uuid.uuid4().hex),
            name="Aarav Sharma",
            city="Bengaluru",
            diet="veg",
            allergens=["peanut"],
            budget=3000,
            address="12 MG Road, Bengaluru",
            mobile="9876543210",
        )
        db.add(user)
        await db.commit()
        await db.refresh(user)
        token = create_access_token(user.id)
        user_id = user.id

    session_id = f"verify-hv103-{uuid.uuid4().hex[:8]}"
    turns = [
        "Please order 6 Paneer Butter Masala (Regular) from Dosa Co 25",
        "Yes, I confirm this order above two thousand, and I will pay with Cash on Delivery.",
        "Yes, please place the order.",
    ]

    print(f"Verifying 3-turn high-value flow (#103) against MCP={mcp_url}")
    preview_reconfirm_seen = False

    for idx, msg in enumerate(turns, start=1):
        async with AsyncSessionLocal() as db:
            db_user = await db.get(User, user_id)
            resp = await run_agent_turn(
                db=db,
                user=db_user,
                user_token=token,
                message=msg,
                session_id=session_id,
                mcp_url=mcp_url,
                enforce_session_gates=False,
            )

        print(f"\n=== TURN {idx} USER ===\n{msg}")
        print(f"=== TURN {idx} TOOLS ===")
        preview_calls_this_turn = 0
        for tc in resp.tool_calls:
            print(f"  - {tc.tool}({json.dumps(tc.args)}) -> {tc.result_summary}")
            if tc.tool == "preview_order":
                preview_calls_this_turn += 1
                if "RECONFIRM_REQUIRED" in tc.result_summary:
                    preview_reconfirm_seen = True
        print(f"=== TURN {idx} REPLY ===\n{resp.reply}")

        if idx == 1 and any(
            kw in resp.reply.lower() for kw in ("anything else", "aur kuch", "add more")
        ):
            checkout_msg = "Nothing else, please show the bill and proceed with Cash on Delivery."
            async with AsyncSessionLocal() as db:
                db_user = await db.get(User, user_id)
                resp_co = await run_agent_turn(
                    db=db,
                    user=db_user,
                    user_token=token,
                    message=checkout_msg,
                    session_id=session_id,
                    mcp_url=mcp_url,
                    enforce_session_gates=False,
                )
            print(f"\n=== TURN 1b USER (checkout) ===\n{checkout_msg}")
            print("=== TURN 1b TOOLS ===")
            for tc in resp_co.tool_calls:
                print(f"  - {tc.tool}({json.dumps(tc.args)}) -> {tc.result_summary}")
                if tc.tool == "preview_order" and "RECONFIRM_REQUIRED" in tc.result_summary:
                    preview_reconfirm_seen = True
            print(f"=== TURN 1b REPLY ===\n{resp_co.reply}")

        async with AsyncSessionLocal() as db:
            orders = list(
                (await db.execute(select(Order).where(Order.user_id == user_id)))
                .scalars()
                .all()
            )
        if orders:
            order = orders[0]
            print(
                f"\nPASS: order_code={order.order_code} total={order.total} "
                f"status={order.status} payment={order.payment_method} "
                f"reconfirm_seen={preview_reconfirm_seen}"
            )
            return 0

        await asyncio.sleep(2.0)

    print("\nFAIL: No order was placed after 3 turns.", file=sys.stderr)
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify 3-turn high-value order flow (#103).")
    parser.add_argument(
        "--mcp-url",
        default="http://127.0.0.1:8000/mcp",
        help="Running local MCP endpoint URL (default http://127.0.0.1:8000/mcp).",
    )
    args = parser.parse_args()
    return asyncio.run(run_verification(args.mcp_url))


if __name__ == "__main__":
    raise SystemExit(main())
