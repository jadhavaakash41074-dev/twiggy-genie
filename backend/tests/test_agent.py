import os
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://u:p@localhost:5432/unused")
os.environ.setdefault("JWT_SECRET", "test-secret-for-unit-tests-only")

import httpx
import pytest
from fastmcp.exceptions import ToolError
from langchain_core.messages import AIMessage, ToolMessage

from app.config import settings
from app.database import get_db
from app.main import app
from app.mcp_server import mcp
from app.models.user import User
from app.routers.auth import get_current_user
from app.services.agent_service import run_agent_turn
from app.services.auth_service import create_access_token

EXPECTED_MCP_TOOLS = {
    "search_restaurants",
    "get_menu",
    "add_to_cart",
    "view_cart",
    "preview_order",
    "place_order",
    "track_order",
    "cancel_order",
}


class _FakeTool:
    def __init__(self, name: str, description: str, input_schema: dict[str, Any]):
        self.name = name
        self.description = description
        self.input_schema = input_schema


class _FakeCallResult:
    def __init__(self, data: Any):
        self.structured_content = data
        self.data = data
        self.content = []


class _FakeMCPClient:
    def __init__(self, token: str, captured: dict[str, Any], fail_tools: dict[str, str] | None = None):
        self.token = token
        self.captured = captured
        self.fail_tools = fail_tools or {}
        self.captured["token"] = token
        self.captured.setdefault("calls", [])

    async def list_tools(self) -> list[_FakeTool]:
        return [
            _FakeTool(
                "search_restaurants",
                "Search open restaurants in user city.",
                {
                    "type": "object",
                    "properties": {
                        "cuisine": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
                        "veg_only": {"type": "boolean", "default": False},
                        "query": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
                        "limit": {"type": "integer", "default": 10},
                    },
                },
            ),
            _FakeTool("get_menu", "Get menu.", {"type": "object", "properties": {"restaurant_id": {"type": "string"}}, "required": ["restaurant_id"]}),
            _FakeTool("add_to_cart", "Add dish.", {"type": "object", "properties": {"dish_id": {"type": "string"}, "quantity": {"type": "integer", "default": 1}}, "required": ["dish_id"]}),
            _FakeTool("view_cart", "View cart.", {"type": "object", "properties": {}}),
            _FakeTool("preview_order", "Preview order.", {"type": "object", "properties": {"confirm_high_value": {"type": "boolean", "default": False}}}),
            _FakeTool("place_order", "Place order.", {"type": "object", "properties": {"confirmation_id": {"type": "string"}}, "required": ["confirmation_id"]}),
            _FakeTool("track_order", "Track order.", {"type": "object", "properties": {"order_id": {"type": "integer"}}, "required": ["order_id"]}),
            _FakeTool("cancel_order", "Cancel order.", {"type": "object", "properties": {"order_id": {"type": "integer"}}, "required": ["order_id"]}),
        ]

    async def call_tool(self, name: str, args: dict[str, Any]) -> _FakeCallResult:
        self.captured["calls"].append((name, args))
        if name in self.fail_tools:
            raise ToolError(self.fail_tools[name])
        if name == "search_restaurants":
            return _FakeCallResult(
                [
                    {
                        "id": "R001",
                        "name": "Chaat Hub 1",
                        "city": "Bengaluru",
                        "cuisine": "South Indian",
                        "rating": 4.7,
                        "eta_minutes": 30,
                    }
                ]
            )
        return _FakeCallResult({"ok": True})


class _FakeLLM:
    """Scripted fake LLM implementing bind_tools() and ainvoke() without network calls."""

    def __init__(self, responses: list[AIMessage], seen_messages: list[list[Any]] | None = None):
        self._responses = list(responses)
        self.bound_tool_names: list[str] = []
        self.seen_messages = seen_messages if seen_messages is not None else []

    def bind_tools(self, tools: list[Any]) -> "_FakeLLM":
        self.bound_tool_names = [t.name for t in tools]
        return self

    async def ainvoke(self, messages: list[Any]) -> AIMessage:
        self.seen_messages.append(list(messages))
        if not self._responses:
            return AIMessage(content="Done.")
        return self._responses.pop(0)


def _make_user(user_id: int = 101, city: str = "Bengaluru") -> User:
    return User(
        id=user_id,
        email=f"user{user_id}@example.com",
        hashed_password="hashed-password",
        name=f"User {user_id}",
        city=city,
        diet="veg",
        allergens=["peanut"],
        budget=500,
        address=None,
        mobile=None,
    )


def _make_mcp_factory(captured: dict[str, Any], fail_tools: dict[str, str] | None = None):
    @asynccontextmanager
    async def _factory(token: str):
        yield _FakeMCPClient(token, captured, fail_tools=fail_tools)

    return _factory


def _mock_db():
    db = AsyncMock()
    db.commit = AsyncMock()
    db.refresh = AsyncMock()
    return db


@pytest.mark.asyncio
async def test_mcp_server_keeps_exact_8_tools():
    tools = await mcp.list_tools()
    names = {t.name for t in tools}
    assert len(tools) == 8
    assert names == EXPECTED_MCP_TOOLS


@pytest.mark.asyncio
async def test_agent_chat_requires_auth():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp_missing = await client.post("/api/agent/chat", json={"message": "hi"})
        assert resp_missing.status_code == 401

        resp_bad = await client.post(
            "/api/agent/chat",
            json={"message": "hi"},
            headers={"Authorization": "Bearer not-a-real-jwt"},
        )
        assert resp_bad.status_code == 401


@pytest.mark.asyncio
async def test_agent_chat_missing_gemini_key_returns_503(monkeypatch):
    user = _make_user(101)
    token = create_access_token(user.id)

    async def _override_user():
        return user

    async def _override_db():
        yield _mock_db()

    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)
    app.dependency_overrides[get_current_user] = _override_user
    app.dependency_overrides[get_db] = _override_db
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/agent/chat",
                json={"message": "show veg food"},
                headers={"Authorization": f"Bearer {token}"},
            )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 503
    assert "GEMINI_API_KEY" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_agent_chat_fake_tool_calling_flow_and_token_forwarding():
    user = _make_user(202)
    token = create_access_token(user.id)
    captured: dict[str, Any] = {}
    fake_llm = _FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_restaurants",
                        "args": {"veg_only": True, "limit": 3},
                        "id": "call_search_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Chaat Hub 1 (rating 4.7, ETA 30 min) is a great veg option. Kitne logon ke liye chahiye?"),
        ]
    )

    result = await run_agent_turn(
        db=_mock_db(),
        user=user,
        user_token=token,
        message="Veg khana dikhao",
        session_id="sess-flow-1",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=fake_llm,
        mcp_client_factory=_make_mcp_factory(captured),
    )

    assert captured["token"] == token
    assert set(fake_llm.bound_tool_names) == EXPECTED_MCP_TOOLS | {"save_contact_details"}
    assert result.session_id == "sess-flow-1"
    assert "Chaat Hub 1" in result.reply
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].tool == "search_restaurants"
    assert result.tool_calls[0].args == {"veg_only": True, "limit": 3}
    assert "1 item(s)" in result.tool_calls[0].result_summary


@pytest.mark.asyncio
async def test_agent_chat_endpoint_with_fake_run_turn():
    user = _make_user(203)
    token = create_access_token(user.id)
    captured: dict[str, Any] = {}

    async def _override_user():
        return user

    async def _override_db():
        yield _mock_db()

    fake_llm = _FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_restaurants",
                        "args": {"cuisine": "South Indian", "veg_only": True, "limit": 2},
                        "id": "call_ep_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Found Chaat Hub 1! Which dish would you like?"),
        ]
    )

    app.dependency_overrides[get_current_user] = _override_user
    app.dependency_overrides[get_db] = _override_db
    try:
        with patch("app.services.agent_service.build_llm", return_value=fake_llm), patch(
            "app.services.agent_service.Client",
            side_effect=lambda transport, timeout=60.0: _make_mcp_factory(captured)(
                transport.headers["Authorization"].split()[1]
            ),
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    "/api/agent/chat",
                    json={"message": "South Indian veg options?", "session_id": "ep-sess-1"},
                    headers={"Authorization": f"Bearer {token}"},
                )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["session_id"] == "ep-sess-1"
    assert "Chaat Hub 1" in body["reply"]
    assert len(body["tool_calls"]) == 1
    assert body["tool_calls"][0]["tool"] == "search_restaurants"
    assert captured["token"] == token


@pytest.mark.asyncio
async def test_agent_guardrail_error_surfaces_cleanly():
    user = _make_user(204)
    captured: dict[str, Any] = {}
    seen: list[list[Any]] = []
    fake_llm = _FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "add_to_cart",
                        "args": {"dish_id": "D0010", "quantity": 1},
                        "id": "call_guard_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Sorry, that dish contains peanut which is in your allergens. Let's pick a safe option."),
        ],
        seen_messages=seen,
    )

    result = await run_agent_turn(
        db=_mock_db(),
        user=user,
        user_token="tok-204",
        message="Add D0010",
        session_id="sess-guard",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=fake_llm,
        mcp_client_factory=_make_mcp_factory(
            captured,
            fail_tools={"add_to_cart": "Allergen violation: dish contains restricted allergen(s): peanut"},
        ),
    )

    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].tool == "add_to_cart"
    assert result.tool_calls[0].result_summary.startswith("ERROR: Allergen violation")
    # Confirm tool message returned readable error text to the LLM.
    tool_msgs = [m for m in seen[1] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    assert "peanut" in tool_msgs[0].content.lower()


@pytest.mark.asyncio
async def test_agent_save_contact_details_and_invalid_mobile():
    user = _make_user(205)
    captured: dict[str, Any] = {}
    fake_llm = _FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "save_contact_details",
                        "args": {"address": "HSR Layout, Bengaluru", "mobile": "12345"},
                        "id": "call_bad_mob",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "save_contact_details",
                        "args": {"address": "HSR Layout, Bengaluru", "mobile": "+91 98765 43210"},
                        "id": "call_good_mob",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Saved your address and mobile number!"),
        ]
    )

    result = await run_agent_turn(
        db=_mock_db(),
        user=user,
        user_token="tok-205",
        message="Save HSR Layout, Bengaluru and +91 98765 43210",
        session_id="sess-contact",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=fake_llm,
        mcp_client_factory=_make_mcp_factory(captured),
    )

    assert len(result.tool_calls) == 2
    assert result.tool_calls[0].result_summary.startswith("ERROR:")
    assert result.tool_calls[1].result_summary == "Saved address, mobile"
    assert user.address == "HSR Layout, Bengaluru"
    assert user.mobile == "9876543210"


@pytest.mark.asyncio
async def test_agent_memory_isolated_per_user_and_session():
    captured: dict[str, Any] = {}
    user_a = _make_user(301)
    user_b = _make_user(302)

    llm_a1 = _FakeLLM([AIMessage(content="Noted! Two masala dosas.")])
    await run_agent_turn(
        db=_mock_db(),
        user=user_a,
        user_token="tok-a",
        message="Remember I want two masala dosas",
        session_id="shared-session-id",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=llm_a1,
        mcp_client_factory=_make_mcp_factory(captured),
    )

    seen_a2: list[list[Any]] = []
    llm_a2 = _FakeLLM([AIMessage(content="Still two masala dosas!")], seen_messages=seen_a2)
    await run_agent_turn(
        db=_mock_db(),
        user=user_a,
        user_token="tok-a",
        message="What did I ask for?",
        session_id="shared-session-id",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=llm_a2,
        mcp_client_factory=_make_mcp_factory(captured),
    )
    a2_text = " ".join(str(m.content) for m in seen_a2[0])
    assert "two masala dosas" in a2_text

    # Different user with the SAME session_id must NOT see user A's history.
    seen_b: list[list[Any]] = []
    llm_b = _FakeLLM([AIMessage(content="You haven't asked for anything yet.")], seen_messages=seen_b)
    await run_agent_turn(
        db=_mock_db(),
        user=user_b,
        user_token="tok-b",
        message="What did I ask for?",
        session_id="shared-session-id",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=llm_b,
        mcp_client_factory=_make_mcp_factory(captured),
    )
    b_text = " ".join(str(m.content) for m in seen_b[0])
    assert "two masala dosas" not in b_text


def test_default_gemini_model_is_3_5_flash_lite():
    from app.config import Settings

    assert Settings.model_fields["GEMINI_MODEL"].default == "gemini-3.5-flash-lite"


@pytest.mark.asyncio
async def test_tool_calls_redact_confirmation_id_and_secrets(monkeypatch):
    user = _make_user(401)
    fake_secret_key = "fake-gemini-key-xyz-999"
    fake_token = "fake-bearer-jwt-abc-123"
    real_conf_id = "super-real-confirmation-id-777"
    captured: dict[str, Any] = {}

    monkeypatch.setattr(settings, "GEMINI_API_KEY", fake_secret_key)
    fake_llm = _FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "place_order",
                        "args": {"confirmation_id": real_conf_id},
                        "id": "call_place_1",
                        "type": "tool_call",
                    },
                    {
                        "name": "search_restaurants",
                        "args": {"query": f"leak {fake_token} {fake_secret_key}"},
                        "id": "call_leak_1",
                        "type": "tool_call",
                    },
                    {
                        "name": "track_order",
                        "args": {"order_id": 1},
                        "id": "call_track_leak",
                        "type": "tool_call",
                    },
                ],
            ),
            AIMessage(content="Order placed!"),
        ]
    )

    result = await run_agent_turn(
        db=_mock_db(),
        user=user,
        user_token=fake_token,
        message="Confirm order",
        session_id="sess-redact",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=fake_llm,
        mcp_client_factory=_make_mcp_factory(
            captured,
            fail_tools={"track_order": f"oops {fake_token} {fake_secret_key}"},
        ),
    )

    # Backend MCP call MUST still receive the real confirmation_id.
    place_sent = next(args for name, args in captured["calls"] if name == "place_order")
    assert place_sent["confirmation_id"] == real_conf_id

    # Returned tool_calls MUST redact confirmation_id and scrub secrets.
    place_recorded = next(tc for tc in result.tool_calls if tc.tool == "place_order")
    assert place_recorded.args == {"confirmation_id": "***"}

    serialized = result.model_dump_json()
    assert real_conf_id not in serialized
    assert fake_token not in serialized
    assert fake_secret_key not in serialized

    search_recorded = next(tc for tc in result.tool_calls if tc.tool == "search_restaurants")
    assert "***" in search_recorded.args["query"]
    track_recorded = next(tc for tc in result.tool_calls if tc.tool == "track_order")
    assert track_recorded.result_summary.startswith("ERROR: oops *** ***")

