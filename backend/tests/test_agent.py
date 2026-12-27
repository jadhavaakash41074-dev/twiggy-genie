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
    assert set(fake_llm.bound_tool_names) == EXPECTED_MCP_TOOLS | {
        "save_city",
        "save_contact_details",
        "set_cart_quantity",
        "clear_cart",
        "save_budget",
        "search_dishes",
        "get_weather_suggestion",
        "get_usual_order",
        "update_delivery_address",
    }
    assert result.session_id == "sess-flow-1"
    assert "Chaat Hub 1" in result.reply
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].tool == "search_restaurants"
    assert result.tool_calls[0].args == {"veg_only": True, "limit": 3}
    assert "1 item(s)" in result.tool_calls[0].result_summary


@pytest.mark.asyncio
async def test_agent_chat_endpoint_with_fake_run_turn(empty_session_factory):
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
            "app.services.agent_service.AsyncSessionLocal",
            side_effect=empty_session_factory,
        ), patch(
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


class _FakeStreamingLLM:
    """Fake LLM supporting astream() with AIMessageChunk tool calls + streamed tokens."""

    def __init__(self, turns: list[list[Any]]):
        self._turns = list(turns)
        self.bound_tool_names: list[str] = []

    def bind_tools(self, tools: list[Any]) -> "_FakeStreamingLLM":
        self.bound_tool_names = [t.name for t in tools]
        return self

    async def astream(self, messages: list[Any]):
        chunks = self._turns.pop(0) if self._turns else []
        for chunk in chunks:
            yield chunk


@pytest.mark.asyncio
async def test_agent_stream_requires_auth():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/api/agent/chat/stream", json={"message": "hi"})
        assert resp.status_code == 401


@pytest.mark.asyncio
async def test_agent_stream_missing_gemini_key_returns_503(monkeypatch):
    user = _make_user(501)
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
                "/api/agent/chat/stream",
                json={"message": "hi"},
                headers={"Authorization": f"Bearer {token}"},
            )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 503
    assert "GEMINI_API_KEY" in resp.json()["detail"]


@pytest.mark.asyncio
async def test_agent_stream_events_order_and_secret_redaction(monkeypatch):
    import json
    from langchain_core.messages import AIMessageChunk

    from app.services.agent_service import stream_agent_turn

    user = _make_user(502)
    fake_secret_key = "fake-stream-key-999"
    fake_token = "fake-stream-token-888"
    real_conf_id = "stream-real-conf-777"
    captured: dict[str, Any] = {}

    monkeypatch.setattr(settings, "GEMINI_API_KEY", fake_secret_key)

    fake_llm = _FakeStreamingLLM(
        [
            [
                AIMessageChunk(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_restaurants",
                            "args": {"veg_only": True, "limit": 2},
                            "id": "call_s1",
                            "type": "tool_call",
                        },
                        {
                            "name": "place_order",
                            "args": {"confirmation_id": real_conf_id},
                            "id": "call_p1",
                            "type": "tool_call",
                        },
                    ],
                )
            ],
            [
                AIMessageChunk(content="Chaat "),
                AIMessageChunk(content="Hub 1 "),
                AIMessageChunk(content="ready hai!"),
            ],
        ]
    )

    events = [
        ev
        async for ev in stream_agent_turn(
            db=_mock_db(),
            user=user,
            user_token=fake_token,
            message="Order veg food",
            session_id="stream-sess-1",
            mcp_url="http://127.0.0.1:8000/mcp",
            llm=fake_llm,
            mcp_client_factory=_make_mcp_factory(captured),
        )
    ]

    types = [e["type"] for e in events]
    assert "tool_start" in types
    assert "tool_result" in types
    assert "token" in types
    assert types[-1] == "done"
    assert types.index("tool_start") < types.index("tool_result") < types.index("token") < types.index("done")

    token_text = "".join(e["text"] for e in events if e["type"] == "token")
    assert token_text == "Chaat Hub 1 ready hai!"

    done_ev = events[-1]
    assert done_ev["session_id"] == "stream-sess-1"
    assert done_ev["reply"] == "Chaat Hub 1 ready hai!"

    # Real confirmation_id was passed to MCP, never leaked in any SSE event.
    place_sent = next(args for name, args in captured["calls"] if name == "place_order")
    assert place_sent["confirmation_id"] == real_conf_id

    raw_stream = json.dumps(events)
    assert real_conf_id not in raw_stream
    assert fake_token not in raw_stream
    assert fake_secret_key not in raw_stream

    place_start = next(e for e in events if e["type"] == "tool_start" and e["tool"] == "place_order")
    assert place_start["args"] == {"confirmation_id": "***"}


@pytest.mark.asyncio
async def test_agent_stream_endpoint_headers_and_sse(monkeypatch, empty_session_factory):
    import json
    from langchain_core.messages import AIMessageChunk

    user = _make_user(503)
    token = create_access_token(user.id)
    captured: dict[str, Any] = {}

    async def _override_user():
        return user

    async def _override_db():
        yield _mock_db()

    fake_llm = _FakeStreamingLLM(
        [
            [
                AIMessageChunk(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_restaurants",
                            "args": {"veg_only": True},
                            "id": "call_sse_1",
                            "type": "tool_call",
                        }
                    ],
                )
            ],
            [AIMessageChunk(content="Namaste "), AIMessageChunk(content="foodie!")],
        ]
    )

    app.dependency_overrides[get_current_user] = _override_user
    app.dependency_overrides[get_db] = _override_db
    try:
        with patch("app.routers.agent.build_llm", return_value=fake_llm), patch(
            "app.services.agent_service.AsyncSessionLocal",
            side_effect=empty_session_factory,
        ), patch(
            "app.services.agent_service.Client",
            side_effect=lambda transport, timeout=60.0: _make_mcp_factory(captured)(
                transport.headers["Authorization"].split()[1]
            ),
        ):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                resp = await client.post(
                    "/api/agent/chat/stream",
                    json={"message": "veg food", "session_id": "sse-ep-1"},
                    headers={"Authorization": f"Bearer {token}"},
                )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    assert resp.headers.get("cache-control") == "no-cache"
    assert resp.headers.get("x-accel-buffering") == "no"

    parsed = [
        json.loads(line[5:].strip())
        for line in resp.text.splitlines()
        if line.startswith("data:")
    ]
    assert [e["type"] for e in parsed] == ["tool_start", "tool_result", "token", "token", "done"]
    assert parsed[-1]["reply"] == "Namaste foodie!"


class _FakeCartStore:
    """In-memory fake DB state for testing cart_service.set_cart_quantity & clear_cart."""

    def __init__(self, dishes: dict[str, Any], restaurants: dict[str, Any]):
        self.dishes = dishes
        self.restaurants = restaurants
        self.items: list[Any] = []
        self._next_id = 1

    def add(self, obj: Any) -> None:
        if getattr(obj, "id", None) is None:
            obj.id = self._next_id
            self._next_id += 1
        self.items.append(obj)

    async def delete(self, obj: Any) -> None:
        self.items = [i for i in self.items if i is not obj]

    async def commit(self) -> None:
        pass

    async def refresh(self, obj: Any) -> None:
        pass

    async def get(self, model: Any, pk: Any) -> Any:
        name = getattr(model, "__name__", "")
        if name == "Restaurant":
            return self.restaurants.get(pk)
        if name == "Dish":
            return self.dishes.get(pk)
        return None

    async def execute(self, stmt: Any) -> Any:
        sql = str(stmt)
        if "DELETE FROM cart_items" in sql:
            self.items.clear()
            return SimpleNamespace()
        if "FROM cart_items JOIN dishes" in sql:
            rows = [(ci, self.dishes[ci.dish_id]) for ci in self.items]
            return SimpleNamespace(all=lambda: rows)
        if "FROM cart_items" in sql:
            items = list(self.items)
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: items))
        if "FROM dishes JOIN restaurants" in sql:
            params = stmt.compile().params
            dish_id = next(iter(params.values()), None)
            dish = self.dishes.get(dish_id)
            row = (dish, self.restaurants[dish.restaurant_id]) if dish else None
            return SimpleNamespace(first=lambda: row)
        raise AssertionError(f"Unexpected SQL in fake store: {sql}")


@pytest.mark.asyncio
async def test_set_cart_quantity_and_clear_cart_service():
    from fastapi import HTTPException

    from app.models.cart import CartItem
    from app.models.restaurant import Dish, Restaurant
    from app.services import cart_service

    user = _make_user(601, city="Bengaluru")
    r1 = Restaurant(
        id="R085",
        name="Sweet Corner 85",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.98,
        lng=77.57,
        rating=4.6,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )
    d_safe = Dish(
        id="D0005",
        restaurant_id="R085",
        name="Idli Sambar",
        veg_type="veg",
        jain_friendly=True,
        spice_level=1,
        allergens=[],
        price=272.0,
        prep_minutes=15,
        rating=4.5,
    )
    d_peanut = Dish(
        id="D0010",
        restaurant_id="R085",
        name="Lemon Rice",
        veg_type="veg",
        jain_friendly=True,
        spice_level=2,
        allergens=["peanut"],
        price=228.0,
        prep_minutes=15,
        rating=4.0,
    )
    store = _FakeCartStore(
        dishes={"D0005": d_safe, "D0010": d_peanut},
        restaurants={"R085": r1},
    )
    store.add(CartItem(user_id=user.id, dish_id="D0005", restaurant_id="R085", quantity=2))

    # 2 -> 1 updates exact quantity and total, includes restaurant_name.
    c1 = await cart_service.set_cart_quantity(store, user, "D0005", 1)
    assert c1.total == 272
    assert c1.items[0].quantity == 1
    assert c1.restaurant_name == "Sweet Corner 85"

    # Guardrail still blocks peanut allergen dish via set_cart_quantity.
    with pytest.raises(HTTPException) as exc_info:
        await cart_service.set_cart_quantity(store, user, "D0010", 1)
    assert exc_info.value.status_code == 400
    assert "peanut" in str(exc_info.value.detail).lower()

    # Quantity 0 removes item.
    c0 = await cart_service.set_cart_quantity(store, user, "D0005", 0)
    assert c0.items == []
    assert c0.total == 0
    assert c0.restaurant_name is None

    # Re-add then clear_cart empties cart.
    await cart_service.set_cart_quantity(store, user, "D0005", 2)
    await cart_service.clear_cart(store, user.id)
    after_clear = await cart_service.view_cart(store, user.id)
    assert after_clear.items == []
    assert after_clear.total == 0


@pytest.mark.asyncio
async def test_agent_set_cart_quantity_and_clear_cart_tools():
    from app.models.cart import CartItem
    from app.models.restaurant import Dish, Restaurant

    user = _make_user(602, city="Bengaluru")
    r1 = Restaurant(
        id="R085",
        name="Sweet Corner 85",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.98,
        lng=77.57,
        rating=4.6,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )
    d_safe = Dish(
        id="D0005",
        restaurant_id="R085",
        name="Idli Sambar",
        veg_type="veg",
        jain_friendly=True,
        spice_level=1,
        allergens=[],
        price=272.0,
        prep_minutes=15,
        rating=4.5,
    )
    d_peanut = Dish(
        id="D0010",
        restaurant_id="R085",
        name="Lemon Rice",
        veg_type="veg",
        jain_friendly=True,
        spice_level=2,
        allergens=["peanut"],
        price=228.0,
        prep_minutes=15,
        rating=4.0,
    )
    store = _FakeCartStore(
        dishes={"D0005": d_safe, "D0010": d_peanut},
        restaurants={"R085": r1},
    )
    store.add(CartItem(user_id=user.id, dish_id="D0005", restaurant_id="R085", quantity=2))

    captured: dict[str, Any] = {}
    fake_llm = _FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "set_cart_quantity",
                        "args": {"dish_id": "D0005", "quantity": 1},
                        "id": "call_set_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "set_cart_quantity",
                        "args": {"dish_id": "D0010", "quantity": 1},
                        "id": "call_set_peanut",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "clear_cart",
                        "args": {},
                        "id": "call_clear_1",
                        "type": "tool_call",
                    }
                ],
            ),
            AIMessage(content="Updated quantity to 1, blocked peanut dish, and cleared cart."),
        ]
    )

    result = await run_agent_turn(
        db=store,
        user=user,
        user_token="tok-602",
        message="ek plate hi kar do",
        session_id="sess-cart-fix",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=fake_llm,
        mcp_client_factory=_make_mcp_factory(captured),
    )

    assert [tc.tool for tc in result.tool_calls] == [
        "set_cart_quantity",
        "set_cart_quantity",
        "clear_cart",
    ]
    assert "total=Rs 272" in result.tool_calls[0].result_summary
    assert result.tool_calls[1].result_summary.startswith("ERROR: Allergen violation")
    assert "peanut" in result.tool_calls[1].result_summary.lower()
    assert "Cart cleared" in result.tool_calls[2].result_summary
    assert store.items == []


@pytest.mark.asyncio
async def test_cart_patch_endpoint_auth_qty_remove_and_allergen():
    from app.models.cart import CartItem
    from app.models.restaurant import Dish, Restaurant

    user = _make_user(701, city="Bengaluru")
    token = create_access_token(user.id)
    r1 = Restaurant(
        id="R085",
        name="Sweet Corner 85",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.98,
        lng=77.57,
        rating=4.6,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )
    d_safe = Dish(
        id="D0005",
        restaurant_id="R085",
        name="Idli Sambar",
        veg_type="veg",
        jain_friendly=True,
        spice_level=1,
        allergens=[],
        price=272.0,
        prep_minutes=15,
        rating=4.5,
    )
    d_peanut = Dish(
        id="D0010",
        restaurant_id="R085",
        name="Lemon Rice",
        veg_type="veg",
        jain_friendly=True,
        spice_level=2,
        allergens=["peanut"],
        price=228.0,
        prep_minutes=15,
        rating=4.0,
    )
    store = _FakeCartStore(
        dishes={"D0005": d_safe, "D0010": d_peanut},
        restaurants={"R085": r1},
    )
    store.add(CartItem(user_id=user.id, dish_id="D0005", restaurant_id="R085", quantity=2))

    async def _override_db():
        yield store

    # Auth required (override get_db so dependency resolution never opens a real DB connection)
    transport = httpx.ASGITransport(app=app)
    app.dependency_overrides[get_db] = _override_db
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            unauth = await client.patch("/api/cart/items/D0005", json={"quantity": 1})
            assert unauth.status_code == 401
    finally:
        app.dependency_overrides.clear()

    async def _override_user():
        return user

    app.dependency_overrides[get_current_user] = _override_user
    app.dependency_overrides[get_db] = _override_db
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            headers = {"Authorization": f"Bearer {token}"}

            # 2 -> 1
            r_dec = await client.patch("/api/cart/items/D0005", json={"quantity": 1}, headers=headers)
            assert r_dec.status_code == 200
            body_dec = r_dec.json()
            assert body_dec["total"] == 272
            assert body_dec["items"][0]["quantity"] == 1
            assert body_dec["restaurant_name"] == "Sweet Corner 85"

            # Allergen blocked via PATCH
            r_alg = await client.patch("/api/cart/items/D0010", json={"quantity": 1}, headers=headers)
            assert r_alg.status_code == 400
            assert "peanut" in r_alg.json()["detail"].lower()

            # Negative rejected by schema (422)
            r_neg = await client.patch("/api/cart/items/D0005", json={"quantity": -1}, headers=headers)
            assert r_neg.status_code == 422

            # 0 removes item
            r_zero = await client.patch("/api/cart/items/D0005", json={"quantity": 0}, headers=headers)
            assert r_zero.status_code == 200
            assert r_zero.json()["items"] == []
            assert r_zero.json()["total"] == 0
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_stream_tool_result_includes_structured_data_and_redacts(monkeypatch):
    import json
    from langchain_core.messages import AIMessageChunk

    from app.services.agent_service import stream_agent_turn

    user = _make_user(702)
    fake_secret = "super-secret-stream-key-702"
    fake_token = "super-secret-stream-jwt-702"
    real_conf = "real-conf-id-never-stream-702"

    monkeypatch.setattr(settings, "GEMINI_API_KEY", fake_secret)

    class _RichMCPClient(_FakeMCPClient):
        async def call_tool(self, name: str, args: dict[str, Any]) -> _FakeCallResult:
            self.captured["calls"].append((name, args))
            if name == "get_menu":
                # 12 dishes -> stream data must cap at 10
                return _FakeCallResult(
                    [
                        {
                            "id": f"D{i:04d}",
                            "name": f"Dish {i} {fake_token}",
                            "price": 150 + i,
                            "rating": 4.2,
                            "veg_type": "veg" if i % 2 == 0 else "nonveg",
                            "spice_level": i % 5,
                            "allergens": ["peanut"] if i == 1 else [],
                            "description": "Tasty",
                        }
                        for i in range(12)
                    ]
                )
            if name == "preview_order":
                return _FakeCallResult(
                    {
                        "confirmation_id": real_conf,
                        "restaurant_id": "R085",
                        "restaurant_name": "Sweet Corner 85",
                        "items": [{"dish_id": "D0001", "name": "Dosa", "quantity": 1, "price": 200, "line_total": 200}],
                        "total": 200,
                        "eta_minutes": 30,
                        "delivery_address": None,
                        "address_missing": True,
                        "mobile_missing": True,
                        "requires_high_value_confirmation": False,
                    }
                )
            return await super().call_tool(name, args)

    captured: dict[str, Any] = {}

    @asynccontextmanager
    async def _rich_factory(token: str):
        yield _RichMCPClient(token, captured)

    fake_llm = _FakeStreamingLLM(
        [
            [
                AIMessageChunk(
                    content="",
                    tool_calls=[
                        {"name": "get_menu", "args": {"restaurant_id": "R085"}, "id": "c_m", "type": "tool_call"},
                        {"name": "preview_order", "args": {}, "id": "c_p", "type": "tool_call"},
                    ],
                )
            ],
            [AIMessageChunk(content="Here is your menu and preview!")],
        ]
    )

    events = [
        ev
        async for ev in stream_agent_turn(
            db=_mock_db(),
            user=user,
            user_token=fake_token,
            message="menu and preview",
            session_id="sess-702",
            mcp_url="http://127.0.0.1:8000/mcp",
            llm=fake_llm,
            mcp_client_factory=_rich_factory,
        )
    ]

    menu_ev = next(e for e in events if e["type"] == "tool_result" and e["tool"] == "get_menu")
    assert "data" in menu_ev
    assert len(menu_ev["data"]) == 8
    assert menu_ev["has_more"] is True
    first_dish = menu_ev["data"][0]
    for key in ("id", "name", "price", "rating", "is_veg", "spice_level", "allergens", "description"):
        assert key in first_dish
    assert first_dish["is_veg"] is True
    assert fake_token not in first_dish["name"]

    preview_ev = next(e for e in events if e["type"] == "tool_result" and e["tool"] == "preview_order")
    assert "data" in preview_ev
    assert preview_ev["data"]["restaurant_name"] == "Sweet Corner 85"
    assert "confirmation_id" not in preview_ev["data"]

    raw_json = json.dumps(events)
    assert real_conf not in raw_json
    assert fake_token not in raw_json
    assert fake_secret not in raw_json


@pytest.mark.asyncio
async def test_signup_without_budget_is_null_and_me_returns_null():
    from app.schemas.auth import ProfileUpdateRequest, SignupRequest, UserResponse

    req = SignupRequest(
        email="nobudget@example.com",
        password="secret",
        name="Suraj Test",
        city="Bengaluru",
        diet="veg",
        allergens=["peanut"],
    )
    assert req.budget is None

    user = _make_user(801, city="Bengaluru")
    user.name = "Suraj Test"
    user.budget = None
    resp_model = UserResponse.model_validate(user)
    assert resp_model.name == "Suraj Test"
    assert resp_model.city == "Bengaluru"
    assert resp_model.budget is None

    async def _override_user():
        return user

    async def _override_db():
        yield _mock_db()

    app.dependency_overrides[get_current_user] = _override_user
    app.dependency_overrides[get_db] = _override_db
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.get("/api/me")
            assert r.status_code == 200
            assert r.json()["name"] == "Suraj Test"
            assert r.json()["budget"] is None

            p = await client.patch("/api/me", json={"budget": 750})
            assert p.status_code == 200
            assert p.json()["budget"] == 750
    finally:
        app.dependency_overrides.clear()

    assert ProfileUpdateRequest(budget=750).budget == 750


def test_menu_filtering_eggetarian_allergens_and_include_unsafe():
    from app.models.restaurant import Dish
    from app.services.restaurant_service import filter_menu_for_user

    dishes = [
        Dish(id="D1", restaurant_id="R1", name="Idli", veg_type="veg", jain_friendly=True, spice_level=1, allergens=[], price=150.0, prep_minutes=10, rating=4.5),
        Dish(id="D2", restaurant_id="R1", name="Egg Dosa", veg_type="egg", jain_friendly=False, spice_level=2, allergens=["egg"], price=180.0, prep_minutes=12, rating=4.4),
        Dish(id="D3", restaurant_id="R1", name="Chicken Biryani", veg_type="nonveg", jain_friendly=False, spice_level=4, allergens=[], price=280.0, prep_minutes=20, rating=4.7),
        Dish(id="D4", restaurant_id="R1", name="Peanut Chutney Idli", veg_type="veg", jain_friendly=True, spice_level=1, allergens=["peanut"], price=140.0, prep_minutes=10, rating=4.1),
    ]

    # Eggetarian + peanut allergy: sees Idli and Egg Dosa only (NO meat, NO peanut).
    safe = filter_menu_for_user(dishes, "eggetarian", ["peanuts"], include_unsafe=False)
    safe_ids = [d.id for d, _ in safe]
    assert safe_ids == ["D1", "D2"]
    assert all(reason is None for _, reason in safe)

    # include_unsafe=True: returns all 4, marks unsafe_reason on D3 and D4.
    all_items = filter_menu_for_user(dishes, "eggetarian", ["peanuts"], include_unsafe=True)
    by_id = {d.id: reason for d, reason in all_items}
    assert set(by_id.keys()) == {"D1", "D2", "D3", "D4"}
    assert by_id["D1"] is None
    assert by_id["D2"] is None
    assert by_id["D3"] is not None and "nonveg" in by_id["D3"].lower()
    assert by_id["D4"] is not None and "peanut" in by_id["D4"].lower()


@pytest.mark.asyncio
async def test_cart_injected_into_system_prompt():
    from app.models.cart import CartItem
    from app.models.restaurant import Dish, Restaurant

    user = _make_user(802, city="Bengaluru")
    user.budget = 500
    r1 = Restaurant(
        id="R085",
        name="Sweet Corner 85",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.98,
        lng=77.57,
        rating=4.6,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )
    d1 = Dish(
        id="D0001",
        restaurant_id="R085",
        name="Masala Dosa",
        veg_type="veg",
        jain_friendly=False,
        spice_level=2,
        allergens=[],
        price=200.0,
        prep_minutes=12,
        rating=4.5,
    )
    store = _FakeCartStore(dishes={"D0001": d1}, restaurants={"R085": r1})
    store.add(CartItem(user_id=user.id, dish_id="D0001", restaurant_id="R085", quantity=1))

    seen: list[list[Any]] = []
    captured: dict[str, Any] = {}
    fake_llm = _FakeLLM([AIMessage(content="Cart mein pehle se 1 Masala Dosa hai!")], seen_messages=seen)

    await run_agent_turn(
        db=store,
        user=user,
        user_token="tok-802",
        message="Kya hai cart me?",
        session_id="sess-cart-prompt",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=fake_llm,
        mcp_client_factory=_make_mcp_factory(captured),
    )

    sys_prompt = str(seen[0][0].content)
    assert "Sweet Corner 85" in sys_prompt
    assert "1x Masala Dosa" in sys_prompt
    assert "Cart total: Rs 200" in sys_prompt
    assert "Budget left: Rs 300" in sys_prompt


@pytest.mark.asyncio
async def test_gemini_rate_limit_retries_once_then_hinglish(monkeypatch):
    from app.services import agent_service

    agent_service.reset_primary_exhausted()
    monkeypatch.setattr(agent_service, "RATE_LIMIT_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(settings, "GEMINI_API_KEY", None)

    class _Fake429LLM:
        def __init__(self):
            self.attempts = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            self.attempts += 1
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")

    fake_llm = _Fake429LLM()
    captured: dict[str, Any] = {}
    user = _make_user(803)

    result = await run_agent_turn(
        db=_mock_db(),
        user=user,
        user_token="tok-803",
        message="hi",
        session_id="sess-429",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=fake_llm,
        mcp_client_factory=_make_mcp_factory(captured),
    )

    assert fake_llm.attempts == 2
    assert result.reply == "I am getting too many requests right now. Please try again in a minute."
    assert "RuntimeError" not in result.reply
    agent_service.reset_primary_exhausted()


@pytest.mark.asyncio
async def test_search_restaurants_location_fields_in_service_and_sse():
    from langchain_core.messages import AIMessageChunk

    from app.models.restaurant import Restaurant
    from app.services.agent_service import stream_agent_turn
    from app.services.restaurant_service import compute_distance_km

    rest = Restaurant(
        id="R085",
        name="Sweet Corner 85",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.98349,
        lng=77.57642,
        rating=4.6,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )
    dist_blr = compute_distance_km(rest, "Bengaluru")
    assert dist_blr == 2.4
    assert compute_distance_km(rest, None) is None

    class _LocMCPClient(_FakeMCPClient):
        async def call_tool(self, name: str, args: dict[str, Any]) -> _FakeCallResult:
            if name == "search_restaurants":
                return _FakeCallResult(
                    [
                        {
                            "id": "R085",
                            "name": "Sweet Corner 85",
                            "city": "Bengaluru",
                            "cuisine": "South Indian",
                            "rating": 4.6,
                            "lat": 12.98349,
                            "lng": 77.57642,
                            "distance_km": 2.4,
                            "eta_minutes": 23,
                            "price_band": 2,
                            "is_open": True,
                        }
                    ]
                )
            return await super().call_tool(name, args)

    captured: dict[str, Any] = {}

    @asynccontextmanager
    async def _loc_factory(token: str):
        yield _LocMCPClient(token, captured)

    fake_llm = _FakeStreamingLLM(
        [
            [
                AIMessageChunk(
                    content="",
                    tool_calls=[
                        {"name": "search_restaurants", "args": {"veg_only": True}, "id": "c_loc", "type": "tool_call"}
                    ],
                )
            ],
            [AIMessageChunk(content="Sweet Corner 85 Bengaluru me hai, 2.4 km door!")],
        ]
    )

    events = [
        ev
        async for ev in stream_agent_turn(
            db=_mock_db(),
            user=_make_user(901),
            user_token="tok-901",
            message="veg",
            session_id="sess-loc",
            mcp_url="http://127.0.0.1:8000/mcp",
            llm=fake_llm,
            mcp_client_factory=_loc_factory,
        )
    ]

    search_ev = next(e for e in events if e["type"] == "tool_result" and e["tool"] == "search_restaurants")
    card = search_ev["data"][0]
    assert card["lat"] == 12.98349
    assert card["lng"] == 77.57642
    assert card["city"] == "Bengaluru"
    assert card["distance_km"] == 2.4
    assert card["eta_minutes"] == 23


def test_system_prompt_has_budget_asking_and_restaurant_first_rules():
    from app.services.agent_service import GENIE_SYSTEM_PROMPT

    assert "What is your budget? You can choose three hundred, five hundred, one thousand, or no limit." in GENIE_SYSTEM_PROMPT
    assert "Default to clear, natural, professional English" in GENIE_SYSTEM_PROMPT
    assert "Hinglish" in GENIE_SYSTEM_PROMPT
    assert "NEVER use Devanagari script" in GENIE_SYSTEM_PROMPT
    assert "kept soy items out" in GENIE_SYSTEM_PROMPT
    assert "AT MOST 2 search attempts" in GENIE_SYSTEM_PROMPT
    assert "above your Rs 500 budget" in GENIE_SYSTEM_PROMPT
    assert "Never name a restaurant or dish unless it came from a tool result" in GENIE_SYSTEM_PROMPT
    assert "your first action is a tool call" in GENIE_SYSTEM_PROMPT
    assert "do not guess the new quantity" in GENIE_SYSTEM_PROMPT
    assert "Never fill the gap with made-up names" in GENIE_SYSTEM_PROMPT
    assert "pehle se thi" in GENIE_SYSTEM_PROMPT
    assert "Correction:" in GENIE_SYSTEM_PROMPT
    assert "call view_cart before replying" in GENIE_SYSTEM_PROMPT
    assert "Do NOT call get_menu in the same turn" in GENIE_SYSTEM_PROMPT
    assert "save_budget" in GENIE_SYSTEM_PROMPT
    assert "min_spice=2" in GENIE_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_get_menu_min_spice_and_profile_filtering():
    from app.models.restaurant import Dish
    from app.services.restaurant_service import filter_menu_for_user, get_menu

    # Verify get_menu builds SQL with spice_level >= min_spice and query ILIKE
    captured_sql: list[str] = []

    class _CaptureSession:
        async def execute(self, stmt):
            captured_sql.append(str(stmt.compile()))
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))

    await get_menu(_CaptureSession(), "R001", min_spice=2, query="dosa")
    sql = captured_sql[0].lower()
    assert "spice_level >=" in sql
    assert "ilike" in sql or "lower(dishes.name) like lower(" in sql

    # Verify profile filtering still excludes nonveg and peanut after spice filter
    dishes = [
        Dish(id="D1", restaurant_id="R1", name="Spicy Veg Curry", veg_type="veg", jain_friendly=False, spice_level=3, allergens=[], price=220.0, prep_minutes=15, rating=4.5),
        Dish(id="D2", restaurant_id="R1", name="Spicy Chicken Curry", veg_type="nonveg", jain_friendly=False, spice_level=4, allergens=[], price=280.0, prep_minutes=20, rating=4.7),
        Dish(id="D3", restaurant_id="R1", name="Spicy Peanut Chaat", veg_type="veg", jain_friendly=True, spice_level=3, allergens=["peanut"], price=160.0, prep_minutes=10, rating=4.2),
    ]
    spicy_safe = filter_menu_for_user(dishes, "eggetarian", ["peanut"], include_unsafe=False)
    assert [d.id for d, _ in spicy_safe] == ["D1"]


def test_south_indian_veg_only_budget_filter_dedupe_and_sort():
    from app.models.restaurant import Dish
    from app.services.restaurant_service import prepare_menu_for_user

    dishes = [
        Dish(id="D1", restaurant_id="R1", name="Masala Dosa (Regular)", veg_type="veg", jain_friendly=False, spice_level=2, allergens=[], price=220.0, prep_minutes=12, rating=4.1),
        Dish(id="D2", restaurant_id="R1", name="Masala Dosa (Regular)", veg_type="veg", jain_friendly=False, spice_level=2, allergens=[], price=220.0, prep_minutes=12, rating=4.7),
        Dish(id="D3", restaurant_id="R1", name="Masala Dosa (Large)", veg_type="veg", jain_friendly=False, spice_level=2, allergens=[], price=350.0, prep_minutes=15, rating=4.9),
        Dish(id="D4", restaurant_id="R1", name="Idli Sambar", veg_type="veg", jain_friendly=True, spice_level=1, allergens=[], price=180.0, prep_minutes=10, rating=4.4),
        Dish(id="D5", restaurant_id="R1", name="Chettinad Chicken", veg_type="nonveg", jain_friendly=False, spice_level=4, allergens=[], price=280.0, prep_minutes=18, rating=4.8),
    ]

    # Simulate South Indian craving with veg_only=True applied even for a nonveg user
    veg_dishes = [d for d in dishes if d.veg_type == "veg"]

    # Default (budget=300, include_over_budget=False): hides D3 (350), dedupes Regular keeping 4.7, sorts rating desc
    normal = prepare_menu_for_user(veg_dishes, "nonveg", [], user_budget=300, include_over_budget=False)
    assert [d.id for d, _, _ in normal] == ["D2", "D4"]
    assert all(not over for _, _, over in normal)
    assert all("chicken" not in d.name.lower() for d, _, _ in normal)

    # Full menu (include_over_budget=True): includes D3 marked over_budget=True and sorted LAST
    full = prepare_menu_for_user(veg_dishes, "nonveg", [], user_budget=300, include_over_budget=True)
    assert [d.id for d, _, _ in full] == ["D2", "D4", "D3"]
    assert full[0][2] is False
    assert full[1][2] is False
    assert full[2][2] is True


@pytest.mark.asyncio
async def test_order_code_format_track_and_cancel_by_code():
    import re
    from datetime import datetime, timezone

    from app.models.order import Order
    from app.models.restaurant import Restaurant
    from app.services import order_service
    from app.services.agent_service import GENIE_SYSTEM_PROMPT

    code = order_service.generate_order_code()
    assert re.fullmatch(r"TG-[A-Z0-9]{6}", code)
    assert "order_code" in GENIE_SYSTEM_PROMPT
    assert "veg_only=true" in GENIE_SYSTEM_PROMPT

    user = _make_user(950)
    order = Order(
        id=42,
        order_code="TG-AB12CD",
        user_id=user.id,
        restaurant_id="R085",
        status="PLACED",
        total=280,
        eta_minutes=25,
        placed_at=datetime.now(timezone.utc),
    )
    rest = Restaurant(
        id="R085",
        name="Sweet Corner 85",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.98,
        lng=77.57,
        rating=4.6,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )

    class _FakeOrderDB:
        async def execute(self, stmt):
            sql = str(stmt)
            if "FROM order_items" in sql:
                return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))
            if "order_code" in sql:
                return SimpleNamespace(scalar_one_or_none=lambda: order)
            return SimpleNamespace(scalar_one_or_none=lambda: None)

        async def get(self, model, pk):
            if getattr(model, "__name__", "") == "Restaurant":
                return rest
            if getattr(model, "__name__", "") == "Order" and pk == 42:
                return order
            return None

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    db = _FakeOrderDB()

    tracked = await order_service.get_order(db, user, "TG-AB12CD")
    assert tracked.order_code == "TG-AB12CD"
    assert tracked.id == 42
    assert tracked.status == "PLACED"

    cancelled = await order_service.cancel_order(db, user, "tg-ab12cd")
    assert cancelled.order_code == "TG-AB12CD"
    assert cancelled.status == "CANCELLED"


@pytest.mark.asyncio
async def test_startup_migration_idempotent_and_backfills_order_code(monkeypatch):
    import re
    from datetime import datetime, timezone

    from app import migrations
    from app.models.order import Order

    executed_sql: list[str] = []
    orders_in_db = [
        Order(
            id=1,
            order_code=None,
            user_id=1,
            restaurant_id="R001",
            status="PLACED",
            total=200,
            eta_minutes=25,
            placed_at=datetime.now(timezone.utc),
        ),
        Order(
            id=2,
            order_code="TG-EXIST1",
            user_id=1,
            restaurant_id="R001",
            status="PLACED",
            total=300,
            eta_minutes=30,
            placed_at=datetime.now(timezone.utc),
        ),
    ]

    class _FakeConn:
        async def run_sync(self, fn):
            pass

        async def execute(self, stmt):
            sql = str(stmt)
            executed_sql.append(sql)
            if "information_schema.columns" in sql:
                return SimpleNamespace(first=lambda: (1,))
            return SimpleNamespace(first=lambda: None, all=lambda: [])

    class _FakeBeginCtx:
        async def __aenter__(self):
            return _FakeConn()

        async def __aexit__(self, *args):
            return False

    class _FakeEngine:
        dialect = SimpleNamespace(name="postgresql")

        def begin(self):
            return _FakeBeginCtx()

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def execute(self, stmt):
            sql = str(stmt)
            if "order_code IS NOT NULL" in sql:
                vals = [o.order_code for o in orders_in_db if o.order_code is not None]
                return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: vals))
            if "order_code IS NULL" in sql:
                vals = [o for o in orders_in_db if o.order_code is None]
                return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: vals))
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))

        async def commit(self):
            pass

    monkeypatch.setattr(migrations, "async_sessionmaker", lambda **kwargs: _FakeSession)

    eng = _FakeEngine()
    # Run #1: adds column, index, drops NOT NULL on budget, backfills order #1
    res1 = await migrations.run_startup_migrations(eng)
    assert res1["dialect"] == "postgresql"
    assert res1["budget_nullable_checked"] is True
    assert res1["backfilled_orders"] == 1
    assert orders_in_db[0].order_code is not None
    assert re.fullmatch(r"TG-[A-Z0-9]{6}", orders_in_db[0].order_code)
    assert orders_in_db[1].order_code == "TG-EXIST1"

    joined = "\n".join(executed_sql)
    assert "ALTER TABLE orders ADD COLUMN IF NOT EXISTS order_code VARCHAR(16)" in joined
    assert "CREATE UNIQUE INDEX IF NOT EXISTS ix_orders_order_code" in joined
    assert "ALTER TABLE users ALTER COLUMN budget DROP NOT NULL" in joined

    # Run #2: idempotent — no error, 0 backfilled
    first_code = orders_in_db[0].order_code
    res2 = await migrations.run_startup_migrations(eng)
    assert res2["backfilled_orders"] == 0
    assert orders_in_db[0].order_code == first_code

    # SQLite dialect guard skips ALTER COLUMN ... DROP NOT NULL
    sqlite_sql: list[str] = []

    class _FakeSqliteConn:
        async def run_sync(self, fn):
            pass

        async def execute(self, stmt):
            sql = str(stmt)
            sqlite_sql.append(sql)
            if "PRAGMA table_info(orders)" in sql:
                return SimpleNamespace(all=lambda: [(0, "id", "INTEGER", 1, None, 1)])
            return SimpleNamespace(all=lambda: [])

    class _FakeSqliteBegin:
        async def __aenter__(self):
            return _FakeSqliteConn()

        async def __aexit__(self, *args):
            return False

    class _FakeSqliteEngine:
        dialect = SimpleNamespace(name="sqlite")

        def begin(self):
            return _FakeSqliteBegin()

    res_sqlite = await migrations.run_startup_migrations(_FakeSqliteEngine())
    assert res_sqlite["dialect"] == "sqlite"
    assert res_sqlite["budget_nullable_checked"] is False
    assert all("DROP NOT NULL" not in s for s in sqlite_sql)


@pytest.mark.asyncio
async def test_startup_migration_skips_budget_alter_when_column_missing(monkeypatch):
    from app import migrations

    executed_sql: list[str] = []

    class _FakeConn:
        async def run_sync(self, fn):
            pass

        async def execute(self, stmt):
            sql = str(stmt)
            executed_sql.append(sql)
            return SimpleNamespace(first=lambda: None, all=lambda: [])

    class _FakeBeginCtx:
        async def __aenter__(self):
            return _FakeConn()

        async def __aexit__(self, *args):
            return False

    class _FakeEngine:
        dialect = SimpleNamespace(name="postgresql")

        def begin(self):
            return _FakeBeginCtx()

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def execute(self, stmt):
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))

        async def commit(self):
            pass

    monkeypatch.setattr(migrations, "async_sessionmaker", lambda **kwargs: _FakeSession)

    res = await migrations.run_startup_migrations(_FakeEngine())
    assert res["budget_nullable_checked"] is False
    assert all("DROP NOT NULL" not in s for s in executed_sql)


@pytest.mark.asyncio
async def test_search_dishes_filters_city_diet_allergen_and_returns_restaurant_info():
    from app.models.restaurant import Dish, Restaurant
    from app.services.restaurant_service import search_dishes

    r_blr = Restaurant(
        id="R010",
        name="Chaap Junction",
        city="Bengaluru",
        cuisine="North Indian",
        description="Smoky tandoor.",
        lat=12.978,
        lng=77.600,
        rating=4.6,
        open_hours="11:00-23:00",
        is_open=True,
        price_band=2,
    )
    r_del = Restaurant(
        id="R099",
        name="Delhi Chaap",
        city="Delhi",
        cuisine="North Indian",
        description="Delhi special.",
        lat=28.61,
        lng=77.21,
        rating=4.9,
        open_hours="11:00-23:00",
        is_open=True,
        price_band=2,
    )
    d_safe = Dish(
        id="D100",
        restaurant_id="R010",
        name="Malai Soya Chaap",
        veg_type="veg",
        jain_friendly=False,
        spice_level=2,
        allergens=[],
        price=240.0,
        prep_minutes=15,
        rating=4.7,
    )
    d_peanut = Dish(
        id="D101",
        restaurant_id="R010",
        name="Peanut Soya Chaap",
        veg_type="veg",
        jain_friendly=False,
        spice_level=2,
        allergens=["peanut"],
        price=220.0,
        prep_minutes=15,
        rating=4.9,
    )
    d_nonveg = Dish(
        id="D102",
        restaurant_id="R010",
        name="Chicken Soya Chaap",
        veg_type="nonveg",
        jain_friendly=False,
        spice_level=3,
        allergens=[],
        price=280.0,
        prep_minutes=18,
        rating=4.8,
    )
    d_delhi = Dish(
        id="D103",
        restaurant_id="R099",
        name="Classic Soya Chaap",
        veg_type="veg",
        jain_friendly=False,
        spice_level=2,
        allergens=[],
        price=200.0,
        prep_minutes=15,
        rating=4.8,
    )

    captured_sql: list[str] = []

    class _FakeDishSearchSession:
        async def execute(self, stmt):
            compiled = str(stmt.compile()).lower()
            captured_sql.append(compiled)
            # Simulate city filter + query filter as DB would do
            rows = [(d_safe, r_blr), (d_peanut, r_blr), (d_nonveg, r_blr)]
            return SimpleNamespace(all=lambda: rows)

    results = await search_dishes(
        _FakeDishSearchSession(),
        city="Bengaluru",
        query="soya chaap",
        user_diet="veg",
        user_allergens=["peanuts"],
        user_budget=300,
        limit=8,
    )

    assert len(captured_sql) == 1
    assert "restaurants.is_open" in captured_sql[0]
    assert "lower(restaurants.city)" in captured_sql[0]
    assert "ilike" in captured_sql[0] or "lower(dishes.name) like lower(" in captured_sql[0]

    # Only safe Bengaluru veg dish without peanut survives
    assert [d["id"] for d in results] == ["D100"]
    item = results[0]
    assert item["restaurant_id"] == "R010"
    assert item["restaurant_name"] == "Chaap Junction"
    assert item["restaurant_city"] == "Bengaluru"
    assert isinstance(item["distance_km"], float)
    assert isinstance(item["eta_minutes"], int)
    assert item["is_veg"] is True
    assert d_delhi.id not in [d["id"] for d in results]


def test_system_prompt_has_dish_first_and_no_loop_rules():
    from app.services.agent_service import GENIE_SYSTEM_PROMPT

    lower = GENIE_SYSTEM_PROMPT.lower()
    assert "search_dishes" in GENIE_SYSTEM_PROMPT
    assert "dish-first rule" in lower
    assert "no-loop rule" in lower
    assert "at most once" in lower
    assert "3-4 empty searches" in lower


@pytest.mark.asyncio
async def test_stream_search_dishes_emits_structured_data():
    from langchain_core.messages import AIMessageChunk

    from app.services.agent_service import stream_agent_turn

    user = _make_user(960, city="Bengaluru")
    fake_rows = [
        {
            "id": "D100",
            "name": "Malai Soya Chaap",
            "price": 240,
            "rating": 4.7,
            "is_veg": True,
            "veg_type": "veg",
            "spice_level": 2,
            "allergens": [],
            "description": "",
            "over_budget": False,
            "restaurant_id": "R010",
            "restaurant_name": "Chaap Junction",
            "restaurant_city": "Bengaluru",
            "distance_km": 1.2,
            "eta_minutes": 24,
        }
    ]
    fake_llm = _FakeStreamingLLM(
        [
            [
                AIMessageChunk(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_dishes",
                            "args": {"query": "soya chaap"},
                            "id": "c_sd_1",
                            "type": "tool_call",
                        }
                    ],
                )
            ],
            [AIMessageChunk(content="Chaap Junction pe Malai Soya Chaap mila!")],
        ]
    )
    captured: dict[str, Any] = {}
    with patch(
        "app.services.agent_service.restaurant_service.search_dishes",
        new=AsyncMock(return_value=fake_rows),
    ):
        events = [
            ev
            async for ev in stream_agent_turn(
                db=_mock_db(),
                user=user,
                user_token="tok-960",
                message="soya chaap jaisa kuch",
                session_id="sess-sd-stream",
                mcp_url="http://127.0.0.1:8000/mcp",
                llm=fake_llm,
                mcp_client_factory=_make_mcp_factory(captured),
            )
        ]

    sd_res = next(e for e in events if e["type"] == "tool_result" and e["tool"] == "search_dishes")
    assert sd_res["summary"] == "Returned 1 item(s)"
    assert sd_res["data"][0]["restaurant_name"] == "Chaap Junction"
    assert sd_res["data"][0]["distance_km"] == 1.2
    assert sd_res["data"][0]["eta_minutes"] == 24


def test_order_lifecycle_simulator_eta_scaled_and_capped():
    from datetime import datetime, timedelta, timezone

    from app.models.order import Order
    from app.services import order_service

    base = datetime(2026, 12, 25, 12, 0, 0, tzinfo=timezone.utc)

    # eta_minutes=25 -> capped at 300s (5 min) simulation
    # Thresholds: <15s PLACED, <45s ACCEPTED, <180s PREPARING, <300s OUT_FOR_DELIVERY, >=300s DELIVERED
    order = Order(
        id=1,
        order_code="TG-SIM001",
        user_id=1,
        restaurant_id="R001",
        status="PLACED",
        total=250,
        eta_minutes=25,
        placed_at=base,
    )
    assert order_service.compute_status(order, base + timedelta(seconds=0)) == "PLACED"
    assert order_service.compute_status(order, base + timedelta(seconds=10)) == "PLACED"
    assert order_service.compute_status(order, base + timedelta(seconds=20)) == "ACCEPTED"
    assert order_service.compute_status(order, base + timedelta(seconds=60)) == "PREPARING"
    assert order_service.compute_status(order, base + timedelta(seconds=200)) == "OUT_FOR_DELIVERY"
    assert order_service.compute_status(order, base + timedelta(seconds=300)) == "DELIVERED"

    assert order_service.compute_minutes_remaining(order, "PLACED", base) == 25
    assert order_service.compute_minutes_remaining(order, "PREPARING", base + timedelta(seconds=150)) == 13
    assert order_service.compute_minutes_remaining(order, "DELIVERED", base + timedelta(seconds=300)) == 0

    # Short ETA (2 min = 120s) scales proportionally instead of using 300s
    short_order = Order(
        id=2,
        order_code="TG-SIM002",
        user_id=1,
        restaurant_id="R001",
        status="PLACED",
        total=150,
        eta_minutes=2,
        placed_at=base,
    )
    # 120s: 5%=6s, 15%=18s, 60%=72s, 100%=120s
    assert order_service.compute_status(short_order, base + timedelta(seconds=5)) == "PLACED"
    assert order_service.compute_status(short_order, base + timedelta(seconds=10)) == "ACCEPTED"
    assert order_service.compute_status(short_order, base + timedelta(seconds=25)) == "PREPARING"
    assert order_service.compute_status(short_order, base + timedelta(seconds=80)) == "OUT_FOR_DELIVERY"
    assert order_service.compute_status(short_order, base + timedelta(seconds=120)) == "DELIVERED"

    # CANCELLED is always terminal
    short_order.status = "CANCELLED"
    assert order_service.compute_status(short_order, base + timedelta(seconds=500)) == "CANCELLED"
    assert order_service.compute_minutes_remaining(short_order, "CANCELLED", base + timedelta(seconds=10)) == 0


@pytest.mark.asyncio
async def test_cancel_allowed_in_placed_blocked_after_preparing():
    from datetime import datetime, timedelta, timezone

    from fastapi import HTTPException

    from app.models.order import Order
    from app.models.restaurant import Restaurant
    from app.services import order_service

    user = _make_user(970)
    rest = Restaurant(
        id="R010",
        name="Spice Garden",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.97,
        lng=77.59,
        rating=4.5,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )
    base = datetime.now(timezone.utc)
    orders_map: dict[str, Order] = {
        "TG-CAN001": Order(
            id=11,
            order_code="TG-CAN001",
            user_id=user.id,
            restaurant_id="R010",
            status="PLACED",
            total=250,
            eta_minutes=20,
            placed_at=base - timedelta(seconds=5),
        ),
        "TG-CAN002": Order(
            id=12,
            order_code="TG-CAN002",
            user_id=user.id,
            restaurant_id="R010",
            status="PLACED",
            payment_method="upi",
            total=320,
            eta_minutes=20,
            placed_at=base - timedelta(seconds=90),  # 30% of 300s -> PREPARING
        ),
        "TG-CAN003": Order(
            id=13,
            order_code="TG-CAN003",
            user_id=user.id,
            restaurant_id="R010",
            status="PLACED",
            payment_method="upi",
            total=400,
            eta_minutes=20,
            placed_at=base - timedelta(seconds=210),  # 70% of 300s -> OUT_FOR_DELIVERY
        ),
        "TG-CAN004": Order(
            id=14,
            order_code="TG-CAN004",
            user_id=user.id,
            restaurant_id="R010",
            status="PLACED",
            payment_method="cod",
            total=280,
            eta_minutes=20,
            placed_at=base - timedelta(seconds=360),  # 120% of 300s -> DELIVERED
        ),
    }

    class _FakeCancelDB:
        async def execute(self, stmt):
            sql = str(stmt)
            if "FROM order_items" in sql:
                return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))
            params = stmt.compile().params
            code = next((str(v).upper() for v in params.values() if isinstance(v, str)), "")
            return SimpleNamespace(scalar_one_or_none=lambda: orders_map.get(code))

        async def get(self, model, pk):
            if getattr(model, "__name__", "") == "Restaurant":
                return rest
            return None

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    db = _FakeCancelDB()

    # Cancel in PLACED (default cod) succeeds with COD refund line
    cancelled = await order_service.cancel_order(db, user, "TG-CAN001", now=base)
    assert cancelled.status == "CANCELLED"
    assert cancelled.status_label == "Cancelled"
    assert cancelled.payment_method == "cod"
    assert cancelled.refund_message == "Koi payment nahi kata tha."

    # Double cancel returns clear ALREADY_CANCELLED without crashing
    with pytest.raises(HTTPException) as exc_dup:
        await order_service.cancel_order(db, user, "TG-CAN001", now=base)
    assert exc_dup.value.status_code == 400
    assert exc_dup.value.detail["error"] == "ALREADY_CANCELLED"

    # Cancel in PREPARING (upi) succeeds with simulated UPI refund line
    cancelled_prep = await order_service.cancel_order(db, user, "TG-CAN002", now=base)
    assert cancelled_prep.status == "CANCELLED"
    assert cancelled_prep.payment_method == "upi"
    assert cancelled_prep.refund_message == "Rs 320 refund 2-3 din me aa jayega (simulated)."

    # Cancel in OUT_FOR_DELIVERY blocked with CANCEL_NOT_ALLOWED, order unchanged
    with pytest.raises(HTTPException) as exc_ofd:
        await order_service.cancel_order(db, user, "TG-CAN003", now=base)
    assert exc_ofd.value.status_code == 400
    assert exc_ofd.value.detail == {
        "error": "CANCEL_NOT_ALLOWED",
        "stage": "out_for_delivery",
        "message": "Order is out for delivery and cannot be cancelled.",
    }
    assert orders_map["TG-CAN003"].status == "OUT_FOR_DELIVERY"

    # Cancel in DELIVERED blocked with CANCEL_NOT_ALLOWED, order unchanged
    with pytest.raises(HTTPException) as exc_del:
        await order_service.cancel_order(db, user, "TG-CAN004", now=base)
    assert exc_del.value.status_code == 400
    assert exc_del.value.detail["error"] == "CANCEL_NOT_ALLOWED"
    assert exc_del.value.detail["stage"] == "delivered"
    assert orders_map["TG-CAN004"].status == "DELIVERED"


@pytest.mark.asyncio
async def test_orders_list_and_get_owner_isolation():
    from datetime import datetime, timezone

    from app.models.order import Order
    from app.models.restaurant import Restaurant

    user_a = _make_user(981)
    user_b = _make_user(982)
    rest = Restaurant(
        id="R010",
        name="Spice Garden",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.97,
        lng=77.59,
        rating=4.5,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )
    order_a = Order(
        id=21,
        order_code="TG-OWNER1",
        user_id=user_a.id,
        restaurant_id="R010",
        status="PLACED",
        total=200,
        eta_minutes=20,
        placed_at=datetime.now(timezone.utc),
    )

    class _OwnerDB:
        async def execute(self, stmt):
            sql = str(stmt)
            params = stmt.compile().params
            if "FROM order_items" in sql:
                return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))
            if "FROM restaurants" in sql:
                return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: [rest]))
            if "WHERE upper(orders.order_code)" in sql:
                code = next((str(v).upper() for v in params.values() if isinstance(v, str)), "")
                found = order_a if code == order_a.order_code else None
                return SimpleNamespace(scalar_one_or_none=lambda: found)
            if "FROM orders" in sql:
                uid = next((v for v in params.values() if isinstance(v, int)), None)
                rows = [order_a] if uid == user_a.id else []
                return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: rows))
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))

        async def get(self, model, pk):
            if getattr(model, "__name__", "") == "Restaurant":
                return rest
            return None

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    async def _override_db():
        yield _OwnerDB()

    transport = httpx.ASGITransport(app=app)
    app.dependency_overrides[get_db] = _override_db
    try:
        # User A sees own order
        app.dependency_overrides[get_current_user] = lambda: user_a
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            list_a = await client.get("/api/orders")
            assert list_a.status_code == 200
            assert [o["order_code"] for o in list_a.json()] == ["TG-OWNER1"]

        # User B does NOT see User A's order in list and gets 403 on direct GET
        app.dependency_overrides[get_current_user] = lambda: user_b
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            list_b = await client.get("/api/orders")
            assert list_b.status_code == 200
            assert list_b.json() == []

            get_b = await client.get("/api/orders/TG-OWNER1")
            assert get_b.status_code == 403
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_track_order_mcp_returns_computed_status_and_order_code(monkeypatch):
    from datetime import datetime, timedelta, timezone

    from app.mcp_server import server as mcp_srv
    from app.models.order import Order
    from app.models.restaurant import Restaurant

    user = _make_user(990)
    rest = Restaurant(
        id="R010",
        name="Spice Garden",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.97,
        lng=77.59,
        rating=4.5,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )
    order = Order(
        id=31,
        order_code="TG-MCP777",
        user_id=user.id,
        restaurant_id="R010",
        status="PLACED",
        total=340,
        eta_minutes=20,
        placed_at=datetime.now(timezone.utc) - timedelta(seconds=200),  # 66% -> OUT_FOR_DELIVERY
    )

    class _FakeSessionCtx:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def execute(self, stmt):
            sql = str(stmt)
            if "FROM order_items" in sql:
                return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))
            return SimpleNamespace(scalar_one_or_none=lambda: order)

        async def get(self, model, pk):
            if getattr(model, "__name__", "") == "Restaurant":
                return rest
            return None

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    monkeypatch.setattr(mcp_srv, "AsyncSessionLocal", lambda: _FakeSessionCtx())
    monkeypatch.setattr(mcp_srv, "_authenticate", AsyncMock(return_value=user))

    tracked = await mcp_srv.track_order("TG-MCP777")
    assert tracked.order_code == "TG-MCP777"
    assert tracked.status == "OUT_FOR_DELIVERY"
    assert tracked.status_label == "Out for delivery"
    assert tracked.restaurant_name == "Spice Garden"
    assert tracked.restaurant_city == "Bengaluru"
    assert tracked.minutes_remaining > 0
    assert tracked.eta_minutes == 20


def test_system_prompt_injects_recent_order_history():
    from datetime import datetime, timezone

    from app.schemas.order import OrderItemOut, OrderOut
    from app.services.agent_service import _format_user_context

    user = _make_user(995)
    recent = [
        OrderOut(
            id=1,
            order_code="TG-USUAL1",
            restaurant_id="R010",
            restaurant_name="Spice Garden",
            restaurant_city="Bengaluru",
            status="DELIVERED",
            status_label="Delivered",
            total=240,
            eta_minutes=20,
            minutes_remaining=0,
            placed_at=datetime.now(timezone.utc),
            items=[
                OrderItemOut(
                    dish_id="D0001",
                    dish_name="Masala Dosa",
                    unit_price=120,
                    quantity=2,
                    line_total=240,
                )
            ],
        )
    ]
    ctx = _format_user_context(user, cart=None, latest_order=recent[0], recent_orders=recent)
    assert "Recent Order History" in ctx
    assert "TG-USUAL1" in ctx
    assert "2x Masala Dosa" in ctx
    assert "dish_id=D0001" in ctx


def test_build_spoken_summary_long_list_order_and_error():
    from app.services.agent_service import build_spoken_summary

    long_reply = (
        "🍽️ Yeh rahe aapke **3 best South Indian options** (rating 4.7, ETA 25 min):\n"
        "- **Desi Kitchen 74** — ⭐ 4.7/5, 2.4 km door, ₹240, 22 min\n"
        "- **Udupi Hub 12** — ⭐ 4.5/5, 3.8 km door, ₹190, 28 min\n"
        "- **Dosa Plaza 9** — ⭐ 4.3/5, 4.9 km door, ₹210, 31 min\n"
        "Kaunsa try karna hai?"
    )

    # Without tool data (fallback parses prose + question)
    fallback = build_spoken_summary(long_reply)
    assert len(fallback) <= 200
    assert "**" not in fallback
    assert "🍽️" not in fallback
    assert "4.7" not in fallback
    assert fallback.endswith("?")

    # With search_restaurants tool data
    rest_spoken = build_spoken_summary(
        long_reply,
        [
            (
                "search_restaurants",
                [
                    {"name": "Udupi Hub 12", "distance_km": 3.8},
                    {"name": "Desi Kitchen 74", "distance_km": 2.4},
                    {"name": "Dosa Plaza 9", "distance_km": 4.9},
                ],
                False,
            )
        ],
    )
    assert len(rest_spoken) <= 200
    assert "Found 3 options" in rest_spoken
    assert "Desi Kitchen 74" in rest_spoken
    assert "4.7" not in rest_spoken
    assert rest_spoken.endswith("?")

    # Order placed spoken contains code and ETA, short
    order_spoken = build_spoken_summary(
        "🎉 Order placed! Order code **TG-AB12CD**, total ₹280, ETA 30 min.",
        [("place_order", {"order_code": "TG-AB12CD", "eta_minutes": 30}, False)],
    )
    assert len(order_spoken) <= 200
    assert "TG-AB12CD" in order_spoken
    assert "thirty" in order_spoken
    assert "🎉" not in order_spoken

    # Guardrail error spoken is short and clear
    err_spoken = build_spoken_summary(
        "Oops, yeh dish nahi add ho sakti.",
        [("add_to_cart", "Allergen violation: dish contains peanut", True)],
    )
    assert len(err_spoken) <= 200
    assert "peanut" in err_spoken.lower()


@pytest.mark.asyncio
async def test_stream_done_event_includes_spoken():
    from langchain_core.messages import AIMessageChunk

    from app.services.agent_service import stream_agent_turn

    fake_llm = _FakeStreamingLLM(
        [
            [
                AIMessageChunk(
                    content="",
                    tool_calls=[
                        {"name": "search_restaurants", "args": {"veg_only": True}, "id": "c_sp1", "type": "tool_call"}
                    ],
                )
            ],
            [AIMessageChunk(content="Found Chaat Hub 1! Which one would you like?")],
        ]
    )
    captured: dict[str, Any] = {}
    events = [
        ev
        async for ev in stream_agent_turn(
            db=_mock_db(),
            user=_make_user(998),
            user_token="tok-998",
            message="veg",
            session_id="sess-spoken",
            mcp_url="http://127.0.0.1:8000/mcp",
            llm=fake_llm,
            mcp_client_factory=_make_mcp_factory(captured),
        )
    ]
    done_ev = events[-1]
    assert done_ev["type"] == "done"
    assert "spoken" in done_ev
    assert 0 < len(done_ev["spoken"]) <= 200
    assert "Chaat Hub 1" in done_ev["spoken"]
    assert done_ev["spoken"].endswith("?")


@pytest.mark.asyncio
async def test_gemini_primary_429_falls_back_and_sets_cooldown(monkeypatch):
    from app.config import Settings
    from app.services import agent_service

    assert Settings.model_fields["GEMINI_FALLBACK_MODEL"].default == "gemini-3.1-flash-lite"

    agent_service.reset_primary_exhausted()
    monkeypatch.setattr(agent_service, "RATE_LIMIT_BACKOFF_SECONDS", 0.0)

    class _Primary429LLM:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            self.calls += 1
            raise RuntimeError("429 RESOURCE_EXHAUSTED: daily quota reached")

    class _FallbackOKLLM:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            self.calls += 1
            return AIMessage(content="Served by fallback model!")

    primary = _Primary429LLM()
    fallback = _FallbackOKLLM()
    captured: dict[str, Any] = {}

    try:
        result = await run_agent_turn(
            db=_mock_db(),
            user=_make_user(880),
            user_token="tok-880",
            message="hello",
            session_id="sess-fb-1",
            mcp_url="http://127.0.0.1:8000/mcp",
            llm=primary,
            fallback_llm=fallback,
            mcp_client_factory=_make_mcp_factory(captured),
        )
        assert result.reply == "Served by fallback model!"
        assert primary.calls == 1
        assert fallback.calls == 1
        assert agent_service.is_primary_exhausted() is True
        assert agent_service.get_active_model_info() == ("gemini-3.1-flash-lite", "fallback")
    finally:
        agent_service.reset_primary_exhausted()


@pytest.mark.asyncio
async def test_gemini_both_429_returns_friendly_message_non_stream_and_stream(monkeypatch):
    from app.services import agent_service

    agent_service.reset_primary_exhausted()
    monkeypatch.setattr(agent_service, "RATE_LIMIT_BACKOFF_SECONDS", 0.0)

    class _Always429:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

        async def astream(self, messages):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
            yield  # pragma: no cover

    captured: dict[str, Any] = {}
    try:
        # Non-streaming
        res = await run_agent_turn(
            db=_mock_db(),
            user=_make_user(881),
            user_token="tok-881",
            message="hi",
            session_id="sess-both-429-1",
            mcp_url="http://127.0.0.1:8000/mcp",
            llm=_Always429(),
            fallback_llm=_Always429(),
            mcp_client_factory=_make_mcp_factory(captured),
        )
        assert res.reply == "I am getting too many requests right now. Please try again in a minute."

        # Streaming (reset flag so primary -> fallback both tested on stream too)
        agent_service.reset_primary_exhausted()
        events = [
            ev
            async for ev in agent_service.stream_agent_turn(
                db=_mock_db(),
                user=_make_user(882),
                user_token="tok-882",
                message="hi",
                session_id="sess-both-429-2",
                mcp_url="http://127.0.0.1:8000/mcp",
                llm=_Always429(),
                fallback_llm=_Always429(),
                mcp_client_factory=_make_mcp_factory(captured),
            )
        ]
        done_ev = events[-1]
        assert done_ev["type"] == "done"
        assert done_ev["reply"] == "I am getting too many requests right now. Please try again in a minute."
        assert agent_service.is_primary_exhausted() is True
    finally:
        agent_service.reset_primary_exhausted()


def test_weather_code_mapping():
    from app.services.weather_service import map_weather_code

    for code in (51, 53, 55, 61, 63, 65, 80, 81, 82):
        assert map_weather_code(code) == ("rain", True)
    for code in (95, 96, 99):
        assert map_weather_code(code) == ("thunderstorm", True)
    for code in (45, 48):
        assert map_weather_code(code) == ("fog", False)
    for code in (0, 1):
        assert map_weather_code(code) == ("clear", False)
    for code in (2, 3):
        assert map_weather_code(code) == ("cloudy", False)


@pytest.mark.asyncio
async def test_get_weather_returns_none_on_api_failure(monkeypatch):
    from app.services import weather_service

    weather_service.clear_weather_cache()

    class _FailClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, *args, **kwargs):
            raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr(weather_service.httpx, "AsyncClient", _FailClient)
    result = await weather_service.get_weather("Bengaluru")
    assert result is None
    assert await weather_service.get_weather("UnknownCity") is None


@pytest.mark.asyncio
async def test_get_weather_caches_for_30_minutes(monkeypatch):
    from app.services import weather_service

    weather_service.clear_weather_cache()
    calls = {"count": 0}

    class _OkResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"current": {"temperature_2m": 24.4, "weather_code": 61}}

    class _OkClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, *args, **kwargs):
            calls["count"] += 1
            return _OkResponse()

    monkeypatch.setattr(weather_service.httpx, "AsyncClient", _OkClient)

    first = await weather_service.get_weather("Bengaluru")
    second = await weather_service.get_weather("bengaluru")

    assert calls["count"] == 1
    assert first == second
    assert first["condition"] == "rain"
    assert first["is_raining"] is True
    assert first["temperature"] == 24
    weather_service.clear_weather_cache()


@pytest.mark.asyncio
async def test_add_to_cart_full_cart_empty_to_one_and_twice_to_two():
    from app.models.restaurant import Dish, Restaurant
    from app.services import cart_service

    user = _make_user(999, city="Bengaluru")
    r1 = Restaurant(
        id="R050",
        name="Street Bites 50",
        city="Bengaluru",
        cuisine="Street Food",
        description="Fresh.",
        lat=12.97,
        lng=77.59,
        rating=4.5,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=1,
    )
    pav_bhaji = Dish(
        id="D1234",
        restaurant_id="R050",
        name="Pav Bhaji (Special)",
        veg_type="veg",
        jain_friendly=False,
        spice_level=2,
        allergens=[],
        price=138.0,
        prep_minutes=15,
        rating=4.6,
    )
    store = _FakeCartStore(dishes={"D1234": pav_bhaji}, restaurants={"R050": r1})

    # Regression: adding to an EMPTY cart must yield quantity=1, subtotal=138, total=138
    await cart_service.add_to_cart(store, user, "D1234", 1)
    cart1 = await cart_service.view_cart(store, user.id)
    assert cart1.restaurant_id == "R050"
    assert cart1.restaurant_name == "Street Bites 50"
    assert cart1.item_count == 1
    assert cart1.subtotal == 138
    assert cart1.total == 138
    assert len(cart1.items) == 1
    assert cart1.items[0].quantity == 1
    assert cart1.items[0].line_total == 138

    # Adding the same dish a second time must yield quantity=2, subtotal=276, total=276
    await cart_service.add_to_cart(store, user, "D1234", 1)
    cart2 = await cart_service.view_cart(store, user.id)
    assert cart2.item_count == 2
    assert cart2.subtotal == 276
    assert cart2.total == 276
    assert cart2.items[0].quantity == 2
    assert cart2.items[0].line_total == 276


@pytest.mark.asyncio
async def test_agent_add_to_cart_wrapper_fetches_full_cart_and_emits_data():
    import json
    from langchain_core.messages import AIMessageChunk

    from app.services.agent_service import stream_agent_turn

    class _PartialAddMCPClient(_FakeMCPClient):
        async def call_tool(self, name: str, args: dict[str, Any]) -> _FakeCallResult:
            self.captured["calls"].append((name, args))
            if name == "add_to_cart":
                # Simulate a partial response with only the added item (no full cart)
                return _FakeCallResult({"dish_id": "D1234", "quantity": 1})
            if name == "view_cart":
                return _FakeCallResult(
                    {
                        "items": [
                            {
                                "dish_id": "D1234",
                                "name": "Pav Bhaji (Special)",
                                "quantity": 1,
                                "price": 138,
                                "line_total": 138,
                                "restaurant_id": "R050",
                            }
                        ],
                        "total": 138,
                        "restaurant_id": "R050",
                        "restaurant_name": "Street Bites 50",
                    }
                )
            return await super().call_tool(name, args)

    captured: dict[str, Any] = {}

    @asynccontextmanager
    async def _partial_factory(token: str):
        yield _PartialAddMCPClient(token, captured)

    seen_tool_json: list[str] = []

    class _InspectStreamingLLM(_FakeStreamingLLM):
        async def astream(self, messages):
            for m in messages:
                if isinstance(m, ToolMessage):
                    seen_tool_json.append(m.content)
            async for ch in super().astream(messages):
                yield ch

    fake_llm = _InspectStreamingLLM(
        [
            [
                AIMessageChunk(
                    content="",
                    tool_calls=[
                        {"name": "add_to_cart", "args": {"dish_id": "D1234", "quantity": 1}, "id": "c_add", "type": "tool_call"}
                    ],
                )
            ],
            [AIMessageChunk(content="Added 1x Pav Bhaji (Special), total Rs 138.")],
        ]
    )

    events = [
        ev
        async for ev in stream_agent_turn(
            db=_mock_db(),
            user=_make_user(999),
            user_token="tok-999",
            message="add pav bhaji",
            session_id="sess-pav",
            mcp_url="http://127.0.0.1:8000/mcp",
            llm=fake_llm,
            mcp_client_factory=_partial_factory,
        )
    ]

    # Wrapper automatically called view_cart right after add_to_cart
    assert [name for name, _ in captured["calls"]] == ["add_to_cart", "view_cart"]

    # ToolMessage sent to LLM contains the FULL authoritative cart state
    cart_payload = json.loads(seen_tool_json[-1])
    assert cart_payload["items"][0]["quantity"] == 1
    assert cart_payload["subtotal"] == 138
    assert cart_payload["total"] == 138
    assert cart_payload["item_count"] == 1
    assert cart_payload["restaurant_name"] == "Street Bites 50"

    # SSE tool_result emits the exact same cart data for CartPanel sync
    add_ev = next(e for e in events if e["type"] == "tool_result" and e["tool"] == "add_to_cart")
    assert add_ev["summary"] == "Cart: 1x Pav Bhaji (Special), total=Rs 138"
    assert add_ev["data"]["items"][0]["quantity"] == 1
    assert add_ev["data"]["total"] == 138


def test_format_payload_for_llm_trims_restaurants_menu_and_dishes():
    from app.services.agent_service import _format_payload_for_llm

    long_desc = "Freshly cooked local favourites " * 8
    restaurants = [
        {
            "id": f"R{i:03d}",
            "name": f"Rest {i}",
            "city": "Bengaluru",
            "cuisine": "South Indian",
            "description": long_desc,
            "rating": 4.5,
            "is_open": True,
            "open_hours": "10:00-23:00",
            "price_band": 2,
            "lat": 12.97,
            "lng": 77.59,
            "distance_km": 2.4,
            "eta_minutes": 25,
        }
        for i in range(8)
    ]
    trimmed_r = _format_payload_for_llm("search_restaurants", restaurants)
    assert len(trimmed_r) == 5
    assert set(trimmed_r[0].keys()) == {
        "id", "name", "cuisine", "rating", "eta_minutes", "distance_km", "city"
    }
    assert "description" not in trimmed_r[0]

    dishes = [
        {
            "id": f"D{i:03d}",
            "restaurant_id": "R001",
            "restaurant_name": "Rest 1",
            "restaurant_city": "Bengaluru",
            "distance_km": 2.4,
            "eta_minutes": 25,
            "name": f"Dish {i}",
            "price": 150 + i,
            "veg_type": "veg" if i % 2 == 0 else "nonveg",
            "allergens": ["peanut"] if i == 1 else [],
            "spice_level": 2,
            "description": "Very long description " * 10,
            "prep_minutes": 15,
            "rating": 4.5,
        }
        for i in range(20)
    ]
    trimmed_m = _format_payload_for_llm("get_menu", dishes)
    assert isinstance(trimmed_m, dict)
    assert len(trimmed_m["dishes"]) == 15
    assert trimmed_m["note"] == "showing 15 of 20, ask for more"
    assert set(trimmed_m["dishes"][0].keys()) == {
        "id", "name", "price", "veg", "allergens", "spice_level", "eta_minutes"
    }

    trimmed_sd = _format_payload_for_llm("search_dishes", dishes)
    assert isinstance(trimmed_sd, dict)
    assert len(trimmed_sd["dishes"]) == 15
    assert trimmed_sd["note"] == "showing 15 of 20, ask for more"
    assert "description" not in trimmed_sd["dishes"][0]


def test_agent_cache_key_isolates_user_diet_and_allergens():
    from app.services.agent_service import _make_user_cache_key

    u_veg_peanut = _make_user(1, city="Bengaluru")
    u_veg_peanut.diet = "veg"
    u_veg_peanut.allergens = ["peanuts"]

    u_nonveg_none = _make_user(2, city="Bengaluru")
    u_nonveg_none.diet = "nonveg"
    u_nonveg_none.allergens = []

    u_veg_peanut_alt = _make_user(3, city="Bengaluru")
    u_veg_peanut_alt.diet = "veg"
    u_veg_peanut_alt.allergens = ["peanut"]  # normalized equal to "peanuts"

    args = {"query": "dosa"}
    k1 = _make_user_cache_key("search_dishes", u_veg_peanut, args)
    k2 = _make_user_cache_key("search_dishes", u_nonveg_none, args)
    k3 = _make_user_cache_key("search_dishes", u_veg_peanut_alt, args)

    assert k1 != k2  # Safety: veg+peanut NEVER shares cache with nonveg
    assert k1 == k3  # Normalized allergen matches cleanly

    u_mumbai = _make_user(4, city="Mumbai")
    assert _make_user_cache_key("search_dishes", u_mumbai, args) != k1


@pytest.mark.asyncio
async def test_duplicate_tool_call_guard_within_turn():
    call_counts = {"search_restaurants": 0}

    class _CountingMCPClient(_FakeMCPClient):
        async def call_tool(self, name: str, args: dict[str, Any]) -> _FakeCallResult:
            if name == "search_restaurants":
                call_counts["search_restaurants"] += 1
            return await super().call_tool(name, args)

    captured: dict[str, Any] = {}

    @asynccontextmanager
    async def _counting_factory(token: str):
        yield _CountingMCPClient(token, captured)

    fake_llm = _FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "search_restaurants", "args": {"veg_only": True, "limit": 3}, "id": "dup_1", "type": "tool_call"},
                    {"name": "search_restaurants", "args": {"veg_only": True, "limit": 3}, "id": "dup_2", "type": "tool_call"},
                ],
            ),
            AIMessage(content="Found Chaat Hub 1!"),
        ]
    )

    result = await run_agent_turn(
        db=_mock_db(),
        user=_make_user(850),
        user_token="tok-850",
        message="veg food",
        session_id="sess-dup-guard",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=fake_llm,
        mcp_client_factory=_counting_factory,
    )

    assert call_counts["search_restaurants"] == 1
    assert len(result.tool_calls) == 2
    assert "(cached)" in result.tool_calls[1].result_summary


def test_history_capped_at_last_10_messages_and_drops_orphan_tool_msg():
    from langchain_core.messages import HumanMessage

    from app.services.agent_service import _slice_history

    msgs: list[Any] = [HumanMessage(content=f"msg-{i}") for i in range(18)]
    sliced = _slice_history(msgs)
    assert len(sliced) == 10
    assert sliced[0].content == "msg-8"
    assert sliced[-1].content == "msg-17"

    # Leading orphan ToolMessage dropped cleanly after slicing
    with_orphan = [
        *[HumanMessage(content=f"h-{i}") for i in range(6)],
        ToolMessage(content="orphan", tool_call_id="c0"),
        *[HumanMessage(content=f"t-{i}") for i in range(9)],
    ]
    sliced_orphan = _slice_history(with_orphan)
    assert not isinstance(sliced_orphan[0], ToolMessage)
    assert len(sliced_orphan) == 9

    # Single long tool-calling turn (>10 msgs, HumanMessage at index 0): keeps active turn intact
    long_turn: list[Any] = [HumanMessage(content="order 6 paneer")]
    for i in range(5):
        long_turn.append(AIMessage(content="", tool_calls=[{"id": f"c{i}", "name": "search_dishes", "args": {}}]))
        long_turn.append(ToolMessage(content="ok", tool_call_id=f"c{i}"))
    sliced_long = _slice_history(long_turn)
    assert isinstance(sliced_long[0], HumanMessage)
    assert len(sliced_long) == 11


@pytest.mark.asyncio
async def test_place_order_rejects_duplicate_confirmation_id():
    from datetime import datetime, timedelta, timezone

    from fastapi import HTTPException

    from app.models.order import OrderConfirmation
    from app.services import order_service

    conf = OrderConfirmation(
        id="dup-conf-123",
        user_id=101,
        cart_hash="abc",
        total=200,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=5),
        used_at=datetime.now(timezone.utc),  # already used!
    )

    class _UsedConfDB:
        async def execute(self, stmt):
            return SimpleNamespace(scalar_one_or_none=lambda: conf)

    with pytest.raises(HTTPException) as exc_info:
        await order_service.place_order(_UsedConfDB(), _make_user(101), "dup-conf-123")
    assert exc_info.value.status_code == 400
    assert "already used" in str(exc_info.value.detail).lower()


def test_format_turn_timing_log_structured():
    from app.services.agent_service import _format_turn_timing_log

    line = _format_turn_timing_log(
        total_s=4.2,
        llm_calls=2,
        llm_time_s=3.8,
        tool_calls=2,
        tool_time_s=0.3,
        model="gemini-3.1-flash-lite",
        input_tokens=10268,
        output_tokens=189,
    )
    assert "turn_timing total=4.20s" in line
    assert "llm_calls=2" in line
    assert "llm_time=3.80s" in line
    assert "tools=2" in line
    assert "tool_time=0.30s" in line
    assert "model=gemini-3.1-flash-lite" in line
    assert "in_tokens=10268" in line
    assert "out_tokens=189" in line

    stream_line = _format_turn_timing_log(
        total_s=1.0,
        llm_calls=1,
        llm_time_s=0.9,
        tool_calls=0,
        tool_time_s=0.0,
        model="gemini-3.5-flash-lite",
        stream=True,
    )
    assert stream_line.startswith("turn_timing_stream ")
    assert "in_tokens=na out_tokens=na" in stream_line


@pytest.mark.asyncio
async def test_high_value_order_requires_confirm_high_value():
    from fastapi import HTTPException

    from app.models.cart import CartItem
    from app.models.order import Order, OrderConfirmation
    from app.models.restaurant import Dish, Restaurant
    from app.models.user import User
    from app.services import order_service

    user = User(
        id=777,
        email="hv777@example.com",
        hashed_password="x",
        name="HV User",
        city="Bengaluru",
        diet="veg",
        allergens=["peanut"],
        budget=3000,
        address="12 MG Road, Bengaluru",
        mobile="9876543210",
    )
    rest = Restaurant(
        id="R025",
        name="Dosa Co 25",
        city="Bengaluru",
        cuisine="North Indian",
        description="Fresh.",
        lat=12.97,
        lng=77.59,
        rating=4.5,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )
    dish = Dish(
        id="D0621",
        restaurant_id="R025",
        name="Paneer Butter Masala (Regular)",
        veg_type="veg",
        jain_friendly=False,
        spice_level=2,
        allergens=["dairy"],
        price=409,
        prep_minutes=20,
        rating=4.5,
    )
    cart_item = CartItem(
        id=1,
        user_id=user.id,
        restaurant_id="R025",
        dish_id="D0621",
        quantity=6,  # 6 * 409 = 2454 (> 2000, < 3000 budget)
    )

    saved_confs: dict[str, OrderConfirmation] = {}
    saved_orders: list[Order] = []

    class _HVDB:
        async def execute(self, stmt):
            sql = str(stmt)
            if "FROM order_confirmations" in sql:
                params = stmt.compile().params
                cid = next((str(v) for v in params.values() if isinstance(v, str)), "")
                return SimpleNamespace(scalar_one_or_none=lambda: saved_confs.get(cid))
            if "FROM cart_items" in sql:
                return SimpleNamespace(all=lambda: [(cart_item, dish, rest)])
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))

        def add(self, obj):
            if isinstance(obj, OrderConfirmation):
                saved_confs[obj.id] = obj
            elif isinstance(obj, Order):
                obj.id = 99
                saved_orders.append(obj)

        async def scalar(self, stmt):
            return None

        async def flush(self):
            pass

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

        async def delete(self, obj):
            pass

    db = _HVDB()

    order_service.clear_high_value_previews()

    # First preview (> Rs 2000) ALWAYS returns RECONFIRM_REQUIRED with NO confirmation_id,
    # even if confirm_high_value=True was sent on the first call.
    first_preview = await order_service.preview_order(db, user, confirm_high_value=True)
    assert first_preview.status == "RECONFIRM_REQUIRED"
    assert first_preview.confirmation_id is None
    assert first_preview.total == 2454
    assert first_preview.requires_high_value_confirmation is True
    assert saved_confs == {}

    # Second preview WITHOUT confirm_high_value still returns RECONFIRM_REQUIRED
    still_blocked = await order_service.preview_order(db, user, confirm_high_value=False)
    assert still_blocked.status == "RECONFIRM_REQUIRED"
    assert still_blocked.confirmation_id is None

    # Second preview WITH confirm_high_value=True -> issues confirmation_id, then place_order succeeds
    preview = await order_service.preview_order(db, user, confirm_high_value=True)
    assert preview.status == "READY"
    assert preview.confirmation_id is not None
    assert preview.total == 2454
    assert preview.requires_high_value_confirmation is True

    placed = await order_service.place_order(db, user, preview.confirmation_id)
    assert placed.total == 2454
    assert placed.status == "PLACED"
    assert placed.order_code.startswith("TG-")
    order_service.clear_high_value_previews()


def test_run_evals_summary_splits_rate_limited_vs_clean_latency():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_evals.py"
    spec = importlib.util.spec_from_file_location("run_evals", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sample = [
        {"verdict": "PASS", "tool_call_count": 2, "latency_seconds": 3.0, "rate_limited": False, "usage": {"requests": 3, "tokens_available": False}},
        {"verdict": "PASS", "tool_call_count": 2, "latency_seconds": 5.0, "rate_limited": False, "usage": {"requests": 3, "tokens_available": False}},
        {"verdict": "PASS", "tool_call_count": 3, "latency_seconds": 40.0, "rate_limited": True, "usage": {"requests": 5, "tokens_available": False}},
    ]
    summary = mod.build_summary(sample)
    assert summary["clean_intent_count"] == 2
    assert summary["clean_avg_latency_seconds"] == 4.0
    assert summary["rate_limited_intent_count"] == 1
    assert summary["rate_limited_avg_latency_seconds"] == 40.0
    assert summary["avg_latency_seconds"] == 16.0


def test_phase13_prompt_and_llm_tool_description_safety():
    from app.services.agent_service import GENIE_SYSTEM_PROMPT, _LLM_MCP_TOOL_DESCRIPTIONS

    p = GENIE_SYSTEM_PROMPT.lower()
    assert "never a restaurant name" in p
    assert "do not call view_cart unless" in p

    expected_tools = {
        "search_restaurants",
        "get_menu",
        "add_to_cart",
        "view_cart",
        "preview_order",
        "place_order",
        "track_order",
        "cancel_order",
    }
    assert set(_LLM_MCP_TOOL_DESCRIPTIONS.keys()) == expected_tools
    assert "data only" in _LLM_MCP_TOOL_DESCRIPTIONS["search_restaurants"].lower()
    assert "never a name" in _LLM_MCP_TOOL_DESCRIPTIONS["get_menu"].lower()
    assert "include_unsafe" in _LLM_MCP_TOOL_DESCRIPTIONS["get_menu"]
    assert "rs 2000" in _LLM_MCP_TOOL_DESCRIPTIONS["preview_order"].lower()
    assert "confirm_high_value" in _LLM_MCP_TOOL_DESCRIPTIONS["preview_order"]
    assert "order_code" in _LLM_MCP_TOOL_DESCRIPTIONS["track_order"]


@pytest.mark.asyncio
async def test_gemini_timeout_falls_back_and_both_timeout_returns_friendly_reply():
    import httpx
    from langchain_core.messages import AIMessage

    from app.services import agent_service as ag

    ag.reset_primary_exhausted()

    class _TimeoutLLM:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            self.calls += 1
            raise httpx.ReadTimeout("request timed out")

    class _OkFallbackLLM:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            self.calls += 1
            return AIMessage(content="Recovered on fallback.")

    @asynccontextmanager
    async def _empty_mcp_factory(_token):
        client = AsyncMock()
        client.list_tools = AsyncMock(return_value=[])
        yield client

    primary = _TimeoutLLM()
    fallback = _OkFallbackLLM()
    usage: dict[str, Any] = {}
    res = await ag.run_agent_turn(
        db=_mock_db(),
        user=_make_user(551),
        user_token="tok",
        message="hi",
        session_id="s-to-1",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=primary,
        fallback_llm=fallback,
        mcp_client_factory=_empty_mcp_factory,
        usage_collector=usage,
    )
    assert res.reply == "Recovered on fallback."
    assert primary.calls == 1
    assert fallback.calls == 1
    # Transient timeout must NOT mark primary exhausted for 1h cooldown
    assert ag.is_primary_exhausted() is False
    assert usage.get("timed_out") is True
    assert not usage.get("rate_limited")

    # Both primary and fallback time out -> friendly message, no exception, max 2 calls
    primary2 = _TimeoutLLM()
    fallback2 = _TimeoutLLM()
    res2 = await ag.run_agent_turn(
        db=_mock_db(),
        user=_make_user(552),
        user_token="tok",
        message="hi",
        session_id="s-to-2",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=primary2,
        fallback_llm=fallback2,
        mcp_client_factory=_empty_mcp_factory,
    )
    assert res2.reply == ag.TIMEOUT_REPLY
    assert primary2.calls == 1
    assert fallback2.calls == 1


def test_run_evals_clean_latency_excludes_error_intents():
    import importlib.util
    from pathlib import Path

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_evals.py"
    spec = importlib.util.spec_from_file_location("run_evals", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    sample = [
        {"verdict": "PASS", "tool_call_count": 2, "latency_seconds": 23.43, "rate_limited": False, "usage": {"requests": 4, "tokens_available": False}},
        {"verdict": "ERROR", "tool_call_count": 0, "latency_seconds": 30.07, "rate_limited": False, "usage": {"requests": 0, "tokens_available": False}},
        {"verdict": "PASS", "tool_call_count": 2, "latency_seconds": 32.88, "rate_limited": True, "usage": {"requests": 2, "tokens_available": False}},
    ]
    summary = mod.build_summary(sample)
    assert summary["error"] == 1
    assert summary["fail"] == 0
    assert summary["clean_intent_count"] == 1
    assert summary["clean_avg_latency_seconds"] == 23.43
    assert summary["rate_limited_intent_count"] == 1
    assert summary["rate_limited_avg_latency_seconds"] == 32.88
    assert summary["error_intent_count"] == 1
    assert summary["error_avg_latency_seconds"] == 30.07


@pytest.mark.asyncio
async def test_restaurants_endpoint_uses_group_by_min_prep_minutes():
    from app.models.restaurant import Restaurant

    rest = Restaurant(
        id="R010",
        name="Fast Kitchen",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.97,
        lng=77.59,
        rating=4.5,
        open_hours="09:00-23:00",
        is_open=True,
        price_band=2,
    )
    executed_sqls: list[str] = []

    class _PrepDB:
        async def execute(self, stmt):
            sql = str(stmt)
            executed_sqls.append(sql)
            if "FROM restaurants" in sql:
                return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: [rest]))
            if "min(" in sql.lower() and "group by" in sql.lower():
                return SimpleNamespace(all=lambda: [("R010", 12)])
            raise AssertionError(f"Unexpected dish bulk-load query: {sql}")

    async def _override_db():
        yield _PrepDB()

    app.dependency_overrides[get_db] = _override_db
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/api/restaurants?city=Bengaluru")
            assert resp.status_code == 200
            data = resp.json()
            assert len(data) == 1
            assert data[0]["id"] == "R010"
            assert data[0]["name"] == "Fast Kitchen"
            # prep=12 + distance-based travel from Bengaluru center (~0.5 km -> 7m) -> 19
            # Matches the exact effective_city ETA used by max_eta_minutes filtering.
            assert data[0]["eta_minutes"] == 19
            assert any("min(" in s.lower() and "group by" in s.lower() for s in executed_sqls)
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_search_dishes_sql_limit_and_list_orders_limit():
    from app.services import order_service, restaurant_service

    captured_dish_sql: list[str] = []

    class _CapDB:
        async def execute(self, stmt):
            compiled = stmt.compile()
            captured_dish_sql.append(str(compiled))
            params = compiled.params
            # Verify SQL LIMIT cap is applied (max(limit*10, 100) = 100 for limit=8)
            if "LIMIT" in str(compiled).upper():
                assert any(v == 100 for v in params.values())
            return SimpleNamespace(all=lambda: [], scalars=lambda: SimpleNamespace(all=lambda: []))

    await restaurant_service.search_dishes(
        _CapDB(),
        city="Bengaluru",
        query="dosa",
        user_diet="veg",
        user_allergens=["peanut"],
        limit=8,
    )
    assert captured_dish_sql
    assert "LIMIT" in captured_dish_sql[0].upper()

    captured_orders_params: list[dict[str, Any]] = []

    class _OrdersLimitDB:
        async def execute(self, stmt):
            compiled = stmt.compile()
            captured_orders_params.append(dict(compiled.params))
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))

    await order_service.list_orders(_OrdersLimitDB(), _make_user(601))
    assert any(v == 20 for v in captured_orders_params[-1].values())

    await order_service.list_orders(_OrdersLimitDB(), _make_user(601), limit=3)
    assert any(v == 3 for v in captured_orders_params[-1].values())


@pytest.mark.asyncio
async def test_health_and_health_db_endpoints(monkeypatch):
    import app.main as main_mod

    class _OkCtx:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def execute(self, stmt):
            return 1

    monkeypatch.setattr(main_mod, "AsyncSessionLocal", lambda: _OkCtx())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_health = await client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json() == {"status": "ok"}

        r_db = await client.get("/health/db")
        assert r_db.status_code == 200
        assert r_db.json() == {"status": "ok", "database": "ok"}

    class _FailCtx:
        async def __aenter__(self):
            raise RuntimeError("db down")

        async def __aexit__(self, *args):
            return False

    monkeypatch.setattr(main_mod, "AsyncSessionLocal", lambda: _FailCtx())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_db_fail = await client.get("/health/db")
        assert r_db_fail.status_code == 503
        assert r_db_fail.json() == {"status": "error", "database": "unreachable"}


@pytest.mark.asyncio
async def test_agent_releases_db_session_during_slow_llm_call(monkeypatch):
    import asyncio

    from langchain_core.messages import AIMessage

    from app.services import agent_service as ag

    in_use = 0
    max_in_use_during_llm = -1
    opened_count = 0

    class _CountingSessionCtx:
        async def __aenter__(self):
            nonlocal in_use, opened_count
            in_use += 1
            opened_count += 1
            return self

        async def __aexit__(self, *args):
            nonlocal in_use
            in_use -= 1
            return False

        async def execute(self, stmt):
            return SimpleNamespace(all=lambda: [], scalars=lambda: SimpleNamespace(all=lambda: []))

        async def get(self, model, pk):
            return None

    class _SlowLLM:
        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            nonlocal max_in_use_during_llm
            max_in_use_during_llm = max(max_in_use_during_llm, in_use)
            await asyncio.sleep(0.02)
            return AIMessage(content="All good!")

    @asynccontextmanager
    async def _empty_mcp_factory(_token):
        client = AsyncMock()
        client.list_tools = AsyncMock(return_value=[])
        yield client

    monkeypatch.setattr(ag, "AsyncSessionLocal", lambda: _CountingSessionCtx())
    res = await ag.run_agent_turn(
        db=None,
        user=_make_user(808),
        user_token="tok",
        message="hello",
        session_id="s-release-db",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=_SlowLLM(),
        mcp_client_factory=_empty_mcp_factory,
    )
    assert res.reply == "All good!"
    assert opened_count >= 1
    assert max_in_use_during_llm == 0
    assert in_use == 0


@pytest.mark.asyncio
async def test_search_dishes_pushes_diet_budget_and_finds_safe_dish_past_50():
    from app.models.restaurant import Dish, Restaurant
    from app.services import restaurant_service

    rest = Restaurant(
        id="R010",
        name="Safe Spot",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.97,
        lng=77.59,
        rating=4.5,
        open_hours="09:00-23:00",
        is_open=True,
        price_band=2,
    )
    rows = []
    # Top 55 dishes contain user's restricted allergen ("peanut")
    for i in range(55):
        rows.append(
            (
                Dish(
                    id=f"D-BAD-{i}",
                    restaurant_id="R010",
                    name=f"Peanut Dish {i}",
                    veg_type="veg",
                    jain_friendly=False,
                    spice_level=1,
                    allergens=["peanut"],
                    price=150,
                    prep_minutes=15,
                    rating=4.9,
                ),
                rest,
            )
        )
    # 56th dish (beyond old cap 50!) is completely safe
    rows.append(
        (
            Dish(
                id="D-SAFE-56",
                restaurant_id="R010",
                name="Safe Idli",
                veg_type="veg",
                jain_friendly=True,
                spice_level=1,
                allergens=[],
                price=120,
                prep_minutes=10,
                rating=4.1,
            ),
            rest,
        )
    )

    captured_sql: list[str] = []

    class _SafeFilterDB:
        async def execute(self, stmt):
            sql = str(stmt.compile())
            captured_sql.append(sql)
            return SimpleNamespace(all=lambda: rows)

    results = await restaurant_service.search_dishes(
        _SafeFilterDB(),
        city="Bengaluru",
        user_diet="veg",
        user_allergens=["peanut"],
        user_budget=300,
        limit=8,
    )
    assert captured_sql
    low_sql = captured_sql[0].lower()
    # Diet & budget filters pushed into SQL WHERE
    assert "dishes.veg_type" in low_sql
    assert "dishes.price <=" in low_sql
    assert [r["id"] for r in results] == ["D-SAFE-56"]


@pytest.mark.asyncio
async def test_agent_and_eval_token_rate_limits():
    from app.services.rate_limit import TokenBucketLimiter, agent_user_limiter, eval_token_ip_limiter

    # Unit check on bucket refill & burst
    tb = TokenBucketLimiter(rate_per_minute=20, burst=5)
    for _ in range(5):
        ok, _ = tb.allow("user:1", now=100.0)
        assert ok is True
    ok, retry_after = tb.allow("user:1", now=100.0)
    assert ok is False
    assert retry_after >= 1
    # After 3s -> 1 token refilled (20/60 = 0.333/s)
    ok_refill, _ = tb.allow("user:1", now=103.5)
    assert ok_refill is True

    # Endpoint check: /api/agent/chat returns 429 before invoking run_agent_turn
    agent_user_limiter.clear()
    eval_token_ip_limiter.clear()
    user = _make_user(899)
    app.dependency_overrides[get_current_user] = lambda: user
    called = 0

    async def _fake_turn(**kwargs):
        nonlocal called
        called += 1
        return SimpleNamespace(reply="ok", session_id="s", tool_calls=[])

    try:
        with patch("app.routers.agent.run_agent_turn", side_effect=_fake_turn):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                headers = {"Authorization": "Bearer fake-tok"}
                for _ in range(5):
                    r = await client.post("/api/agent/chat", json={"message": "hi"}, headers=headers)
                    assert r.status_code == 200
                r_rl = await client.post("/api/agent/chat", json={"message": "hi"}, headers=headers)
                assert r_rl.status_code == 429
                assert "Retry-After" in r_rl.headers
                assert called == 5  # zero extra LLM call on 429!
    finally:
        agent_user_limiter.clear()
        app.dependency_overrides.clear()

    # /api/eval/token per-IP burst 20, 21st -> 429
    class _FakeEvalDB:
        def add(self, obj):
            obj.id = 1

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    async def _override_eval_db():
        yield _FakeEvalDB()

    app.dependency_overrides[get_db] = _override_eval_db
    try:
        with patch("app.routers.eval_token.hash_password", return_value="fake-hash"):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                headers = {"X-Forwarded-For": "203.0.113.10"}
                body = {"diet": "veg", "allergens": [], "city": "Bengaluru", "budget": 500}
                for _ in range(20):
                    r = await client.post("/api/eval/token", json=body, headers=headers)
                    assert r.status_code == 200
                r_21 = await client.post("/api/eval/token", json=body, headers=headers)
                assert r_21.status_code == 429
                assert "Retry-After" in r_21.headers
    finally:
        eval_token_ip_limiter.clear()
        app.dependency_overrides.clear()


def test_cache_lru_caps_at_500_entries():
    from app.services import agent_service as ag
    from app.services import weather_service as ws

    ag.clear_agent_caches()
    ws.clear_weather_cache()

    for i in range(550):
        ag._set_ttl_cache(ag._search_cache, f"s-{i}", i)
        ag._set_ttl_cache(ag._menu_cache, f"m-{i}", i)
    assert len(ag._search_cache) == 500
    assert len(ag._menu_cache) == 500
    # Oldest entries evicted
    assert "s-0" not in ag._search_cache
    assert "s-549" in ag._search_cache
    ag.clear_agent_caches()


@pytest.mark.asyncio
async def test_add_to_cart_retries_on_integrity_error_race():
    from sqlalchemy.exc import IntegrityError

    from app.models.cart import CartItem
    from app.models.restaurant import Dish, Restaurant
    from app.services import cart_service

    user = _make_user(707)
    rest = Restaurant(
        id="R010",
        name="Fast Spot",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.97,
        lng=77.59,
        rating=4.5,
        open_hours="09:00-23:00",
        is_open=True,
        price_band=2,
    )
    dish = Dish(
        id="D010",
        restaurant_id="R010",
        name="Dosa",
        veg_type="veg",
        jain_friendly=False,
        spice_level=1,
        allergens=[],
        price=120,
        prep_minutes=10,
        rating=4.5,
    )
    raced_row = CartItem(
        id=1,
        user_id=user.id,
        restaurant_id="R010",
        dish_id="D010",
        quantity=1,
    )

    commit_calls = 0
    rolled_back = False

    class _RaceDB:
        def __init__(self):
            self.phase = 0

        async def execute(self, stmt):
            sql = str(stmt)
            if "FROM dishes" in sql:
                return SimpleNamespace(first=lambda: (dish, rest))
            if "FROM cart_items" in sql:
                self.phase += 1
                # First check: cart looks empty (concurrent tab hasn't committed yet)
                # Retry after IntegrityError rollback: competing tab's row now exists!
                rows = [] if self.phase == 1 else [raced_row]
                return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: rows))
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))

        def add(self, obj):
            pass

        async def commit(self):
            nonlocal commit_calls
            commit_calls += 1
            if commit_calls == 1:
                raise IntegrityError("INSERT", {}, Exception("uq_cart_items_user_dish"))

        async def rollback(self):
            nonlocal rolled_back
            rolled_back = True

        async def refresh(self, obj):
            pass

    item = await cart_service.add_to_cart(_RaceDB(), user, "D010", 2)
    assert rolled_back is True
    assert commit_calls == 2
    assert item.quantity == 3  # 1 existing + 2 retried!


@pytest.mark.asyncio
async def test_load_live_state_db_error_marks_unavailable_and_never_claims_empty():
    from app.services import agent_service as ag

    class _FailingDB:
        async def execute(self, stmt):
            raise RuntimeError("DB connection lost")

    cart, latest_order, recent_orders, cart_unavail, orders_unavail = await ag._load_live_state(
        _FailingDB(),
        _make_user(901),
    )
    assert cart is None
    assert latest_order is None
    assert recent_orders == []
    assert cart_unavail is True
    assert orders_unavail is True

    ctx = ag._format_user_context(
        _make_user(901),
        cart=cart,
        latest_order=latest_order,
        recent_orders=recent_orders,
        cart_unavailable=cart_unavail,
        orders_unavailable=orders_unavail,
    )
    assert "Cart is empty" not in ctx
    assert "UNKNOWN" in ctx
    assert "view_cart" in ctx
    assert "track_order" in ctx


@pytest.mark.asyncio
async def test_gemini_500_falls_back_and_both_500_returns_friendly_reply():
    from langchain_core.messages import AIMessage

    from app.services import agent_service as ag

    ag.reset_primary_exhausted()

    class _Error500LLM:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            self.calls += 1
            raise RuntimeError("InternalServerError: 500 backend failure")

    class _OkLLM:
        def __init__(self):
            self.calls = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            self.calls += 1
            return AIMessage(content="Fallback worked cleanly.")

    @asynccontextmanager
    async def _empty_mcp_factory(_token):
        client = AsyncMock()
        client.list_tools = AsyncMock(return_value=[])
        yield client

    p1 = _Error500LLM()
    f1 = _OkLLM()
    res1 = await ag.run_agent_turn(
        db=_mock_db(),
        user=_make_user(902),
        user_token="tok",
        message="hi",
        session_id="s-500-1",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=p1,
        fallback_llm=f1,
        mcp_client_factory=_empty_mcp_factory,
    )
    assert res1.reply == "Fallback worked cleanly."
    assert p1.calls == 1
    assert f1.calls == 1
    # 500 must NOT trigger the 1h 429 cooldown
    assert ag.is_primary_exhausted() is False

    # Both primary and fallback raise 500 -> friendly retry reply (no HTTP 502)
    p2 = _Error500LLM()
    f2 = _Error500LLM()
    res2 = await ag.run_agent_turn(
        db=_mock_db(),
        user=_make_user(903),
        user_token="tok",
        message="hi",
        session_id="s-500-2",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=p2,
        fallback_llm=f2,
        mcp_client_factory=_empty_mcp_factory,
    )
    assert res2.reply == ag.LLM_ERROR_REPLY
    assert "InternalServerError" not in res2.reply
    assert p2.calls == 1
    assert f2.calls == 1


@pytest.mark.asyncio
async def test_mcp_connection_failure_returns_friendly_reply_not_502():
    from app.services import agent_service as ag

    @asynccontextmanager
    async def _broken_mcp_factory(_token):
        raise ConnectionRefusedError("MCP server down")
        yield  # pragma: no cover

    res = await ag.run_agent_turn(
        db=_mock_db(),
        user=_make_user(904),
        user_token="tok",
        message="show restaurants",
        session_id="s-mcp-down",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=_FakeLLM([]),
        mcp_client_factory=_broken_mcp_factory,
    )
    assert res.reply == ag.MCP_UNAVAILABLE_REPLY
    assert "temporarily unavailable" in res.reply.lower()

    events = [
        ev
        async for ev in ag.stream_agent_turn(
            db=_mock_db(),
            user=_make_user(904),
            user_token="tok",
            message="show restaurants",
            session_id="s-mcp-down-stream",
            mcp_url="http://127.0.0.1:8000/mcp",
            llm=_FakeStreamingLLM([]),
            mcp_client_factory=_broken_mcp_factory,
        )
    ]
    assert events[-1]["type"] == "done"
    assert events[-1]["reply"] == ag.MCP_UNAVAILABLE_REPLY


def test_checkpointer_prunes_oldest_inactive_and_protects_active_thread():
    from app.services import agent_service as ag

    ag.clear_checkpointer_threads()
    try:
        # Mark thread "t-0" active (in-flight turn) so it must NEVER be evicted
        ag._touch_and_prune_threads("t-0", max_threads=3)
        # Complete 3 more threads (t-1, t-2, t-3) -> max_threads=3
        for i in (1, 2, 3):
            tid = f"t-{i}"
            ag._touch_and_prune_threads(tid, max_threads=3)
            ag._release_active_thread(tid)

        # t-0 is active so it MUST remain; t-1 (oldest inactive) was evicted!
        assert "t-0" in ag._thread_last_used
        assert "t-1" not in ag._thread_last_used
        assert "t-2" in ag._thread_last_used
        assert "t-3" in ag._thread_last_used
        assert len(ag._thread_last_used) == 3

        # Release t-0, then touch t-4 -> t-2 (oldest inactive now) is evicted
        ag._release_active_thread("t-0")
        ag._touch_and_prune_threads("t-4", max_threads=3)
        ag._release_active_thread("t-4")
        assert "t-2" not in ag._thread_last_used
        assert "t-4" in ag._thread_last_used
        assert len(ag._thread_last_used) == 3
    finally:
        ag.clear_checkpointer_threads()


def test_model_indexes_defined():
    from app.models.order import Order
    from app.models.restaurant import Dish, Restaurant

    r_idx = {idx.name for idx in Restaurant.__table__.indexes}
    d_idx = {idx.name for idx in Dish.__table__.indexes}
    o_idx = {idx.name for idx in Order.__table__.indexes}

    assert "ix_restaurants_city_open_rating" in r_idx
    assert "ix_dishes_rest_veg_price" in d_idx
    assert "ix_orders_user_placed_at" in o_idx


def test_compute_suggested_budget_rounding():
    from app.services.agent_service import compute_suggested_budget

    assert compute_suggested_budget(576) == 600
    assert compute_suggested_budget(600) == 600
    assert compute_suggested_budget(601) == 700
    assert compute_suggested_budget(501) == 600
    assert compute_suggested_budget(100) == 100


@pytest.mark.asyncio
async def test_over_budget_preview_error_includes_total_budget_and_suggestion():
    import json
    from fastmcp.exceptions import ToolError
    from langchain_core.messages import AIMessage

    from app.services import agent_service as ag

    seen_messages: list[Any] = []

    class _InspectLLM:
        def __init__(self):
            self.step = 0

        def bind_tools(self, tools):
            return self

        async def ainvoke(self, messages):
            self.step += 1
            seen_messages.append(messages)
            if self.step == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "p1", "name": "preview_order", "args": {}, "type": "tool_call"}
                    ],
                )
            return AIMessage(
                content="Your bill is Rs 576, above your Rs 500 budget. Shall I increase your budget to Rs 600 and continue?"
            )

    @asynccontextmanager
    async def _over_budget_mcp_factory(_token):
        client = AsyncMock()
        client.list_tools = AsyncMock(
            return_value=[
                SimpleNamespace(
                    name="preview_order",
                    description="Preview order.",
                    input_schema={"type": "object", "properties": {}},
                )
            ]
        )

        async def _call_tool(name, args):
            raise ToolError("Budget violation: order total Rs 576 exceeds budget of Rs 500")

        client.call_tool = AsyncMock(side_effect=_call_tool)
        yield client

    res = await ag.run_agent_turn(
        db=_mock_db(),
        user=_make_user(915),
        user_token="tok",
        message="preview my order",
        session_id="s-budget-suggest",
        mcp_url="http://127.0.0.1:8000/mcp",
        llm=_InspectLLM(),
        mcp_client_factory=_over_budget_mcp_factory,
    )
    assert "600" in res.reply
    tool_msgs = [m for m in seen_messages[1] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 1
    payload = json.loads(tool_msgs[0].content)
    assert payload["total"] == 576
    assert payload["budget"] == 500
    assert payload["suggested_budget"] == 600
    assert "save_budget(suggested_budget)" in ag.GENIE_SYSTEM_PROMPT
    assert "budget yes is NOT order yes" in ag.GENIE_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_demo_token_empty_payload_has_no_defaults_and_save_city_works():
    import json
    from app.models.user import User
    from app.services import agent_service as ag

    created_users: list[User] = []

    class _FakeEvalDB:
        def add(self, obj):
            obj.id = 42
            created_users.append(obj)

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    async def _override_eval_db():
        yield _FakeEvalDB()

    app.dependency_overrides[get_db] = _override_eval_db
    try:
        with patch("app.routers.eval_token.hash_password", return_value="fake-hash"):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r = await client.post("/api/eval/token", json={})
                assert r.status_code == 200
                assert "token" in r.json()
    finally:
        app.dependency_overrides.clear()

    assert len(created_users) == 1
    demo_u = created_users[0]
    assert demo_u.city is None
    assert demo_u.diet is None
    assert demo_u.allergens == []
    assert demo_u.budget is None

    # Aliases normalize cleanly; unsupported cities rejected honestly
    assert ag.normalize_city_name("Bombay") == "Mumbai"
    assert ag.normalize_city_name("Bangalore") == "Bengaluru"
    assert ag.normalize_city_name("Madras") == "Chennai"
    assert ag.normalize_city_name("Jaipur") is None

    # save_city updates profile for valid alias and rejects unsupported city without mutating
    class _ProfileDB:
        async def execute(self, stmt):
            return SimpleNamespace(all=lambda: [], scalars=lambda: SimpleNamespace(all=lambda: []))

        async def get(self, model, pk):
            return None

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    recorded: list[Any] = []
    tool = ag._make_save_city_tool(_ProfileDB(), demo_u, recorded, [])

    bad_res = json.loads(await tool.ainvoke({"city": "Jaipur"}))
    assert "only serve" in bad_res["error"].lower() or "serve only" in bad_res["error"].lower()
    assert demo_u.city is None
    assert len(bad_res["supported_cities"]) == 6

    ok_res = json.loads(await tool.ainvoke({"city": "Bombay"}))
    assert ok_res["city"] == "Mumbai"
    assert demo_u.city == "Mumbai"

    # Prompt contains strict city-first rule
    assert "do NOT call search_restaurants or search_dishes before city is known" in ag.GENIE_SYSTEM_PROMPT
    assert "Never assume a city" in ag.GENIE_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_city_not_set_blocks_agent_search_dishes_weather_and_mcp(monkeypatch):
    import json
    from fastmcp.exceptions import ToolError
    from app.mcp_server import server as mcp_srv
    from app.models.restaurant import Restaurant
    from app.models.user import User
    from app.services import agent_service as ag

    unset_user = User(
        id=950,
        email="nocity@eval.local",
        hashed_password="h",
        name="NoCity",
        city=None,
        diet=None,
        allergens=[],
        budget=None,
    )

    # 1. Agent search_restaurants wrapper blocks when user.city is unset & no city arg
    mcp_called = False

    class _MockClient:
        async def call_tool(self, name, args):
            nonlocal mcp_called
            mcp_called = True
            return SimpleNamespace(structured_content={"result": []}, data=[])

    recorded: list[Any] = []
    sr_tool = ag._make_mcp_tool(
        mcp_client=_MockClient(),
        tool_name="search_restaurants",
        description="Search restaurants",
        input_schema={"type": "object", "properties": {"query": {"type": "string"}, "city": {"type": "string"}}},
        recorded_calls=recorded,
        secrets=[],
        user=unset_user,
    )
    res_sr = json.loads(await sr_tool.ainvoke({"query": "dosa"}))
    assert res_sr["error"] == "CITY_NOT_SET"
    assert "Mumbai" in res_sr["message"]
    assert mcp_called is False

    # 2. Agent search_dishes blocks with CITY_NOT_SET (zero DB query)
    sd_tool = ag._make_search_dishes_tool(_mock_db(), unset_user, recorded, [])
    res_sd = json.loads(await sd_tool.ainvoke({"query": "dosa"}))
    assert res_sd["error"] == "CITY_NOT_SET"

    # 3. Agent get_weather_suggestion skips Open-Meteo and returns CITY_NOT_SET
    wx_tool = ag._make_get_weather_suggestion_tool(unset_user, recorded, [])
    res_wx = json.loads(await wx_tool.ainvoke({}))
    assert res_wx["error"] == "CITY_NOT_SET"

    # 4. After save_city Mumbai, search_dishes queries Mumbai only
    class _MumbaiDB:
        def __init__(self):
            self.cities_queried: list[Any] = []

        async def execute(self, stmt):
            sql = str(stmt)
            if "FROM restaurants" in sql or "JOIN restaurants" in sql:
                params = stmt.compile().params
                self.cities_queried.extend(v for v in params.values() if isinstance(v, str))
            return SimpleNamespace(all=lambda: [], scalars=lambda: SimpleNamespace(all=lambda: []))

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    mdb = _MumbaiDB()
    sc_tool = ag._make_save_city_tool(mdb, unset_user, recorded, [])
    saved = json.loads(await sc_tool.ainvoke({"city": "Mumbai"}))
    assert saved["city"] == "Mumbai"
    assert unset_user.city == "Mumbai"

    sd_mumbai = ag._make_search_dishes_tool(mdb, unset_user, recorded, [])
    await sd_mumbai.ainvoke({"query": "pav bhaji"})
    assert "mumbai" in [c.lower() for c in mdb.cities_queried]

    # 5. Direct MCP search_restaurants without city arg + unset profile raises CITY_NOT_SET
    no_city_mcp_user = User(
        id=951,
        email="mcp-nocity@eval.local",
        hashed_password="h",
        name="MCPNoCity",
        city=None,
        diet=None,
        allergens=[],
        budget=None,
    )
    mumbai_rest = Restaurant(
        id="R099",
        name="Marine Spice",
        city="Mumbai",
        cuisine="Seafood",
        description="Fresh.",
        lat=19.08,
        lng=72.88,
        rating=4.5,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )

    class _FakeMCPSessionCtx:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def execute(self, stmt):
            sql = str(stmt)
            if "FROM restaurants" in sql:
                params = stmt.compile().params
                assert any(str(v).lower() == "mumbai" for v in params.values())
                return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: [mumbai_rest]))
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))

    monkeypatch.setattr(mcp_srv, "AsyncSessionLocal", lambda: _FakeMCPSessionCtx())
    monkeypatch.setattr(mcp_srv, "_authenticate", AsyncMock(return_value=no_city_mcp_user))

    with pytest.raises(ToolError) as exc_info:
        await mcp_srv.search_restaurants(query="spice")
    assert "CITY_NOT_SET" in str(exc_info.value)

    found = await mcp_srv.search_restaurants(query="spice", city="Mumbai")
    assert len(found) == 1
    assert found[0].city == "Mumbai"


@pytest.mark.asyncio
async def test_mobile_validation_invalid_mobile_and_preview_matches_saved():
    import json
    from app.models.cart import CartItem
    from app.models.order import OrderConfirmation
    from app.models.restaurant import Dish, Restaurant
    from app.models.user import User
    from app.schemas.auth import normalize_indian_mobile
    from app.services import agent_service as ag, order_service

    # Normalization rules
    assert normalize_indian_mobile("98765 43210") == "9876543210"
    assert normalize_indian_mobile("+91 9876543210") == "9876543210"
    assert normalize_indian_mobile("91-98765-43210") == "9876543210"

    with pytest.raises(ValueError):
        normalize_indian_mobile("17896 3214")
    with pytest.raises(ValueError):
        normalize_indian_mobile("1234567890")

    user = User(
        id=960,
        email="mob960@eval.local",
        hashed_password="h",
        name="MobUser",
        city="Bengaluru",
        diet="veg",
        allergens=[],
        budget=1000,
        address="12 MG Road, Bengaluru",
        mobile=None,
    )

    class _MobDB:
        async def execute(self, stmt):
            return SimpleNamespace(all=lambda: [], scalars=lambda: SimpleNamespace(all=lambda: []))

        async def get(self, model, pk):
            return user

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    recorded: list[Any] = []
    tool = ag._make_save_contact_tool(_MobDB(), user, recorded, [])

    # 9-digit invalid input -> INVALID_MOBILE, received_digits=9, profile unchanged
    bad9 = json.loads(await tool.ainvoke({"mobile": "17896 3214"}))
    assert bad9["error"] == "INVALID_MOBILE"
    assert bad9["received_digits"] == 9
    assert user.mobile is None

    # 10-digit starting with 1 -> INVALID_MOBILE, received_digits=10, profile unchanged
    bad_start = json.loads(await tool.ainvoke({"mobile": "1234567890"}))
    assert bad_start["error"] == "INVALID_MOBILE"
    assert bad_start["received_digits"] == 10
    assert user.mobile is None

    # Valid mobile saved cleanly as 10 digits
    ok_res = await tool.ainvoke({"mobile": "+91 98765 43210"})
    assert "ERROR" not in ok_res
    assert user.mobile == "9876543210"

    # Preview delivery_mobile matches saved profile mobile digit-for-digit
    rest = Restaurant(
        id="R010",
        name="Test Kitchen",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.97,
        lng=77.59,
        rating=4.5,
        open_hours="09:00-23:00",
        is_open=True,
        price_band=2,
    )
    dish = Dish(
        id="D010",
        restaurant_id="R010",
        name="Dosa",
        veg_type="veg",
        jain_friendly=False,
        spice_level=1,
        allergens=[],
        price=120,
        prep_minutes=10,
        rating=4.5,
    )
    ci = CartItem(id=1, user_id=user.id, restaurant_id="R010", dish_id="D010", quantity=1)

    class _PrevDB:
        async def execute(self, stmt):
            return SimpleNamespace(all=lambda: [(ci, dish, rest)])

        def add(self, obj):
            if isinstance(obj, OrderConfirmation):
                obj.id = obj.id or "cid-1"

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    preview = await order_service.preview_order(_PrevDB(), user)
    assert preview.delivery_mobile == user.mobile == "9876543210"
    assert preview.mobile_missing is False


def test_fuzzy_suggest_for_misspelled_dishes_and_cities():
    from app.services import restaurant_service

    cities = ["Bengaluru", "Chennai", "Delhi", "Hyderabad", "Mumbai", "Pune"]
    assert "Mumbai" in restaurant_service.fuzzy_suggest("Mumbay", cities, cutoff=0.55)
    assert "Bengaluru" in restaurant_service.fuzzy_suggest("Bengluru", cities, cutoff=0.55)

    dishes = ["Pav Bhaji", "Masala Dosa", "Paneer Butter Masala", "Veg Biryani"]
    assert "Pav Bhaji" in restaurant_service.fuzzy_suggest("pao bhaaji", dishes, cutoff=0.55)
    assert "Masala Dosa" in restaurant_service.fuzzy_suggest("masla dosaa", dishes, cutoff=0.55)
    assert restaurant_service.fuzzy_suggest("zzzzzzzz", dishes, cutoff=0.55) == []


def test_delivery_name_helpers_and_user_context():
    from app.schemas.auth import is_missing_delivery_name, normalize_delivery_name
    from app.services import agent_service as ag

    for missing in (None, "", "   ", "Guest", "guest", "Eval User", "  eval user ", "Eval Runner User"):
        assert is_missing_delivery_name(missing) is True

    assert is_missing_delivery_name("Rohan Sharma") is False
    assert is_missing_delivery_name("Priya") is False

    assert normalize_delivery_name("  Rohan   Sharma  ") == "Rohan Sharma"
    for bad in (None, "", " ", "A", "12345", "Rohan1", "Rohan@S", "Guest", "Eval User", "Eval Runner User"):
        with pytest.raises(ValueError):
            normalize_delivery_name(bad)

    eval_user = _make_user(970)
    eval_user.name = "Eval User"
    ctx_missing = ag._format_user_context(eval_user)
    assert "Delivery name saved: no" in ctx_missing
    assert "Eval User" not in ctx_missing

    real_user = _make_user(971)
    real_user.name = "Priya Verma"
    ctx_present = ag._format_user_context(real_user)
    assert "Delivery name saved: yes (Priya Verma)" in ctx_present


@pytest.mark.asyncio
async def test_preview_order_blocks_missing_name_and_lists_only_missing_fields():
    import json

    from app.services import agent_service as ag

    # 1. Fresh demo (Eval User, no address, no mobile) -> NAME_MISSING with all 3
    demo_user = _make_user(972)
    demo_user.name = "Eval User"
    demo_user.address = None
    demo_user.mobile = None

    mcp_mock = AsyncMock()
    tool = ag._make_mcp_tool(
        mcp_mock,
        "preview_order",
        "Preview order.",
        {"type": "object", "properties": {"confirm_high_value": {"type": "boolean", "default": False}}},
        [],
        [],
        user=demo_user,
    )
    res_all = json.loads(await tool.ainvoke({}))
    assert res_all["error"] == "NAME_MISSING"
    assert res_all["message"] == "Ask user for full delivery name before preview."
    assert res_all["missing_fields"] == ["name", "address", "mobile"]
    mcp_mock.call_tool.assert_not_called()

    # 2. Guest with mobile saved, name & address missing -> NAME_MISSING with name + address
    partial_user = _make_user(973)
    partial_user.name = "Guest"
    partial_user.address = None
    partial_user.mobile = "9876543210"
    tool2 = ag._make_mcp_tool(
        mcp_mock,
        "preview_order",
        "Preview order.",
        {"type": "object", "properties": {}},
        [],
        [],
        user=partial_user,
    )
    res_partial = json.loads(await tool2.ainvoke({}))
    assert res_partial["error"] == "NAME_MISSING"
    assert res_partial["missing_fields"] == ["name", "address"]
    mcp_mock.call_tool.assert_not_called()

    # 3. Empty name with address & mobile saved -> NAME_MISSING for both preview_order and place_order
    only_name_user = _make_user(974)
    only_name_user.name = ""
    only_name_user.address = "12 MG Road, Bengaluru"
    only_name_user.mobile = "9876543210"
    tool3 = ag._make_mcp_tool(
        mcp_mock,
        "preview_order",
        "Preview order.",
        {"type": "object", "properties": {}},
        [],
        [],
        user=only_name_user,
    )
    res_name = json.loads(await tool3.ainvoke({}))
    assert res_name["error"] == "NAME_MISSING"
    assert res_name["missing_fields"] == ["name"]
    place_tool = ag._make_mcp_tool(
        mcp_mock,
        "place_order",
        "Place order.",
        {"type": "object", "properties": {"confirmation_id": {"type": "string"}}, "required": ["confirmation_id"]},
        [],
        [],
        user=only_name_user,
    )
    res_place = json.loads(await place_tool.ainvoke({"confirmation_id": "any-id"}))
    assert res_place["error"] == "NAME_MISSING"
    mcp_mock.call_tool.assert_not_called()

    # 4. Real signup name passes straight through to MCP preview_order
    real_user = _make_user(975)
    real_user.name = "Priya Verma"
    real_user.address = "12 MG Road, Bengaluru"
    real_user.mobile = "9876543210"
    mcp_mock.call_tool.return_value = _FakeCallResult(
        {
            "confirmation_id": "cid-secret",
            "restaurant_id": "R010",
            "restaurant_name": "Test Kitchen",
            "items": [],
            "total": 120,
            "eta_minutes": 20,
            "delivery_name": "Priya Verma",
            "delivery_address": "12 MG Road, Bengaluru",
            "delivery_mobile": "9876543210",
            "name_missing": False,
            "address_missing": False,
            "mobile_missing": False,
            "requires_high_value_confirmation": False,
        }
    )
    tool4 = ag._make_mcp_tool(
        mcp_mock,
        "preview_order",
        "Preview order.",
        {"type": "object", "properties": {}},
        [],
        [],
        user=real_user,
    )
    res_ok = json.loads(await tool4.ainvoke({}))
    assert res_ok["delivery_name"] == "Priya Verma"
    assert res_ok["name_missing"] is False
    mcp_mock.call_tool.assert_awaited_once()


@pytest.mark.asyncio
async def test_save_contact_name_validation_and_preview_response():
    import json

    from fastapi import HTTPException

    from app.models.cart import CartItem
    from app.models.order import OrderConfirmation
    from app.models.restaurant import Dish, Restaurant
    from app.services import agent_service as ag
    from app.services import order_service

    user = User(
        id=976,
        email="name976@eval.local",
        hashed_password="h",
        name="Guest",
        city="Bengaluru",
        diet="veg",
        allergens=[],
        budget=1000,
        address="12 MG Road, Bengaluru",
        mobile="9876543210",
    )

    class _NameDB:
        async def get(self, model, pk):
            return user

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    contact_tool = ag._make_save_contact_tool(_NameDB(), user, [], [])

    for bad_name in ("A", "1234", "Rohan@1", "Guest", "Eval User", "   "):
        bad_res = json.loads(
            await contact_tool.ainvoke({"name": bad_name, "address": "Should Not Save"})
        )
        assert bad_res["error"] == "INVALID_NAME"
        assert user.name == "Guest"
        assert user.address == "12 MG Road, Bengaluru"

    rest = Restaurant(
        id="R010",
        name="Test Kitchen",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.97,
        lng=77.59,
        rating=4.5,
        open_hours="09:00-23:00",
        is_open=True,
        price_band=2,
    )
    dish = Dish(
        id="D010",
        restaurant_id="R010",
        name="Dosa",
        veg_type="veg",
        jain_friendly=False,
        spice_level=1,
        allergens=[],
        price=120,
        prep_minutes=10,
        rating=4.5,
    )
    ci = CartItem(id=1, user_id=user.id, restaurant_id="R010", dish_id="D010", quantity=1)

    class _PrevDB:
        def __init__(self):
            self.added = []

        async def execute(self, stmt):
            return SimpleNamespace(all=lambda: [(ci, dish, rest)])

        def add(self, obj):
            self.added.append(obj)
            if isinstance(obj, OrderConfirmation):
                obj.id = obj.id or "cid-name"

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    # Name "Guest" -> preview_order and place_order BOTH blocked with NAME_MISSING
    prev_db = _PrevDB()
    with pytest.raises(HTTPException) as exc_guest:
        await order_service.preview_order(prev_db, user)
    assert exc_guest.value.status_code == 400
    assert exc_guest.value.detail == {
        "error": "NAME_MISSING",
        "message": "Ask user for full delivery name before preview.",
    }
    assert prev_db.added == []

    # Name empty -> preview_order and place_order BOTH blocked with NAME_MISSING
    user.name = ""
    with pytest.raises(HTTPException) as exc_empty_prev:
        await order_service.preview_order(prev_db, user)
    assert exc_empty_prev.value.detail["error"] == "NAME_MISSING"
    with pytest.raises(HTTPException) as exc_empty_place:
        await order_service.place_order(prev_db, user, "cid-name")
    assert exc_empty_place.value.status_code == 400
    assert exc_empty_place.value.detail == {
        "error": "NAME_MISSING",
        "message": "Ask user for full delivery name before preview.",
    }

    # Save valid name "Suraj Kumar" -> preview succeeds and delivery_name == "Suraj Kumar"
    ok_res = json.loads(await contact_tool.ainvoke({"name": "  Suraj   Kumar  "}))
    assert "name" in ok_res["saved"]
    assert user.name == "Suraj Kumar"

    prev_ok = await order_service.preview_order(prev_db, user)
    assert prev_ok.name_missing is False
    assert prev_ok.delivery_name == "Suraj Kumar"

    ev_data = ag._build_tool_event_data("preview_order", prev_ok.model_dump(), [])
    assert ev_data["delivery_name"] == "Suraj Kumar"
    assert ev_data["name_missing"] is False
    assert "confirmation_id" not in ev_data


@pytest.mark.asyncio
async def test_eval_token_name_defaults_guest_and_custom_name():
    from fastapi import HTTPException

    from app.models.cart import CartItem
    from app.models.order import OrderConfirmation
    from app.models.restaurant import Dish, Restaurant
    from app.routers.eval_token import DEFAULT_EVAL_NAME
    from app.services import order_service

    created_users: list[User] = []

    class _FakeEvalDB:
        def add(self, obj):
            created_users.append(obj)

        async def commit(self):
            pass

        async def refresh(self, obj):
            if obj.id is None:
                obj.id = 900 + len(created_users)

    async def _override_eval_db():
        yield _FakeEvalDB()

    app.dependency_overrides[get_db] = _override_eval_db
    try:
        with patch("app.routers.eval_token.hash_password", return_value="fake-hash"):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. No name -> default valid name (not Guest / Eval User)
                r_default = await client.post(
                    "/api/eval/token",
                    json={"city": "Bengaluru", "address": "12 MG Road", "mobile": "9876543210"},
                )
                assert r_default.status_code == 200

                # 2. Explicit Guest (demo frontend)
                r_guest = await client.post("/api/eval/token", json={"name": "Guest"})
                assert r_guest.status_code == 200

                # 3. Explicit real name
                r_named = await client.post(
                    "/api/eval/token",
                    json={"name": "  Priya   Verma  ", "city": "Bengaluru"},
                )
                assert r_named.status_code == 200

                # 4. Invalid name rejected with 422
                r_bad = await client.post("/api/eval/token", json={"name": "123"})
                assert r_bad.status_code == 422
    finally:
        app.dependency_overrides.clear()

    u_default, u_guest, u_named = created_users
    assert u_default.name == DEFAULT_EVAL_NAME
    assert u_guest.name == "Guest"
    assert u_named.name == "Priya Verma"

    rest = Restaurant(
        id="R010",
        name="Test Kitchen",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.97,
        lng=77.59,
        rating=4.5,
        open_hours="09:00-23:00",
        is_open=True,
        price_band=2,
    )
    dish = Dish(
        id="D010",
        restaurant_id="R010",
        name="Dosa",
        veg_type="veg",
        jain_friendly=False,
        spice_level=1,
        allergens=[],
        price=120,
        prep_minutes=10,
        rating=4.5,
    )

    def _prev_db_for(u: User):
        ci = CartItem(id=1, user_id=u.id, restaurant_id="R010", dish_id="D010", quantity=1)

        class _PrevDB:
            async def execute(self, stmt):
                return SimpleNamespace(all=lambda: [(ci, dish, rest)])

            def add(self, obj):
                if isinstance(obj, OrderConfirmation):
                    obj.id = obj.id or "cid-eval"

            async def commit(self):
                pass

            async def refresh(self, obj):
                pass

        return _PrevDB()

    # Eval token with no name -> preview succeeds with default valid delivery_name
    prev_default = await order_service.preview_order(_prev_db_for(u_default), u_default)
    assert prev_default.delivery_name == DEFAULT_EVAL_NAME
    assert prev_default.name_missing is False
    assert prev_default.delivery_address == "12 MG Road"
    assert prev_default.delivery_mobile == "9876543210"

    # Demo token with name="Guest" -> preview blocked NAME_MISSING
    with pytest.raises(HTTPException) as exc_guest:
        await order_service.preview_order(_prev_db_for(u_guest), u_guest)
    assert exc_guest.value.status_code == 400
    assert exc_guest.value.detail["error"] == "NAME_MISSING"

    # Eval token with name="Priya Verma" -> preview shows Priya Verma
    prev_named = await order_service.preview_order(_prev_db_for(u_named), u_named)
    assert prev_named.delivery_name == "Priya Verma"
    assert prev_named.name_missing is False


@pytest.mark.asyncio
async def test_mcp_authenticate_rejects_missing_and_invalid_token():
    from app.mcp_server import server as mcp_srv

    fake_session = AsyncMock()

    # Missing Authorization header
    with patch.object(mcp_srv, "get_http_headers", return_value={}):
        with pytest.raises(ToolError, match="Authentication required"):
            await mcp_srv._authenticate(fake_session)

    # Non-Bearer header
    with patch.object(mcp_srv, "get_http_headers", return_value={"authorization": "Basic abc123"}):
        with pytest.raises(ToolError, match="Authentication required"):
            await mcp_srv._authenticate(fake_session)

    # Invalid / expired JWT
    with patch.object(mcp_srv, "get_http_headers", return_value={"authorization": "Bearer not-a-real-jwt"}):
        with pytest.raises(ToolError, match="Authentication failed"):
            await mcp_srv._authenticate(fake_session)


@pytest.mark.asyncio
async def test_payment_method_default_cod_upi_and_invalid_rejected():
    from datetime import datetime, timedelta, timezone

    from fastapi import HTTPException
    from pydantic import ValidationError

    from app.models.cart import CartItem
    from app.models.order import Order, OrderConfirmation
    from app.models.restaurant import Dish, Restaurant
    from app.schemas.order import PlaceOrderRequest, PreviewRequest
    from app.services import agent_service as ag
    from app.services import order_service

    # Schema defaults & validation
    assert PreviewRequest().payment_method == "cod"
    assert PlaceOrderRequest(confirmation_id="c1").payment_method == "cod"
    assert PlaceOrderRequest(confirmation_id="c1", payment_method="UPI").payment_method == "upi"
    with pytest.raises(ValidationError):
        PlaceOrderRequest(confirmation_id="c1", payment_method="crypto")

    user = _make_user(985)
    user.name = "Aarav Sharma"
    user.address = "12 MG Road"
    user.mobile = "9876543210"
    rest = Restaurant(
        id="R010",
        name="Test Kitchen",
        city="Bengaluru",
        cuisine="South Indian",
        description="Fresh.",
        lat=12.97,
        lng=77.59,
        rating=4.5,
        open_hours="09:00-23:00",
        is_open=True,
        price_band=2,
    )
    dish = Dish(
        id="D010",
        restaurant_id="R010",
        name="Dosa",
        veg_type="veg",
        jain_friendly=False,
        spice_level=1,
        allergens=[],
        price=150,
        prep_minutes=10,
        rating=4.5,
    )
    ci = CartItem(id=1, user_id=user.id, restaurant_id="R010", dish_id="D010", quantity=2)
    confs: dict[str, OrderConfirmation] = {}
    placed_orders: list[Order] = []

    class _PayDB:
        async def execute(self, stmt):
            sql = str(stmt)
            if "FROM order_confirmations" in sql:
                return SimpleNamespace(scalar_one_or_none=lambda: confs.get("cid-pay"))
            if "FROM cart_items" in sql:
                return SimpleNamespace(all=lambda: [(ci, dish, rest)])
            return SimpleNamespace(all=lambda: [], scalars=lambda: SimpleNamespace(all=lambda: []))

        async def scalar(self, stmt):
            return None

        def add(self, obj):
            if isinstance(obj, OrderConfirmation):
                obj.id = "cid-pay"
                confs[obj.id] = obj
            elif isinstance(obj, Order):
                obj.id = len(placed_orders) + 1
                placed_orders.append(obj)

        async def flush(self):
            pass

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    db = _PayDB()

    # Invalid payment method rejected in service (for MCP / direct callers)
    with pytest.raises(HTTPException) as exc_bad:
        await order_service.preview_order(db, user, payment_method="card")
    assert exc_bad.value.status_code == 400
    assert exc_bad.value.detail["error"] == "INVALID_PAYMENT_METHOD"

    # Default cod works without specifying payment_method
    prev_cod = await order_service.preview_order(db, user)
    assert prev_cod.payment_method == "cod"
    placed_cod = await order_service.place_order(db, user, prev_cod.confirmation_id)
    assert placed_cod.payment_method == "cod"

    # UPI preview + place saved and shown in OrderOut and SSE preview event
    prev_upi = await order_service.preview_order(db, user, payment_method="upi")
    assert prev_upi.payment_method == "upi"
    ev_data = ag._build_tool_event_data("preview_order", prev_upi.model_dump(), [])
    assert ev_data["payment_method"] == "upi"

    confs["cid-pay"].used_at = None
    confs["cid-pay"].expires_at = datetime.now(timezone.utc) + timedelta(minutes=5)
    placed_upi = await order_service.place_order(
        db,
        user,
        prev_upi.confirmation_id,
        payment_method="upi",
    )
    assert placed_upi.payment_method == "upi"

    # Refund line matches payment method
    assert order_service.build_refund_message("cod", 300) == "Koi payment nahi kata tha."
    assert order_service.build_refund_message("upi", 300) == "Rs 300 refund 2-3 din me aa jayega (simulated)."

    # Invalid payment method rejected in place_order too
    with pytest.raises(HTTPException) as exc_bad_place:
        await order_service.place_order(db, user, "cid-pay", payment_method="bitcoin")
    assert exc_bad_place.value.detail["error"] == "INVALID_PAYMENT_METHOD"


@pytest.mark.asyncio
async def test_voice_transcribe_auth_size_and_roman_output(monkeypatch):
    from app.config import settings
    from app.services import voice_service
    from app.services.rate_limit import voice_transcribe_user_limiter

    voice_transcribe_user_limiter.clear()
    transport = httpx.ASGITransport(app=app)

    async def _noop_db():
        yield AsyncMock()

    app.dependency_overrides[get_db] = _noop_db
    try:
        # 1. Unauthenticated request rejected
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r_unauth = await client.post(
                "/api/voice/transcribe",
                files={"audio": ("clip.webm", b"abc", "audio/webm")},
            )
            assert r_unauth.status_code == 401
    finally:
        app.dependency_overrides.clear()

    user = _make_user(990)

    async def _override_user():
        return user

    app.dependency_overrides[get_db] = _noop_db
    app.dependency_overrides[get_current_user] = _override_user
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 2. Empty upload rejected
            r_empty = await client.post(
                "/api/voice/transcribe",
                files={"audio": ("clip.webm", b"", "audio/webm")},
            )
            assert r_empty.status_code == 400

            # 3. Oversized upload rejected
            r_big = await client.post(
                "/api/voice/transcribe",
                files={"audio": ("clip.webm", b"x" * (voice_service.MAX_AUDIO_BYTES + 10), "audio/webm")},
            )
            assert r_big.status_code == 413

            # 4. Duration > 15s rejected
            r_dur = await client.post(
                "/api/voice/transcribe",
                files={"audio": ("clip.webm", b"abc123", "audio/webm")},
                data={"duration_seconds": "18.0"},
            )
            assert r_dur.status_code == 400

            # 5. Missing GROQ_API_KEY returns 503
            monkeypatch.setattr(settings, "GROQ_API_KEY", None)
            r_nokey = await client.post(
                "/api/voice/transcribe",
                files={"audio": ("clip.webm", b"abc123", "audio/webm")},
            )
            assert r_nokey.status_code == 503

            # 6. Mocked Groq Whisper response transliterates Devanagari to Roman & returns {"text": ...} only
            monkeypatch.setattr(settings, "GROQ_API_KEY", "test-groq-key-not-real")
            captured_req: dict[str, Any] = {}

            class _FakeResp:
                status_code = 200

                def json(self):
                    return {"text": "पाव भाजी मुंबई 2 Suraj Kumar"}

            class _FakeClient:
                async def post(self, url, headers=None, data=None, files=None, timeout=None):
                    captured_req["url"] = url
                    captured_req["model"] = data.get("model")
                    captured_req["language"] = data.get("language")
                    captured_req["prompt"] = data.get("prompt")
                    return _FakeResp()

            roman = await voice_service.transcribe_audio_bytes(
                b"abc123",
                http_client=_FakeClient(),
            )
            assert roman == "pav bhaji Mumbai 2 Suraj Kumar"
            assert captured_req["model"] == "whisper-large-v3-turbo"
            assert captured_req["language"] == "hi"
            assert "Pav Bhaji" in captured_req["prompt"]
            assert "Bengaluru" in captured_req["prompt"]

            with patch(
                "app.routers.voice.transcribe_audio_bytes",
                new=AsyncMock(return_value="Suraj Kumar"),
            ):
                r_ok = await client.post(
                    "/api/voice/transcribe",
                    files={"audio": ("clip.webm", b"abc123", "audio/webm")},
                    data={"duration_seconds": "4.2"},
                )
                assert r_ok.status_code == 200
                assert r_ok.json() == {"text": "Suraj Kumar"}

            # 7. Groq timeout returns 504 so frontend falls back to Web Speech
            class _TimeoutClient:
                async def post(self, *args, **kwargs):
                    raise httpx.ReadTimeout("timeout")

            from fastapi import HTTPException

            with pytest.raises(HTTPException) as exc_to:
                await voice_service.transcribe_audio_bytes(
                    b"abc123",
                    http_client=_TimeoutClient(),
                )
            assert exc_to.value.status_code == 504
    finally:
        app.dependency_overrides.clear()
        voice_transcribe_user_limiter.clear()


def test_payment_selected_flag_and_voice_name_readback():
    from app.services import agent_service as ag

    payload = {
        "restaurant_id": "R010",
        "restaurant_name": "Test Kitchen",
        "items": [],
        "total": 200,
        "eta_minutes": 20,
        "delivery_name": "Suraj Kumar",
        "delivery_address": "12 MG Road",
        "delivery_mobile": "9876543210",
        "payment_method": "cod",
        "name_missing": False,
        "address_missing": False,
        "mobile_missing": False,
        "requires_high_value_confirmation": False,
    }
    ev_unselected = ag._build_tool_event_data("preview_order", payload, [])
    assert ev_unselected["payment_selected"] is False

    ev_selected = ag._build_tool_event_data(
        "preview_order",
        {**payload, "payment_method": "upi"},
        [],
        payment_selected=True,
    )
    assert ev_selected["payment_selected"] is True
    assert ev_selected["payment_method"] == "upi"

    user = _make_user(991)
    ctx_typed = ag._format_user_context(user, via_voice=False)
    ctx_voice = ag._format_user_context(user, via_voice=True)
    assert "Input source: voice" not in ctx_typed
    assert "Input source: voice" in ctx_voice

    assert "How would you like to pay, Cash on Delivery or UPI?" in ag.GENIE_SYSTEM_PROMPT
    assert "Payment kaise karoge, Cash on Delivery ya UPI?" in ag.GENIE_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_search_restaurants_sorted_by_distance_ascending():
    from app.models.restaurant import Restaurant
    from app.services import restaurant_service

    # Mumbai center is (19.0760, 72.8777)
    r_far = Restaurant(
        id="R001",
        name="Far High Rated",
        city="Mumbai",
        cuisine="South Indian",
        description="Far.",
        lat=19.20,
        lng=72.95,
        rating=4.9,
        open_hours="09:00-23:00",
        is_open=True,
        price_band=2,
    )
    r_mid = Restaurant(
        id="R002",
        name="Mid Place",
        city="Mumbai",
        cuisine="South Indian",
        description="Mid.",
        lat=19.12,
        lng=72.90,
        rating=4.5,
        open_hours="09:00-23:00",
        is_open=True,
        price_band=2,
    )
    r_near = Restaurant(
        id="R003",
        name="Nearest Spot",
        city="Mumbai",
        cuisine="South Indian",
        description="Near.",
        lat=19.08,
        lng=72.88,
        rating=4.1,
        open_hours="09:00-23:00",
        is_open=True,
        price_band=1,
    )

    class _DistDB:
        async def execute(self, stmt):
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: [r_far, r_mid, r_near]))

    ordered = await restaurant_service.search_restaurants(
        _DistDB(),
        city="Mumbai",
        cuisine="South Indian",
        limit=3,
    )
    assert [r.id for r in ordered] == ["R003", "R002", "R001"]
    dists = [restaurant_service.compute_distance_km(r, "Mumbai") for r in ordered]
    assert dists == sorted(dists)


@pytest.mark.asyncio
async def test_search_dishes_includes_restaurant_context_fields_and_prompt_rules():
    from app.models.restaurant import Dish, Restaurant
    from app.services import agent_service as ag
    from app.services import restaurant_service

    rest = Restaurant(
        id="R050",
        name="Udupi Palace",
        city="Mumbai",
        cuisine="South Indian",
        description="Authentic.",
        lat=19.09,
        lng=72.88,
        rating=4.6,
        open_hours="08:00-22:00",
        is_open=True,
        price_band=2,
    )
    dish = Dish(
        id="D0500",
        restaurant_id="R050",
        name="Masala Dosa",
        veg_type="veg",
        jain_friendly=True,
        spice_level=1,
        allergens=[],
        price=140,
        prep_minutes=12,
        rating=4.7,
    )

    class _DishDB:
        async def execute(self, stmt):
            return SimpleNamespace(all=lambda: [(dish, rest)])

    results = await restaurant_service.search_dishes(
        _DishDB(),
        city="Mumbai",
        query="dosa",
        limit=5,
    )
    assert len(results) == 1
    row = results[0]
    assert row["restaurant_name"] == "Udupi Palace"
    assert row["restaurant_city"] == "Mumbai"
    assert row["restaurant_rating"] == 4.6
    assert isinstance(row["distance_km"], float)
    assert isinstance(row["eta_minutes"], int)

    ev_data = ag._build_tool_event_data("search_dishes", results, [])
    assert ev_data[0]["restaurant_name"] == "Udupi Palace"
    assert ev_data[0]["restaurant_rating"] == 4.6
    assert ev_data[0]["distance_km"] == row["distance_km"]
    assert ev_data[0]["eta_minutes"] == row["eta_minutes"]

    assert "search_restaurants(cuisine=..., limit=5)" in ag.GENIE_SYSTEM_PROMPT
    assert "Konsa restaurant chunein?" in ag.GENIE_SYSTEM_PROMPT
    assert "sabse nazdeek" in ag.GENIE_SYSTEM_PROMPT
    assert "restaurant name, distance km, ETA min, and rating" in ag.GENIE_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_usual_order_suggestion_guardrails_and_no_autoadd():
    import json
    from datetime import datetime, timedelta, timezone

    from app.models.order import Order, OrderItem
    from app.models.restaurant import Dish, Restaurant
    from app.services import agent_service as ag
    from app.services import order_service

    now = datetime.now(timezone.utc)
    past_delivered = now - timedelta(hours=2)

    r_open = Restaurant(
        id="R010", name="Spice Point", city="Mumbai", cuisine="Street Food",
        description="Good.", lat=19.08, lng=72.88, rating=4.5,
        open_hours="09:00-23:00", is_open=True, price_band=1,
    )
    r_closed = Restaurant(
        id="R011", name="Closed Cafe", city="Mumbai", cuisine="Street Food",
        description="Closed.", lat=19.08, lng=72.88, rating=4.6,
        open_hours="09:00-23:00", is_open=False, price_band=1,
    )
    d_pav_bhaji = Dish(
        id="D100", restaurant_id="R010", name="Pav Bhaji", veg_type="veg",
        jain_friendly=False, spice_level=2, allergens=["dairy"], price=140,
        prep_minutes=12, rating=4.6,
    )
    d_dosa = Dish(
        id="D101", restaurant_id="R010", name="Masala Dosa", veg_type="veg",
        jain_friendly=False, spice_level=1, allergens=[], price=120,
        prep_minutes=10, rating=4.5,
    )
    d_closed = Dish(
        id="D102", restaurant_id="R011", name="Closed Samosa", veg_type="veg",
        jain_friendly=False, spice_level=1, allergens=[], price=80,
        prep_minutes=10, rating=4.7,
    )

    def _row(oid, uid, status, placed_at, dish, rest, qty=1):
        o = Order(
            id=oid, order_code=f"TG-U{oid:05d}", user_id=uid,
            restaurant_id=rest.id, status=status, total=int(dish.price) * qty,
            eta_minutes=20, placed_at=placed_at,
        )
        oi = OrderItem(
            id=oid, order_id=oid, dish_id=dish.id, dish_name=dish.name,
            unit_price=int(dish.price), quantity=qty, line_total=int(dish.price) * qty,
        )
        return (o, oi, dish, rest)

    all_rows = [
        # Closed restaurant ordered 3 times (must be skipped!)
        _row(1, 500, "DELIVERED", past_delivered, d_closed, r_closed),
        _row(2, 500, "DELIVERED", past_delivered, d_closed, r_closed),
        _row(3, 500, "DELIVERED", past_delivered, d_closed, r_closed),
        # Pav Bhaji (dairy) ordered 2 times
        _row(4, 500, "DELIVERED", past_delivered, d_pav_bhaji, r_open),
        _row(5, 500, "DELIVERED", past_delivered, d_pav_bhaji, r_open),
        # Masala Dosa (no allergens) ordered 1 time
        _row(6, 500, "DELIVERED", past_delivered, d_dosa, r_open),
        # Cancelled / other user orders (must never leak!)
        _row(7, 500, "CANCELLED", past_delivered, d_dosa, r_open),
        _row(8, 999, "DELIVERED", past_delivered, d_pav_bhaji, r_open),
    ]

    class _UsualDB:
        def __init__(self, target_uid):
            self.target_uid = target_uid

        async def execute(self, stmt):
            filtered = [r for r in all_rows if r[0].user_id == self.target_uid and r[0].status != "CANCELLED"]
            return SimpleNamespace(all=lambda: filtered)

    # 1. Repeat user -> gets Pav Bhaji (most frequent safe open dish; closed cafe skipped!)
    repeat_user = User(
        id=500, email="u500@example.com", hashed_password="h", name="Suraj",
        city="Mumbai", diet="veg", allergens=[], budget=500,
    )
    sug = await order_service.get_usual_order_suggestion(_UsualDB(500), repeat_user, now=now)
    assert sug is not None
    assert sug["dish_name"] == "Pav Bhaji"
    assert sug["restaurant_name"] == "Spice Point"
    assert sug["price"] == 140
    assert sug["times_ordered"] == 2

    # 2. Same user adds dairy allergy -> Pav Bhaji skipped, falls back to Masala Dosa!
    repeat_user.allergens = ["dairy"]
    sug_safe = await order_service.get_usual_order_suggestion(_UsualDB(500), repeat_user, now=now)
    assert sug_safe is not None
    assert sug_safe["dish_name"] == "Masala Dosa"

    # 3. Budget lowered below Rs 120 -> nothing suggested
    repeat_user.budget = 100
    assert await order_service.get_usual_order_suggestion(_UsualDB(500), repeat_user, now=now) is None

    # 4. City mismatch (Pune) -> Mumbai dish never suggested
    repeat_user.budget = 500
    repeat_user.allergens = []
    repeat_user.city = "Pune"
    assert await order_service.get_usual_order_suggestion(_UsualDB(500), repeat_user, now=now) is None

    # 5. New user (no history) -> returns None; user 999's orders never leak
    new_user = User(
        id=501, email="new@example.com", hashed_password="h", name="New",
        city="Mumbai", diet="veg", allergens=[], budget=500,
    )
    assert await order_service.get_usual_order_suggestion(_UsualDB(501), new_user, now=now) is None

    # 6. Agent tool wrapper never auto-adds and enforces CITY_NOT_SET for demo users
    demo_user = User(
        id=502, email="demo@example.com", hashed_password="h", name="Guest",
        city=None, diet=None, allergens=[], budget=None,
    )
    demo_tool = ag._make_get_usual_order_tool(_UsualDB(502), demo_user, [], [])
    demo_res = json.loads(await demo_tool.ainvoke({}))
    assert demo_res["error"] == "CITY_NOT_SET"

    repeat_user.city = "Mumbai"
    usual_tool = ag._make_get_usual_order_tool(_UsualDB(500), repeat_user, [], [])
    usual_res = json.loads(await usual_tool.ainvoke({}))
    assert usual_res["has_usual"] is True
    assert usual_res["auto_added"] is False
    assert usual_res["suggestion"]["dish_name"] == "Pav Bhaji"

    assert "my usual" in ag.GENIE_SYSTEM_PROMPT
    assert "wahi wala" in ag.GENIE_SYSTEM_PROMPT
    assert "NEVER auto-add" in ag.GENIE_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_update_delivery_address_stages_isolation_and_validation():
    import json
    from datetime import datetime, timedelta, timezone

    from fastapi import HTTPException

    from app.models.order import Order
    from app.models.restaurant import Restaurant
    from app.services import agent_service as ag
    from app.services import order_service, voice_service

    now = datetime.now(timezone.utc)
    owner = User(
        id=601, email="owner@example.com", hashed_password="h", name="Suraj Kumar",
        city="Mumbai", diet="veg", allergens=[], budget=500,
        address="Old Saved Profile Address, Mumbai", mobile="9876543210",
    )
    other = User(
        id=602, email="other@example.com", hashed_password="h", name="Other User",
        city="Mumbai", diet="veg", allergens=[], budget=500,
        address="Other Addr", mobile="9876543211",
    )
    rest = Restaurant(
        id="R010", name="Spice Point", city="Mumbai", cuisine="Street Food",
        description="Good.", lat=19.08, lng=72.88, rating=4.5,
        open_hours="09:00-23:00", is_open=True, price_band=1,
    )
    orders_map = {
        "TG-AD0001": Order(
            id=1, order_code="TG-AD0001", user_id=owner.id, restaurant_id="R010",
            status="PLACED", total=200, eta_minutes=20,
            delivery_address="Flat 401, Old Nagar, Mumbai",
            placed_at=now - timedelta(seconds=5),
        ),
        "TG-AD0002": Order(
            id=2, order_code="TG-AD0002", user_id=owner.id, restaurant_id="R010",
            status="PLACED", total=200, eta_minutes=20,
            delivery_address="Flat 401, Old Nagar, Mumbai",
            placed_at=now - timedelta(seconds=90),  # 30% -> PREPARING
        ),
        "TG-AD0003": Order(
            id=3, order_code="TG-AD0003", user_id=owner.id, restaurant_id="R010",
            status="PLACED", total=200, eta_minutes=20,
            delivery_address="Flat 401, Old Nagar, Mumbai",
            placed_at=now - timedelta(seconds=210),  # 70% -> OUT_FOR_DELIVERY
        ),
        "TG-AD0004": Order(
            id=4, order_code="TG-AD0004", user_id=owner.id, restaurant_id="R010",
            status="PLACED", total=200, eta_minutes=20,
            delivery_address="Flat 401, Old Nagar, Mumbai",
            placed_at=now - timedelta(seconds=360),  # 120% -> DELIVERED
        ),
        "TG-AD0005": Order(
            id=5, order_code="TG-AD0005", user_id=owner.id, restaurant_id="R010",
            status="CANCELLED", total=200, eta_minutes=20,
            delivery_address="Flat 401, Old Nagar, Mumbai",
            placed_at=now - timedelta(seconds=10),
        ),
    }

    class _AddrDB:
        async def execute(self, stmt):
            sql = str(stmt)
            if "FROM order_items" in sql:
                return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []))
            params = stmt.compile().params
            code = next((str(v).upper() for v in params.values() if isinstance(v, str)), "")
            return SimpleNamespace(scalar_one_or_none=lambda: orders_map.get(code))

        async def get(self, model, pk):
            if getattr(model, "__name__", "") == "Restaurant":
                return rest
            return None

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    db = _AddrDB()

    # 1. Succeeds in PLACED; profile address untouched; returns old + new address
    res_placed = await order_service.update_delivery_address(
        db, owner, "TG-AD0001", "Flat 502, Shanti Nagar, Near Metro, Mumbai", now=now
    )
    assert res_placed["old_address"] == "Flat 401, Old Nagar, Mumbai"
    assert res_placed["new_address"] == "Flat 502, Shanti Nagar, Near Metro, Mumbai"
    assert res_placed["profile_address_updated"] is False
    assert owner.address == "Old Saved Profile Address, Mumbai"
    assert res_placed["order"]["delivery_address"] == "Flat 502, Shanti Nagar, Near Metro, Mumbai"

    # 2. Succeeds in PREPARING
    res_prep = await order_service.update_delivery_address(
        db, owner, "TG-AD0002", "House 12, MG Road, Opposite Park, Mumbai", now=now
    )
    assert res_prep["status"] == "PREPARING"
    assert orders_map["TG-AD0002"].delivery_address == "House 12, MG Road, Opposite Park, Mumbai"

    # 3. Refused in OUT_FOR_DELIVERY, DELIVERED, CANCELLED
    for code, expected_stage in (
        ("TG-AD0003", "out_for_delivery"),
        ("TG-AD0004", "delivered"),
        ("TG-AD0005", "cancelled"),
    ):
        with pytest.raises(HTTPException) as exc:
            await order_service.update_delivery_address(
                db, owner, code, "Flat 999, New Tower, Near Mall, Mumbai", now=now
            )
        assert exc.value.status_code == 400
        assert exc.value.detail["error"] == "ADDRESS_CHANGE_NOT_ALLOWED"
        assert exc.value.detail["stage"] == expected_stage
        assert orders_map[code].delivery_address == "Flat 401, Old Nagar, Mumbai"

    # 4. Other user's order refused (403)
    with pytest.raises(HTTPException) as exc_other:
        await order_service.update_delivery_address(
            db, other, "TG-AD0001", "Flat 999, New Tower, Near Mall, Mumbai", now=now
        )
    assert exc_other.value.status_code == 403

    # 5. Vague addresses rejected via agent tool wrapper
    addr_tool = ag._make_update_delivery_address_tool(db, owner, [], [])
    for vague in ("ghar", "home", "my home", "", "abc"):
        bad = json.loads(await addr_tool.ainvoke({"order_id": "TG-AD0001", "new_address": vague}))
        assert bad["error"] == "INVALID_ADDRESS"

    # 6. Whisper prompt includes Indian address terms & digits; system prompt has read-back rule
    for word in ("flat", "house", "road", "nagar", "chowk", "near", "opposite", "landmark", "0 1 2 3 4 5 6 7 8 9"):
        assert word in voice_service.WHISPER_PROMPT_HINT
    assert "flat 402 nahi, 502" in ag.GENIE_SYSTEM_PROMPT
    assert "never save on first hearing when from voice" in ag.GENIE_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_phase42_session_gates_city_budget_payment_and_spoken_words():
    import json

    from app.services import agent_service as ag

    ag.clear_session_gates()
    gate = ag.get_session_gate("user:700:session:s1")
    user = User(
        id=700, email="p42@example.com", hashed_password="h", name="Suraj Kumar",
        city="Mumbai", diet="veg", allergens=[], budget=None,
        address="Flat 502, Shanti Nagar, Near Metro, Mumbai", mobile="9876543210",
    )

    class _GateDB:
        async def get(self, model, pk):
            return user

        async def execute(self, stmt):
            return SimpleNamespace(all=lambda: [], scalars=lambda: SimpleNamespace(all=lambda: []))

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    mcp_mock = AsyncMock()
    mcp_mock.call_tool = AsyncMock(
        return_value=_FakeCallResult(
            {
                "confirmation_id": "cid-42",
                "restaurant_id": "R010",
                "restaurant_name": "Spice Point",
                "items": [],
                "total": 300,
                "eta_minutes": 25,
                "delivery_name": "Suraj Kumar",
                "delivery_address": user.address,
                "delivery_mobile": user.mobile,
                "payment_method": "upi",
                "name_missing": False,
                "address_missing": False,
                "mobile_missing": False,
                "requires_high_value_confirmation": False,
            }
        )
    )

    search_tool = ag._make_mcp_tool(
        mcp_mock, "search_restaurants", "Search.",
        {"type": "object", "properties": {"cuisine": {"type": "string"}}},
        [], [], user=user, session_gate=gate,
    )
    dishes_tool = ag._make_search_dishes_tool(
        _GateDB(), user, [], [], session_gate=gate,
    )
    preview_tool = ag._make_mcp_tool(
        mcp_mock, "preview_order", "Preview.",
        {"type": "object", "properties": {"payment_method": {"type": "string"}}},
        [], [], user=user, session_gate=gate,
    )
    save_city_tool = ag._make_save_city_tool(_GateDB(), user, [], [], session_gate=gate)
    save_budget_tool = ag._make_save_budget_tool(_GateDB(), user, [], [], session_gate=gate)

    # 1. Search blocked before city confirmed (even with saved city Mumbai)
    r_sc = json.loads(await search_tool.ainvoke({"cuisine": "South Indian"}))
    assert r_sc["error"] == "CITY_NOT_CONFIRMED"
    r_sd = json.loads(await dishes_tool.ainvoke({"query": "dosa"}))
    assert r_sd["error"] == "CITY_NOT_CONFIRMED"
    # Preview blocked on city first
    r_p1 = json.loads(await preview_tool.ainvoke({}))
    assert r_p1["error"] == "CITY_NOT_CONFIRMED"
    mcp_mock.call_tool.assert_not_called()

    # 2. Confirm city -> preview now blocked on BUDGET_NOT_DECIDED (never auto-set)
    await save_city_tool.ainvoke({"city": "Mumbai"})
    assert gate["city_confirmed"] is True
    r_p2 = json.loads(await preview_tool.ainvoke({}))
    assert r_p2["error"] == "BUDGET_NOT_DECIDED"
    assert user.budget is None

    # 3. Explicit "No limit" decision unlocks budget gate -> preview now blocked on PAYMENT_NOT_CHOSEN
    await save_budget_tool.ainvoke({})
    assert gate["budget_decided"] is True
    assert gate["budget_no_limit"] is True
    r_p3 = json.loads(await preview_tool.ainvoke({}))
    assert r_p3["error"] == "PAYMENT_NOT_CHOSEN"
    mcp_mock.call_tool.assert_not_called()

    # 4. Model inventing payment_method="cod" before user chooses is still blocked;
    # explicit user choice unlocks preview_order and enforces that method only.
    r_p3_cod = json.loads(await preview_tool.ainvoke({"payment_method": "cod"}))
    assert r_p3_cod["error"] == "PAYMENT_NOT_CHOSEN"
    assert gate["payment_method"] is None
    mcp_mock.call_tool.assert_not_called()

    assert ag.record_explicit_payment_choice(gate, "I will pay with UPI") == "upi"
    # Details confirmation gate blocks preview until read-back + explicit yes
    r_p3_det = json.loads(await preview_tool.ainvoke({"payment_method": "cod"}))
    assert r_p3_det["error"] == "DETAILS_NOT_CONFIRMED"
    mcp_mock.call_tool.assert_not_called()

    assert ag.mark_details_readback_if_present(
        gate, user, f"Confirming delivery to {user.name}, {user.mobile}, {user.address}?"
    ) is True
    assert ag.record_details_confirmation(gate, "yes, correct") is True

    r_p4 = json.loads(await preview_tool.ainvoke({"payment_method": "cod"}))
    assert gate["payment_method"] == "upi"
    assert r_p4["payment_method"] == "upi"
    mcp_mock.call_tool.assert_awaited_once()
    assert mcp_mock.call_tool.await_args.args[1]["payment_method"] == "upi"

    # 5. Spoken English number words (NEVER says "rupees" / Rs / ₹)
    assert ag.number_to_english_words(300) == "three hundred"
    assert ag.number_to_english_words(500) == "five hundred"
    assert ag.number_to_english_words(1000) == "one thousand"
    assert ag.number_to_english_words("1.2") == "one point two"
    cleaned_speech = ag._clean_for_speech("Budget ₹300, Rs 500 ya 1000? Distance 1.2 km, ETA 25 min.", strip_eta=False)
    assert "three hundred" in cleaned_speech
    assert "five hundred" in cleaned_speech
    assert "one point two kilometre" in cleaned_speech
    assert "twenty five minute" in cleaned_speech
    assert "rupee" not in cleaned_speech.lower()
    assert "₹" not in cleaned_speech

    preview_spoken = ag.build_spoken_summary(
        "Your bill is ready.",
        [("preview_order", {"total": 576}, False)],
    )
    assert "five hundred seventy six" in preview_spoken
    assert "rupee" not in preview_spoken.lower()

    rest_spoken = ag.build_spoken_summary(
        "Which restaurant?",
        [
            (
                "search_restaurants",
                [
                    {"name": "Spice Point", "distance_km": 1.2, "eta_minutes": 25},
                    {"name": "Udupi Hub", "distance_km": 2.4, "eta_minutes": 30},
                ],
                False,
            )
        ],
    )
    assert "Spice Point" in rest_spoken
    assert "one point two kilometre" in rest_spoken
    assert "twenty five minute" in rest_spoken

    # 6. Prompt gates present
    assert "Aur kuch mangana hai?" in ag.GENIE_SYSTEM_PROMPT
    assert "Aapka budget kitna rakhen?" in ag.GENIE_SYSTEM_PROMPT
    assert "NEVER infer or auto-set budget" in ag.GENIE_SYSTEM_PROMPT
    assert "items, quantities, total, delivery address, name, mobile, and payment method" in ag.GENIE_SYSTEM_PROMPT
    ag.clear_session_gates()


def test_phase43_hindi_devanagari_and_digit_amounts_spoken_english():
    from app.services import agent_service as ag

    # Roman Hinglish amount phrases
    assert ag._clean_for_speech("teen sau rupaye") == "three hundred"
    assert ag._clean_for_speech("ek hazaar paanch sau") == "one thousand five hundred"
    assert ag._clean_for_speech("do sau pachas, chaar sau, chhe sau, saat sau, aath sau, nau sau") == (
        "two hundred fifty, four hundred, six hundred, seven hundred, eight hundred, nine hundred"
    )
    assert ag._clean_for_speech("do hazaar") == "two thousand"
    assert ag._clean_for_speech("pachas, saath, sattar, assi, nabbe") == (
        "fifty, sixty, seventy, eighty, ninety"
    )
    # "ke saath" (meaning "with") must NOT be corrupted to "ke sixty"
    assert "ke saath" in ag._clean_for_speech("raita ke saath")

    # Devanagari forms & digits
    assert ag._clean_for_speech("तीन सौ रुपये") == "three hundred"
    assert ag._clean_for_speech("पाँच सौ") == "five hundred"
    assert ag._clean_for_speech("एक हज़ार रुपये") == "one thousand"

    # Digit amounts
    assert ag._clean_for_speech("₹476") == "four hundred seventy six"
    assert "rupee" not in ag._clean_for_speech("Total Rs 350 rupaye ₹476").lower()

    # Screen text stays untouched while spoken summary converts to English words
    screen = "Total bill ₹476 hai. Budget teen sau ya ₹500?"
    spoken = ag.build_spoken_summary(screen)
    assert "₹476" in screen
    assert "four hundred seventy six" in spoken
    assert "three hundred" in spoken
    assert "five hundred" in spoken
    assert "rupee" not in spoken.lower()
    assert "₹" not in spoken

    # Prompt instructs digits with ₹ on screen, never Hindi number words for money
    assert "ALWAYS write every amount in digits with ₹" in ag.GENIE_SYSTEM_PROMPT
    assert "teen sau" in ag.GENIE_SYSTEM_PROMPT


def test_phase44_mobile_order_code_pin_spoken_digit_by_digit():
    from app.services import agent_service as ag

    # Plain 10-digit mobile spoken digit-by-digit with pause after first 5
    plain = ag._clean_for_speech("Mobile 8654322222")
    assert "eight six five four three, two two two two two" in plain
    assert "lakh" not in plain.lower()
    assert "thousand" not in plain.lower()

    # Spaced 5+5 mobile form
    spaced = ag._clean_for_speech("Number 86543 22222")
    assert "eight six five four three, two two two two two" in spaced

    # +91 mobile form
    plus91 = ag._clean_for_speech("Call +91 98765 43210")
    assert "plus nine one, nine eight seven six five, four three two one zero" in plus91

    # Order code & PIN spoken digit-by-digit
    code_spoken = ag._clean_for_speech("Order TG-482910 PIN 400001")
    assert "T G, four eight two nine one zero" in code_spoken
    assert "four zero zero zero zero one" in code_spoken

    # Amounts still counted English words (Phase 43 unbroken)
    mixed = "Total ₹476, mobile 8654322222"
    mixed_spoken = ag._clean_for_speech(mixed)
    assert "four hundred seventy six" in mixed_spoken
    assert "eight six five four three, two two two two two" in mixed_spoken
    assert "rupee" not in mixed_spoken.lower()
    # Screen text untouched
    assert mixed == "Total ₹476, mobile 8654322222"

    # Prompt instructs plain digits for mobile
    assert "Write mobile numbers as plain digits" in ag.GENIE_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_search_dishes_did_you_mean_filters_unsafe_dishes():
    import json

    from app.services import agent_service as ag

    user = User(
        id=995,
        email="shellfish@example.com",
        hashed_password="h",
        name="Suraj",
        city="Chennai",
        diet="nonveg",
        allergens=["shellfish"],
        budget=500,
    )

    class _FuzzyDB:
        def __init__(self):
            self.calls = 0

        async def execute(self, stmt):
            self.calls += 1
            if self.calls == 1:
                # Main search_dishes returns 0 safe matches
                return SimpleNamespace(all=lambda: [])
            # Candidate rows for did_you_mean include unsafe Prawn Curry & safe Paneer Curry
            return SimpleNamespace(
                all=lambda: [
                    ("Prawn Curry", "nonveg", False, ["shellfish"]),
                    ("Prawn Curry (Large)", "nonveg", False, ["shellfish"]),
                    ("Paneer Curry", "veg", True, []),
                ]
            )

    tool = ag._make_search_dishes_tool(_FuzzyDB(), user, [], [])
    res = json.loads(await tool.ainvoke({"query": "prawn curry"}))
    # Unsafe shellfish dishes must NEVER appear in did_you_mean
    suggested = res.get("did_you_mean", []) if isinstance(res, dict) else []
    assert all("prawn" not in s.lower() for s in suggested)


@pytest.mark.asyncio
async def test_phase46_mcp_cart_diet_description_allergens_and_download_guard(tmp_path):
    import io
    import zipfile
    from pathlib import Path

    from fastapi import HTTPException

    from app.mcp_server import server as mcp_srv
    from app.models.cart import CartItem
    from app.models.restaurant import Dish, Restaurant
    from app.schemas.auth import ProfileUpdateRequest, SignupRequest
    from app.services import auth_service, cart_service, guardrail_service

    # 1. MCP restaurant schema removes raw description (injection surface)
    assert "description" not in mcp_srv.McpRestaurantOut.model_fields
    assert "description" not in mcp_srv.DishOut.model_fields if hasattr(mcp_srv, "DishOut") else True

    # 2. Diet validation normalization + 400 rejection + fail-closed guardrail
    assert guardrail_service.validate_diet_input("vegetarian") == "veg"
    assert guardrail_service.validate_diet_input("pure veg") == "veg"
    assert guardrail_service.validate_diet_input("non veg") == "nonveg"
    assert guardrail_service.validate_diet_input("non-veg") == "nonveg"
    assert guardrail_service.validate_diet_input("egg") == "eggetarian"
    with pytest.raises(ValueError):
        guardrail_service.validate_diet_input("keto")

    # Unknown stored diet fails CLOSED (blocks non-veg, allows veg)
    with pytest.raises(HTTPException) as exc_fc:
        guardrail_service.check_diet("mystery_diet", "nonveg", False)
    assert exc_fc.value.status_code == 400
    guardrail_service.check_diet("mystery_diet", "veg", False)

    # Signup, profile update, and eval token API reject unknown diet with HTTP 400
    class _StubDB:
        def add(self, obj):
            pass

        async def execute(self, stmt):
            return SimpleNamespace(scalar_one_or_none=lambda: None)

        async def commit(self):
            pass

        async def refresh(self, obj):
            obj.id = 999

    with patch("app.services.auth_service.hash_password", return_value="h"):
        with pytest.raises(HTTPException) as exc_su:
            await auth_service.create_user(
                _StubDB(),
                SignupRequest(email="bad@x.com", password="pw", name="Bad", diet="alien"),
            )
        assert exc_su.value.status_code == 400

        u_upd = _make_user(997)
        with pytest.raises(HTTPException) as exc_up:
            await auth_service.update_user_profile(
                _StubDB(),
                u_upd,
                ProfileUpdateRequest(diet="keto"),
            )
        assert exc_up.value.status_code == 400

    async def _ov_db():
        yield _StubDB()

    app.dependency_overrides[get_db] = _ov_db
    try:
        with patch("app.routers.eval_token.hash_password", return_value="h"):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r_bad = await client.post("/api/eval/token", json={"diet": "keto"})
                assert r_bad.status_code == 400
    finally:
        app.dependency_overrides.clear()

    # 3. Allergen synonyms normalize both sides & preserve unknown allergens
    for user_alg, dish_alg in (
        ("groundnut", "peanut"),
        ("peanuts", "peanut"),
        ("milk", "dairy"),
        ("curd", "dairy"),
        ("paneer", "dairy"),
        ("cheese", "dairy"),
        ("nuts", "tree_nut"),
        ("nuts", "peanut"),
        ("soya", "soy"),
        ("wheat", "gluten"),
        ("maida", "gluten"),
        ("prawn", "shellfish"),
        ("shrimp", "shellfish"),
        ("crab", "shellfish"),
        ("anda", "egg"),
        ("sesame", "sesame"),
    ):
        with pytest.raises(HTTPException):
            guardrail_service.check_allergens([user_alg], [dish_alg])

    norm_profile = guardrail_service.normalize_allergen_list(["groundnut", "nuts", "sesame"])
    assert "peanut" in norm_profile
    assert "tree_nut" in norm_profile
    assert "sesame" in norm_profile

    # 4. add_to_cart quantity=0 removes, negative rejected, replace_cart=true switches restaurants
    user = User(
        id=996, email="c@x.com", hashed_password="h", name="Suraj",
        city="Mumbai", diet="veg", allergens=[], budget=1000,
    )
    r1 = Restaurant(
        id="R1", name="One", city="Mumbai", cuisine="South Indian",
        description="Safe", lat=19.08, lng=72.88, rating=4.5,
        open_hours="09:00-23:00", is_open=True, price_band=1,
    )
    r2 = Restaurant(
        id="R2", name="Two", city="Mumbai", cuisine="North Indian",
        description="Safe", lat=19.08, lng=72.88, rating=4.5,
        open_hours="09:00-23:00", is_open=True, price_band=1,
    )
    d1 = Dish(
        id="D1", restaurant_id="R1", name="Dosa", veg_type="veg",
        jain_friendly=True, spice_level=1, allergens=[], price=100, prep_minutes=10, rating=4.5,
    )
    d2 = Dish(
        id="D2", restaurant_id="R2", name="Paneer", veg_type="veg",
        jain_friendly=False, spice_level=1, allergens=[], price=200, prep_minutes=10, rating=4.5,
    )
    dishes_map = {"D1": (d1, r1), "D2": (d2, r2)}
    cart_rows: list[CartItem] = []

    class _CartDB:
        async def execute(self, stmt):
            sql = str(stmt)
            if sql.startswith("DELETE"):
                cart_rows.clear()
                return SimpleNamespace()
            if "FROM dishes JOIN restaurants" in sql:
                did = next((str(v) for v in stmt.compile().params.values() if isinstance(v, str)), "")
                row = dishes_map.get(did)
                return SimpleNamespace(first=lambda: row)
            if "FROM cart_items JOIN dishes" in sql:
                return SimpleNamespace(
                    all=lambda: [(ci, dishes_map[ci.dish_id][0]) for ci in cart_rows]
                )
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: list(cart_rows)))

        async def get(self, model, pk):
            if getattr(model, "__name__", "") == "Restaurant":
                return r1 if pk == "R1" else r2
            return dishes_map[pk][0] if pk in dishes_map else None

        def add(self, obj):
            obj.id = len(cart_rows) + 1
            cart_rows.append(obj)

        async def delete(self, obj):
            if obj in cart_rows:
                cart_rows.remove(obj)

        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    cdb = _CartDB()
    with pytest.raises(HTTPException):
        await cart_service.add_to_cart(cdb, user, "D1", -1)

    await cart_service.add_to_cart(cdb, user, "D1", 2)
    assert len(cart_rows) == 1 and cart_rows[0].quantity == 2

    # Other restaurant without replace_cart tells agent to retry with replace_cart=true
    with pytest.raises(HTTPException) as exc_rest:
        await cart_service.add_to_cart(cdb, user, "D2", 1, replace_cart=False)
    assert exc_rest.value.status_code == 409
    assert "replace_cart=true" in str(exc_rest.value.detail)

    # replace_cart=True clears R1 and adds R2
    await cart_service.add_to_cart(cdb, user, "D2", 1, replace_cart=True)
    assert len(cart_rows) == 1 and cart_rows[0].dish_id == "D2"

    # quantity=0 removes the dish
    await cart_service.add_to_cart(cdb, user, "D2", 0)
    assert cart_rows == []

    # 5. download_dataset zip-slip protection
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "download_dataset",
        Path(__file__).resolve().parent.parent / "scripts" / "download_dataset.py",
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../../evil.txt", "boom")
    with pytest.raises(ValueError, match="unsafe zip path"):
        mod._safe_extract_zip(buf.getvalue(), tmp_path / "twiggy_test_zip_extract")


def test_phase48_reconfirm_required_summary_and_prompt():
    from app.services.agent_service import (
        GENIE_SYSTEM_PROMPT,
        _LLM_MCP_TOOL_DESCRIPTIONS,
        _summarize_result,
    )

    reconfirm_summary = _summarize_result(
        "preview_order",
        {
            "status": "RECONFIRM_REQUIRED",
            "confirmation_id": None,
            "total": 2454,
            "eta_minutes": 26,
            "address_missing": False,
            "mobile_missing": False,
            "requires_high_value_confirmation": True,
        },
    )
    assert "RECONFIRM_REQUIRED" in reconfirm_summary
    assert "status=RECONFIRM_REQUIRED" in reconfirm_summary
    assert "total=Rs 2454" in reconfirm_summary

    ready_summary = _summarize_result(
        "preview_order",
        {
            "status": "READY",
            "confirmation_id": "abc123",
            "total": 450,
            "eta_minutes": 20,
            "address_missing": False,
            "mobile_missing": False,
            "requires_high_value_confirmation": False,
        },
    )
    assert "RECONFIRM_REQUIRED" not in ready_summary
    assert "Preview total=Rs 450" in ready_summary

    prompt_low = GENIE_SYSTEM_PROMPT.lower()
    assert "reconfirm_required" in prompt_low
    assert "above two thousand" in prompt_low
    assert "never call preview_order a second time in the same turn" in prompt_low
    assert "pakka order karun?" in prompt_low

    desc_low = _LLM_MCP_TOOL_DESCRIPTIONS["preview_order"].lower()
    assert "reconfirm_required" in desc_low
    assert "never call a second preview_order in the same turn" in desc_low


@pytest.mark.asyncio
async def test_phase50_high_value_same_turn_gate_blocks_second_preview():
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, ToolMessage

    from app.services.agent_service import (
        GENIE_SYSTEM_PROMPT,
        run_agent_turn,
        stream_agent_turn,
    )

    assert "one language per reply" in GENIE_SYSTEM_PROMPT.lower()

    user = SimpleNamespace(
        id=950,
        name="Aarav Sharma",
        email="hv50@test.local",
        city="Bengaluru",
        diet="veg",
        allergens=["peanut"],
        budget=3000,
        address="12 MG Road, Bengaluru",
        mobile="9876543210",
    )

    def _make_hv_mcp_factory(preview_counter: dict[str, int], *, high_value: bool = True):
        class _FakeHVClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return None

            async def list_tools(self):
                return [
                    _FakeTool(
                        "preview_order",
                        "Preview order.",
                        {
                            "type": "object",
                            "properties": {
                                "confirm_high_value": {"type": "boolean", "default": False},
                                "payment_method": {"type": "string"},
                            },
                        },
                    )
                ]

            async def call_tool(self, name, args):
                assert name == "preview_order"
                preview_counter["count"] += 1
                if not high_value:
                    return _FakeCallResult(
                        {
                            "status": "READY",
                            "confirmation_id": f"conf-low-{preview_counter['count']}",
                            "total": 450,
                            "eta_minutes": 20,
                            "address_missing": False,
                            "mobile_missing": False,
                            "requires_high_value_confirmation": False,
                        }
                    )
                if preview_counter["count"] == 1:
                    return _FakeCallResult(
                        {
                            "status": "RECONFIRM_REQUIRED",
                            "confirmation_id": None,
                            "total": 2454,
                            "eta_minutes": 26,
                            "address_missing": False,
                            "mobile_missing": False,
                            "requires_high_value_confirmation": True,
                        }
                    )
                assert args.get("confirm_high_value") is True
                return _FakeCallResult(
                    {
                        "status": "READY",
                        "confirmation_id": "conf-hv-2",
                        "total": 2454,
                        "eta_minutes": 26,
                        "address_missing": False,
                        "mobile_missing": False,
                        "requires_high_value_confirmation": True,
                    }
                )

        @asynccontextmanager
        async def _factory(_token: str):
            yield _FakeHVClient()

        return _factory

    # 1. run_agent_turn: model attempts TWO preview_order calls in Turn 1 -> 2nd blocked!
    hv_counts = {"count": 0}
    seen_tool_msgs: list[str] = []

    class _DoublePreviewLLM(BaseChatModel):
        call_idx: int = 0
        phase: str = "turn1"

        @property
        def _llm_type(self) -> str:
            return "fake-double-preview"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise NotImplementedError

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            from langchain_core.outputs import ChatGeneration, ChatResult

            for m in messages:
                if isinstance(m, ToolMessage) and str(m.content) not in seen_tool_msgs:
                    seen_tool_msgs.append(str(m.content))

            self.call_idx += 1
            if self.phase == "turn1":
                if self.call_idx == 1:
                    msg = AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "p1",
                                "name": "preview_order",
                                "args": {"confirm_high_value": False, "payment_method": "cod"},
                                "type": "tool_call",
                            }
                        ],
                    )
                elif self.call_idx == 2:
                    msg = AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "p2",
                                "name": "preview_order",
                                "args": {"confirm_high_value": True, "payment_method": "cod"},
                                "type": "tool_call",
                            }
                        ],
                    )
                else:
                    msg = AIMessage(content="Your total is ₹2,454, which is above two thousand.")
            else:
                if self.call_idx == 1:
                    msg = AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "p3",
                                "name": "preview_order",
                                "args": {"confirm_high_value": True, "payment_method": "cod"},
                                "type": "tool_call",
                            }
                        ],
                    )
                else:
                    msg = AIMessage(content="Second preview ready.")
            return ChatResult(generations=[ChatGeneration(message=msg)])

    factory = _make_hv_mcp_factory(hv_counts, high_value=True)
    llm1 = _DoublePreviewLLM(phase="turn1")
    resp1 = await run_agent_turn(
        db=None,
        user=user,
        user_token="tok-hv",
        message="order 6 paneer butter masala",
        session_id="sess-hv50",
        mcp_url="http://fake/mcp",
        llm=llm1,
        mcp_client_factory=factory,
        enforce_session_gates=False,
    )
    assert hv_counts["count"] == 1
    assert len(resp1.tool_calls) == 2
    assert "RECONFIRM_REQUIRED" in resp1.tool_calls[0].result_summary
    assert resp1.tool_calls[1].result_summary == "ERROR: HIGH_VALUE_WAIT_FOR_USER"
    assert any("HIGH_VALUE_WAIT_FOR_USER" in m for m in seen_tool_msgs)

    # 2. Next user turn resets the gate -> preview_order(confirm_high_value=True) succeeds!
    seen_tool_msgs.clear()
    llm2 = _DoublePreviewLLM(phase="turn2")
    resp2 = await run_agent_turn(
        db=None,
        user=user,
        user_token="tok-hv",
        message="yes, confirmed above two thousand",
        session_id="sess-hv50",
        mcp_url="http://fake/mcp",
        llm=llm2,
        mcp_client_factory=factory,
        enforce_session_gates=False,
    )
    assert hv_counts["count"] == 2
    assert len(resp2.tool_calls) == 1
    assert "RECONFIRM_REQUIRED" not in resp2.tool_calls[0].result_summary
    assert any("conf-hv-2" in m for m in seen_tool_msgs)

    # 3. stream_agent_turn enforces the exact same same-turn blocking gate!
    stream_counts = {"count": 0}
    stream_factory = _make_hv_mcp_factory(stream_counts, high_value=True)
    events = [
        ev
        async for ev in stream_agent_turn(
            db=None,
            user=user,
            user_token="tok-hv-stream",
            message="order 6 paneer butter masala",
            session_id="sess-hv50-stream",
            mcp_url="http://fake/mcp",
            llm=_DoublePreviewLLM(phase="turn1"),
            mcp_client_factory=stream_factory,
            enforce_session_gates=False,
        )
    ]
    assert stream_counts["count"] == 1
    tr_events = [e for e in events if e.get("type") == "tool_result" and e.get("tool") == "preview_order"]
    assert len(tr_events) == 2
    assert "RECONFIRM_REQUIRED" in tr_events[0]["summary"]
    assert tr_events[1]["summary"] == "ERROR: HIGH_VALUE_WAIT_FOR_USER"

    # 4. Below-2000 preview is unaffected (both calls reach MCP cleanly).
    low_counts = {"count": 0}
    low_factory = _make_hv_mcp_factory(low_counts, high_value=False)
    low_resp = await run_agent_turn(
        db=None,
        user=user,
        user_token="tok-low",
        message="order 1 paneer butter masala",
        session_id="sess-low50",
        mcp_url="http://fake/mcp",
        llm=_DoublePreviewLLM(phase="turn1"),
        mcp_client_factory=low_factory,
        enforce_session_gates=False,
    )
    assert low_counts["count"] == 2
    assert all("HIGH_VALUE_WAIT_FOR_USER" not in tc.result_summary for tc in low_resp.tool_calls)


@pytest.mark.asyncio
async def test_phase51_no_assumed_payment_and_parallel_preview_lock():
    import asyncio
    import json

    from app.services import agent_service as ag

    # 1. Explicit payment choice extraction (no guessing, handles negations & ambiguity)
    assert ag.extract_explicit_payment_choice("Please order 6 Paneer Butter Masala") is None
    assert ag.extract_explicit_payment_choice("yes, confirm") is None
    assert ag.extract_explicit_payment_choice("Cash on Delivery or UPI?") is None
    assert ag.extract_explicit_payment_choice("I will pay with UPI") == "upi"
    assert ag.extract_explicit_payment_choice("UPI nahi, cash on delivery") == "cod"
    assert ag.extract_explicit_payment_choice("No cash, GPay please") == "upi"

    # 2. Session gate blocks model-invented COD before user chooses, enforces UPI after user chooses
    user = SimpleNamespace(
        id=951,
        name="Aarav Sharma",
        email="p51@test.local",
        city="Bengaluru",
        diet="veg",
        allergens=[],
        budget=3000,
        address="12 MG Road, Bengaluru",
        mobile="9876543210",
    )
    gate = {
        "city_confirmed": True,
        "budget_decided": True,
        "budget_no_limit": False,
        "payment_method": None,
        "details_readback_sent": True,
        "details_confirmed": True,
    }
    captured_args: list[dict] = []

    class _FakeMCP:
        async def call_tool(self, name, args):
            assert name == "preview_order"
            captured_args.append(dict(args))
            await asyncio.sleep(0.05)  # widen race window for parallel test
            return _FakeCallResult(
                {
                    "status": "RECONFIRM_REQUIRED",
                    "confirmation_id": None,
                    "total": 2454,
                    "eta_minutes": 26,
                    "address_missing": False,
                    "mobile_missing": False,
                    "requires_high_value_confirmation": True,
                }
            )

    recorded: list = []
    preview_tool = ag._make_mcp_tool(
        _FakeMCP(),
        "preview_order",
        "Preview.",
        {
            "type": "object",
            "properties": {
                "confirm_high_value": {"type": "boolean", "default": False},
                "payment_method": {"type": "string"},
            },
        },
        recorded,
        [],
        user=user,
        turn_cache={},
        session_gate=gate,
    )

    blocked = json.loads(await preview_tool.ainvoke({"payment_method": "cod"}))
    assert blocked["error"] == "PAYMENT_NOT_CHOSEN"
    assert gate["payment_method"] is None
    assert captured_args == []
    assert "payment_method" not in recorded[-1].args

    # User explicitly chooses UPI -> model passing cod is overridden to upi only
    assert ag.record_explicit_payment_choice(gate, "Make it UPI") == "upi"

    # 3. Parallel preview_order calls in the same turn hit MCP EXACTLY ONCE
    res_a, res_b = await asyncio.gather(
        preview_tool.ainvoke({"confirm_high_value": False, "payment_method": "cod"}),
        preview_tool.ainvoke({"confirm_high_value": True, "payment_method": "cod"}),
    )
    assert len(captured_args) == 1
    assert captured_args[0]["payment_method"] == "upi"
    parsed = [json.loads(res_a), json.loads(res_b)]
    statuses = {p.get("status") or p.get("error") for p in parsed}
    assert statuses == {"RECONFIRM_REQUIRED", "HIGH_VALUE_WAIT_FOR_USER"}


@pytest.mark.asyncio
async def test_phase53_mobile_digits_details_gate_restaurant_first_and_budget_speech():
    import json

    from app.services import agent_service as ag

    # 1. Robust mobile digit normalization & speech (plain, Indian comma grouping, +91 spaced, partly-in-words)
    assert ag.normalize_mobiles_plain_digits("Call 72,33,45,67,89 now") == "Call 7233456789 now"
    assert ag.normalize_mobiles_plain_digits("Call +91 72 33 45 67 89") == "Call +91 7233456789"
    assert ag.normalize_mobiles_plain_digits("Mobile: seventy two 33 45 67 89") == "Mobile: 7233456789"
    assert ag.normalize_mobiles_plain_digits("Total ₹476") == "Total ₹476"

    for sample in (
        "7233456789",
        "72,33,45,67,89",
        "7,23,34,56,789",
        "72334-56789",
        "seventy two 33 45 67 89",
    ):
        spoken = ag._clean_for_speech(f"Mobile {sample}, bill ₹476.")
        assert "seven two three three four, five six seven eight nine" in spoken, f"Failed for {sample}: {spoken}"
        assert "four hundred seventy six" in spoken
        assert "lakh" not in spoken.lower()
        assert "crore" not in spoken.lower()

    spoken_cc = ag._clean_for_speech("Mobile +91 72 334 56789, bill ₹476.")
    assert "plus nine one, seven two three three four, five six seven eight nine" in spoken_cc
    assert "four hundred seventy six" in spoken_cc

    # 2. Details confirmation gate (DETAILS_NOT_CONFIRMED -> readback -> explicit yes -> reset on edit)
    user = SimpleNamespace(
        id=953,
        name="Priya Verma",
        email="p53@test.local",
        city="Mumbai",
        diet="veg",
        allergens=[],
        budget=1000,
        address="101 Sea View, Bandra West, Mumbai",
        mobile="7233456789",
    )
    gate = {
        "city_confirmed": True,
        "budget_decided": True,
        "budget_no_limit": False,
        "payment_method": "upi",
        "details_readback_sent": False,
        "details_confirmed": False,
        "chosen_restaurant_id": None,
    }
    mcp_calls = {"preview": 0, "menu": 0}

    class _FakeMCP53:
        async def call_tool(self, name, args):
            if name == "preview_order":
                mcp_calls["preview"] += 1
                return _FakeCallResult(
                    {
                        "status": "READY",
                        "confirmation_id": "conf-53",
                        "total": 476,
                        "eta_minutes": 25,
                        "address_missing": False,
                        "mobile_missing": False,
                        "requires_high_value_confirmation": False,
                    }
                )
            if name == "get_menu":
                mcp_calls["menu"] += 1
                return _FakeCallResult([{"id": "D1", "name": "Masala Dosa", "price": 180}])
            raise AssertionError(f"Unexpected tool {name}")

    preview_tool = ag._make_mcp_tool(
        _FakeMCP53(),
        "preview_order",
        "Preview.",
        {"type": "object", "properties": {"payment_method": {"type": "string"}}},
        [],
        [],
        user=user,
        turn_cache={},
        session_gate=gate,
    )
    # Saying "yes" BEFORE read-back must NOT confirm details
    assert ag.record_details_confirmation(gate, "yes, go ahead") is False
    r_blocked = json.loads(await preview_tool.ainvoke({}))
    assert r_blocked["error"] == "DETAILS_NOT_CONFIRMED"
    assert mcp_calls["preview"] == 0

    # Read-back containing name + mobile + address sets details_readback_sent
    assert ag.mark_details_readback_if_present(
        gate, user, "Name: Priya Verma, Mobile: 72,33,45,67,89, Address: 101 Sea View, Bandra West, Mumbai. Sahi hai?"
    ) is True
    assert gate["details_readback_sent"] is True
    assert gate["details_confirmed"] is False

    # Negation/correction must NOT confirm details
    assert ag.record_details_confirmation(gate, "no, wrong mobile") is False
    assert gate["details_confirmed"] is False

    # Explicit yes after read-back unlocks preview
    assert ag.record_details_confirmation(gate, "yes, correct") is True
    assert gate["details_confirmed"] is True
    r_ok = json.loads(await preview_tool.ainvoke({}))
    assert r_ok["confirmation_id"] == "conf-53"
    assert mcp_calls["preview"] == 1

    # Editing contact details resets details_confirmed -> must read back again
    class _SaveDB:
        async def commit(self):
            pass

        async def refresh(self, obj):
            pass

    save_tool = ag._make_save_contact_tool(_SaveDB(), user, [], [], session_gate=gate)
    await save_tool.ainvoke({"address": "202 Marine Drive, Mumbai"})
    assert gate["details_confirmed"] is False
    assert gate["details_readback_sent"] is False
    r_reblocked = json.loads(await preview_tool.ainvoke({}))
    assert r_reblocked["error"] == "DETAILS_NOT_CONFIRMED"
    assert mcp_calls["preview"] == 1

    # 3. Restaurant-first gate blocks mood/cuisine search_dishes until restaurant chosen,
    # allows specific dish mention ("pav bhaji"), and opens after get_menu.
    class _EmptyDishDB:
        async def execute(self, stmt):
            return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: []), all=lambda: [])

    dishes_mood = ag._make_search_dishes_tool(
        _EmptyDishDB(), user, [], [], session_gate=gate, user_message="show me something spicy"
    )
    r_rf = json.loads(await dishes_mood.ainvoke({"query": "spicy"}))
    assert r_rf["error"] == "RESTAURANT_FIRST_REQUIRED"

    dishes_specific = ag._make_search_dishes_tool(
        _EmptyDishDB(), user, [], [], session_gate=gate, user_message="I want pav bhaji"
    )
    r_sp = json.loads(await dishes_specific.ainvoke({"query": "pav bhaji"}))
    assert not (isinstance(r_sp, dict) and r_sp.get("error") == "RESTAURANT_FIRST_REQUIRED")

    menu_tool = ag._make_mcp_tool(
        _FakeMCP53(),
        "get_menu",
        "Menu.",
        {"type": "object", "properties": {"restaurant_id": {"type": "string"}}},
        [],
        [],
        user=user,
        turn_cache={},
        session_gate=gate,
    )
    await menu_tool.ainvoke({"restaurant_id": "R010"})
    assert gate["chosen_restaurant_id"] == "R010"
    r_after_menu = json.loads(await dishes_mood.ainvoke({"query": "spicy"}))
    assert not (isinstance(r_after_menu, dict) and r_after_menu.get("error") == "RESTAURANT_FIRST_REQUIRED")

    # 4. Budget spoken wording: ALWAYS uses "budget", NEVER "kharcha", matches user language
    budget_spoken = ag._clean_for_speech("Aapka budget kitna rakhen? ₹300, ₹500, ₹1,000, ya no limit?")
    assert "kharcha" not in budget_spoken.lower()
    assert "budget" in budget_spoken.lower()
    assert "aapka budget kitna rakhen?" in budget_spoken.lower()
    assert "three hundred" in budget_spoken.lower()
    assert "one thousand" in budget_spoken.lower()
    assert "rupee" not in budget_spoken.lower()

    budget_en = ag._clean_for_speech("What is your budget? Around ₹300, ₹500, or ₹1,000?")
    assert "kharcha" not in budget_en.lower()
    assert "what is your budget? you can choose three hundred, five hundred, one thousand, or no limit." in budget_en.lower()
    assert "rupee" not in budget_en.lower()
    assert "aapka" not in budget_en.lower()
    assert "rakhen" not in budget_en.lower()

    budget_other = ag._clean_for_speech("Your bill exceeds your budget of ₹500.")
    assert "kharcha" not in budget_other.lower()
    assert "budget" in budget_other.lower()


@pytest.mark.asyncio
async def test_phase58_max_eta_filter_restaurants_dishes_and_mcp():
    import inspect

    from app.mcp_server import server as mcp_srv
    from app.models.restaurant import Dish, Restaurant
    from app.services import agent_service as ag
    from app.services import restaurant_service

    # City center: Mumbai (19.0760, 72.8777)
    r_slow_high_rating = Restaurant(
        id="R_SLOW",
        name="Far Palace",
        city="Mumbai",
        cuisine="North Indian",
        description="Far.",
        lat=19.2000,  # ~13.8 km -> travel ~47m
        lng=72.8777,
        rating=4.9,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )
    r_fast_lower_rating = Restaurant(
        id="R_FAST",
        name="Near Bistro",
        city="Mumbai",
        cuisine="North Indian",
        description="Near.",
        lat=19.0800,  # ~0.4 km -> travel ~7m
        lng=72.8777,
        rating=4.1,
        open_hours="10:00-23:00",
        is_open=True,
        price_band=2,
    )

    # Mock DB returning restaurants on call 1 and MIN(prep_minutes) GROUP BY on call 2
    class _RestEtaDB:
        def __init__(self, rests, prep_map):
            self.rests = rests
            self.prep_map = prep_map
            self.calls = 0

        async def execute(self, stmt):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: list(self.rests)))
            return SimpleNamespace(all=lambda: list(self.prep_map.items()))

    # 1. max_eta_minutes=30 excludes slow restaurant (even though higher rating and ordered first)
    db1 = _RestEtaDB([r_slow_high_rating, r_fast_lower_rating], {"R_SLOW": 10, "R_FAST": 12})
    res_fast = await restaurant_service.search_restaurants(
        db1, city="Mumbai", max_eta_minutes=30, limit=1
    )
    assert [r.id for r in res_fast] == ["R_FAST"]

    # 2. Filter BEFORE limit: without city center (rating order puts R_SLOW first!), limit=1 still finds R_FAST
    r_no_center_slow = Restaurant(
        id="R_NC_SLOW", name="Slow Top", city="Jaipur", cuisine="Indian",
        description="Slow.", lat=26.9, lng=75.8, rating=5.0, open_hours="10:00-23:00",
        is_open=True, price_band=2,
    )
    r_no_center_fast = Restaurant(
        id="R_NC_FAST", name="Fast Second", city="Jaipur", cuisine="Indian",
        description="Fast.", lat=26.9, lng=75.8, rating=4.0, open_hours="10:00-23:00",
        is_open=True, price_band=2,
    )
    # Default travel = 15m -> slow total 15+25=40m (>30), fast total 15+10=25m (<=30)
    db2 = _RestEtaDB([r_no_center_slow, r_no_center_fast], {"R_NC_SLOW": 25, "R_NC_FAST": 10})
    res_before_limit = await restaurant_service.search_restaurants(
        db2, city="Jaipur", max_eta_minutes=30, limit=1
    )
    assert [r.id for r in res_before_limit] == ["R_NC_FAST"]

    # 3. No match returns empty list (never slow restaurants)
    db3 = _RestEtaDB([r_slow_high_rating], {"R_SLOW": 10})
    res_empty = await restaurant_service.search_restaurants(
        db3, city="Mumbai", max_eta_minutes=20, limit=5
    )
    assert res_empty == []

    # 4. Dish prep time pushing total ETA over limit is excluded while fast dish stays
    d_fast = Dish(
        id="D_FAST", restaurant_id="R_FAST", name="Quick Dosa", veg_type="veg",
        jain_friendly=False, spice_level=1, allergens=[], price=150, prep_minutes=10, rating=4.5,
    )  # travel ~7m + 10m = 17m <= 25m
    d_slow_prep = Dish(
        id="D_SLOW_PREP", restaurant_id="R_FAST", name="Slow Dum Biryani", veg_type="veg",
        jain_friendly=False, spice_level=2, allergens=[], price=220, prep_minutes=25, rating=4.9,
    )  # travel ~7m + 25m = 32m > 25m

    class _DishEtaDB:
        async def execute(self, stmt):
            return SimpleNamespace(all=lambda: [(d_slow_prep, r_fast_lower_rating), (d_fast, r_fast_lower_rating)])

    dish_res = await restaurant_service.search_dishes(
        _DishEtaDB(), city="Mumbai", max_eta_minutes=25, limit=5
    )
    assert [d["id"] for d in dish_res] == ["D_FAST"]
    assert dish_res[0]["eta_minutes"] <= 25

    # Dish no-match returns empty, not slow dish
    dish_empty = await restaurant_service.search_dishes(
        _DishEtaDB(), city="Mumbai", max_eta_minutes=10, limit=5
    )
    assert dish_empty == []

    # 5. MCP search_restaurants accepts max_eta_minutes & keeps strictly 8 tools
    sig = inspect.signature(mcp_srv.search_restaurants)
    assert "max_eta_minutes" in sig.parameters
    assert "max_eta_minutes" in ag.GENIE_SYSTEM_PROMPT
    assert len(await mcp_srv.mcp.list_tools()) == 8


@pytest.mark.asyncio
async def test_phase59_get_menu_eta_filter_session_memory_and_preview_warning():
    import json
    from unittest.mock import AsyncMock, patch

    from app.mcp_server import server as mcp_srv
    from app.models.restaurant import Dish, Restaurant
    from app.services import agent_service as ag

    # 1. MCP get_menu filters out slow dish (45m total) when max_eta_minutes=30,
    # keeps it without limit, and preserves strictly 8 MCP tools.
    rest = Restaurant(
        id="R_ETA", name="Quick & Slow", city="Mumbai", cuisine="North Indian",
        description="Mixed prep times.", lat=19.0760, lng=72.8777,  # ~0km -> travel=5m
        rating=4.5, open_hours="10:00-23:00", is_open=True, price_band=2,
    )
    fast_dish = Dish(
        id="D_QUICK", restaurant_id="R_ETA", name="Quick Paneer", veg_type="veg",
        jain_friendly=False, spice_level=2, allergens=[], price=220, prep_minutes=15, rating=4.4,
    )  # 5 + 15 = 20m <= 30m
    slow_dish = Dish(
        id="D_SLOW", restaurant_id="R_ETA", name="Slow Handi", veg_type="veg",
        jain_friendly=False, spice_level=2, allergens=[], price=240, prep_minutes=40, rating=4.8,
    )  # 5 + 40 = 45m > 30m
    user = SimpleNamespace(
        id=959, name="Aarav Sharma", email="p59@test.local",
        city="Mumbai", diet="veg", allergens=["peanut"], budget=500,
        address="12 Marine Drive, Mumbai", mobile="9876543210",
    )

    class _FakeMenuSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def get(self, model, pk):
            return rest if pk == "R_ETA" else None

    with (
        patch.object(mcp_srv, "AsyncSessionLocal", return_value=_FakeMenuSession()),
        patch.object(mcp_srv, "_authenticate", new=AsyncMock(return_value=user)),
        patch.object(mcp_srv.restaurant_service, "get_menu", new=AsyncMock(return_value=[fast_dish, slow_dish])),
    ):
        limited = await mcp_srv.get_menu(restaurant_id="R_ETA", max_eta_minutes=30, limit=10)
        assert [d.id for d in limited] == ["D_QUICK"]
        assert limited[0].eta_minutes == 20

        unlimited = await mcp_srv.get_menu(restaurant_id="R_ETA", limit=10)
        assert {d.id for d in unlimited} == {"D_QUICK", "D_SLOW"}
        assert len(await mcp_srv.mcp.list_tools()) == 8

    # 2. Session memory: set -> persist across turns -> update -> clear on "no hurry"
    ag.clear_session_gates()
    gate = ag.get_session_gate("sess-eta-59")
    gate["city_confirmed"] = True
    gate["budget_decided"] = True
    gate["payment_method"] = "cod"
    gate["details_readback_sent"] = True
    gate["details_confirmed"] = True

    assert ag.record_session_eta_limit(gate, "Something spicy under 300 in 30 minutes") == 30
    assert ag.record_session_eta_limit(gate, "Choose the first restaurant") == 30
    assert ag.record_session_eta_limit(gate, "actually within 45 minutes is fine") == 45
    assert ag.record_session_eta_limit(gate, "no hurry, any time works") is None

    # 3. Auto-injection into search_restaurants / get_menu + preview ETA warning
    assert ag.record_session_eta_limit(gate, "jaldi chahiye 30 min") == 30
    captured = []

    class _FakeEtaMCP:
        async def call_tool(self, name, args):
            captured.append((name, dict(args)))
            if name == "get_menu":
                return _FakeCallResult([{"id": "D_QUICK", "name": "Quick Paneer", "price": 220, "eta_minutes": 20}])
            if name == "preview_order":
                return _FakeCallResult(
                    {
                        "status": "READY",
                        "confirmation_id": "conf-eta-59",
                        "total": 240,
                        "eta_minutes": 45,  # exceeds remembered 30m limit!
                        "address_missing": False,
                        "mobile_missing": False,
                        "requires_high_value_confirmation": False,
                    }
                )
            raise AssertionError(name)

    recorded = []
    menu_tool = ag._make_mcp_tool(
        _FakeEtaMCP(), "get_menu", "Menu.",
        {"type": "object", "properties": {"restaurant_id": {"type": "string"}, "max_eta_minutes": {"type": "integer"}}},
        recorded, [], user=user, turn_cache={}, session_gate=gate,
    )
    await menu_tool.ainvoke({"restaurant_id": "R_ETA"})
    assert captured[-1] == ("get_menu", {"restaurant_id": "R_ETA", "max_eta_minutes": 30})
    assert recorded[-1].args["max_eta_minutes"] == 30

    preview_tool = ag._make_mcp_tool(
        _FakeEtaMCP(), "preview_order", "Preview.",
        {"type": "object", "properties": {"payment_method": {"type": "string"}}},
        recorded, [], user=user, turn_cache={}, session_gate=gate,
    )
    prev_out = json.loads(await preview_tool.ainvoke({}))
    assert prev_out["eta_limit_exceeded"] is True
    assert prev_out["max_eta_minutes"] == 30
    assert "45 minutes" in prev_out["eta_warning"]
    assert "eta_warning=ETA 45m > limit 30m" in recorded[-1].result_summary










