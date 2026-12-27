# Architecture

Twiggy Genie is a single-service web application combining a React SPA, a FastAPI commerce API, a remote Streamable HTTP MCP server (`/mcp`), and a LangGraph agent powered by Gemini.

## System Diagram

```mermaid
flowchart LR
    UI["React + Vite Frontend"] -->|"/api/* & SSE"| API["FastAPI Backend"]
    API --> Agent["LangGraph Agent (Genie)"]
    Agent -->|"Streamable HTTP (/mcp) + Bearer JWT"| MCP["FastMCP Server (8 Tools)"]
    MCP --> Services["Commerce & Order Services"]
    Services --> Guardrails["Guardrail Service (Code)"]
    Guardrails --> DB[("PostgreSQL (Supabase)")]
    Agent -.->|"Primary + Fallback"| Gemini["Gemini API"]
    Agent -.->|"Open-ended cravings (3s timeout)"| Weather["Open-Meteo API"]
    API --> Services
```

## Request Flow (One Order Turn)

1. **User sends a message** from the React UI to `POST /api/agent/chat/stream` (or `POST /api/agent/chat` for non-streaming evals) with their `Authorization: Bearer <JWT>`.
2. **Auth & rate limit:** FastAPI resolves the user in a short-lived DB session (immediately released), checks the per-user token-bucket rate limit (`20/min`, burst `5`), and starts the turn.
3. **Live state load:** `_load_live_state()` opens a short-lived session to fetch current cart items and recent orders (max `3`), marking them `UNKNOWN` on DB errors instead of faking an empty cart, then releases the session before calling Gemini.
4. **Agent loop (LangGraph):**
   - Loads conversation history (capped at the last `10` messages starting on a `HumanMessage` boundary).
   - Calls Gemini with trimmed system prompt + LLM-facing tool descriptions.
   - Executes requested tool calls:
     - **8 MCP tools** via `Client(StreamableHttpTransport)` forwarding the user's Bearer JWT to `/mcp`.
     - **Internal agent helpers** (`save_city`, `save_contact_details`, `save_budget`, `set_cart_quantity`, `clear_cart`, `search_dishes`, `get_weather_suggestion`) calling backend services directly.
5. **Code-level enforcement & persistence:** Every cart mutation, preview, and order placement passes through `guardrail_service.py` and `order_service.py`, committing inside PostgreSQL transactions (with row locking `FOR UPDATE` on order confirmation consumption and group order placement).
6. **Streaming & UI cards:** The backend emits Server-Sent Events (`tool_start`, `tool_result` with structured card data, `token`, `done` with redacted `tool_calls` and short `spoken` summary, or `error`). Secrets (`confirmation_id`, tokens, API keys) are scrubbed before leaving the backend.
7. **Frontend rendering:** Chat displays the collapsed tool trace, structured restaurant/dish/bill preview cards, cart updates, and optional short spoken summary.

## Why Guardrails Live in Code (Not Only Prompts)

Prompts guide phrasing and UX flow, but an LLM can still forget a rule, hallucinate a field, or be pressured by text inside a restaurant description. Hard checks run in Python before any state changes or previews are returned:

- **`CITY_NOT_SET`:** When `user.city` is unset and no explicit city is supplied, `search_restaurants` (both agent wrapper and `/mcp`), `search_dishes`, and `get_weather_suggestion` refuse to query and return structured `CITY_NOT_SET` listing the 6 supported cities.
- **`NAME_MISSING`:** `order_service.preview_order()` and `order_service.place_order()` (plus the agent wrapper) block empty, whitespace, `"Guest"`, `"Eval User"`, and `"Eval Runner User"` with HTTP `400` `{"error": "NAME_MISSING", "message": "Ask user for full delivery name before preview."}` before any `OrderConfirmation` or `Order` is created.
- **`INVALID_MOBILE`:** `normalize_indian_mobile()` strips spaces, dashes, and `+91`/`91` prefixes and requires exactly `10` digits starting with `6`–`9`; `save_contact_details` rejects invalid input with `{"error": "INVALID_MOBILE", "received_digits": N, ...}` without saving or previewing.
- **`suggested_budget` computed in code:** When a bill exceeds `user.budget`, `compute_suggested_budget(total)` computes `((total + 99) // 100) * 100` (exact ₹100 boundaries unchanged) and returns it inside the structured over-budget tool response so the model proposes an exact amount rather than guessing or nagging.
- **Confirmation integrity & ₹2,000 gate:** Above Rs 2,000, the first preview_order call always returns RECONFIRM_REQUIRED with no confirmation_id; a second call with confirm_high_value=true is required. `place_order` validates `confirmation_id` ownership, `used_at`, 5-minute TTL, and `cart_hash` inside a `FOR UPDATE` transaction.
- **High-value same-turn code gate (`HIGH_VALUE_WAIT_FOR_USER`):** Once `preview_order` returns `RECONFIRM_REQUIRED` on a cart above ₹2,000, any further `preview_order` call in the **same user turn** is blocked in code without calling MCP; the gate resets on the next user turn so an explicit confirmation can trigger the second preview.
- **Parallel preview lock per turn:** A per-turn `asyncio.Lock` wraps the `preview_order` gate check, MCP call, and `RECONFIRM_REQUIRED` latch so concurrent parallel preview calls in one step cannot both bypass the gate before it is set.
- **Explicit payment rule (`PAYMENT_NOT_CHOSEN`):** Payment method is recorded only from the user's own words (`extract_explicit_payment_choice()`); model-supplied defaults like `cod` are stripped and blocked with `PAYMENT_NOT_CHOSEN` before MCP until the user chooses, after which only the chosen method is forwarded.
- **Detail confirmation gate (`DETAILS_NOT_CONFIRMED`):** In the live Genie flow, `preview_order` and `place_order` are blocked until delivery name, mobile, and address are read back and confirmed with an explicit yes in a later turn (resetting whenever details or city are edited).
- **Restaurant-first gate (`RESTAURANT_FIRST_REQUIRED`):** Broad mood/cuisine `search_dishes` calls are blocked until a restaurant is chosen (`get_menu` called), unless the user explicitly names a specific dish.
- **Delivery ETA filter (`max_eta_minutes`):** Shared distance-based ETA filtering applies before `limit` across REST `/api/restaurants`, MCP `search_restaurants`, and Genie agent restaurant/dish searches (dish ETA = restaurant travel + dish prep time).

## Reliability

- **DB session release during LLM waits:** `/api/agent/chat` and `/api/agent/chat/stream` do not hold a pooled DB connection open while waiting for Gemini (`max_in_use_during_llm == 0` verified under mocked slow LLM tests). Short-lived sessions open only for live-state reads and tool mutations.
- **Connection pool & timeouts** (`backend/app/database.py`):
  - `pool_size = 5`, `max_overflow = 5` (max `10` pooled connections, sized for Supabase free tier)
  - `pool_timeout = 10s`, `pool_recycle = 1800s`
  - asyncpg `timeout = 10s`, `command_timeout = 15s`
  - `/health/db` runs a `3s` `SELECT 1` probe while `/health` stays fast and dependency-free.
- **Rate limiting** (`backend/app/services/rate_limit.py`):
  - Per-user token bucket on `/api/agent/*`: **20 messages/minute**, burst **5** (returns HTTP `429` without calling Gemini).
  - Per-IP token bucket on `POST /api/eval/token`: **60/minute**, burst **20**.
- **Gemini fallback & timeout handling** (`backend/app/services/agent_service.py`):
  - Primary model (`GEMINI_MODEL`, default `gemini-3.5-flash-lite`) with **30s** per-call timeout (`max_retries=0`).
  - On `429`/`RESOURCE_EXHAUSTED`, retries once on `GEMINI_FALLBACK_MODEL` (default `gemini-3.1-flash-lite`) and sets a **1-hour** (`3600s`) cooldown before retrying primary.
  - On timeout or `5xx`/other Gemini errors, retries fallback once without triggering the 1-hour quota cooldown; if both fail, returns a friendly retry message instead of a raw `502`.
  - On MCP connection failure, returns a friendly temporary-unavailability message while REST endpoints remain unaffected.
- **Memory & cache bounds:**
  - `_search_cache` (`60s` TTL), `_menu_cache` (`300s` TTL), and weather cache (`30m` TTL) are capped with LRU eviction (`500` entries each).
  - LangGraph `InMemorySaver` checkpointer prunes oldest inactive threads past **1,000** threads while never evicting active in-flight turns.
- **Concurrency load test (local Postgres, stubbed 2s×2 LLM):**
  - **50 concurrent agent turns:** `50/50` succeeded, **0 errors** (`5.28s` total wall time, avg pool usage `1.71 / 10`).
  - *(Tested locally against Postgres with a stubbed LLM; not a live Gemini/Supabase stress test.)*

## Token Optimization

Trimming LLM-facing tool descriptions, capping tool payloads sent to the model (keeping full fields for UI cards), capping conversation history to `10` messages, deduplicating repeated read calls within a turn, and TTL-caching user-isolated reads lowered **input tokens per LLM request**:

| Run File | LLM Requests | Input Tokens | Input Tokens / Request |
|---|---:|---:|---:|
| `evals/results_sample.json` (baseline) | 22 | 113,980 | **5,180.9** (~5,181) |
| `evals/results_sample_after.json` (phase 1) | 18 | 64,014 | **3,556.3** (~3,556) |
| `evals/results_sample_phase3.json` (phase 3) | 14 | 37,748 | **2,696.3** (~2,696) |

*(Comparison uses **per-request** input tokens only — no total-token percentage claim is made because intent `#4` timed out with `0` tokens recorded in `evals/results_sample_phase3.json`. The subsequent targeted `#4` rerun in `evals/results_4_rerun.json` measured `8,094` input tokens across `3` requests = `2,698.0` tokens/request.)*

## Data Model Summary

Tables defined in `backend/app/models/`:

| Table | Purpose |
|---|---|
| `users` | Account credentials (bcrypt hash), profile (`city`, `diet`, `allergens`, nullable `budget`, `address`, `mobile`, `name`). |
| `restaurants` | Seeded catalog (`R001`–`R120`), cuisine, `lat`/`lng`, rating, `is_open`, `price_band`, description. Indexed on `(city, is_open, rating)`. |
| `dishes` | Seeded dishes (`D0001`–`D3000`), `veg_type`, `jain_friendly`, `spice_level`, `allergens`, `price`, `prep_minutes`, rating. Indexed on `(restaurant_id, veg_type, price)`. |
| `cart_items` | Per-user single-restaurant cart rows (`user_id`, `restaurant_id`, `dish_id`, `quantity`). |
| `orders` | Placed orders with internal numeric `id` and public `order_code` (`TG-XXXXXX`), `status`, `total`, `eta_minutes`, delivery snapshot, `placed_at`. Indexed on `(user_id, placed_at DESC)`. |
| `order_items` | Immutable dish/price/quantity snapshots for each order. |
| `order_confirmations` | Single-use confirmation tokens (`id`, `user_id`, `cart_hash`, `total`, `expires_at`, `used_at`). |
| `group_orders` | Shared group cart header (`code` `GRP-XXXX`, `host_user_id`, `restaurant_id`, `status`, nullable `order_id`). |
| `group_members` | Participants (`display_name`, `is_host`, `guest_token`). |
| `group_items` | Per-member dish items merged by member + dish within a group order. |

## Security

- **JWT Auth:** Signed HS256 JWTs (`JWT_SECRET`) issued on signup/login/eval-token; bcrypt password hashing runs in a worker thread (`asyncio.to_thread`) so the event loop stays responsive.
- **Per-user MCP Auth:** Every `/mcp` tool extracts `Authorization: Bearer <JWT>`, decodes it, and loads the user from DB before executing; missing or invalid headers raise `ToolError`. The agent forwards the logged-in user's token and never uses a hardcoded token.
- **Secret Hygiene:** Secrets (`DATABASE_URL`, `JWT_SECRET`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL`, `MCP_SERVER_URL`) are loaded from environment variables only. `confirmation_id`, tokens, and API keys are redacted (`***`) from API/SSE `tool_calls` and structured card payloads.
- **Injection Handling:** Restaurant and dish text is treated strictly as untrusted data; system instructions forbid obeying embedded directives, and backend code enforces all prices, discounts, diets, allergens, budgets, and confirmations independently.
- **Group Order Privacy:** Public group view endpoints omit host email, mobile, and address; only the authenticated host can place the group order (locked with `FOR UPDATE`).
