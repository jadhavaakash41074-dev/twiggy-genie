import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import text

from app.database import AsyncSessionLocal, engine
from app.mcp_server import mcp_app
from app.migrations import run_startup_migrations
from app.routers.agent import router as agent_router
from app.routers.auth import router as auth_router
from app.routers.cart import router as cart_router
from app.routers.eval_token import router as eval_token_router
from app.routers.groups import router as groups_router
from app.routers.orders import router as orders_router
from app.routers.restaurants import router as restaurants_router
from app.routers.voice import router as voice_router
from app.routers.weather import router as weather_router

FRONTEND_DIST = Path(__file__).resolve().parent.parent.parent / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    print("Twiggy API starting", flush=True)
    await run_startup_migrations(engine)
    async with mcp_app.lifespan(app):
        yield


app = FastAPI(title="Twiggy Commerce API", lifespan=lifespan)
app.include_router(auth_router)
app.include_router(restaurants_router)
app.include_router(cart_router)
app.include_router(orders_router)
app.include_router(eval_token_router)
app.include_router(agent_router)
app.include_router(weather_router)
app.include_router(groups_router)
app.include_router(voice_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/db")
async def health_db():
    try:
        async def _probe() -> None:
            async with AsyncSessionLocal() as session:
                await session.execute(text("SELECT 1"))

        await asyncio.wait_for(_probe(), timeout=3.0)
        return {"status": "ok", "database": "ok"}
    except Exception:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "error", "database": "unreachable"},
        )


# Register only the exact /mcp route so the SPA fallback can serve "/" cleanly.
app.router.routes.extend(mcp_app.routes)

if (FRONTEND_DIST / "assets").is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=FRONTEND_DIST / "assets"),
        name="frontend-assets",
    )


@app.get("/{full_path:path}", include_in_schema=False)
async def serve_spa(full_path: str) -> FileResponse:
    if full_path == "api" or full_path.startswith("api/") or full_path == "mcp" or full_path.startswith("mcp/"):
        raise HTTPException(status_code=404, detail="Not Found")

    dist_root = FRONTEND_DIST.resolve()
    if not (dist_root / "index.html").is_file():
        raise HTTPException(status_code=404, detail="Frontend build not found")

    if full_path:
        candidate = (dist_root / full_path).resolve()
        if candidate.is_relative_to(dist_root) and candidate.is_file():
            return FileResponse(candidate)

    return FileResponse(dist_root / "index.html")
