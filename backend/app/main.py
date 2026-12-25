from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.database import engine
from app.mcp_server import mcp_app
from app.migrations import run_startup_migrations
from app.routers.agent import router as agent_router
from app.routers.auth import router as auth_router
from app.routers.cart import router as cart_router
from app.routers.eval_token import router as eval_token_router
from app.routers.groups import router as groups_router
from app.routers.orders import router as orders_router
from app.routers.restaurants import router as restaurants_router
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


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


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
