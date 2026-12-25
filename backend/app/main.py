from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.mcp_server import mcp_app
from app.routers.agent import router as agent_router
from app.routers.auth import router as auth_router
from app.routers.cart import router as cart_router
from app.routers.eval_token import router as eval_token_router
from app.routers.orders import router as orders_router
from app.routers.restaurants import router as restaurants_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    print("Twiggy API starting", flush=True)
    async with mcp_app.lifespan(app):
        yield


app = FastAPI(title="Twiggy Commerce API", lifespan=lifespan)
app.include_router(auth_router)
app.include_router(restaurants_router)
app.include_router(cart_router)
app.include_router(orders_router)
app.include_router(eval_token_router)
app.include_router(agent_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


app.mount("/", mcp_app)
