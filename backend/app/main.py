from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.routers.auth import router as auth_router
from app.routers.cart import router as cart_router
from app.routers.restaurants import router as restaurants_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    print("Twiggy API starting", flush=True)
    yield


app = FastAPI(title="Twiggy Commerce API", lifespan=lifespan)
app.include_router(auth_router)
app.include_router(restaurants_router)
app.include_router(cart_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
