from fastapi import APIRouter, Query

from app.services.weather_service import build_weather_time_suggestion, get_weather

router = APIRouter(prefix="/api", tags=["weather"])


@router.get("/weather")
async def weather_endpoint(city: str = Query(..., min_length=1)) -> dict:
    weather = await get_weather(city)
    if weather is None:
        return {"available": False, "city": city}
    suggestion = build_weather_time_suggestion(weather)
    return {
        "available": True,
        **weather,
        "time_of_day": suggestion["time_of_day"],
        "hint": suggestion["hint"],
    }
