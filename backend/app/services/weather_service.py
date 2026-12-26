import logging
import time
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

try:
    from zoneinfo import ZoneInfo

    _IST_TZ: Any = ZoneInfo("Asia/Kolkata")
except Exception:
    _IST_TZ = timezone(timedelta(hours=5, minutes=30))

logger = logging.getLogger(__name__)

CITY_COORDS: dict[str, tuple[float, float]] = {
    "bengaluru": (12.97, 77.59),
    "mumbai": (19.08, 72.88),
    "delhi": (28.61, 77.20),
    "hyderabad": (17.39, 78.49),
    "chennai": (13.08, 80.27),
    "pune": (18.52, 73.86),
}

_CANONICAL_CITY_NAMES = {
    "bengaluru": "Bengaluru",
    "mumbai": "Mumbai",
    "delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "chennai": "Chennai",
    "pune": "Pune",
}

_OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
_REQUEST_TIMEOUT_SECONDS = 3.0
_CACHE_TTL_SECONDS = 1800.0  # 30 minutes per city
MAX_CACHE_ENTRIES = 500

_RAIN_CODES = frozenset({51, 53, 55, 61, 63, 65, 80, 81, 82})
_THUNDERSTORM_CODES = frozenset({95, 96, 99})
_FOG_CODES = frozenset({45, 48})
_CLEAR_CODES = frozenset({0, 1})
_CLOUDY_CODES = frozenset({2, 3})

_weather_cache: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()


def clear_weather_cache() -> None:
    _weather_cache.clear()


def map_weather_code(code: int) -> tuple[str, bool]:
    """Return (condition, is_raining) for an Open-Meteo WMO weather code."""
    c = int(code)
    if c in _RAIN_CODES:
        return "rain", True
    if c in _THUNDERSTORM_CODES:
        return "thunderstorm", True
    if c in _FOG_CODES:
        return "fog", False
    if c in _CLEAR_CODES:
        return "clear", False
    if c in _CLOUDY_CODES:
        return "cloudy", False
    return "clear", False


async def get_weather(city: str | None) -> dict[str, Any] | None:
    """Fetch current weather for a supported city from Open-Meteo (30-min cache)."""
    if not city or not city.strip():
        return None
    key = city.strip().lower()
    coords = CITY_COORDS.get(key)
    if coords is None:
        return None

    now_mono = time.monotonic()
    cached = _weather_cache.get(key)
    if cached is not None and (now_mono - cached[0]) < _CACHE_TTL_SECONDS:
        _weather_cache.move_to_end(key)
        return dict(cached[1])

    lat, lng = coords
    params = {
        "latitude": lat,
        "longitude": lng,
        "current": "temperature_2m,weather_code",
    }
    try:
        async with httpx.AsyncClient(timeout=_REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.get(_OPEN_METEO_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()
        current = payload.get("current") or {}
        temp_raw = current.get("temperature_2m")
        code_raw = current.get("weather_code")
        if temp_raw is None or code_raw is None:
            return None
        condition, is_raining = map_weather_code(int(code_raw))
        result = {
            "city": _CANONICAL_CITY_NAMES[key],
            "temperature": round(float(temp_raw)),
            "weather_code": int(code_raw),
            "condition": condition,
            "is_raining": is_raining,
        }
        _weather_cache[key] = (now_mono, result)
        _weather_cache.move_to_end(key)
        while len(_weather_cache) > MAX_CACHE_ENTRIES:
            _weather_cache.popitem(last=False)
        return dict(result)
    except Exception as exc:
        logger.warning("Weather lookup failed for %s: %s", key, type(exc).__name__)
        return None


def _get_time_context(now: datetime | None = None) -> tuple[str, list[str], str]:
    try:
        ist_now = (now or datetime.now(timezone.utc)).astimezone(_IST_TZ)
    except Exception:
        ist_now = (now or datetime.now(timezone.utc)).astimezone(
            timezone(timedelta(hours=5, minutes=30))
        )
    hour = ist_now.hour
    minute = ist_now.minute
    total_mins = hour * 60 + minute

    if 300 <= total_mins < 660:
        return "morning", ["idli", "dosa", "paratha", "poha"], "Good morning — breakfast dishes fit well right now."
    if 660 <= total_mins < 960:
        return "afternoon", ["rice", "biryani", "paneer", "thali"], "It's lunchtime — hearty lunch dishes fit well."
    if 960 <= total_mins < 1170:
        return "evening", ["chaat", "samosa", "pakora", "momos"], "It's evening snack time — crispy snacks sound great."
    if 1170 <= total_mins < 1380:
        return "dinner", ["paneer", "dal", "biryani", "dosa"], "It's dinner time — a warm satisfying meal fits well."
    return "late_night", ["khichdi", "soup", "salad", "dosa"], "It's late night — something light and easy works best."


def build_weather_time_suggestion(
    weather: dict[str, Any] | None,
    now: datetime | None = None,
) -> dict[str, Any]:
    time_of_day, time_keywords, time_hint = _get_time_context(now)
    keywords = list(time_keywords)
    weather_hint = ""

    if weather:
        city = weather.get("city", "your city")
        temp = weather.get("temperature")
        if weather.get("is_raining"):
            weather_hint = f"It's raining in {city} ({temp}°C) — warm crispy snacks or hot soup would be cozy."
            keywords = ["pakora", "samosa", "soup", "chaat"]
        elif isinstance(temp, (int, float)) and temp > 32:
            weather_hint = f"It's warm in {city} ({temp}°C) — cool drinks, lassi, ice cream, or fresh salads fit nicely."
            keywords = ["lassi", "ice cream", "salad", "custard"]
        elif isinstance(temp, (int, float)) and temp < 18:
            weather_hint = f"It's cool in {city} ({temp}°C) — hot soup and warm comfort food would feel great."
            keywords = ["soup", "khichdi", "dal", "paneer"]
        else:
            cond = weather.get("condition", "clear")
            weather_hint = f"Weather in {city} is {cond} ({temp}°C)."

    return {
        "time_of_day": time_of_day,
        "weather": weather,
        "suggestion_keywords": keywords,
        "hint": f"{weather_hint} {time_hint}".strip(),
    }
