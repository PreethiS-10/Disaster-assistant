"""
data/api_clients.py
Async clients for NASA EONET, USGS Earthquakes, OpenWeatherMap and NewsAPI.
All clients normalise their data into the common DisasterEvent schema.
"""

#EONET - Earth observatory Nature Event Tracker
from __future__ import annotations

import asyncio
import os
from datetime import datetime, timezone, timedelta
from typing import Any

import httpx
from loguru import logger
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from app.utils.helpers import utc_now, classify_severity, clean_text

# ── Common schema ──────────────────────────────────────────────────────────────

def make_event(
    event_type: str,
    title: str,
    location: str,
    severity_score: float,
    timestamp: str,
    source: str,
    latitude: float | None = None,
    longitude: float | None = None,
    description: str = "",
    url: str = "",
) -> dict:
    return {
        "event_type": event_type,
        "title": title,
        "location": location,
        "severity": classify_severity(severity_score),
        "severity_score": round(severity_score, 2),
        "timestamp": timestamp,
        "source": source,
        "latitude": latitude,
        "longitude": longitude,
        "description": clean_text(description)[:600],
        "url": url,
        "fetched_at": utc_now(),
    }


# ── Retry decorator ────────────────────────────────────────────────────────────

def _retry():
    return retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type((httpx.HTTPError, asyncio.TimeoutError)),
    )


TIMEOUT = httpx.Timeout(15.0, connect=5.0)


# ── NASA EONET ─────────────────────────────────────────────────────────────────

EONET_CATEGORY_SCORES = {
    "Wildfires": 8.0,
    "Severe Storms": 7.5,
    "Floods": 7.0,
    "Volcanoes": 8.5,
    "Earthquakes": 7.0,
    "Landslides": 6.5,
    "Drought": 5.0,
    "Sea and Lake Ice": 4.0,
    "Snow": 3.5,
    "Temperature Extremes": 6.0,
    "Manmade": 6.0,
    "Water Color": 3.0,
}


@_retry()
async def fetch_nasa_eonet(days: int = 7, limit: int = 50) -> list[dict]:
    url = os.getenv("NASA_EONET_URL", "https://eonet.gsfc.nasa.gov/api/v3/events")
    params = {"days": days, "limit": limit, "status": "open"}

    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

    events = []
    for item in data.get("events", []):
        cats = item.get("categories", [])
        cat_title = cats[0].get("title", "Unknown") if cats else "Unknown"
        score = EONET_CATEGORY_SCORES.get(cat_title, 5.0)

        geometry = item.get("geometry", [])
        lat = lon = None
        ts = utc_now()
        if geometry:
            last_geo = geometry[-1]
            coords = last_geo.get("coordinates", [])
            if len(coords) >= 2:
                lon, lat = coords[0], coords[1]
            ts = last_geo.get("date", ts)

        events.append(
            make_event(
                event_type=cat_title,
                title=item.get("title", "NASA Event"),
                location=f"Lat {lat:.2f}, Lon {lon:.2f}" if lat and lon else "Unknown",
                severity_score=score,
                timestamp=ts,
                source="NASA EONET",
                latitude=lat,
                longitude=lon,
                url=item.get("sources", [{}])[0].get("url", ""),
            )
        )

    logger.info(f"NASA EONET: fetched {len(events)} events")
    return events


# ── USGS Earthquakes ───────────────────────────────────────────────────────────

@_retry()
async def fetch_usgs_earthquakes(
    min_magnitude: float = 3.5, days: int = 3
) -> list[dict]:
    url = os.getenv("USGS_URL", "https://earthquake.usgs.gov/fdsnws/event/1/query")
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    params = {
        "format": "geojson",
        "starttime": start.strftime("%Y-%m-%dT%H:%M:%S"),
        "endtime": end.strftime("%Y-%m-%dT%H:%M:%S"),
        "minmagnitude": min_magnitude,
        "orderby": "magnitude",
        "limit": 100,
    }

    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

    events = []
    for feat in data.get("features", []):
        props = feat.get("properties", {})
        mag = props.get("mag", 0) or 0
        coords = feat.get("geometry", {}).get("coordinates", [])
        lon = coords[0] if len(coords) > 0 else None
        lat = coords[1] if len(coords) > 1 else None

        # Map magnitude 3-9+ → score 1-10
        score = min(10.0, max(1.0, (mag - 2) * 1.3))
        place = props.get("place") or "Unknown location"
        ts_ms = props.get("time")
        ts = (
            datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc).isoformat()
            if ts_ms
            else utc_now()
        )

        events.append(
            make_event(
                event_type="Earthquake",
                title=f"M{mag:.1f} Earthquake – {place}",
                location=place,
                severity_score=score,
                timestamp=ts,
                source="USGS",
                latitude=lat,
                longitude=lon,
                description=f"Magnitude {mag} earthquake. {props.get('title', '')}",
                url=props.get("url", ""),
            )
        )

    logger.info(f"USGS: fetched {len(events)} earthquakes")
    return events


# ── OpenWeatherMap (severe weather alerts) ────────────────────────────────────

_MONITORED_CITIES: list[tuple[str, float, float]] = [
    ("Chennai", 13.08, 80.27),
    ("Mumbai", 19.07, 72.87),
    ("Delhi", 28.61, 77.20),
    ("Kolkata", 22.57, 88.36),
    ("Bangalore", 12.97, 77.59),
    ("New York", 40.71, -74.01),
    ("Los Angeles", 34.05, -118.24),
    ("Houston", 29.76, -95.37),
    ("Miami", 25.77, -80.19),
    ("Tokyo", 35.68, 139.69),
    ("Jakarta", -6.21, 106.84),
    ("Dhaka", 23.81, 90.41),
    ("Manila", 14.59, 120.98),
    ("Lagos", 6.45, 3.40),
    ("Cairo", 30.04, 31.24),
]

WEATHER_ALERT_KEYWORDS = {
    "thunderstorm": 6.5,
    "tornado": 9.0,
    "hurricane": 9.5,
    "cyclone": 9.0,
    "typhoon": 9.0,
    "extreme": 7.5,
    "heavy rain": 5.5,
    "flood": 8.0,
    "blizzard": 7.0,
    "heatwave": 6.5,
    "cold wave": 6.0,
    "dust storm": 5.5,
    "fog": 3.5,
}


@_retry()
async def _fetch_city_weather(
    client: httpx.AsyncClient,
    city: str,
    lat: float,
    lon: float,
    api_key: str = None,  # not needed anymore
) -> list[dict]:
    """Fetch weather using Open-Meteo (no API key required)."""

    events = []

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current_weather": True,
    }

    try:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

        current = data.get("current_weather", {})

        temp = current.get("temperature", 25)
        wind = current.get("windspeed", 0)
        weather_code = current.get("weathercode", -1)

        # Simple mapping of weather codes to description
        WEATHER_CODES = {
            0: "Clear sky",
            1: "Mainly clear",
            2: "Partly cloudy",
            3: "Overcast",
            45: "Fog",
            48: "Depositing rime fog",
            51: "Light drizzle",
            61: "Rain",
            71: "Snow",
            80: "Rain showers",
            95: "Thunderstorm",
        }

        w_desc = WEATHER_CODES.get(weather_code, "Unknown")

        # Severity scoring logic
        score = 0.0

        for kw, sc in WEATHER_ALERT_KEYWORDS.items():
            if kw in w_desc.lower():
                score = max(score, sc)

        # Wind-based severity
        if wind > 15:
            score = max(score, 5.0 + min(wind / 10, 4.0))

        # Temperature-based severity
        if temp > 45 or temp < 0:
            score = max(score, 6.5)

        # Extreme weather codes
        if weather_code in [95]:  # thunderstorm
            score = max(score, 7.5)

        if score >= 5.0:
            events.append(
                make_event(
                    event_type="Severe Weather",
                    title=f"{w_desc} – {city}",
                    location=city,
                    severity_score=score,
                    timestamp=utc_now(),
                    source="Open-Meteo",
                    latitude=lat,
                    longitude=lon,
                    description=f"Wind: {wind} km/h, Temp: {temp}°C, Condition: {w_desc}",
                )
            )

    except Exception as exc:
        logger.warning(f"Open-Meteo {city}: {exc}")

    return events

async def fetch_openweather() -> list[dict]:
    """Fetch weather data using Open-Meteo (no API key required)."""

    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        results = []
        for city, lat, lon in _MONITORED_CITIES:
            try:
                r = await _fetch_city_weather(client, city, lat, lon)
                results.append(r)
            except Exception as e:
                logger.debug(f"Weather city error: {e}")
            await asyncio.sleep(0.6)  # Rate limiting protection for Open-Meteo

    events = []
    for r in results:
        if isinstance(r, list):
            events.extend(r)
        elif isinstance(r, Exception):
            logger.debug(f"Weather city error: {r}")

    logger.info(f"Open-Meteo: fetched {len(events)} weather events")
    return events

# ── NewsAPI – Disaster news ────────────────────────────────────────────────────

DISASTER_KEYWORDS = [
    "earthquake", "flood", "hurricane", "cyclone", "typhoon",
    "wildfire", "tsunami", "landslide", "volcano", "tornado",
    "drought", "avalanche", "disaster relief",
]

NEWS_TYPE_MAP = {
    "earthquake": "Earthquake",
    "flood": "Flood",
    "hurricane": "Hurricane",
    "cyclone": "Cyclone",
    "typhoon": "Typhoon",
    "wildfire": "Wildfire",
    "tsunami": "Tsunami",
    "landslide": "Landslide",
    "volcano": "Volcano",
    "tornado": "Tornado",
    "drought": "Drought",
    "avalanche": "Avalanche",
}


@_retry()
async def fetch_news(api_key: str | None = None, page_size: int = 30) -> list[dict]:
    api_key = api_key or os.getenv("NEWS_API_KEY", "")
    if not api_key:
        logger.warning("NEWS_API_KEY not set — skipping news fetch")
        return []

    query = " OR ".join(DISASTER_KEYWORDS[:6])  # keep URL short
    url = "https://newsapi.org/v2/everything"
    params = {
        "q": query,
        "sortBy": "publishedAt",
        "pageSize": page_size,
        "language": "en",
        "apiKey": api_key,
    }

    async with httpx.AsyncClient(timeout=TIMEOUT) as client:
        resp = await client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()

    events = []
    for article in data.get("articles", []):
        title = article.get("title", "") or ""
        desc = article.get("description", "") or ""
        combined = (title + " " + desc).lower()

        event_type = "Disaster News"
        score = 4.0
        for kw, etype in NEWS_TYPE_MAP.items():
            if kw in combined:
                event_type = etype
                score = 5.5
                break

        events.append(
            make_event(
                event_type=event_type,
                title=title[:200],
                location=article.get("source", {}).get("name", "News Source"),
                severity_score=score,
                timestamp=article.get("publishedAt", utc_now()),
                source=f"NewsAPI – {article.get('source', {}).get('name', 'Unknown')}",
                description=clean_text(desc)[:500],
                url=article.get("url", ""),
            )
        )

    logger.info(f"NewsAPI: fetched {len(events)} articles")
    return events


# ── Aggregator ─────────────────────────────────────────────────────────────────

async def fetch_all_events() -> list[dict]:
    """Fetch from all sources concurrently and return combined list."""
    tasks = {}
    
    if os.getenv("ENABLE_NASA", "true").lower() == "true":
        tasks["eonet"] = fetch_nasa_eonet()
    if os.getenv("ENABLE_USGS", "true").lower() == "true":
        tasks["usgs"] = fetch_usgs_earthquakes()
    if os.getenv("ENABLE_WEATHER", "true").lower() == "true":
        tasks["weather"] = fetch_openweather()
    if os.getenv("ENABLE_NEWS", "true").lower() == "true":
        tasks["news"] = fetch_news()
        
    if not tasks:
        logger.warning("All data sources are disabled in configuration.")
        return []

    results = await asyncio.gather(*tasks.values(), return_exceptions=True)
    all_events: list[dict] = []
    for source, result in zip(tasks.keys(), results):
        if isinstance(result, Exception):
            logger.error(f"Source {source} failed: {result}")
        else:
            all_events.extend(result)

    # Sort newest first
    all_events.sort(key=lambda e: e.get("timestamp", ""), reverse=True)
    logger.success(f"Total events fetched: {len(all_events)}")
    return all_events
