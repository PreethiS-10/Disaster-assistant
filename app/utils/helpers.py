"""
utils/helpers.py
Shared utility functions used across the project.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

import pytz
from loguru import logger


# ── Logging setup ─────────────────────────────────────────────────────────────

def setup_logger(level: str = "INFO") -> None:
    """Configure loguru for structured logging."""
    logger.remove()
    logger.add(
        "logs/disaster_ai.log",
        rotation="10 MB",
        retention="7 days",
        compression="gz",
        level=level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {name}:{line} | {message}",
        enqueue=True,
    )
    logger.add(
        lambda msg: print(msg, end=""),
        level=level,
        colorize=True,
        format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | {message}",
    )


# ── Event deduplication ───────────────────────────────────────────────────────

def event_fingerprint(event: dict) -> str:
    """
    Create a stable hash for an event so duplicates from different sources
    can be detected and removed.
    """
    key = (
        f"{event.get('event_type', '').lower()}"
        f"|{event.get('location', '').lower()}"
        f"|{event.get('timestamp', '')[:13]}"  # hour-level granularity
    )
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def deduplicate_events(events: list[dict]) -> list[dict]:
    """Remove duplicate events by fingerprint, keeping the highest severity."""
    seen: dict[str, dict] = {}
    for ev in events:
        fp = event_fingerprint(ev)
        if fp not in seen:
            seen[fp] = ev
        else:
            # Keep the one with higher severity score
            if ev.get("severity_score", 0) > seen[fp].get("severity_score", 0):
                seen[fp] = ev
    result = list(seen.values())
    logger.debug(f"Deduplication: {len(events)} → {len(result)} events")
    return result


# ── Severity helpers ───────────────────────────────────────────────────────────

SEVERITY_THRESHOLDS = {
    "earthquake": {
        "high": 6.0,
        "medium": 4.0,
    },
    "flood": {"high": 7, "medium": 4},
    "wildfire": {"high": 7, "medium": 4},
    "hurricane": {"high": 3, "medium": 1},  # category scale
    "default": {"high": 7, "medium": 4},
}

SEVERITY_LABELS = {
    "high": "🔴 High",
    "medium": "🟡 Medium",
    "low": "🟢 Low",
}

COLOR_MAP = {
    "high": "#ef4444",
    "medium": "#f59e0b",
    "low": "#22c55e",
}


def classify_severity(score: float) -> str:
    if score >= 7:
        return "high"
    elif score >= 4:
        return "medium"
    return "low"


def severity_color(level: str) -> str:
    return COLOR_MAP.get(level, "#6b7280")


# ── Time utilities ─────────────────────────────────────────────────────────────

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def format_timestamp(ts: str | None) -> str:
    if not ts:
        return "Unknown"
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M UTC")
    except Exception:
        return ts


def time_ago(ts: str | None) -> str:
    """Human-readable time delta, e.g. '2 hours ago'."""
    if not ts:
        return "Unknown"
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        now = datetime.now(timezone.utc)
        diff = now - dt
        seconds = int(diff.total_seconds())
        if seconds < 60:
            return "just now"
        elif seconds < 3600:
            return f"{seconds // 60}m ago"
        elif seconds < 86400:
            return f"{seconds // 3600}h ago"
        else:
            return f"{seconds // 86400}d ago"
    except Exception:
        return ts


# ── Geo helpers ────────────────────────────────────────────────────────────────

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Distance in km between two lat/lon points."""
    import math
    R = 6371.0
    φ1, φ2 = math.radians(lat1), math.radians(lat2)
    dφ = math.radians(lat2 - lat1)
    dλ = math.radians(lon2 - lon1)
    a = math.sin(dφ / 2) ** 2 + math.cos(φ1) * math.cos(φ2) * math.sin(dλ / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def events_near(
    events: list[dict],
    lat: float,
    lon: float,
    radius_km: float = 500.0,
) -> list[dict]:
    nearby = []
    for ev in events:
        elat = ev.get("latitude")
        elon = ev.get("longitude")
        if elat is None or elon is None:
            continue
        try:
            d = haversine_km(lat, lon, float(elat), float(elon))
            if d <= radius_km:
                ev = dict(ev)
                ev["distance_km"] = round(d, 1)
                nearby.append(ev)
        except Exception:
            pass
    return sorted(nearby, key=lambda e: e.get("distance_km", 999))


# ── Text helpers ───────────────────────────────────────────────────────────────

def truncate(text: str, max_chars: int = 300) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "…"


def clean_text(text: str) -> str:
    """Strip HTML tags and normalise whitespace."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def safe_json(obj: Any) -> str:
    try:
        return json.dumps(obj, default=str, ensure_ascii=False, indent=2)
    except Exception as exc:
        return f"<serialization error: {exc}>"
