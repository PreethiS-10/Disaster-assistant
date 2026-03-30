"""
data/data_processor.py
Normalise, validate, deduplicate and enrich raw events.
"""
from __future__ import annotations

import re
from typing import Any

from loguru import logger

from app.utils.helpers import (
    classify_severity,
    deduplicate_events,
    utc_now,
    clean_text,
)


# ── Validation ─────────────────────────────────────────────────────────────────

REQUIRED_FIELDS = {"event_type", "title", "location", "severity", "timestamp", "source"}


def validate_event(ev: dict) -> dict | None:
    """Return the event if valid, None otherwise."""
    missing = REQUIRED_FIELDS - set(ev.keys())
    if missing:
        logger.warning(f"Event missing fields {missing}: {ev.get('title', '?')}")
        return None
    if not ev.get("title"):
        return None
    return ev


# ── Normalisation ──────────────────────────────────────────────────────────────

EVENT_TYPE_ALIASES: dict[str, str] = {
    "wildfires": "Wildfire",
    "wildfire": "Wildfire",
    "severe storms": "Severe Storm",
    "severe storm": "Severe Storm",
    "severe weather": "Severe Weather",
    "floods": "Flood",
    "flood": "Flood",
    "volcanoes": "Volcano",
    "volcano": "Volcano",
    "earthquakes": "Earthquake",
    "earthquake": "Earthquake",
    "landslides": "Landslide",
    "landslide": "Landslide",
    "tsunami": "Tsunami",
    "hurricane": "Hurricane",
    "cyclone": "Cyclone",
    "typhoon": "Typhoon",
    "tornado": "Tornado",
    "drought": "Drought",
    "avalanche": "Avalanche",
    "disaster news": "Disaster News",
}

EVENT_ICONS: dict[str, str] = {
    "Wildfire": "🔥",
    "Severe Storm": "⛈️",
    "Severe Weather": "🌩️",
    "Flood": "🌊",
    "Volcano": "🌋",
    "Earthquake": "📳",
    "Landslide": "⛰️",
    "Tsunami": "🌊",
    "Hurricane": "🌀",
    "Cyclone": "🌀",
    "Typhoon": "🌀",
    "Tornado": "🌪️",
    "Drought": "☀️",
    "Avalanche": "❄️",
    "Disaster News": "📰",
}


def normalise_event(ev: dict) -> dict:
    """Standardise fields and add computed fields."""
    ev = dict(ev)

    # Normalise event_type
    raw_type = ev.get("event_type", "Unknown")
    ev["event_type"] = EVENT_TYPE_ALIASES.get(raw_type.lower(), raw_type)
    ev["icon"] = EVENT_ICONS.get(ev["event_type"], "⚠️")

    # Ensure severity is classified
    score = ev.get("severity_score", 5.0)
    ev["severity"] = classify_severity(float(score))

    # Clean text fields
    ev["description"] = clean_text(ev.get("description", ""))
    ev["title"] = clean_text(ev.get("title", ""))[:250]
    ev["location"] = ev.get("location", "Unknown")[:200]

    # Ensure coords are floats or None
    for field in ("latitude", "longitude"):
        val = ev.get(field)
        if val is not None:
            try:
                ev[field] = float(val)
            except (TypeError, ValueError):
                ev[field] = None

    return ev


# ── Pipeline ───────────────────────────────────────────────────────────────────

def process_events(raw_events: list[dict]) -> list[dict]:
    """
    Full processing pipeline:
    1. Validate
    2. Normalise
    3. Deduplicate
    4. Sort by severity then timestamp
    """
    # Validate
    validated = [validate_event(ev) for ev in raw_events]
    validated = [ev for ev in validated if ev is not None]
    logger.debug(f"Validated: {len(validated)}/{len(raw_events)}")

    # Normalise
    normalised = [normalise_event(ev) for ev in validated]

    # Deduplicate
    unique = deduplicate_events(normalised)

    # Sort: severity score desc, then timestamp desc
    unique.sort(
        key=lambda e: (
            -float(e.get("severity_score", 0)),
            e.get("timestamp", ""),
        ),
        reverse=False,
    )
    # Actually reverse only the timestamp part — sort by score desc first
    unique.sort(key=lambda e: -float(e.get("severity_score", 0)))

    logger.success(f"Processed {len(unique)} unique events")
    return unique


def filter_events(
    events: list[dict],
    event_types: list[str] | None = None,
    severity_levels: list[str] | None = None,
    keyword: str | None = None,
) -> list[dict]:
    """Apply UI filters to processed events."""
    filtered = events

    if event_types:
        et_lower = [t.lower() for t in event_types]
        filtered = [e for e in filtered if e.get("event_type", "").lower() in et_lower]

    if severity_levels:
        sl_lower = [s.lower() for s in severity_levels]
        filtered = [e for e in filtered if e.get("severity", "").lower() in sl_lower]

    if keyword:
        kw = keyword.lower()
        filtered = [
            e
            for e in filtered
            if kw in e.get("title", "").lower()
            or kw in e.get("location", "").lower()
            or kw in e.get("description", "").lower()
        ]

    return filtered


def summary_stats(events: list[dict]) -> dict[str, Any]:
    """Compute dashboard summary statistics."""
    total = len(events)
    by_severity: dict[str, int] = {"high": 0, "medium": 0, "low": 0}
    by_type: dict[str, int] = {}
    for ev in events:
        s = ev.get("severity", "low")
        by_severity[s] = by_severity.get(s, 0) + 1
        t = ev.get("event_type", "Unknown")
        by_type[t] = by_type.get(t, 0) + 1

    return {
        "total": total,
        "high": by_severity["high"],
        "medium": by_severity["medium"],
        "low": by_severity["low"],
        "by_type": dict(sorted(by_type.items(), key=lambda x: -x[1])),
        "top_event": events[0] if events else None,
    }
