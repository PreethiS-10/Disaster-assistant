"""
app/routes.py
FastAPI route definitions for the Disaster AI backend.
"""
from __future__ import annotations

import asyncio
from typing import Optional

from fastapi import APIRouter, Query, HTTPException, Body
from pydantic import BaseModel
from loguru import logger

from app.data.api_clients import fetch_all_events
from app.data.data_processor import process_events, filter_events, summary_stats
from app.ai.summarizer import summarise_event, summarise_bulk
from app.ai.extractor import extract_entities
from app.ai.translator import translate, generate_alert_multilang, SUPPORTED_LANGUAGES
from app.ai.response_generator import generate_response, rank_events_by_urgency, generate_situation_report
from app.rag.retriever import answer_query
from app.utils.helpers import events_near

router = APIRouter()

# ── In-memory event cache ─────────────────────────────────────────────────────
_event_cache: list[dict] = []
_cache_lock = asyncio.Lock()


async def refresh_cache() -> list[dict]:
    global _event_cache
    raw = await fetch_all_events()
    processed = process_events(raw)
    async with _cache_lock:
        _event_cache = processed
    logger.info(f"Cache refreshed: {len(_event_cache)} events")
    return _event_cache


# ── Request/Response models ────────────────────────────────────────────────────

class TranslateRequest(BaseModel):
    text: str
    target_lang: str = "ta"
    source_lang: str = "en"


class RAGQueryRequest(BaseModel):
    question: str


class NearbyRequest(BaseModel):
    latitude: float
    longitude: float
    radius_km: float = 500.0


# ── Routes ─────────────────────────────────────────────────────────────────────

@router.get("/health")
async def health():
    return {"status": "ok", "service": "AI Disaster Response Assistant"}


@router.get("/events")
async def get_events(
    event_type: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    keyword: Optional[str] = Query(None),
    limit: int = Query(100, ge=1, le=500),
    refresh: bool = Query(False),
):
    """Get all processed events with optional filters."""
    global _event_cache

    if refresh or not _event_cache:
        await refresh_cache()

    event_types = [event_type] if event_type else None
    severity_levels = [severity] if severity else None

    filtered = filter_events(
        _event_cache,
        event_types=event_types,
        severity_levels=severity_levels,
        keyword=keyword,
    )

    return {
        "total": len(filtered),
        "events": filtered[:limit],
    }


@router.get("/events/stats")
async def get_stats():
    """Return summary statistics for the current event cache."""
    global _event_cache
    if not _event_cache:
        await refresh_cache()
    return summary_stats(_event_cache)


@router.post("/events/refresh")
async def force_refresh():
    """Force a refresh of the event cache from all APIs."""
    events = await refresh_cache()
    return {"message": "Cache refreshed", "count": len(events)}


@router.get("/events/{event_idx}/summary")
async def get_event_summary(event_idx: int):
    """Get an LLM-generated summary for a specific event."""
    global _event_cache
    if not _event_cache:
        await refresh_cache()
    if event_idx < 0 or event_idx >= len(_event_cache):
        raise HTTPException(status_code=404, detail="Event not found")
    event = _event_cache[event_idx]
    summary = summarise_event(event)
    return {"event_id": event_idx, "summary": summary}


@router.get("/events/{event_idx}/response")
async def get_event_response(event_idx: int):
    """Get emergency response recommendations for a specific event."""
    global _event_cache
    if not _event_cache:
        await refresh_cache()
    if event_idx < 0 or event_idx >= len(_event_cache):
        raise HTTPException(status_code=404, detail="Event not found")
    event = _event_cache[event_idx]
    response = generate_response(event)
    return {"event_id": event_idx, "response": response}


@router.get("/events/{event_idx}/extract")
async def get_event_entities(event_idx: int):
    """Extract entities from a specific event."""
    global _event_cache
    if not _event_cache:
        await refresh_cache()
    if event_idx < 0 or event_idx >= len(_event_cache):
        raise HTTPException(status_code=404, detail="Event not found")
    event = _event_cache[event_idx]
    text = f"{event.get('title', '')} {event.get('description', '')}"
    entities = extract_entities(text)
    return {"event_id": event_idx, "entities": entities}


@router.get("/events/{event_idx}/alert")
async def get_event_alert(event_idx: int, langs: str = "en,ta,hi"):
    """Generate multi-language alerts for a specific event."""
    global _event_cache
    if not _event_cache:
        await refresh_cache()
    if event_idx < 0 or event_idx >= len(_event_cache):
        raise HTTPException(status_code=404, detail="Event not found")
    event = _event_cache[event_idx]
    lang_list = [l.strip() for l in langs.split(",")]
    alerts = generate_alert_multilang(event, languages=lang_list)
    return {"event_id": event_idx, "alerts": alerts}


@router.post("/events/nearby")
async def get_nearby_events(req: NearbyRequest):
    """Get events near a given location."""
    global _event_cache
    if not _event_cache:
        await refresh_cache()
    nearby = events_near(_event_cache, req.latitude, req.longitude, req.radius_km)
    return {"count": len(nearby), "events": nearby}


@router.get("/briefing")
async def get_briefing():
    """Get an executive briefing across all current events."""
    global _event_cache
    if not _event_cache:
        await refresh_cache()
    ranked = rank_events_by_urgency(list(_event_cache))
    briefing = summarise_bulk(ranked[:10])
    sitrep = generate_situation_report(ranked[:10])
    return {"briefing": briefing, "sitrep": sitrep}


@router.post("/translate")
async def translate_text(req: TranslateRequest):
    """Translate disaster text between languages."""
    if req.target_lang not in SUPPORTED_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported language. Supported: {list(SUPPORTED_LANGUAGES.keys())}",
        )
    result = translate(req.text, target_lang=req.target_lang, source_lang=req.source_lang)
    return {
        "source_lang": req.source_lang,
        "target_lang": req.target_lang,
        "original": req.text,
        "translated": result,
    }


@router.post("/rag/query")
async def rag_query(req: RAGQueryRequest):
    """Query the RAG system with a disaster safety question."""
    if not req.question or len(req.question.strip()) < 5:
        raise HTTPException(status_code=400, detail="Question too short")
    answer = answer_query(req.question)
    return {"question": req.question, "answer": answer}


@router.get("/languages")
async def list_languages():
    """List supported languages for translation."""
    return {"languages": SUPPORTED_LANGUAGES}
