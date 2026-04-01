"""
ai/extractor.py
Extract structured entities (location, severity, casualties) from disaster text.
"""
from __future__ import annotations

import json
import re

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from loguru import logger

from .llm_pipeline import get_llm

_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a disaster intelligence extraction engine. "
                "Extract structured data from disaster reports. "
                "Respond ONLY with valid JSON. No markdown, no explanation."
            ),
        ),
        (
            "human",
            (
                "Extract entities from this disaster report:\n\n"
                "{text}\n\n"
                "Return JSON with these keys:\n"
                "- locations: list of affected locations\n"
                "- severity: 'low' | 'medium' | 'high'\n"
                "- severity_score: 1-10 number\n"
                "- casualties: estimated number or null\n"
                "- displaced: estimated displaced persons or null\n"
                "- event_type: disaster type\n"
                "- hazards: list of specific hazards mentioned\n"
                "- agencies_involved: list of response agencies mentioned\n"
                "- timeline: list of key timestamps mentioned\n\n"
                "JSON only:"
            ),
        ),
    ]
)


def extract_entities(text: str) -> dict:
    """Extract structured entities from free-form disaster text."""
    if not text or len(text.strip()) < 20:
        return _empty_extraction()
    try:
        chain = _EXTRACTION_PROMPT | get_llm(temperature=0.0) | StrOutputParser()
        raw = chain.invoke({"text": text[:2000]})

        # Strip markdown code fences if present
        raw = re.sub(r"```(?:json)?", "", raw).strip()
        try:
            data = json.loads(raw)
        except:
            logger.warning("Trying relaxed JSON parsing")
            import ast
            data = ast.literal_eval(raw)
        # Validate / fill defaults
        return {
            "locations": data.get("locations", []),
            "severity": data.get("severity", "unknown"),
            "severity_score": float(data.get("severity_score", 5)),
            "casualties": data.get("casualties"),
            "displaced": data.get("displaced"),
            "event_type": data.get("event_type", "Unknown"),
            "hazards": data.get("hazards", []),
            "agencies_involved": data.get("agencies_involved", []),
            "timeline": data.get("timeline", []),
        }
    except json.JSONDecodeError as exc:
        logger.warning(f"Entity extraction JSON parse error: {exc}")
        return _empty_extraction()
    except Exception as exc:
        logger.error(f"Entity extraction failed: {exc}")
        return _empty_extraction()


def _empty_extraction() -> dict:
    return {
        "locations": [],
        "severity": "unknown",
        "severity_score": 5.0,
        "casualties": None,
        "displaced": None,
        "event_type": "Unknown",
        "hazards": [],
        "agencies_involved": [],
        "timeline": [],
    }


def enrich_event_with_entities(event: dict) -> dict:
    """Enrich a single event dict with extracted entities."""
    text = f"{event.get('title', '')} {event.get('description', '')}"
    entities = extract_entities(text)
    event = dict(event)
    event["entities"] = entities
    return event
