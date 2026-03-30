"""
ai/response_generator.py
Generate actionable emergency response suggestions and risk scoring.
"""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from loguru import logger

from .llm_pipeline import get_llm, invoke_llm

# ── Response suggestion prompt ─────────────────────────────────────────────────

_RESPONSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a senior emergency management expert. "
                "Provide specific, actionable, prioritised response recommendations. "
                "Include: immediate actions, evacuation guidance if needed, "
                "shelters/resources, authorities to contact, and safety precautions. "
                "Be direct and use numbered lists. Consider the severity and location."
            ),
        ),
        (
            "human",
            (
                "Generate emergency response recommendations for:\n\n"
                "Event: {title}\n"
                "Type: {event_type}\n"
                "Location: {location}\n"
                "Severity: {severity} ({severity_score}/10)\n"
                "Description: {description}\n\n"
                "Provide:\n"
                "1. Immediate actions (next 1 hour)\n"
                "2. Evacuation zones/guidance (if applicable)\n"
                "3. Emergency contacts and resources\n"
                "4. Safety precautions\n"
                "5. What to bring/prepare\n\n"
                "Be specific to the location and disaster type:"
            ),
        ),
    ]
)


def generate_response(event: dict) -> str:
    """Generate emergency response recommendations for a disaster event."""
    try:
        chain = _RESPONSE_PROMPT | get_llm(temperature=0.3) | StrOutputParser()
        response = chain.invoke(
            {
                "title": event.get("title", "Unknown Event"),
                "event_type": event.get("event_type", "Disaster"),
                "location": event.get("location", "Unknown"),
                "severity": event.get("severity", "unknown").upper(),
                "severity_score": event.get("severity_score", 5),
                "description": event.get("description", "No details available.")[:800],
            }
        )
        logger.debug(f"Generated response for: {event.get('title', '')[:60]}")
        return response
    except Exception as exc:
        logger.error(f"Response generation failed: {exc}")
        return _fallback_response(event)


def _fallback_response(event: dict) -> str:
    etype = event.get("event_type", "disaster")
    return (
        f"EMERGENCY RESPONSE — {etype.upper()}\n\n"
        "1. IMMEDIATE: Follow instructions from local emergency services.\n"
        "2. EVACUATION: If ordered to evacuate, do so immediately.\n"
        "3. CONTACTS: Call 112 (India) / 911 (US) for emergencies.\n"
        "4. SAFETY: Stay away from affected areas. Monitor official broadcasts.\n"
        "5. PREPARE: Keep emergency kit ready (water, food, documents, medicines).\n"
    )


# ── Risk scoring ───────────────────────────────────────────────────────────────

def compute_risk_score(event: dict) -> float:
    """
    Compute a composite risk score (1–10) based on multiple factors.
    Uses LLM for nuanced assessment when description is rich enough.
    """
    base_score = float(event.get("severity_score", 5.0))
    desc = event.get("description", "")

    # Keyword boosters
    boosters = {
        "casualt": 1.5, "death": 1.5, "killed": 1.5, "dead": 1.0,
        "evacuate": 0.8, "missing": 0.8, "collapse": 1.2,
        "tsunami warning": 2.0, "category 4": 1.8, "category 5": 2.0,
        "magnitude 7": 1.5, "magnitude 8": 2.0, "magnitude 9": 2.5,
        "radioactive": 2.5, "chemical": 1.5, "toxic": 1.5,
        "wildfire spreading": 1.2, "out of control": 1.0,
    }
    combined = (event.get("title", "") + " " + desc).lower()
    boost = sum(v for k, v in boosters.items() if k in combined)

    raw = min(10.0, base_score + boost * 0.4)
    return round(raw, 2)


def rank_events_by_urgency(events: list[dict]) -> list[dict]:
    """Re-rank events using composite risk score."""
    for ev in events:
        ev["risk_score"] = compute_risk_score(ev)
    return sorted(events, key=lambda e: -e["risk_score"])


# ── Briefing generation ────────────────────────────────────────────────────────

def generate_situation_report(events: list[dict], location: str = "Global") -> str:
    """Generate a situation report (SITREP) for a set of events."""
    if not events:
        return "No active disaster events requiring immediate response."

    high = [e for e in events if e.get("severity") == "high"]
    medium = [e for e in events if e.get("severity") == "medium"]

    summary_lines = []
    for ev in events[:10]:
        summary_lines.append(
            f"- {ev.get('icon', '⚠️')} {ev.get('title', 'Unknown')} "
            f"[{ev.get('severity', '?').upper()}] | {ev.get('location', 'Unknown')}"
        )

    prompt = (
        f"Generate a concise Situation Report (SITREP) for emergency coordinators.\n\n"
        f"Area of Concern: {location}\n"
        f"Total Active Events: {len(events)}\n"
        f"High Priority: {len(high)}, Medium: {len(medium)}\n\n"
        f"Active Events:\n" + "\n".join(summary_lines) + "\n\n"
        f"SITREP (include: overall threat level, top priorities, recommended actions):"
    )

    system = (
        "You are a senior emergency coordinator writing a formal SITREP. "
        "Use concise, professional language. Include threat assessment and priorities."
    )

    try:
        return invoke_llm(prompt, system=system)
    except Exception as exc:
        logger.error(f"SITREP generation failed: {exc}")
        return f"Active disasters: {len(events)} events, {len(high)} high priority."
