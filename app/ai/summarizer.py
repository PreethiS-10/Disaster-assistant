"""
ai/summarizer.py
Summarise disaster events using LangChain.
"""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from loguru import logger

from .llm_pipeline import get_llm


_SYSTEM = (
    "You are an expert disaster management analyst. "
    "Your summaries are concise, factual, and actionable. "
    "Always include: what happened, where, severity, and immediate implications. "
    "Respond in 2–4 sentences."
)

_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", _SYSTEM),
        (
            "human",
            (
                "Summarise this disaster event:\n\n"
                "Type: {event_type}\n"
                "Title: {title}\n"
                "Location: {location}\n"
                "Severity Score: {severity_score}/10\n"
                "Time: {timestamp}\n"
                "Details: {description}\n\n"
                "Write a concise professional summary:"
            ),
        ),
    ]
)


def summarise_event(event: dict) -> str:
    """Return a 2–4 sentence LLM summary for a single event."""
    try:
        chain = _PROMPT | get_llm() | StrOutputParser()
        summary = chain.invoke(
            {
                "event_type": event.get("event_type", "Unknown"),
                "title": event.get("title", ""),
                "location": event.get("location", "Unknown"),
                "severity_score": event.get("severity_score", 5),
                "timestamp": event.get("timestamp", "Unknown"),
                "description": event.get("description", "No details available."),
            }
        )
        logger.debug(f"Summarised: {event.get('title', '')[:60]}")
        return summary
    except Exception as exc:
        logger.error(f"Summarisation failed: {exc}")
        return f"[Summarisation unavailable] {event.get('description', '')[:200]}"


def summarise_bulk(events: list[dict], max_events: int = 5) -> str:
    """
    Produce an executive summary across multiple events.
    Used for the dashboard's top-level briefing.
    """
    if not events:
        return "No active disaster events at this time."

    top = events[:max_events]
    lines = []
    for ev in top:
        lines.append(
            f"• {ev.get('icon', '⚠️')} {ev.get('title', 'Unnamed')} "
            f"[{ev.get('severity', 'unknown').upper()}] — {ev.get('location', 'Unknown location')}"
        )
    events_text = "\n".join(lines)

    system = (
        "You are a senior emergency coordinator providing a high-level briefing. "
        "Be direct, urgent where appropriate, and suggest overall priorities."
    )
    prompt = (
        f"Provide an executive disaster briefing based on these active events:\n\n"
        f"{events_text}\n\n"
        f"In 3–5 sentences, summarise the overall situation and recommended priorities."
    )

    try:
        from .llm_pipeline import invoke_llm
        return invoke_llm(prompt, system=system)
    except Exception as exc:
        logger.error(f"Bulk summarisation failed: {exc}")
        return f"Active disasters:\n{events_text}"
