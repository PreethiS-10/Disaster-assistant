"""
ai/translator.py
Multi-language translation (English ↔ Tamil) using LangChain.
"""
from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from loguru import logger

from .llm_pipeline import get_llm

SUPPORTED_LANGUAGES = {
    "en": "English",
    "ta": "Tamil",
    "hi": "Hindi",
    "te": "Telugu",
    "fr": "French",
    "es": "Spanish",
    "ar": "Arabic",
}

_TRANSLATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an expert disaster communication translator. "
                "Translate disaster alerts and emergency messages accurately. "
                "Preserve technical terms (magnitude, evacuation, etc.). "
                "Use clear, simple language appropriate for emergency broadcast."
            ),
        ),
        (
            "human",
            (
                "Translate the following disaster alert from {source_lang} to {target_lang}.\n\n"
                "Text:\n{text}\n\n"
                "Provide ONLY the translation, no explanations:"
            ),
        ),
    ]
)


def translate(
    text: str,
    target_lang: str = "ta",
    source_lang: str = "en",
) -> str:
    """
    Translate text between languages.

    Args:
        text: Source text to translate
        target_lang: ISO-639-1 code ('ta', 'hi', 'fr', ...)
        source_lang: ISO-639-1 code of source (default 'en')

    Returns:
        Translated string
    """
    if not text or not text.strip():
        return ""
    if source_lang == target_lang:
        return text

    src_name = SUPPORTED_LANGUAGES.get(source_lang, source_lang)
    tgt_name = SUPPORTED_LANGUAGES.get(target_lang, target_lang)

    try:
        chain = _TRANSLATION_PROMPT | get_llm(temperature=0.1) | StrOutputParser()
        result = chain.invoke(
            {
                "source_lang": src_name,
                "target_lang": tgt_name,
                "text": text[:1500],
            }
        )
        logger.debug(f"Translated {len(text)} chars {source_lang}→{target_lang}")
        return result.strip()
    except Exception as exc:
        logger.error(f"Translation failed ({source_lang}→{target_lang}): {exc}")
        return f"[Translation unavailable] {text}"


def generate_alert_multilang(event: dict, languages: list[str] | None = None) -> dict[str, str]:
    """
    Generate a disaster alert in multiple languages.

    Returns:
        dict mapping language code → alert text
    """
    languages = languages or ["en", "ta", "hi"]

    # Build English alert first
    en_alert = (
        f"⚠️ DISASTER ALERT: {event.get('event_type', 'Disaster')} detected.\n"
        f"Location: {event.get('location', 'Unknown')}\n"
        f"Severity: {event.get('severity', 'Unknown').upper()} "
        f"(Score: {event.get('severity_score', '?')}/10)\n"
        f"Time: {event.get('timestamp', 'Unknown')}\n"
    )

    if event.get("description"):
        en_alert += f"Details: {event['description'][:300]}\n"

    en_alert += "\nStay safe. Follow official guidance. Monitor local authorities."

    results = {"en": en_alert}
    for lang in languages:
        if lang == "en":
            continue
        results[lang] = translate(en_alert, target_lang=lang, source_lang="en")

    return results
