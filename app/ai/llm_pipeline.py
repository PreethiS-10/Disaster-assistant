"""
ai/llm_pipeline.py
LangChain LLM factory — supports OpenAI GPT-4o and Mistral.
"""
from __future__ import annotations

import os
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel
from loguru import logger


def _get_provider() -> str:
    return os.getenv("LLM_PROVIDER", "mistral").lower()


@lru_cache(maxsize=1)
def get_llm(temperature: float = 0.2) -> BaseChatModel:
    provider = _get_provider()

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o")
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set in environment.")
        logger.info(f"Using OpenAI model: {model_name}")
        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=api_key,
            max_retries=3,
        )

    elif provider == "mistral":
        from langchain_mistralai import ChatMistralAI
        model_name = os.getenv("MISTRAL_MODEL", "mistral-small")
        api_key = os.getenv("MISTRAL_API_KEY", "")
        if not api_key:
            raise ValueError("MISTRAL_API_KEY is not set in environment.")
        logger.info(f"Using Mistral model: {model_name}")
        return ChatMistralAI(
            model=model_name,
            temperature=temperature,
            api_key=api_key,
        )

    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {provider!r}. Use 'openai' or 'mistral'.")


def invoke_llm(prompt: str, system: str = "") -> str:
    """Convenience wrapper — calls the LLM and returns plain text."""
    from langchain_core.messages import HumanMessage, SystemMessage
    llm = get_llm()
    messages = []
    if system:
        messages.append(SystemMessage(content=system))
    messages.append(HumanMessage(content=prompt))
    try:
        response = llm.invoke(messages)
        return response.content.strip()
    except Exception as exc:
        logger.error(f"LLM invocation error: {exc}")
        raise
