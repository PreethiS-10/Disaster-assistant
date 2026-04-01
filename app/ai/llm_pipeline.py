"""
ai/llm_pipeline.py
LangChain LLM factory — supports OpenAI, Mistral, and Ollama.
"""
from __future__ import annotations

import os
from functools import lru_cache

from langchain_core.language_models.chat_models import BaseChatModel
from loguru import logger
from langchain.globals import set_llm_cache
from langchain_community.cache import SQLiteCache

# Enable default caching for standard LLM queries
set_llm_cache(SQLiteCache(database_path=".langchain.db"))


def _get_provider() -> str:
    return os.getenv("LLM_PROVIDER", "ollama").lower()


@lru_cache(maxsize=1)
def get_llm(temperature: float = 0.2) -> BaseChatModel:
    provider = _get_provider()

    # 🔵 OpenAI
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        model_name = os.getenv("OPENAI_MODEL", "gpt-4o")
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise ValueError("OPENAI_API_KEY is not set.")

        logger.info(f"Using OpenAI model: {model_name}")

        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=api_key,
            max_retries=3,
        )

    # 🟢 Mistral API
    elif provider == "mistral":
        from langchain_mistralai import ChatMistralAI

        model_name = os.getenv("MISTRAL_MODEL", "mistral-small")
        api_key = os.getenv("MISTRAL_API_KEY", "")
        if not api_key:
            raise ValueError("MISTRAL_API_KEY is not set.")

        logger.info(f"Using Mistral model: {model_name}")

        return ChatMistralAI(
            model=model_name,
            temperature=temperature,
            api_key=api_key,
        )

    # 🔥 🧠 OLLAMA (LOCAL)
    elif provider == "ollama":
        from langchain_community.chat_models import ChatOllama

        model_name = os.getenv("OLLAMA_MODEL", "mistral")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434")

        logger.info(f"Using Ollama model: {model_name} @ {base_url}")

        return ChatOllama(
            model=model_name,
            base_url=base_url,
            temperature=temperature,
        )

    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER: {provider!r}. Use 'openai', 'mistral', or 'ollama'."
        )


import time

def invoke_llm(prompt: str, system: str = "") -> str:
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = get_llm()

    messages = []
    if system:
        messages.append(SystemMessage(content=system))
    messages.append(HumanMessage(content=prompt))

    for attempt in range(5):  # 🔥 retry logic
        try:
            response = llm.invoke(messages)
            return response.content.strip()

        except Exception as exc:
            logger.warning(f"LLM retry {attempt+1}: {exc}")
            time.sleep(2)

    raise Exception("LLM failed after retries")