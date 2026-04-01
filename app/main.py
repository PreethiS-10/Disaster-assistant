"""
app/main.py
FastAPI application entry point with lifespan, CORS and background refresh.
"""
from __future__ import annotations

import asyncio
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

load_dotenv()

from app.utils.helpers import setup_logger
from app.routes import router, refresh_cache
from app.rag.retriever import build_vectorstore

setup_logger(os.getenv("LOG_LEVEL", "INFO"))

REFRESH_INTERVAL = int(os.getenv("REFRESH_INTERVAL", "60"))
_refresh_task: asyncio.Task | None = None


async def _background_refresh():
    while True:
        try:
            await asyncio.wait_for(refresh_cache(), timeout=30)
        except asyncio.TimeoutError:
            logger.warning("Refresh timeout")
        except Exception as exc:
            logger.error(f"Background refresh failed: {exc}")

        await asyncio.sleep(REFRESH_INTERVAL)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _refresh_task
    logger.info("🚀 AI Disaster Response Assistant starting up...")

    # Initial data fetch
    try:
        await refresh_cache()
    except Exception as exc:
        logger.warning(f"Initial fetch failed (will retry): {exc}")

    # Build RAG vector store
    try:
        vs = build_vectorstore()
        if vs is None:
            logger.warning("RAG vectorstore not available — fallback mode")
        else:
            logger.success("RAG initialized successfully")
    except Exception as exc:
        logger.warning(f"RAG init failed (non-critical): {exc}")

    # Start background refresh
    _refresh_task = asyncio.create_task(_background_refresh())
    logger.success(f"Background refresh started (interval: {REFRESH_INTERVAL}s)")

    yield

    # Cleanup
    if _refresh_task:
        _refresh_task.cancel()
        try:
            await _refresh_task
        except asyncio.CancelledError:
            pass
    logger.info("Shutting down...")


app = FastAPI(
    title="AI Disaster Response Assistant",
    description="Real-time disaster monitoring and AI-powered response system",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow Streamlit dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "name": "AI Disaster Response Assistant",
        "version": "1.0.0",
        "docs": "/docs",
        "api": "/api/v1",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=int(os.getenv("BACKEND_PORT", "8000")),
        reload=False,
        log_level="info",
    )
