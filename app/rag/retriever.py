"""
rag/retriever.py
RAG pipeline using LangChain + FAISS for disaster safety Q&A.
Loads guidelines from data/guidelines/ folder.
"""
from __future__ import annotations

import os
import glob
from pathlib import Path
from typing import Optional

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from loguru import logger


_vectorstore: Optional[FAISS] = None
GUIDELINES_DIR = Path(__file__).parent.parent.parent / "data" / "guidelines"


def _get_embeddings():
    """Return embeddings model based on configured provider."""
    provider = os.getenv("LLM_PROVIDER", "openai").lower()
    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(api_key=os.getenv("OPENAI_API_KEY", ""))
    else:
        # Mistral doesn't have official embeddings yet — use OpenAI or local
        try:
            from langchain_openai import OpenAIEmbeddings
            api_key = os.getenv("OPENAI_API_KEY", "")
            if api_key:
                return OpenAIEmbeddings(api_key=api_key)
        except Exception:
            pass
        # Final fallback: simple TF-IDF style (no API needed)
        from langchain_community.embeddings import FakeEmbeddings
        logger.warning("Using FakeEmbeddings — RAG quality will be limited. Set OPENAI_API_KEY for best results.")
        return FakeEmbeddings(size=1536)


def load_documents() -> list:
    """Load all .txt and .pdf files from the guidelines directory."""
    docs = []
    GUIDELINES_DIR.mkdir(parents=True, exist_ok=True)

    # Text files
    for txt_file in GUIDELINES_DIR.glob("*.txt"):
        try:
            loader = TextLoader(str(txt_file), encoding="utf-8")
            docs.extend(loader.load())
            logger.info(f"Loaded guideline: {txt_file.name}")
        except Exception as exc:
            logger.warning(f"Could not load {txt_file}: {exc}")

    # PDF files
    for pdf_file in GUIDELINES_DIR.glob("*.pdf"):
        try:
            loader = PyPDFLoader(str(pdf_file))
            docs.extend(loader.load())
            logger.info(f"Loaded PDF guideline: {pdf_file.name}")
        except Exception as exc:
            logger.warning(f"Could not load {pdf_file}: {exc}")

    if not docs:
        logger.warning("No guideline documents found. Using built-in knowledge.")

    return docs


def _create_built_in_docs() -> list:
    """Create built-in disaster safety knowledge as fallback."""
    from langchain_core.documents import Document

    content = """
# Earthquake Safety Guidelines

## During an Earthquake
- DROP to your hands and knees immediately
- Take COVER under a sturdy desk/table or against an interior wall away from windows
- HOLD ON until shaking stops
- Stay indoors if you are indoors; do not run outside
- If outdoors, move away from buildings, trees, and power lines
- If driving, pull over safely away from bridges and overpasses

## After an Earthquake
- Check yourself and others for injuries
- Be prepared for aftershocks
- Check for gas leaks — if you smell gas, open windows and evacuate
- Inspect utilities before use; do not use electrical switches if gas leak suspected
- Document damage with photos before cleaning up

---

# Flood Safety Guidelines

## Before a Flood
- Know your flood risk zone
- Prepare an emergency kit (water, food, medications, documents)
- Create a family evacuation plan
- Elevate electrical systems and appliances
- Consider flood insurance

## During a Flood
- Move to higher ground immediately if ordered to evacuate
- Never walk, swim, or drive through flood waters
- 6 inches of moving water can knock you down; 12 inches can carry a vehicle
- Disconnect utilities if safe to do so
- Avoid contact with floodwater — it may be contaminated

## After a Flood
- Return home only when authorities say it is safe
- Clean and disinfect everything that got wet
- Watch for mold and structural damage
- Document all damage for insurance

---

# Wildfire Safety Guidelines

## Evacuation
- Leave early — don't wait for evacuation orders if you feel at risk
- Take: medications, important documents, cash, phone chargers, clothes, pets
- Close all windows and doors before leaving
- Follow designated evacuation routes

## If Trapped by Wildfire
- Call 911 immediately; give your location
- Move to an area with less fuel (parking lot, cleared area)
- Get low to the ground to avoid smoke
- Cover yourself with a wool blanket if available

---

# Hurricane/Cyclone Safety Guidelines

## Before the Storm
- Board up windows and secure outdoor objects
- Stock at least 3 days of supplies (water: 1 gallon/person/day)
- Charge all devices; fill car with fuel
- Know your evacuation zone and route
- Evacuate if Category 3+ or if in storm surge zone

## During the Storm
- Stay indoors away from windows
- Shelter in the innermost room on the lowest level
- Do not go outside during the eye of the storm
- Avoid floodwaters

---

# Tsunami Safety Guidelines

## Warning Signs
- Strong earthquake lasting more than 20 seconds
- Ocean suddenly recedes (this is a major warning!)
- Loud ocean roar

## Immediate Actions
- Move inland and to higher ground IMMEDIATELY — do not wait for official warning
- Go at least 100 feet above sea level or 2 miles inland
- Do not return until officials give all-clear

---

# General Emergency Preparedness

## Emergency Kit Contents
- Water: 1 gallon per person per day for 3 days
- Food: 3-day supply of non-perishable items
- Battery-powered or hand-crank radio
- Flashlight and extra batteries
- First aid kit
- Whistle to signal for help
- Dust masks
- Local maps
- Cell phone with chargers and backup battery
- Copies of important documents (in waterproof container)
- Medications and medical items
- Cash in small bills
- Extra clothing and sturdy shoes

## Emergency Contacts (India)
- National Emergency: 112
- Police: 100
- Fire: 101
- Ambulance: 108
- Disaster Management: 1078 (NDMA)
- Coast Guard: 1554

## Emergency Contacts (USA)
- Emergency: 911
- FEMA: 1-800-621-3362
- Red Cross: 1-800-RED-CROSS
- Poison Control: 1-800-222-1222

---

# Landslide Safety

## Warning Signs
- Cracks in ground or pavement
- Unusual sounds (cracking, rumbling)
- Tilted trees or poles
- Sudden changes in stream flow

## Safety Actions
- Move away from the slide path immediately
- Run to the nearest high ground
- Alert others nearby
- Contact authorities after reaching safety

---

# Heat Wave Safety

## Prevention
- Stay in air-conditioned spaces during peak hours (10am-4pm)
- Drink water regularly even if not thirsty
- Wear lightweight, light-colored, loose-fitting clothing
- Check on elderly neighbors and relatives

## Heat Stroke Signs
- High body temperature (above 103°F/39.4°C)
- Hot, red, dry skin
- Rapid, strong pulse
- Possible unconsciousness
- CALL 911 IMMEDIATELY if signs present
"""

    return [Document(page_content=content, metadata={"source": "Built-in Safety Guidelines"})]


def build_vectorstore(force_rebuild: bool = False) -> Optional[FAISS]:
    """Build or load FAISS vector store from guidelines."""
    global _vectorstore

    if _vectorstore is not None and not force_rebuild:
        return _vectorstore

    try:
        embeddings = _get_embeddings()

        # Load documents
        docs = load_documents()
        if not docs:
            docs = _create_built_in_docs()

        # Split into chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=100,
            separators=["\n\n", "\n", "---", ". ", " "],
        )
        chunks = splitter.split_documents(docs)
        logger.info(f"RAG: {len(chunks)} chunks from {len(docs)} documents")

        # Build vector store
        _vectorstore = FAISS.from_documents(chunks, embeddings)
        logger.success("RAG vector store built successfully")
        return _vectorstore

    except Exception as exc:
        logger.error(f"Vector store build failed: {exc}")
        return None


def answer_query(question: str, k: int = 4) -> str:
    """
    Answer a disaster safety question using RAG.
    Falls back to direct LLM if vector store unavailable.
    """
    from app.ai.llm_pipeline import get_llm

    vs = build_vectorstore()

    if vs is None:
        # Direct LLM fallback
        return _direct_llm_answer(question)

    try:
        retriever = vs.as_retriever(search_kwargs={"k": k})

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    (
                        "You are a disaster preparedness expert. "
                        "Answer questions using the provided guidelines context. "
                        "Be specific, actionable, and cite numbered steps where possible. "
                        "If the context doesn't fully cover the question, supplement with general knowledge."
                    ),
                ),
                (
                    "human",
                    (
                        "Context from safety guidelines:\n\n{context}\n\n"
                        "Question: {question}\n\n"
                        "Provide a detailed, helpful answer:"
                    ),
                ),
            ]
        )

        def format_docs(docs):
            return "\n\n".join(
                f"[{doc.metadata.get('source', 'Guidelines')}]\n{doc.page_content}"
                for doc in docs
            )

        chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | get_llm()
            | StrOutputParser()
        )

        answer = chain.invoke(question)
        logger.debug(f"RAG answered: {question[:60]}")
        return answer

    except Exception as exc:
        logger.error(f"RAG query failed: {exc}")
        return _direct_llm_answer(question)


def _direct_llm_answer(question: str) -> str:
    """Direct LLM answer without RAG context."""
    from app.ai.llm_pipeline import invoke_llm
    system = (
        "You are a disaster preparedness and emergency management expert. "
        "Provide accurate, actionable safety guidance."
    )
    try:
        return invoke_llm(question, system=system)
    except Exception as exc:
        return f"I'm unable to answer at this time. Please consult official emergency management resources. ({exc})"
