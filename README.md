# 🌍 AI Disaster Response Assistant

> **Real-time disaster monitoring and AI-powered emergency response system**  
> Built with FastAPI · LangChain · Streamlit · GPT-4 / Mistral

---

## ✨ Features

| Feature | Description |
|---|---|
| 🛰️ **Real-time Data** | NASA EONET, USGS Earthquakes, OpenWeatherMap, NewsAPI — refreshed every 60s |
| 🤖 **GenAI Processing** | LangChain + GPT-4o/Mistral: summarisation, entity extraction, response generation |
| 🗺️ **Interactive Map** | Folium map with colour-coded severity markers and location search |
| 🚨 **Smart Alerts** | "Disasters Near Me" with configurable radius + multi-language alerts |
| 🌐 **Translation** | English ↔ Tamil / Hindi / French / Spanish / Arabic via LLM |
| 📚 **RAG Q&A** | Ask disaster safety questions — answered from built-in guidelines |
| 📊 **Analytics** | Severity distribution, type breakdown, risk score histogram |
| 🐳 **Docker Ready** | Single `docker compose up` to run everything |

---

## 🚀 Quick Start

### 1. Clone & Configure

```bash
git clone https://github.com/your-org/disaster-ai.git
cd disaster-ai

# Copy environment template
cp .env.example .env
```

Edit `.env` and fill in your API keys:

```bash
# Required: choose one LLM provider
OPENAI_API_KEY=sk-...           # for GPT-4o
# OR
MISTRAL_API_KEY=...             # for Mistral
LLM_PROVIDER=openai             # or mistral

# Optional but recommended
OPENWEATHER_API_KEY=...         # for weather alerts
NEWS_API_KEY=...                # for disaster news
```

> **Note:** NASA EONET and USGS are free APIs — no key needed.

---

### 2. Install & Run (local)

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Terminal 1: Start FastAPI backend
python -m app.main
# → http://localhost:8000/docs

# Terminal 2: Start Streamlit dashboard
streamlit run dashboard/streamlit_app.py \
  --theme.base dark \
  --theme.primaryColor "#818cf8"
# → http://localhost:8501
```

---

### 3. Run with Docker

```bash
# Build and start (both services)
docker compose up --build

# Dashboard: http://localhost:8501
# API docs:   http://localhost:8000/docs
```

---

## 🗂️ Project Structure

```
disaster-ai/
│
├── app/
│   ├── main.py                  ← FastAPI app + background refresh
│   ├── routes.py                ← All API endpoints
│   │
│   ├── ai/
│   │   ├── llm_pipeline.py      ← LangChain LLM factory (OpenAI / Mistral)
│   │   ├── summarizer.py        ← Event + bulk summarisation
│   │   ├── extractor.py         ← Entity extraction (location, casualties…)
│   │   ├── translator.py        ← Multi-language translation
│   │   └── response_generator.py← Emergency response plans + risk scoring
│   │
│   ├── data/
│   │   ├── api_clients.py       ← NASA EONET, USGS, OpenWeather, NewsAPI
│   │   └── data_processor.py    ← Normalise, validate, deduplicate, filter
│   │
│   ├── rag/
│   │   └── retriever.py         ← FAISS vector store + RAG Q&A pipeline
│   │
│   └── utils/
│       └── helpers.py           ← Logging, deduplication, geo, text utils
│
├── dashboard/
│   └── streamlit_app.py         ← Complete Streamlit UI
│
├── data/
│   └── guidelines/              ← Drop PDFs/TXTs here for RAG
│       └── disaster_safety_guidelines.txt
│
├── .env.example
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## 🔌 API Reference

Base URL: `http://localhost:8000/api/v1`

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/events` | Get all events (supports `?event_type=`, `?severity=`, `?keyword=`) |
| GET | `/events/stats` | Summary statistics |
| POST | `/events/refresh` | Force data refresh |
| GET | `/events/{idx}/summary` | AI summary for event |
| GET | `/events/{idx}/response` | Emergency response plan |
| GET | `/events/{idx}/extract` | Entity extraction |
| GET | `/events/{idx}/alert?langs=en,ta,hi` | Multi-language alert |
| POST | `/events/nearby` | Events near a lat/lon |
| GET | `/briefing` | Executive briefing + SITREP |
| POST | `/translate` | Translate text |
| POST | `/rag/query` | Disaster safety Q&A |
| GET | `/languages` | Supported languages |

Full interactive docs: `http://localhost:8000/docs`

---

## 🌐 Data Sources

| Source | API | Data Type | Key Required |
|---|---|---|---|
| [NASA EONET](https://eonet.gsfc.nasa.gov/) | v3 | Natural events (fires, storms, floods) | ❌ Free |
| [USGS Earthquake](https://earthquake.usgs.gov/fdsnws/event/1/) | GeoJSON | Earthquake data | ❌ Free |
| [OpenWeatherMap](https://openweathermap.org/api) | One Call 3.0 | Weather alerts | ✅ Required |
| [NewsAPI](https://newsapi.org/) | v2 | Disaster news | ✅ Required |

---

## 🤖 AI Capabilities

### Summarisation
```python
from app.ai.summarizer import summarise_event
summary = summarise_event(event_dict)
```

### Entity Extraction
```python
from app.ai.extractor import extract_entities
entities = extract_entities("M7.2 earthquake near Chennai, 50 casualties reported")
# → { "locations": ["Chennai"], "severity_score": 8.5, "casualties": 50, ... }
```

### Translation
```python
from app.ai.translator import translate
tamil_alert = translate("Flood warning issued for Chennai", target_lang="ta")
```

### Emergency Response
```python
from app.ai.response_generator import generate_response
plan = generate_response(event_dict)
```

### RAG Q&A
```python
from app.rag.retriever import answer_query
answer = answer_query("What should I do during an earthquake?")
```

---

## 📚 Adding RAG Guidelines

Drop any `.txt` or `.pdf` file into `data/guidelines/` and restart the application. The RAG system will automatically index them.

```bash
cp my_emergency_protocol.pdf data/guidelines/
# Restart app — files will be auto-indexed
```

---

## ⚙️ Configuration

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `openai` | `openai` or `mistral` |
| `OPENAI_MODEL` | `gpt-4o` | OpenAI model name |
| `REFRESH_INTERVAL` | `60` | Cache refresh interval (seconds) |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `BACKEND_PORT` | `8000` | FastAPI port |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Streamlit Dashboard                           │
│  Live Feed │ Map │ Analytics │ Alerts │ Q&A │ Translate          │
└───────────────────────────┬─────────────────────────────────────┘
                            │ HTTP
┌───────────────────────────▼─────────────────────────────────────┐
│                      FastAPI Backend                             │
│  /events │ /briefing │ /translate │ /rag/query                   │
└──────┬────────┬──────────┬──────────────────────────────────────┘
       │        │          │
  ┌────▼───┐ ┌──▼────┐ ┌──▼────────────────────────────┐
  │  Data  │ │  AI   │ │           RAG                  │
  │Sources │ │Layer  │ │  FAISS + LangChain + LLM       │
  │        │ │       │ │  data/guidelines/*.txt,*.pdf   │
  │ EONET  │ │ GPT-4 │ └────────────────────────────────┘
  │ USGS   │ │   or  │
  │ OWM    │ │Mistral│
  │ News   │ └───────┘
  └────────┘
```

---

## 🛠️ Troubleshooting

**API keys not working?**
- Verify keys in `.env` file (no quotes, no spaces)
- Ensure `LLM_PROVIDER` matches your key (`openai` or `mistral`)

**No events showing?**
- NASA EONET and USGS work without keys — check internet connection
- Run `python -c "import asyncio; from app.data.api_clients import fetch_all_events; print(asyncio.run(fetch_all_events()))"`

**RAG not finding answers?**
- Check that `OPENAI_API_KEY` is set (needed for embeddings)
- Add documents to `data/guidelines/`
- System falls back to direct LLM answers if embeddings fail

**Streamlit can't connect to backend?**
- Ensure backend is running on port 8000
- Dashboard runs standalone — it imports backend modules directly

---

## 📄 License

MIT License — see LICENSE file for details.

---

## 🙏 Acknowledgements

- [NASA EONET](https://eonet.gsfc.nasa.gov/) for natural event data
- [USGS](https://earthquake.usgs.gov/) for earthquake data
- [LangChain](https://langchain.com/) for LLM orchestration
- [Streamlit](https://streamlit.io/) for the dashboard framework
- [Folium](https://python-visualization.github.io/folium/) for interactive maps
