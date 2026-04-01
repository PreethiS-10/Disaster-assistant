"""
dashboard/streamlit_app.py
AI Disaster Response Assistant — Full Streamlit Dashboard
"""
from __future__ import annotations

import asyncio
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# ── Path setup ─────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import folium
from streamlit_folium import st_folium

# ── Page config (MUST be first Streamlit call) ─────────────────────────────────
st.set_page_config(
    page_title="AI Disaster Response Assistant",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Lazy imports (after dotenv loaded) ────────────────────────────────────────
from app.data.api_clients import fetch_all_events
from app.data.data_processor import process_events, filter_events, summary_stats
from app.ai.summarizer import summarise_event, summarise_bulk
from app.ai.translator import translate, generate_alert_multilang, SUPPORTED_LANGUAGES
from app.ai.response_generator import generate_response, rank_events_by_urgency, generate_situation_report
from app.ai.extractor import extract_entities
from app.rag.retriever import answer_query, build_vectorstore
from app.utils.helpers import events_near, format_timestamp, time_ago, severity_color

# ═══════════════════════════════════════════════════════════════════════════════
#  CSS — Modern dark/light premium styling
# ═══════════════════════════════════════════════════════════════════════════════

CUSTOM_CSS = """
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Root variables ── */
:root {
    --red:    #ef4444;
    --yellow: #f59e0b;
    --green:  #22c55e;
    --blue:   #3b82f6;
    --purple: #8b5cf6;
    --bg-card: rgba(255,255,255,0.04);
    --border:  rgba(255,255,255,0.10);
    --radius:  14px;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Hide Streamlit chrome ── */
#MainMenu, footer, header { visibility: hidden; }
.stDeployButton { display: none; }

/* ── Page background ── */
.stApp {
    background: linear-gradient(135deg, #0f0f1a 0%, #0a0a14 50%, #0d0d1f 100%);
}

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1.1rem 1.4rem;
    backdrop-filter: blur(10px);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
[data-testid="metric-container"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 24px rgba(0,0,0,0.3);
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d0d1f 0%, #111128 100%);
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] .stMarkdown h1,
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #a5b4fc;
}

/* ── Cards ── */
.disaster-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 1rem 1.2rem;
    margin-bottom: 0.7rem;
    transition: all 0.2s ease;
    cursor: pointer;
}
.disaster-card:hover {
    background: rgba(255,255,255,0.07);
    border-color: rgba(255,255,255,0.2);
    transform: translateX(3px);
}

/* ── Severity badges ── */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 99px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
.badge-high   { background: rgba(239,68,68,0.2);  color: #f87171; border: 1px solid rgba(239,68,68,0.4); }
.badge-medium { background: rgba(245,158,11,0.2); color: #fbbf24; border: 1px solid rgba(245,158,11,0.4); }
.badge-low    { background: rgba(34,197,94,0.2);  color: #4ade80; border: 1px solid rgba(34,197,94,0.4); }

/* ── Alert boxes ── */
.alert-high   { background: rgba(239,68,68,0.1);  border-left: 4px solid #ef4444; padding: 0.8rem 1rem; border-radius: 8px; margin: 0.4rem 0; }
.alert-medium { background: rgba(245,158,11,0.1); border-left: 4px solid #f59e0b; padding: 0.8rem 1rem; border-radius: 8px; margin: 0.4rem 0; }
.alert-low    { background: rgba(34,197,94,0.1);  border-left: 4px solid #22c55e; padding: 0.8rem 1rem; border-radius: 8px; margin: 0.4rem 0; }

/* ── Section headers ── */
.section-header {
    font-size: 1.05rem;
    font-weight: 600;
    color: #c7d2fe;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
    margin-bottom: 1rem;
    letter-spacing: 0.03em;
}

/* ── Live pulse animation ── */
@keyframes pulse {
    0%, 100% { opacity: 1; }
    50% { opacity: 0.4; }
}
@keyframes blink {
    0%, 100% { box-shadow: 0 0 20px rgba(239,68,68,0.8), inset 0 0 15px rgba(239,68,68,0.1); border-color: rgba(239,68,68,0.9); }
    50% { box-shadow: 0 0 5px rgba(239,68,68,0.2), inset 0 0 2px rgba(239,68,68,0.0); border-color: rgba(239,68,68,0.4); }
}
.critical-alert {
    animation: blink 1.8s ease-in-out infinite;
    border-left-width: 6px !important;
}
.live-dot {
    display: inline-block;
    width: 8px; height: 8px;
    background: #22c55e;
    border-radius: 50%;
    animation: pulse 1.5s infinite;
    margin-right: 6px;
}

/* ── Scrollable feed ── */
.feed-container {
    max-height: 520px;
    overflow-y: auto;
    padding-right: 4px;
}
.feed-container::-webkit-scrollbar { width: 4px; }
.feed-container::-webkit-scrollbar-track { background: transparent; }
.feed-container::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.15); border-radius: 4px; }

/* ── Buttons ── */
.stButton > button {
    border-radius: 8px;
    font-weight: 500;
    transition: all 0.15s ease;
}
.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 12px rgba(0,0,0,0.3);
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-card);
    border-radius: 10px;
    padding: 3px;
    gap: 2px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    font-weight: 500;
}

/* ── Expanders ── */
.streamlit-expanderHeader {
    font-weight: 600;
    color: #a5b4fc;
}

/* ── Dividers ── */
hr { border-color: var(--border); }

/* ── Logo header ── */
.app-header {
    background: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(139,92,246,0.08));
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: var(--radius);
    padding: 1.2rem 1.8rem;
    margin-bottom: 1.5rem;
}

/* ── Stat numbers ── */
.big-stat {
    font-size: 2.2rem;
    font-weight: 700;
    line-height: 1;
}
.stat-label {
    font-size: 0.78rem;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 2px;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  Session state initialisation
# ═══════════════════════════════════════════════════════════════════════════════

def init_session():
    defaults = {
        "events": [],
        "last_refresh": None,
        "auto_refresh": True,
        "selected_event_idx": None,
        "rag_history": [],
        "user_lat": None,
        "user_lon": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session()

# ═══════════════════════════════════════════════════════════════════════════════
#  Data helpers
# ═══════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=60, show_spinner=False)
def load_events_cached(_ts: int) -> list[dict]:
    """Fetch + process events; cache busted every 60 s via _ts."""
    try:
        raw = asyncio.run(fetch_all_events())
        return process_events(raw)
    except Exception as exc:
        st.error(f"Data fetch error: {exc}")
        return []


def get_events(force: bool = False) -> list[dict]:
    now = int(time.time())
    bucket = now // 60  # changes every 60 s
    events = load_events_cached(bucket if not force else now)
    st.session_state.events = events
    st.session_state.last_refresh = datetime.now(timezone.utc)
    return events


def severity_html(level: str) -> str:
    return f'<span class="badge badge-{level}">{level}</span>'


# ═══════════════════════════════════════════════════════════════════════════════
#  Sidebar
# ═══════════════════════════════════════════════════════════════════════════════

def render_sidebar(events: list[dict]) -> dict:
    """Render sidebar filters/controls; return filter state."""
    with st.sidebar:
        st.markdown("## 🌍 Disaster AI")
        st.markdown("*Real-time monitoring powered by GenAI*")
        st.divider()

        # Auto-refresh
        st.markdown("### ⚙️ Controls")
        col1, col2 = st.columns(2)
        with col1:
            auto = st.toggle("Auto-refresh", value=st.session_state.auto_refresh, key="ar_toggle")
            st.session_state.auto_refresh = auto
        with col2:
            if st.button("🔄 Refresh", use_container_width=True):
                st.cache_data.clear()
                st.rerun()

        if st.session_state.last_refresh:
            ts = st.session_state.last_refresh.strftime("%H:%M:%S UTC")
            st.caption(f"Last updated: {ts}")

        st.divider()

        # Filters
        st.markdown("### 🔍 Filters")
        all_types = sorted(set(e.get("event_type", "Unknown") for e in events))
        selected_types = st.multiselect(
            "Event Type",
            options=all_types,
            default=[],
            placeholder="All types",
        )

        selected_severities = st.multiselect(
            "Severity",
            options=["high", "medium", "low"],
            default=[],
            placeholder="All severities",
            format_func=lambda x: {"high": "🔴 High", "medium": "🟡 Medium", "low": "🟢 Low"}[x],
        )

        keyword = st.text_input("🔎 Search keyword", placeholder="e.g. earthquake, Chennai...")

        st.divider()

        # Location
        st.markdown("### 📍 My Location")
        st.caption("Find disasters near you")
        loc_col1, loc_col2 = st.columns(2)
        with loc_col1:
            user_lat = st.number_input("Latitude", value=13.08, format="%.4f", step=0.1)
        with loc_col2:
            user_lon = st.number_input("Longitude", value=80.27, format="%.4f", step=0.1)
        radius_km = st.slider("Search radius (km)", 100, 5000, 500, step=100)
        show_nearby = st.button("🎯 Find Nearby Events", use_container_width=True)

        st.session_state.user_lat = user_lat
        st.session_state.user_lon = user_lon

        st.divider()

        # Quick stats
        stats = summary_stats(events)
        st.markdown("### 📊 Live Stats")
        st.markdown(
            f"""
            <div style='display:grid;grid-template-columns:1fr 1fr;gap:8px;'>
                <div style='background:rgba(239,68,68,0.1);border:1px solid rgba(239,68,68,0.3);
                    border-radius:10px;padding:10px;text-align:center;'>
                    <div class='big-stat' style='color:#f87171;'>{stats['high']}</div>
                    <div class='stat-label'>High Risk</div>
                </div>
                <div style='background:rgba(245,158,11,0.1);border:1px solid rgba(245,158,11,0.3);
                    border-radius:10px;padding:10px;text-align:center;'>
                    <div class='big-stat' style='color:#fbbf24;'>{stats['medium']}</div>
                    <div class='stat-label'>Medium</div>
                </div>
                <div style='background:rgba(34,197,94,0.1);border:1px solid rgba(34,197,94,0.3);
                    border-radius:10px;padding:10px;text-align:center;'>
                    <div class='big-stat' style='color:#4ade80;'>{stats['low']}</div>
                    <div class='stat-label'>Low Risk</div>
                </div>
                <div style='background:rgba(99,102,241,0.1);border:1px solid rgba(99,102,241,0.3);
                    border-radius:10px;padding:10px;text-align:center;'>
                    <div class='big-stat' style='color:#818cf8;'>{stats['total']}</div>
                    <div class='stat-label'>Total</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return {
        "types": selected_types,
        "severities": selected_severities,
        "keyword": keyword,
        "show_nearby": show_nearby,
        "user_lat": user_lat,
        "user_lon": user_lon,
        "radius_km": radius_km,
    }


# ═══════════════════════════════════════════════════════════════════════════════
#  Header
# ═══════════════════════════════════════════════════════════════════════════════

def render_header():
    st.markdown(
        """
        <div class="app-header">
            <div style="display:flex;align-items:center;gap:14px;">
                <span style="font-size:2.2rem;">🌍</span>
                <div>
                    <h1 style="margin:0;font-size:1.7rem;font-weight:700;
                        background:linear-gradient(90deg,#818cf8,#c084fc);
                        -webkit-background-clip:text;-webkit-text-fill-color:transparent;">
                        AI Disaster Response Assistant
                    </h1>
                    <p style="margin:0;color:#94a3b8;font-size:0.85rem;">
                        <span class="live-dot"></span>
                        Real-time monitoring · GenAI powered · Multi-language alerts
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  KPI Row
# ═══════════════════════════════════════════════════════════════════════════════

def render_kpi_row(events: list[dict]):
    stats = summary_stats(events)
    c1, c2, c3, c4, c5 = st.columns(5)
    top = stats.get("top_event", {}) or {}

    with c1:
        st.metric("🌐 Total Events", stats["total"])
    with c2:
        st.metric("🔴 High Risk", stats["high"], delta=None)
    with c3:
        st.metric("🟡 Medium Risk", stats["medium"])
    with c4:
        st.metric("🟢 Low Risk", stats["low"])
    with c5:
        top_type = list(stats["by_type"].keys())[0] if stats["by_type"] else "—"
        st.metric("📌 Top Type", top_type)


# ═══════════════════════════════════════════════════════════════════════════════
#  Map
# ═══════════════════════════════════════════════════════════════════════════════

SEVERITY_COLORS = {"high": "red", "medium": "orange", "low": "green"}
SEVERITY_ICONS  = {"high": "exclamation-sign", "medium": "warning-sign", "low": "info-sign"}


def render_map(events: list[dict], user_lat: float = None, user_lon: float = None):
    st.markdown('<p class="section-header">🗺️ Live Disaster Map</p>', unsafe_allow_html=True)

    mappable = [e for e in events if e.get("latitude") and e.get("longitude")]

    if not mappable:
        st.info("No geo-located events to display on the map.")
        return

    # Centre map
    avg_lat = sum(e["latitude"] for e in mappable) / len(mappable)
    avg_lon = sum(e["longitude"] for e in mappable) / len(mappable)

    m = folium.Map(
        location=[avg_lat, avg_lon],
        zoom_start=3,
        tiles="CartoDB dark_matter",
        prefer_canvas=True,
    )

    # Add event markers
    for ev in mappable:
        sev = ev.get("severity", "low")
        color = SEVERITY_COLORS.get(sev, "blue")
        icon  = SEVERITY_ICONS.get(sev, "info-sign")
        score = ev.get("severity_score", 5)
        radius = 6 + score * 0.8

        popup_html = f"""
        <div style='font-family:Inter,sans-serif;min-width:200px;'>
            <b style='font-size:14px;'>{ev.get('icon','⚠️')} {ev.get('title','')[:80]}</b><br>
            <span style='color:{"#ef4444" if sev=="high" else "#f59e0b" if sev=="medium" else "#22c55e"};
                font-weight:600;font-size:12px;'>● {sev.upper()} ({score}/10)</span><br>
            <span style='color:#6b7280;font-size:11px;'>📍 {ev.get('location','')[:60]}</span><br>
            <span style='color:#6b7280;font-size:11px;'>🕐 {time_ago(ev.get('timestamp'))}</span><br>
            <hr style='margin:6px 0;border-color:#e5e7eb;'>
            <span style='font-size:11px;'>{ev.get('description','')[:120]}...</span>
        </div>
        """

        folium.CircleMarker(
            location=[ev["latitude"], ev["longitude"]],
            radius=radius,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.6,
            weight=2,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"{ev.get('icon','⚠️')} {ev.get('title','')[:50]}",
        ).add_to(m)

    # User location marker
    if user_lat and user_lon:
        folium.Marker(
            [user_lat, user_lon],
            popup="📍 Your Location",
            tooltip="Your Location",
            icon=folium.Icon(color="blue", icon="user", prefix="fa"),
        ).add_to(m)
        folium.Circle(
            [user_lat, user_lon],
            radius=500_000,
            color="#3b82f6",
            fill=False,
            weight=1,
            dash_array="5 5",
        ).add_to(m)

    # Legend
    legend_html = """
    <div style='position:fixed;bottom:30px;left:30px;z-index:1000;background:rgba(15,15,26,0.9);
        border:1px solid rgba(255,255,255,0.1);border-radius:10px;padding:10px 14px;
        font-family:Inter,sans-serif;font-size:12px;color:#e2e8f0;'>
        <b>Risk Level</b><br>
        <span style='color:#ef4444;'>● High Risk</span><br>
        <span style='color:#f59e0b;'>● Medium Risk</span><br>
        <span style='color:#22c55e;'>● Low Risk</span>
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    st_folium(m, width=None, height=450, returned_objects=[])


# ═══════════════════════════════════════════════════════════════════════════════
#  Event Feed
# ═══════════════════════════════════════════════════════════════════════════════

def render_event_feed(events: list[dict]) -> Optional[int]:
    """Render scrollable event feed; return selected event index or None."""
    st.markdown('<p class="section-header">📡 Live Event Feed</p>', unsafe_allow_html=True)

    if not events:
        st.info("No events match your filters.")
        return None

    selected_idx = None

    for idx, ev in enumerate(events[:50]):
        sev   = ev.get("severity", "low")
        score = ev.get("severity_score", 5)
        icon  = ev.get("icon", "⚠️")
        title = ev.get("title", "Unnamed Event")
        loc   = ev.get("location", "Unknown")
        src   = ev.get("source", "")
        ago   = time_ago(ev.get("timestamp"))

        bar_pct = int(score * 10)
        bar_color = {"high": "#ef4444", "medium": "#f59e0b", "low": "#22c55e"}.get(sev, "#6b7280")
        
        is_critical = sev == "high" and idx < 3
        card_class = "disaster-card critical-alert" if is_critical else "disaster-card"
        
        card_html = f"""
        <div class="{card_class}" style="border-left: 3px solid {bar_color};">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:8px;">
                <div style="flex:1;min-width:0;">
                    <div style="font-weight:600;font-size:0.9rem;margin-bottom:4px;
                        white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">
                        {icon} {title[:90]} {'<span style="color:#ef4444;font-size:0.7rem;">🚨 CRITICAL</span>' if is_critical else ''}
                    </div>
                    <div style="color:#94a3b8;font-size:0.78rem;margin-bottom:6px;">
                        📍 {loc[:50]} &nbsp;·&nbsp; 🕐 {ago} &nbsp;·&nbsp; {src[:30]}
                    </div>
                    <div style="background:rgba(255,255,255,0.07);border-radius:4px;height:4px;width:100%;">
                        <div style="background:{bar_color};border-radius:4px;height:4px;
                            width:{bar_pct}%;transition:width 0.3s ease;"></div>
                    </div>
                </div>
                <div style="text-align:right;white-space:nowrap;">
                    <span class="badge badge-{sev}">{sev}</span>
                    <div style="color:#64748b;font-size:0.72rem;margin-top:4px;">{score}/10</div>
                </div>
            </div>
        </div>
        """
        st.markdown(card_html, unsafe_allow_html=True)

        if st.button(f"🔍 Analyse {'🚨' if is_critical else ''}", key=f"sel_{idx}", use_container_width=False):
            selected_idx = idx

    return selected_idx


# ═══════════════════════════════════════════════════════════════════════════════
#  Event Detail Panel
# ═══════════════════════════════════════════════════════════════════════════════

def render_event_detail(event: dict, event_idx: int):
    """Full AI analysis panel for a selected event."""
    sev   = event.get("severity", "low")
    score = event.get("severity_score", 5)
    color = {"high": "#ef4444", "medium": "#f59e0b", "low": "#22c55e"}.get(sev, "#6b7280")

    st.markdown(
        f"""
        <div style="background:rgba(255,255,255,0.04);border:1px solid {color}40;
            border-left:4px solid {color};border-radius:{14}px;padding:1.2rem 1.4rem;margin-bottom:1rem;">
            <h3 style="margin:0 0 0.4rem;font-size:1.1rem;">{event.get('icon','⚠️')} {event.get('title','')}</h3>
            <div style="display:flex;gap:12px;flex-wrap:wrap;color:#94a3b8;font-size:0.82rem;">
                <span>📍 {event.get('location','')}</span>
                <span>🕐 {format_timestamp(event.get('timestamp'))}</span>
                <span>📡 {event.get('source','')}</span>
                <span>Score: <b style="color:{color}">{score}/10</b></span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if event.get("description"):
        st.markdown(f"**Details:** {event['description']}")

    # AI Tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📝 Summary", "🚨 Response Plan", "🔍 Entity Extraction",
        "🌐 Translate Alert", "📊 Risk Analysis"
    ])

    with tab1:
        with st.spinner("Generating AI summary…"):
            summary = summarise_event(event)
            
        def stream_summary():
            for word in summary.split(" "):
                yield word + " "
                time.sleep(0.03)

        st.markdown(f'<div class="alert-{sev}">', unsafe_allow_html=True)
        st.write_stream(stream_summary)
        st.markdown('</div>', unsafe_allow_html=True)
        
        if event.get("url"):
            st.markdown(f"🔗 [Original Source]({event['url']})")

    with tab2:
        with st.spinner("Generating emergency response plan…"):
            resp = generate_response(event)
            
        def stream_response():
            for word in resp.split(" "):
                yield word + " "
                time.sleep(0.02)
                
        st.write_stream(stream_response)

    with tab3:
        with st.spinner("Extracting entities…"):
            text = f"{event.get('title','')} {event.get('description','')}"
            entities = extract_entities(text)

        e_col1, e_col2 = st.columns(2)
        with e_col1:
            st.metric("Severity Score", f"{entities.get('severity_score', '?')}/10")
            locs = entities.get("locations", [])
            st.markdown(f"**📍 Locations:** {', '.join(locs) if locs else 'Not identified'}")
            haz = entities.get("hazards", [])
            st.markdown(f"**⚠️ Hazards:** {', '.join(haz) if haz else 'None identified'}")
        with e_col2:
            cas = entities.get("casualties")
            dis = entities.get("displaced")
            st.metric("Estimated Casualties", str(cas) if cas else "Unknown")
            st.metric("Displaced Persons", str(dis) if dis else "Unknown")
            agencies = entities.get("agencies_involved", [])
            if agencies:
                st.markdown(f"**🏛️ Agencies:** {', '.join(agencies)}")

        tl = entities.get("timeline", [])
        if tl:
            st.markdown("**🕐 Timeline:**")
            for t in tl:
                st.markdown(f"- {t}")

    with tab4:
        lang_options = {v: k for k, v in SUPPORTED_LANGUAGES.items()}
        target_lang_name = st.selectbox(
            "Translate to",
            options=list(SUPPORTED_LANGUAGES.values()),
            index=list(SUPPORTED_LANGUAGES.keys()).index("ta"),
        )
        target_lang = lang_options[target_lang_name]

        if st.button("🌐 Generate Multi-language Alert", use_container_width=True):
            with st.spinner(f"Translating to {target_lang_name}…"):
                alerts = generate_alert_multilang(event, languages=["en", target_lang])
            for lang_code, alert_text in alerts.items():
                lang_name = SUPPORTED_LANGUAGES.get(lang_code, lang_code)
                st.markdown(f"**{lang_name}:**")
                st.markdown(
                    f'<div class="alert-{sev}" style="white-space:pre-wrap;">{alert_text}</div>',
                    unsafe_allow_html=True,
                )

    with tab5:
        risk = event.get("risk_score", score)
        gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=risk,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Composite Risk Score", "font": {"size": 16, "color": "#e2e8f0"}},
            delta={"reference": 5, "increasing": {"color": "#ef4444"}, "decreasing": {"color": "#22c55e"}},
            gauge={
                "axis": {"range": [0, 10], "tickcolor": "#94a3b8"},
                "bar": {"color": color},
                "bgcolor": "rgba(255,255,255,0.05)",
                "bordercolor": "rgba(255,255,255,0.1)",
                "steps": [
                    {"range": [0, 4], "color": "rgba(34,197,94,0.1)"},
                    {"range": [4, 7], "color": "rgba(245,158,11,0.1)"},
                    {"range": [7, 10], "color": "rgba(239,68,68,0.1)"},
                ],
                "threshold": {
                    "line": {"color": color, "width": 3},
                    "thickness": 0.85,
                    "value": risk,
                },
            },
        ))
        gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={"color": "#e2e8f0"},
            height=280,
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(gauge, use_container_width=True)
        st.markdown(
            f"**Risk Classification:** {severity_html(sev)}  \n"
            f"**Urgency Level:** {'IMMEDIATE ACTION REQUIRED' if sev=='high' else 'MONITOR CLOSELY' if sev=='medium' else 'ROUTINE MONITORING'}",
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Charts Tab
# ═══════════════════════════════════════════════════════════════════════════════

def render_analytics(events: list[dict]):
    st.markdown('<p class="section-header">📈 Analytics & Insights</p>', unsafe_allow_html=True)

    if not events:
        st.info("No data to display.")
        return

    stats = summary_stats(events)
    c1, c2 = st.columns(2)

    with c1:
        # Severity pie
        sev_data = {
            "High": stats["high"],
            "Medium": stats["medium"],
            "Low": stats["low"],
        }
        fig_pie = px.pie(
            names=list(sev_data.keys()),
            values=list(sev_data.values()),
            color=list(sev_data.keys()),
            color_discrete_map={"High": "#ef4444", "Medium": "#f59e0b", "Low": "#22c55e"},
            title="Events by Severity",
            hole=0.45,
        )
        fig_pie.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
            legend=dict(font=dict(color="#94a3b8")),
            title_font_color="#c7d2fe",
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with c2:
        # Type bar chart
        type_data = dict(list(stats["by_type"].items())[:10])
        if type_data:
            fig_bar = px.bar(
                x=list(type_data.values()),
                y=list(type_data.keys()),
                orientation="h",
                title="Events by Type",
                color=list(type_data.values()),
                color_continuous_scale=["#22c55e", "#f59e0b", "#ef4444"],
                labels={"x": "Count", "y": "Event Type"},
            )
            fig_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                title_font_color="#c7d2fe",
                coloraxis_showscale=False,
                margin=dict(l=10, r=10, t=40, b=10),
                yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
                xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # Severity score distribution
    scores = [e.get("severity_score", 5) for e in events]
    fig_hist = px.histogram(
        x=scores,
        nbins=20,
        title="Risk Score Distribution",
        labels={"x": "Severity Score", "y": "Count"},
        color_discrete_sequence=["#818cf8"],
    )
    fig_hist.add_vline(x=7, line_dash="dash", line_color="#ef4444", annotation_text="High risk threshold")
    fig_hist.add_vline(x=4, line_dash="dash", line_color="#f59e0b", annotation_text="Medium threshold")
    fig_hist.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#e2e8f0",
        title_font_color="#c7d2fe",
        bargap=0.05,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        yaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    # Top 10 highest-risk events
    st.markdown('<p class="section-header">🔥 Top 10 Highest Risk Events</p>', unsafe_allow_html=True)
    ranked = sorted(events, key=lambda e: -e.get("severity_score", 0))[:10]
    for i, ev in enumerate(ranked, 1):
        sev = ev.get("severity", "low")
        color = {"high": "#ef4444", "medium": "#f59e0b", "low": "#22c55e"}.get(sev, "#6b7280")
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:12px;padding:8px 12px;
                background:rgba(255,255,255,0.03);border-radius:8px;margin-bottom:5px;
                border-left:3px solid {color};">
                <span style="color:{color};font-weight:700;min-width:24px;">#{i}</span>
                <span style="flex:1;font-size:0.88rem;">{ev.get('icon','⚠️')} {ev.get('title','')[:80]}</span>
                <span style="color:#94a3b8;font-size:0.78rem;">{ev.get('location','')[:30]}</span>
                <span class="badge badge-{sev}">{ev.get('severity_score',5)}/10</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  Alerts Tab
# ═══════════════════════════════════════════════════════════════════════════════

def render_alerts(events: list[dict], filters: dict):
    st.markdown('<p class="section-header">🚨 Smart Alerts System</p>', unsafe_allow_html=True)

    high_events = [e for e in events if e.get("severity") == "high"]

    if high_events:
        st.markdown(
            f"""
            <div style="background:rgba(239,68,68,0.12);border:1px solid rgba(239,68,68,0.4);
                border-radius:12px;padding:1rem 1.2rem;margin-bottom:1.2rem;">
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:0.5rem;">
                    <span style="font-size:1.5rem;">🚨</span>
                    <b style="color:#f87171;font-size:1rem;">
                        CRITICAL ALERT: {len(high_events)} High-Risk Event{'s' if len(high_events)>1 else ''} Active
                    </b>
                </div>
                <p style="color:#94a3b8;margin:0;font-size:0.85rem;">
                    Immediate attention required for the following events.
                    Follow official guidance and emergency protocols.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for ev in high_events[:5]:
            with st.expander(f"🔴 {ev.get('icon','⚠️')} {ev.get('title','')[:70]}", expanded=False):
                st.markdown(f"**Location:** {ev.get('location','Unknown')}")
                st.markdown(f"**Time:** {format_timestamp(ev.get('timestamp'))}")
                st.markdown(f"**Score:** {ev.get('severity_score',0)}/10")
                if ev.get("description"):
                    st.markdown(f"**Details:** {ev['description'][:300]}")
    else:
        st.success("✅ No high-risk events currently active.")

    # Nearby alerts
    st.markdown('<p class="section-header">📍 Disasters Near Me</p>', unsafe_allow_html=True)
    user_lat = filters.get("user_lat", 13.08)
    user_lon = filters.get("user_lon", 80.27)
    radius   = filters.get("radius_km", 500)

    nearby = events_near(events, user_lat, user_lon, radius)

    if filters.get("show_nearby") or nearby:
        if nearby:
            st.warning(f"⚠️ **{len(nearby)} disaster event(s)** found within {radius} km of your location!")
            for ev in nearby[:5]:
                sev = ev.get("severity", "low")
                st.markdown(
                    f"""
                    <div class="alert-{sev}">
                        <b>{ev.get('icon','⚠️')} {ev.get('title','')[:80]}</b><br>
                        <span style="font-size:0.82rem;color:#94a3b8;">
                            📍 {ev.get('location','')} &nbsp;·&nbsp;
                            📏 {ev.get('distance_km','?')} km away &nbsp;·&nbsp;
                            🕐 {time_ago(ev.get('timestamp'))}
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info(f"✅ No disaster events found within {radius} km of your location.")

    # Executive briefing
    st.markdown('<p class="section-header">📋 AI Executive Briefing</p>', unsafe_allow_html=True)
    if st.button("🤖 Generate Situation Report (SITREP)", use_container_width=True):
        with st.spinner("AI is generating situation report…"):
            ranked = rank_events_by_urgency(list(events))
            sitrep = generate_situation_report(ranked[:10])
        st.markdown(
            f'<div style="background:rgba(99,102,241,0.08);border:1px solid rgba(99,102,241,0.2);'
            f'border-radius:12px;padding:1rem 1.2rem;">{sitrep}</div>',
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
#  RAG / Q&A Tab
# ═══════════════════════════════════════════════════════════════════════════════

def render_rag():
    st.markdown('<p class="section-header">💬 Disaster Safety Q&A (RAG)</p>', unsafe_allow_html=True)
    st.markdown(
        "Ask any question about disaster preparedness and safety. "
        "Powered by Retrieval-Augmented Generation over safety guidelines."
    )

    # Suggested questions
    st.markdown("**💡 Try these questions:**")
    suggestions = [
        "What should I do during an earthquake?",
        "How do I prepare an emergency kit?",
        "What are the warning signs of a tsunami?",
        "How should I evacuate during a flood?",
        "What to do if trapped in a wildfire?",
    ]

    cols = st.columns(3)
    for i, q in enumerate(suggestions):
        with cols[i % 3]:
            if st.button(q, key=f"sugg_{i}", use_container_width=True):
                st.session_state.rag_history.append({"role": "user", "content": q})

    st.divider()

    # Chat history
    for msg in st.session_state.rag_history:
        role = msg["role"]
        content = msg["content"]
        if role == "user":
            st.markdown(
                f'<div style="background:rgba(99,102,241,0.1);border-radius:10px;'
                f'padding:10px 14px;margin:6px 0;text-align:right;">👤 {content}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div style="background:rgba(255,255,255,0.04);border-radius:10px;'
                f'border-left:3px solid #818cf8;padding:10px 14px;margin:6px 0;">🤖 {content}</div>',
                unsafe_allow_html=True,
            )

    # Input
    question = st.text_input(
        "Ask a disaster safety question:",
        placeholder="e.g. What should I do during an earthquake?",
        key="rag_input",
    )

    col_ask, col_clear = st.columns([3, 1])
    with col_ask:
        ask_clicked = st.button("🔍 Ask AI", use_container_width=True, type="primary")
    with col_clear:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.rag_history = []
            st.rerun()

    if ask_clicked and question.strip():
        st.session_state.rag_history.append({"role": "user", "content": question})
        with st.spinner("Searching safety guidelines and generating answer…"):
            answer = answer_query(question)
        st.session_state.rag_history.append({"role": "assistant", "content": answer})
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
#  Translate Tab
# ═══════════════════════════════════════════════════════════════════════════════

def render_translate():
    st.markdown('<p class="section-header">🌐 Multi-Language Translation</p>', unsafe_allow_html=True)
    st.markdown("Translate any disaster alert or message into multiple languages.")

    lang_map = {v: k for k, v in SUPPORTED_LANGUAGES.items()}
    src_lang_name = st.selectbox("Source Language", list(SUPPORTED_LANGUAGES.values()), index=0)
    tgt_lang_name = st.selectbox("Target Language", list(SUPPORTED_LANGUAGES.values()), index=1)
    src_lang = lang_map[src_lang_name]
    tgt_lang = lang_map[tgt_lang_name]

    text_input = st.text_area(
        "Text to translate:",
        height=150,
        placeholder="Enter disaster alert or safety message here…",
    )

    if st.button("🌐 Translate", use_container_width=True, type="primary"):
        if text_input.strip():
            with st.spinner(f"Translating to {tgt_lang_name}…"):
                result = translate(text_input, target_lang=tgt_lang, source_lang=src_lang)
            st.markdown(f"**{tgt_lang_name} Translation:**")
            st.markdown(
                f'<div style="background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);'
                f'border-radius:10px;padding:1rem;white-space:pre-wrap;">{result}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.warning("Please enter text to translate.")


# ═══════════════════════════════════════════════════════════════════════════════
#  Main App
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    render_header()

    # Load events
    with st.spinner("Fetching real-time disaster data…"):
        all_events = get_events()

    # Sidebar (returns filter state)
    filters = render_sidebar(all_events)

    # Apply filters
    events = filter_events(
        all_events,
        event_types=filters["types"] or None,
        severity_levels=filters["severities"] or None,
        keyword=filters["keyword"] or None,
    )

    # KPI row
    render_kpi_row(events)
    st.markdown("")

    # Main tabs
    tab_feed, tab_map, tab_analytics, tab_alerts, tab_rag, tab_translate = st.tabs([
        "📡 Live Feed",
        "🗺️ Map",
        "📈 Analytics",
        "🚨 Alerts",
        "💬 Safety Q&A",
        "🌐 Translate",
    ])

    with tab_feed:
        left_col, right_col = st.columns([5, 5])
        with left_col:
            selected = render_event_feed(events)
            if selected is not None:
                st.session_state.selected_event_idx = selected

        with right_col:
            if st.session_state.selected_event_idx is not None:
                idx = st.session_state.selected_event_idx
                if idx < len(events):
                    ev = events[idx]
                    ranked = rank_events_by_urgency(list(events))
                    ev["risk_score"] = next(
                        (r.get("risk_score", ev.get("severity_score", 5)) for r in ranked
                         if r.get("title") == ev.get("title")),
                        ev.get("severity_score", 5),
                    )
                    st.markdown('<p class="section-header">🔬 AI Event Analysis</p>', unsafe_allow_html=True)
                    render_event_detail(ev, idx)
                else:
                    st.session_state.selected_event_idx = None
            else:
                # Default: show executive briefing
                st.markdown('<p class="section-header">📋 Executive Briefing</p>', unsafe_allow_html=True)
                st.markdown("*Select an event from the feed to view full AI analysis.*")
                with st.spinner("Generating AI briefing…"):
                    try:
                        briefing = summarise_bulk(
                            rank_events_by_urgency(list(events))[:5]
                        )
                        st.markdown(
                            f'<div style="background:rgba(99,102,241,0.08);border:1px solid '
                            f'rgba(99,102,241,0.2);border-radius:12px;padding:1rem 1.2rem;">'
                            f'{briefing}</div>',
                            unsafe_allow_html=True,
                        )
                    except Exception as e:
                        st.info("Configure your LLM API key to enable AI briefings.")

    with tab_map:
        render_map(
            events,
            user_lat=filters["user_lat"],
            user_lon=filters["user_lon"],
        )

    with tab_analytics:
        render_analytics(events)

    with tab_alerts:
        render_alerts(events, filters)

    with tab_rag:
        render_rag()

    with tab_translate:
        render_translate()

    # Auto-refresh
    if st.session_state.auto_refresh:
        time.sleep(0.5)
        st.markdown(
            '<div style="position:fixed;bottom:12px;right:16px;font-size:0.75rem;color:#475569;">'
            '<span class="live-dot"></span>Auto-refresh ON (60s)</div>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
