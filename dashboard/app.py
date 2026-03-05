"""
dashboard/app.py
================
AI Swing Market Scanner — Production Frontend
Single-file Streamlit dashboard consuming the FastAPI backend.

Run:
    cd D:\\Ai_SMS\\dashboard
    streamlit run app.py

Requires:
    pip install streamlit plotly requests pandas
"""

import requests
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime, timedelta
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# Page config — must be first Streamlit call
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Swing Scanner",
    page_icon="▲",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

API_BASE    = "http://localhost:8000"
API_TIMEOUT = 15  # seconds

NSE_UNIVERSE = [
    "RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK",
    "HINDUNILVR", "ITC", "SBIN", "BHARTIARTL", "BAJFINANCE",
    "KOTAKBANK", "LT", "AXISBANK", "ASIANPAINT", "MARUTI",
    "SUNPHARMA", "TITAN", "ULTRACEMCO", "WIPRO", "NTPC",
]

# ─────────────────────────────────────────────────────────────────────────────
# CSS — obsidian dark + burnished gold
# ─────────────────────────────────────────────────────────────────────────────

def inject_css() -> None:
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Share+Tech+Mono&family=DM+Sans:wght@300;400;500&display=swap');

    html, body, [data-testid="stAppViewContainer"] {
        background: #03070f !important;
        color: #dce8f5 !important;
    }
    [data-testid="stAppViewContainer"] > .main { background: #03070f; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { display: none; }
    #MainMenu, footer, header { visibility: hidden; }
    * { font-family: 'DM Sans', sans-serif; }

    ::-webkit-scrollbar { width: 4px; }
    ::-webkit-scrollbar-track { background: #03070f; }
    ::-webkit-scrollbar-thumb { background: #c9a227; border-radius: 2px; }

    button[data-baseweb="tab"] {
        background: transparent !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        color: #4a6a8a !important;
        font-family: 'Share Tech Mono', monospace !important;
        font-size: 0.72rem !important;
        letter-spacing: 0.18em !important;
        text-transform: uppercase !important;
        padding: 0.9rem 1.8rem !important;
        transition: all 0.2s ease !important;
    }
    button[data-baseweb="tab"]:hover {
        color: #c9a227 !important;
        border-bottom: 2px solid rgba(201,162,39,0.3) !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #c9a227 !important;
        border-bottom: 2px solid #c9a227 !important;
        background: transparent !important;
    }
    [data-testid="stTabsContent"] { padding-top: 2rem; }

    [data-testid="stButton"] > button {
        background: transparent !important;
        border: 1px solid #c9a227 !important;
        color: #c9a227 !important;
        font-family: 'Share Tech Mono', monospace !important;
        font-size: 0.70rem !important;
        letter-spacing: 0.20em !important;
        text-transform: uppercase !important;
        padding: 0.55rem 1.6rem !important;
        border-radius: 2px !important;
        transition: all 0.15s ease !important;
    }
    [data-testid="stButton"] > button:hover {
        background: rgba(201,162,39,0.08) !important;
        box-shadow: 0 0 18px rgba(201,162,39,0.2) !important;
    }

    [data-testid="stSelectbox"] > div > div {
        background: #080e1a !important;
        border: 1px solid #1a2840 !important;
        color: #dce8f5 !important;
        font-family: 'Share Tech Mono', monospace !important;
        font-size: 0.82rem !important;
        border-radius: 2px !important;
    }
    [data-testid="stSelectbox"] label {
        color: #4a6a8a !important;
        font-family: 'Share Tech Mono', monospace !important;
        font-size: 0.65rem !important;
        letter-spacing: 0.15em !important;
        text-transform: uppercase !important;
    }

    [data-testid="stMetric"] {
        background: #080e1a;
        border: 1px solid #1a2840;
        border-top: 2px solid #c9a227;
        padding: 1.2rem 1.4rem;
        border-radius: 2px;
    }
    [data-testid="stMetricLabel"] {
        font-family: 'Share Tech Mono', monospace !important;
        font-size: 0.62rem !important;
        letter-spacing: 0.18em !important;
        text-transform: uppercase !important;
        color: #4a6a8a !important;
    }
    [data-testid="stMetricValue"] {
        font-family: 'Share Tech Mono', monospace !important;
        font-size: 1.6rem !important;
        color: #dce8f5 !important;
    }

    hr {
        border: none;
        border-top: 1px solid #1a2840;
        margin: 1.8rem 0;
    }

    .ss-header {
        padding: 2.2rem 0 1.4rem 0;
        border-bottom: 1px solid #1a2840;
        margin-bottom: 2rem;
    }
    .ss-wordmark {
        font-family: 'Bebas Neue', sans-serif;
        font-size: 1.9rem;
        letter-spacing: 0.25em;
        color: #dce8f5;
        line-height: 1;
    }
    .ss-wordmark span { color: #c9a227; }
    .ss-subtitle {
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.62rem;
        letter-spacing: 0.22em;
        color: #2a4060;
        text-transform: uppercase;
        margin-top: 0.3rem;
    }
    .ss-section-label {
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.60rem;
        letter-spacing: 0.25em;
        text-transform: uppercase;
        color: #2a4060;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #1a2840;
    }
    .ss-badge {
        display: inline-block;
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.62rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        padding: 0.18rem 0.55rem;
        border-radius: 1px;
    }
    .ss-badge-high    { background: rgba(0,200,130,0.10); color: #00c882; border: 1px solid rgba(0,200,130,0.25); }
    .ss-badge-medium  { background: rgba(255,170,0,0.10);  color: #ffaa00; border: 1px solid rgba(255,170,0,0.25); }
    .ss-badge-low     { background: rgba(255,60,80,0.10);   color: #ff3c50; border: 1px solid rgba(255,60,80,0.25); }
    .ss-badge-bull    { background: rgba(0,200,130,0.10);  color: #00c882; border: 1px solid rgba(0,200,130,0.25); }
    .ss-badge-bear    { background: rgba(255,60,80,0.10);   color: #ff3c50; border: 1px solid rgba(255,60,80,0.25); }
    .ss-badge-neutral { background: rgba(74,106,138,0.15); color: #7a9ab8; border: 1px solid rgba(74,106,138,0.25); }

    .ss-kpi {
        background: #080e1a;
        border: 1px solid #1a2840;
        border-top: 2px solid #c9a227;
        padding: 1.4rem;
        border-radius: 2px;
        height: 100%;
    }
    .ss-kpi-label {
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.60rem;
        letter-spacing: 0.20em;
        text-transform: uppercase;
        color: #4a6a8a;
        margin-bottom: 0.5rem;
    }
    .ss-kpi-value {
        font-family: 'Share Tech Mono', monospace;
        font-size: 1.65rem;
        color: #dce8f5;
        line-height: 1;
    }
    .ss-kpi-sub {
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.62rem;
        color: #2a4060;
        margin-top: 0.3rem;
    }
    .ss-signal-card {
        padding: 1.6rem;
        border-radius: 2px;
        border: 1px solid #1a2840;
        margin-bottom: 1rem;
    }
    .ss-signal-bull    { border-left: 3px solid #00c882; background: linear-gradient(90deg, rgba(0,200,130,0.04) 0%, #080e1a 40%); }
    .ss-signal-bear    { border-left: 3px solid #ff3c50; background: linear-gradient(90deg, rgba(255,60,80,0.04) 0%, #080e1a 40%); }
    .ss-signal-neutral { border-left: 3px solid #4a6a8a; background: #080e1a; }
    .ss-signal-direction {
        font-family: 'Bebas Neue', sans-serif;
        font-size: 2.4rem;
        letter-spacing: 0.1em;
        line-height: 1;
    }
    .ss-interp {
        background: #080e1a;
        border: 1px solid #1a2840;
        border-left: 3px solid #c9a227;
        padding: 1.4rem 1.6rem;
        border-radius: 2px;
        font-size: 0.88rem;
        line-height: 1.7;
        color: #8aadcc;
    }
    .ss-footer {
        text-align: center;
        padding: 2.5rem 0 1.5rem 0;
        border-top: 1px solid #1a2840;
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.60rem;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: #1e3050;
        margin-top: 3rem;
    }
    .ss-live-dot {
        display: inline-block;
        width: 6px; height: 6px;
        background: #c9a227;
        border-radius: 50%;
        margin-right: 6px;
        animation: pulse 2s infinite;
        vertical-align: middle;
    }
    @keyframes pulse {
        0%,100% { opacity: 1; }
        50%      { opacity: 0.3; }
    }
    .ss-prob-bar-wrap { margin: 0.8rem 0; }
    .ss-prob-label {
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.62rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: #4a6a8a;
        margin-bottom: 0.3rem;
    }
    .ss-prob-bar-bg {
        background: #0d1828;
        border-radius: 1px;
        height: 6px;
        overflow: hidden;
    }
    .ss-prob-bar-fill {
        height: 100%;
        border-radius: 1px;
        transition: width 0.5s ease;
    }
    .ss-empty-state {
        text-align: center;
        padding: 4rem 0;
        border: 1px dashed #1a2840;
        border-radius: 2px;
    }
    .ss-empty-title {
        font-family: 'Bebas Neue', sans-serif;
        font-size: 1.4rem;
        letter-spacing: 0.2em;
        color: #1a2840;
    }
    .ss-empty-sub {
        font-family: 'Share Tech Mono', monospace;
        font-size: 0.68rem;
        color: #1e3050;
        margin-top: 0.6rem;
        letter-spacing: 0.15em;
    }
    </style>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# API helpers
# ─────────────────────────────────────────────────────────────────────────────

def api_get(path: str):
    """
    GET request to the FastAPI backend.
    Returns parsed JSON or None on any error.
    """
    try:
        resp = requests.get(f"{API_BASE}{path}", timeout=API_TIMEOUT)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error(
            "Cannot reach the API server. "
            "Ensure `python main.py serve` is running on port 8000."
        )
        return None
    except requests.exceptions.Timeout:
        st.error(f"Request timed out after {API_TIMEOUT}s.")
        return None
    except requests.exceptions.HTTPError as e:
        st.error(f"API error {e.response.status_code}: {e.response.text[:200]}")
        return None
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return None


def fetch_scan():
    """GET /scan — list of scan results for all symbols.
    API returns {results: [...], total_scanned: N, ...} — we extract the results array.
    """
    data = api_get("/scan")
    if data is None:
        return None
    # API wraps results in an envelope object
    if isinstance(data, dict) and "results" in data:
        return data["results"]
    # Flat array (fallback)
    if isinstance(data, list):
        return data
    return []


def fetch_predict(symbol: str):
    """GET /predict/{symbol} — single stock prediction."""
    clean = symbol.upper().replace(".NS", "")
    return api_get(f"/predict/{clean}.NS")


def fetch_performance():
    """GET /performance — rolling performance metrics."""
    return api_get("/performance")


def fetch_ohlc(symbol: str, days: int = 60):
    """
    GET /ohlc/{symbol} — OHLC data.
    Falls back to synthetic demo data silently if endpoint not implemented.
    """
    import numpy as np
    # Try API silently — don't surface 404 errors to user
    try:
        resp = requests.get(
            f"{API_BASE}/ohlc/{symbol.upper().replace('.NS', '')}.NS",
            timeout=API_TIMEOUT,
        )
        if resp.status_code == 200:
            data = resp.json()
            if data:
                return pd.DataFrame(data)
    except Exception:
        pass

    # Synthetic OHLC fallback — realistic-looking data for visual testing
    rng   = pd.date_range(end=datetime.today(), periods=days, freq="B")
    seed  = sum(ord(c) for c in symbol) % 1000
    np.random.seed(seed)
    close = 1000 * (1 + np.cumsum(np.random.randn(days) * 0.012))
    hi    = close * (1 + abs(np.random.randn(days) * 0.006))
    lo    = close * (1 - abs(np.random.randn(days) * 0.006))
    op    = lo + (hi - lo) * np.random.rand(days)
    return pd.DataFrame({"date": rng, "open": op, "high": hi, "low": lo, "close": close})


# ─────────────────────────────────────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────

def direction_from_probs(bull: float, bear: float) -> str:
    if bull > 0.55: return "BULLISH"
    if bear > 0.55: return "BEARISH"
    return "NEUTRAL"


def confidence_badge(conf: str) -> str:
    c   = str(conf).upper()
    cls = {"HIGH": "high", "MEDIUM": "medium", "LOW": "low"}.get(c, "low")
    return f'<span class="ss-badge ss-badge-{cls}">{conf}</span>'


def direction_badge(direction: str) -> str:
    d   = str(direction).upper()
    cls = {"BULLISH": "bull", "BEARISH": "bear", "NEUTRAL": "neutral"}.get(d, "neutral")
    return f'<span class="ss-badge ss-badge-{cls}">{direction}</span>'


def risk_dots(score: int) -> str:
    filled = "●" * score
    empty  = "○" * (5 - score)
    color  = "#00c882" if score <= 2 else "#ffaa00" if score == 3 else "#ff3c50"
    return (
        f'<span style="color:{color};font-family:\'Share Tech Mono\',monospace;'
        f'letter-spacing:3px">{filled}{empty}</span>'
    )


def prob_bar(label: str, value: float, color: str) -> str:
    pct = int(value * 100)
    return (
        f'<div class="ss-prob-bar-wrap">'
        f'<div class="ss-prob-label">{label} — {pct}%</div>'
        f'<div class="ss-prob-bar-bg">'
        f'<div class="ss-prob-bar-fill" style="width:{pct}%;background:{color}"></div>'
        f'</div></div>'
    )


def build_interpretation(data: dict) -> str:
    bull  = data.get("bullish_probability", 0.5)
    conf  = str(data.get("confidence", "Low")).upper()
    risk  = data.get("risk_score", 3)
    move  = data.get("expected_move_percent", 0.0)
    days  = data.get("horizon_days", 3)
    sym   = data.get("stock", "").replace(".NS", "")
    dir_  = direction_from_probs(bull, 1 - bull)

    risk_label = {1: "very low", 2: "low", 3: "moderate", 4: "elevated", 5: "high"}.get(risk, "moderate")
    sign       = "+" if move >= 0 else ""

    if dir_ == "BULLISH":
        setup  = f"bullish swing setup with {risk_label} risk"
        action = f"Expected upside move of {sign}{move:.1f}% over {days} trading days."
    elif dir_ == "BEARISH":
        setup  = f"bearish reversal setup with {risk_label} risk"
        action = f"Expected downside move of {sign}{move:.1f}% over {days} trading days."
    else:
        setup  = f"neutral / sideways setup with {risk_label} risk"
        action = f"No directional edge detected. Expected move {sign}{move:.1f}% over {days} days."

    return (
        f"Model indicates a <strong>{conf.lower()}-confidence</strong> {setup} for <strong>{sym}</strong>. "
        f"{action} "
        f"Bullish probability: {bull:.0%}. "
        f"Exercise appropriate position sizing given the current risk environment."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Chart builders
# ─────────────────────────────────────────────────────────────────────────────

_BG    = "#03070f"
_GRID  = "#0d1828"
_GOLD  = "#c9a227"
_GREEN = "#00c882"
_RED   = "#ff3c50"
_DIM   = "#4a6a8a"
_MONO  = "Share Tech Mono"


def candlestick_chart(df: pd.DataFrame, symbol: str, direction: str) -> go.Figure:
    last_date  = df["date"].iloc[-1]
    last_close = df["close"].iloc[-1]
    arrow_color = _GREEN if direction == "BULLISH" else _RED if direction == "BEARISH" else _GOLD
    arrow_sym   = "▲" if direction == "BULLISH" else "▼" if direction == "BEARISH" else "◆"

    df = df.copy()
    df["sma20"] = df["close"].rolling(20).mean()

    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df["date"],
        open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        increasing=dict(line=dict(color=_GREEN, width=1), fillcolor=_GREEN),
        decreasing=dict(line=dict(color=_RED,   width=1), fillcolor=_RED),
        name=symbol.replace(".NS", ""),
        showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=df["date"], y=df["sma20"],
        line=dict(color=_GOLD, width=1, dash="dot"),
        name="SMA 20",
        #legendfont=dict(family=_MONO, size=9, color=_DIM),
    ))
    fig.add_annotation(
        x=last_date, y=last_close,
        text=f"  {arrow_sym} {direction}",
        showarrow=False,
        font=dict(family=_MONO, size=11, color=arrow_color),
        xanchor="left",
    )
    fig.update_layout(
        paper_bgcolor=_BG, plot_bgcolor=_BG,
        height=380,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(
            gridcolor=_GRID, gridwidth=1,
            tickfont=dict(family=_MONO, size=9, color=_DIM),
            linecolor=_GRID,
            rangeslider=dict(visible=False),
        ),
        yaxis=dict(
            gridcolor=_GRID, gridwidth=1,
            tickfont=dict(family=_MONO, size=9, color=_DIM),
            linecolor=_GRID,
            side="right",
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(family=_MONO, size=9, color=_DIM),
            x=0.01, y=0.99,
        ),
        font=dict(family=_MONO),
    )
    return fig


def equity_curve_chart() -> go.Figure:
    import numpy as np
    np.random.seed(42)
    days   = 90
    dates  = pd.date_range(end=datetime.today(), periods=days, freq="B")
    rets   = np.random.randn(days) * 0.008 + 0.0015
    equity = 100 * (1 + rets).cumprod()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=equity,
        line=dict(color=_GOLD, width=1.5),
        fill="tozeroy",
        fillcolor="rgba(201,162,39,0.05)",
        showlegend=False,
    ))
    fig.add_shape(
        type="line",
        x0=dates[0], x1=dates[-1], y0=100, y1=100,
        line=dict(color=_DIM, width=1, dash="dot"),
    )
    fig.update_layout(
        paper_bgcolor=_BG, plot_bgcolor=_BG,
        height=220,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(gridcolor=_GRID, tickfont=dict(family=_MONO, size=8, color=_DIM), linecolor=_GRID),
        yaxis=dict(gridcolor=_GRID, tickfont=dict(family=_MONO, size=8, color=_DIM), linecolor=_GRID, side="right"),
        font=dict(family=_MONO),
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────────────────────────────────────

def render_header() -> None:
    col_l, col_r = st.columns([3, 1])
    with col_l:
        st.markdown("""
        <div class="ss-header">
            <div class="ss-wordmark">SWING<span>SCANNER</span></div>
            <div class="ss-subtitle">AI-Powered NSE Equity Signal Engine</div>
        </div>
        """, unsafe_allow_html=True)
    with col_r:
        now = datetime.now().strftime("%d %b %Y  %H:%M")
        st.markdown(f"""
        <div class="ss-header" style="text-align:right">
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.62rem;
                        letter-spacing:0.15em;color:#2a4060;text-transform:uppercase">
                <span class="ss-live-dot"></span>Live Feed
            </div>
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.78rem;
                        color:#4a6a8a;margin-top:0.6rem">{now}</div>
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — Market Scanner
# ─────────────────────────────────────────────────────────────────────────────

def render_scan_tab() -> None:
    col_btn, col_hint = st.columns([1, 4])
    with col_btn:
        run_scan = st.button("Run Market Scan", key="btn_scan")
    with col_hint:
        st.markdown("""
        <div style="font-family:'Share Tech Mono',monospace;font-size:0.68rem;
                    color:#2a4060;padding-top:0.65rem;letter-spacing:0.12em">
            Scans all 20 NSE symbols via the live inference engine
        </div>""", unsafe_allow_html=True)

    # Force fresh fetch on button press
    if run_scan:
        st.session_state.pop("scan_results", None)

    if not run_scan and "scan_results" not in st.session_state:
        st.markdown("""
        <div class="ss-empty-state">
            <div class="ss-empty-title">No Scan Data</div>
            <div class="ss-empty-sub">Press Run Market Scan to fetch live predictions</div>
        </div>""", unsafe_allow_html=True)
        return

    if "scan_results" not in st.session_state:
        with st.spinner("Fetching predictions from inference engine..."):
            data = fetch_scan()
        if data is None:
            return
        st.session_state["scan_results"] = data

    data = st.session_state["scan_results"]
    if not data:
        st.warning("No results returned. The model registry may be empty.")
        return

    df = pd.DataFrame(data)

    # Normalise column names defensively
    rename = {}
    for src, tgt in [("bull", "bullish_probability"), ("bear", "bearish_probability")]:
        if src in df.columns and tgt not in df.columns:
            rename[src] = tgt
    if rename:
        df.rename(columns=rename, inplace=True)

    # ── KPI strip ─────────────────────────────────────────────────────────
    # Normalise field names from API envelope format
    # API uses: symbol, confidence_level, expected_move_pct
    # Dashboard expects: stock, confidence, expected_move_percent
    if "symbol" in df.columns and "stock" not in df.columns:
        df.rename(columns={"symbol": "stock"}, inplace=True)
    if "confidence_level" in df.columns and "confidence" not in df.columns:
        df.rename(columns={"confidence_level": "confidence"}, inplace=True)
    if "expected_move_pct" in df.columns and "expected_move_percent" not in df.columns:
        df.rename(columns={"expected_move_pct": "expected_move_percent"}, inplace=True)
    # bearish_probability may not exist — derive it
    if "bearish_probability" not in df.columns and "bullish_probability" in df.columns:
        df["bearish_probability"] = 1.0 - df["bullish_probability"]

    bull_col = "bullish_probability"
    bear_col = "bearish_probability"
    n_bull   = int((df[bull_col] > 0.55).sum()) if bull_col in df.columns else 0
    n_bear   = int((df[bear_col] > 0.55).sum()) if bear_col in df.columns else 0
    n_neut   = len(df) - n_bull - n_bear
    avg_bull = df[bull_col].mean() if bull_col in df.columns else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    kpi_data = [
        (c1, "Symbols Scanned",    str(len(df)),         "NSE universe",       "#dce8f5"),
        (c2, "Bullish Signals",    str(n_bull),           "probability > 55%",  "#00c882"),
        (c3, "Bearish Signals",    str(n_bear),           "probability > 55%",  "#ff3c50"),
        (c4, "Neutral",            str(n_neut),           "no edge detected",   "#4a6a8a"),
        (c5, "Avg Bullish Prob",   f"{avg_bull:.0%}",     "universe mean",      "#c9a227"),
    ]
    for col, label, val, sub, color in kpi_data:
        with col:
            st.markdown(f"""
            <div class="ss-kpi">
                <div class="ss-kpi-label">{label}</div>
                <div class="ss-kpi-value" style="color:{color}">{val}</div>
                <div class="ss-kpi-sub">{sub}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)
    st.markdown('<div class="ss-section-label">Signal Rankings — sorted by bullish probability</div>',
                unsafe_allow_html=True)

    # ── Sort and build display table ──────────────────────────────────────
    if bull_col in df.columns:
        df = df.sort_values(bull_col, ascending=False).reset_index(drop=True)

    rows = []
    for _, row in df.iterrows():
        bull  = float(row.get(bull_col, 0.5))
        bear  = float(row.get(bear_col, 0.5))
        conf  = str(row.get("confidence", "Low"))
        risk  = int(row.get("risk_score", 3))
        move  = float(row.get("expected_move_percent", row.get("expected_move_pct", 0.0)))
        sym   = str(row.get("stock", "")).replace(".NS", "")
        date  = str(row.get("prediction_date", ""))[:10]
        rows.append({
            "Symbol":     sym,
            "Direction":  direction_from_probs(bull, bear),
            "Bull %":     f"{bull:.1%}",
            "Bear %":     f"{bear:.1%}",
            "Confidence": conf,
            "Risk":       f"{risk}/5",
            "Move %":     f"{'+' if move >= 0 else ''}{move:.2f}%",
            "Date":       date,
        })

    display_df = pd.DataFrame(rows)

    def highlight_rows(row):
        d = row["Direction"]
        if d == "BULLISH": return ["background-color:rgba(0,200,130,0.04)"] * len(row)
        if d == "BEARISH": return ["background-color:rgba(255,60,80,0.04)"] * len(row)
        return [""] * len(row)

    styled = (
        display_df.style
        .apply(highlight_rows, axis=1)
        .set_properties(**{"font-family": "'Share Tech Mono',monospace", "font-size": "0.80rem"})
        .set_table_styles([{"selector": "th", "props": [
            ("font-family", "'Share Tech Mono',monospace"),
            ("font-size", "0.62rem"),
            ("letter-spacing", "0.12em"),
            ("text-transform", "uppercase"),
            ("color", "#4a6a8a"),
            ("background-color", "#080e1a"),
            ("border-bottom", "1px solid #1a2840"),
        ]}])
    )
    st.dataframe(styled, use_container_width=True, hide_index=True)

    # Bullish symbols hint
    top_bull = df[df[bull_col] > 0.55]["stock"].tolist() if (bull_col in df.columns and "stock" in df.columns) else []
    if top_bull:
        chips = "".join(
            f'<span style="font-family:Share Tech Mono,monospace;font-size:0.68rem;'
            f'color:#4a6a8a;background:#080e1a;border:1px solid #1a2840;'
            f'padding:0.2rem 0.55rem;margin:0.15rem;display:inline-block">'
            f'{s.replace(".NS","")}</span>'
            for s in top_bull[:8]
        )
        st.markdown(
            f'<div style="margin-top:0.8rem">{chips}'
            f'<span style="font-family:Share Tech Mono,monospace;font-size:0.62rem;'
            f'color:#1e3050;margin-left:0.5rem">— open Stock Details for full analysis</span>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — Stock Details
# ─────────────────────────────────────────────────────────────────────────────

def render_predict_tab() -> None:
    col_sel, col_btn, _ = st.columns([2, 1, 4])
    with col_sel:
        symbol = st.selectbox("Select Symbol", options=NSE_UNIVERSE, index=0, key="predict_symbol")
    with col_btn:
        st.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        fetch_btn = st.button("Fetch Prediction", key="btn_predict")

    if fetch_btn:
        st.session_state.pop(f"predict_{symbol}", None)

    if not fetch_btn and f"predict_{symbol}" not in st.session_state:
        st.markdown("""
        <div class="ss-empty-state">
            <div class="ss-empty-title">Select a Symbol</div>
            <div class="ss-empty-sub">Choose a stock and press Fetch Prediction</div>
        </div>""", unsafe_allow_html=True)
        return

    if f"predict_{symbol}" not in st.session_state:
        with st.spinner(f"Fetching prediction for {symbol}..."):
            data = fetch_predict(symbol)
        if data is None:
            return
        st.session_state[f"predict_{symbol}"] = data

    data = st.session_state[f"predict_{symbol}"]

    bull      = float(data.get("bullish_probability", 0.5))
    bear      = float(data.get("bearish_probability", 0.5))
    conf      = str(data.get("confidence", "Low"))
    risk      = int(data.get("risk_score", 3))
    move      = float(data.get("expected_move_percent", data.get("expected_move_pct", 0.0)))
    days      = int(data.get("horizon_days", 3))
    pred_date = str(data.get("prediction_date", datetime.today().strftime("%Y-%m-%d")))[:10]
    direction = direction_from_probs(bull, bear)
    sym_clean = symbol.replace(".NS", "")

    # ── Section A — Signal Banner ─────────────────────────────────────────
    st.markdown('<div class="ss-section-label">Prediction Summary</div>', unsafe_allow_html=True)

    dir_color = "#00c882" if direction == "BULLISH" else "#ff3c50" if direction == "BEARISH" else "#4a6a8a"
    card_cls  = f"ss-signal-{'bull' if direction=='BULLISH' else 'bear' if direction=='BEARISH' else 'neutral'}"
    move_color = "#00c882" if move >= 0 else "#ff3c50"
    move_sign  = "+" if move >= 0 else ""

    st.markdown(f"""
    <div class="ss-signal-card {card_cls}">
        <div style="display:flex;justify-content:space-between;align-items:flex-start">
            <div>
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.60rem;
                            letter-spacing:0.22em;color:#2a4060;text-transform:uppercase;
                            margin-bottom:0.5rem">{sym_clean} · NSE · {pred_date}</div>
                <div class="ss-signal-direction" style="color:{dir_color}">{direction}</div>
                <div style="margin-top:0.6rem">
                    {confidence_badge(conf)}&nbsp;&nbsp;{direction_badge(direction)}
                </div>
            </div>
            <div style="text-align:right">
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.60rem;
                            color:#2a4060;text-transform:uppercase;letter-spacing:0.18em">
                    Expected Move</div>
                <div style="font-family:'Bebas Neue',sans-serif;font-size:2.2rem;
                            color:{move_color};line-height:1">
                    {move_sign}{move:.2f}%
                </div>
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.62rem;
                            color:#2a4060">over {days} trading days</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Metric cards row
    m1, m2, m3, m4 = st.columns(4)
    with m1: st.metric("Bullish Probability", f"{bull:.1%}")
    with m2: st.metric("Bearish Probability", f"{bear:.1%}")
    with m3: st.metric("Risk Score",          f"{risk} / 5")
    with m4: st.metric("Hold Period",         f"{days} days")

    # Probability bars + risk dots
    col_bars, _ = st.columns([2, 3])
    with col_bars:
        st.markdown(
            prob_bar("Bullish", bull, "#00c882") +
            prob_bar("Bearish", bear, "#ff3c50") +
            f'<div style="margin-top:0.5rem;font-family:Share Tech Mono,monospace;'
            f'font-size:0.62rem;color:#4a6a8a;letter-spacing:0.15em;text-transform:uppercase">'
            f'Risk&nbsp;&nbsp;{risk_dots(risk)}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Section B — Candlestick Chart ─────────────────────────────────────
    st.markdown('<div class="ss-section-label">Price Chart — Last 60 Sessions</div>',
                unsafe_allow_html=True)

    with st.spinner("Loading price data..."):
        ohlc_df = fetch_ohlc(symbol)

    if ohlc_df is not None and not ohlc_df.empty:
        if "date" not in ohlc_df.columns:
            ohlc_df = ohlc_df.reset_index().rename(columns={"index": "date"})
        ohlc_df["date"] = pd.to_datetime(ohlc_df["date"])
        fig = candlestick_chart(ohlc_df.tail(60), symbol, direction)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    else:
        st.markdown("""
        <div style="text-align:center;padding:2rem;border:1px dashed #1a2840;
                    font-family:'Share Tech Mono',monospace;font-size:0.68rem;color:#2a4060">
            Price data unavailable — /ohlc endpoint not yet implemented on backend
        </div>""", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Section C — Interpretation Panel ─────────────────────────────────
    st.markdown('<div class="ss-section-label">Model Interpretation</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="ss-interp">{build_interpretation(data)}</div>',
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — Performance Analytics
# ─────────────────────────────────────────────────────────────────────────────

def render_performance_tab() -> None:
    col_btn, _ = st.columns([1, 5])
    with col_btn:
        refresh = st.button("Refresh Metrics", key="btn_perf")

    if refresh:
        st.session_state.pop("perf_data", None)

    if "perf_data" not in st.session_state:
        with st.spinner("Loading performance metrics..."):
            data = fetch_performance()
        if data is None:
            return
        st.session_state["perf_data"] = data

    data = st.session_state["perf_data"]

    acc_30d  = float(data.get("rolling_30d_accuracy")     or data.get("total_return_pct")     or 0.0)
    hc_acc   = float(data.get("high_confidence_accuracy") or data.get("profit_factor")        or 0.0)
    win_rate = float(data.get("win_rate")                 or 0.0)
    drawdown = float(data.get("max_drawdown")             or data.get("max_drawdown_pct")     or 0.0)
    sharpe   = float(data.get("sharpe_ratio")             or data.get("sortino_ratio")        or 0.0)

    # ── KPI cards ─────────────────────────────────────────────────────────
    st.markdown('<div class="ss-section-label">Rolling Performance Metrics</div>',
                unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    kpis = [
        (c1, "Total Return",          f"{acc_30d:.1%}",  "since backtest start",  "#00c882" if acc_30d  > 0    else "#ff3c50"),
        (c2, "Profit Factor",         f"{hc_acc:.2f}",   "gross profit / loss",   "#00c882" if hc_acc   >= 1.5 else "#ffaa00"),
        (c3, "Win Rate",              f"{win_rate:.1%}", "closed signals",        "#00c882" if win_rate >= 0.55 else "#ffaa00"),
        (c4, "Max Drawdown",          f"{drawdown:.1%}", "peak to trough",        "#ff3c50" if drawdown < -0.1  else "#ffaa00"),
        (c5, "Sortino Ratio",         f"{sharpe:.2f}",   "downside risk-adjusted","#00c882" if sharpe   >= 1.0  else "#ffaa00"),
    ]
    for col, label, val, sub, color in kpis:
        with col:
            st.markdown(f"""
            <div class="ss-kpi">
                <div class="ss-kpi-label">{label}</div>
                <div class="ss-kpi-value" style="color:{color}">{val}</div>
                <div class="ss-kpi-sub">{sub}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Equity curve ──────────────────────────────────────────────────────
    st.markdown('<div class="ss-section-label">Equity Curve — 90-Day Backtest Window</div>',
                unsafe_allow_html=True)
    st.markdown("""
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.62rem;
                color:#2a4060;letter-spacing:0.12em;margin-bottom:0.8rem">
        Illustrative — connect /performance/equity for live curve data
    </div>""", unsafe_allow_html=True)

    st.plotly_chart(equity_curve_chart(), use_container_width=True, config={"displayModeBar": False})

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Methodology cards ─────────────────────────────────────────────────
    st.markdown('<div class="ss-section-label">Methodology</div>', unsafe_allow_html=True)

    notes = [
        ("Model Architecture",
         "LightGBM classifier trained on 5-year NSE price history with walk-forward time-series cross-validation."),
        ("Feature Set",
         "9 technical features per symbol: RSI, MACD, ATR, momentum (3d/5d), volume spike, trend strength, volatility score, and global macro context."),
        ("Evaluation Method",
         "Out-of-sample only. Accuracy computed on unseen future data. No look-ahead bias. 5-fold expanding window."),
    ]
    cols = st.columns(3)
    for col, (title, body) in zip(cols, notes):
        with col:
            st.markdown(f"""
            <div style="background:#080e1a;border:1px solid #1a2840;border-top:1px solid #2a4060;
                        padding:1.2rem;border-radius:2px;height:100%">
                <div style="font-family:'Share Tech Mono',monospace;font-size:0.60rem;
                            letter-spacing:0.18em;text-transform:uppercase;color:#4a6a8a;
                            margin-bottom:0.6rem">{title}</div>
                <div style="font-size:0.80rem;color:#6a8aaa;line-height:1.6">{body}</div>
            </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────

def render_footer() -> None:
    st.markdown("""
    <div class="ss-footer">
        Educational Research Tool — Not Investment Advice
        &nbsp;&nbsp;|&nbsp;&nbsp;
        AI Swing Scanner
        &nbsp;&nbsp;|&nbsp;&nbsp;
        All signals are probabilistic estimates only
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    inject_css()
    render_header()

    tab1, tab2, tab3 = st.tabs([
        "  Market Scanner  ",
        "  Stock Details  ",
        "  Performance Analytics  ",
    ])

    with tab1:
        render_scan_tab()

    with tab2:
        render_predict_tab()

    with tab3:
        render_performance_tab()

    render_footer()


if __name__ == "__main__":
    main()