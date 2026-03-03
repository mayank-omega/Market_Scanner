import streamlit as st

def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Bebas+Neue&family=DM+Sans:ital,wght@0,300;0,400;0,500;1,300&display=swap');

:root {
    --bg:         #040810;
    --bg1:        #070c16;
    --bg2:        #0a1020;
    --bg3:        #0e1628;
    --bg4:        #121c30;
    --b0:         #101828;
    --b1:         #1a2840;
    --b2:         #243450;
    --gold:       #f0b429;
    --gold2:      #d4980a;
    --gold3:      #7a5200;
    --goldfx:     rgba(240,180,41,0.10);
    --goldfx2:    rgba(240,180,41,0.05);
    --cyan:       #00cfff;
    --cyanfx:     rgba(0,207,255,0.08);
    --green:      #00e5a0;
    --greenfx:    rgba(0,229,160,0.10);
    --red:        #ff3358;
    --redfx:      rgba(255,51,88,0.10);
    --amber:      #ffaa00;
    --t0:         #edf2f8;
    --t1:         #7a9ab8;
    --t2:         #334d66;
    --t3:         #1a2d40;
    --mono:       'Share Tech Mono', monospace;
    --head:       'Bebas Neue', sans-serif;
    --sans:       'DM Sans', sans-serif;
}

*, *::before, *::after { box-sizing: border-box; }

html, body, [class*="css"] {
    background: var(--bg) !important;
    color: var(--t0) !important;
    font-family: var(--sans) !important;
}

.stApp {
    background: var(--bg) !important;
    background-image:
        radial-gradient(ellipse 70% 50% at 10% -10%, rgba(240,180,41,0.035) 0%, transparent 55%),
        radial-gradient(ellipse 50% 70% at 90% 110%, rgba(0,207,255,0.025) 0%, transparent 55%),
        linear-gradient(180deg, #040810 0%, #030609 100%) !important;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--bg1) !important;
    border-right: 1px solid var(--b0) !important;
    width: 252px !important;
    min-width: 252px !important;
}
section[data-testid="stSidebar"] > div { background: transparent !important; padding: 0 !important; }
section[data-testid="stSidebar"] .stButton > button {
    display: none !important;
}

/* Hide chrome */
#MainMenu, footer, header { visibility: hidden !important; }
.stDeployButton, [data-testid="stToolbar"] { display: none !important; }

.main .block-container {
    padding: 2rem 2.5rem 2rem 2rem !important;
    max-width: 100% !important;
}

/* Selectbox */
.stSelectbox > div > div {
    background: var(--bg3) !important;
    border: 1px solid var(--b1) !important;
    border-radius: 0 !important;
    color: var(--t0) !important;
    font-family: var(--mono) !important;
    font-size: 0.78rem !important;
    letter-spacing: 0.04em !important;
}
.stSelectbox label {
    color: var(--t2) !important;
    font-family: var(--mono) !important;
    font-size: 0.58rem !important;
    letter-spacing: 0.18em !important;
    text-transform: uppercase !important;
}
.stSelectbox [data-baseweb="select"] > div:first-child {
    border-color: var(--b1) !important;
}

/* Buttons */
.stButton > button {
    background: transparent !important;
    border: 1px solid var(--b2) !important;
    color: var(--t1) !important;
    font-family: var(--mono) !important;
    font-size: 0.68rem !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    padding: 0.55rem 1.25rem !important;
    border-radius: 0 !important;
    transition: all 0.15s ease !important;
}
.stButton > button:hover {
    border-color: var(--gold) !important;
    color: var(--gold) !important;
    background: var(--goldfx) !important;
    box-shadow: 0 0 20px var(--goldfx), inset 0 0 20px var(--goldfx2) !important;
}

/* Metrics */
[data-testid="metric-container"] {
    background: var(--bg2) !important;
    border: 1px solid var(--b0) !important;
    border-radius: 0 !important;
    padding: 0.9rem 1.1rem !important;
    position: relative !important;
    overflow: hidden !important;
}
[data-testid="metric-container"]::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, var(--gold) 0%, transparent 60%);
    opacity: 0.5;
}
[data-testid="metric-container"] label {
    color: var(--t2) !important;
    font-family: var(--mono) !important;
    font-size: 0.58rem !important;
    letter-spacing: 0.18em !important;
    text-transform: uppercase !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: var(--t0) !important;
    font-family: var(--mono) !important;
    font-size: 1.45rem !important;
    font-weight: 400 !important;
    letter-spacing: -0.01em !important;
}
[data-testid="stMetricDelta"] {
    font-family: var(--mono) !important;
    font-size: 0.65rem !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--b0) !important;
    gap: 0 !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--t2) !important;
    font-family: var(--mono) !important;
    font-size: 0.62rem !important;
    letter-spacing: 0.14em !important;
    text-transform: uppercase !important;
    border: none !important;
    padding: 0.65rem 1.6rem !important;
    border-bottom: 2px solid transparent !important;
    transition: all 0.15s !important;
}
.stTabs [aria-selected="true"] {
    color: var(--gold) !important;
    border-bottom-color: var(--gold) !important;
}

/* Spinner */
.stSpinner > div { border-top-color: var(--gold) !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 3px; height: 3px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--b2); border-radius: 0; }
::-webkit-scrollbar-thumb:hover { background: var(--gold3); }

hr { border-color: var(--b0) !important; margin: 0.5rem 0 !important; }

/* ── DESIGN TOKENS ── */
.page-title {
    font-family: var(--head) !important;
    font-size: 2.6rem !important;
    letter-spacing: 0.05em !important;
    color: var(--t0) !important;
    line-height: 1 !important;
    margin: 0 !important;
}
.page-sub {
    font-family: var(--mono) !important;
    font-size: 0.58rem !important;
    letter-spacing: 0.22em !important;
    text-transform: uppercase !important;
    color: var(--t3) !important;
    margin-top: 5px !important;
}
.gold-rule {
    height: 1px;
    background: linear-gradient(90deg, var(--gold), rgba(240,180,41,0.1) 60%, transparent);
    margin: 1.2rem 0 1.5rem;
}
.dim-rule {
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--b1), transparent);
    margin: 1.5rem 0;
}

.card {
    background: var(--bg2);
    border: 1px solid var(--b0);
    padding: 1.2rem 1.4rem;
    position: relative;
    overflow: hidden;
}
.card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, var(--gold) 0%, transparent 55%);
    opacity: 0.6;
}

.kpi-block {
    background: var(--bg2);
    border: 1px solid var(--b0);
    padding: 0.85rem 1rem;
    text-align: center;
    position: relative;
}
.kpi-block::after {
    content: '';
    position: absolute;
    bottom: 0; left: 0; right: 0; height: 1px;
    background: linear-gradient(90deg, transparent, var(--b2), transparent);
}
.kl { font-family: var(--mono); font-size: 0.55rem; letter-spacing: 0.18em; text-transform: uppercase; color: var(--t2); }
.kv { font-family: var(--mono); font-size: 1.25rem; color: var(--t0); margin-top: 3px; line-height: 1; }
.kv.gold  { color: var(--gold); }
.kv.green { color: var(--green); text-shadow: 0 0 12px rgba(0,229,160,0.3); }
.kv.red   { color: var(--red);   text-shadow: 0 0 12px rgba(255,51,88,0.3); }
.kv.cyan  { color: var(--cyan);  text-shadow: 0 0 12px rgba(0,207,255,0.3); }
.kv.amber { color: var(--amber); }

.lbl { font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.16em; text-transform: uppercase; color: var(--t2); }
.val { font-family: var(--mono); font-size: 1rem; color: var(--t0); margin-top: 2px; }
.val.gold  { color: var(--gold); }
.val.green { color: var(--green); }
.val.red   { color: var(--red); }
.val.cyan  { color: var(--cyan); }

/* Signal tags */
.tag-b { background: rgba(0,229,160,0.08); border: 1px solid rgba(0,229,160,0.35); color: #00e5a0; font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.1em; padding: 3px 9px; display: inline-block; }
.tag-s { background: rgba(255,51,88,0.08);  border: 1px solid rgba(255,51,88,0.35);  color: #ff3358; font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.1em; padding: 3px 9px; display: inline-block; }
.tag-n { background: rgba(255,170,0,0.08);  border: 1px solid rgba(255,170,0,0.35);  color: #ffaa00; font-family: var(--mono); font-size: 0.58rem; letter-spacing: 0.1em; padding: 3px 9px; display: inline-block; }

/* API status */
.dot-on  { display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--green);box-shadow:0 0 8px var(--green),0 0 16px rgba(0,229,160,0.3);animation:blink 2s infinite; }
.dot-off { display:inline-block;width:6px;height:6px;border-radius:50%;background:var(--red);  box-shadow:0 0 8px var(--red); }
@keyframes blink { 0%,100%{opacity:1;} 50%{opacity:0.5;} }

/* Prob bars */
.pbar { height: 4px; background: var(--bg3); overflow: hidden; margin: 4px 0; }
.pbar-bull { height:100%; background:linear-gradient(90deg, rgba(0,229,160,0.3), var(--green)); box-shadow:0 0 6px rgba(0,229,160,0.2); }
.pbar-bear { height:100%; background:linear-gradient(90deg, rgba(255,51,88,0.3),  var(--red));   box-shadow:0 0 6px rgba(255,51,88,0.2); }

/* Corner accent */
.corner-tl::after {
    content: '';
    position: absolute;
    top: -1px; left: -1px;
    width: 12px; height: 12px;
    border-top: 2px solid var(--gold);
    border-left: 2px solid var(--gold);
}
.corner-br::after {
    content: '';
    position: absolute;
    bottom: -1px; right: -1px;
    width: 12px; height: 12px;
    border-bottom: 2px solid var(--gold);
    border-right: 2px solid var(--gold);
}
</style>""", unsafe_allow_html=True)
