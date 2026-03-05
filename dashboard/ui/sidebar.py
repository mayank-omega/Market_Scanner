"""ui/sidebar.py — Fixed: nav buttons visible and working"""
from __future__ import annotations
import streamlit as st
from datetime import datetime
from api.client import get_health

NSE = ["RELIANCE","TCS","HDFCBANK","INFY","ICICIBANK","HINDUNILVR","ITC","SBIN",
       "BHARTIARTL","BAJFINANCE","KOTAKBANK","LT","AXISBANK","ASIANPAINT","MARUTI",
       "SUNPHARMA","TITAN","ULTRACEMCO","WIPRO","NTPC"]

PAGES = [
    ("Scan",        "01", "MARKET SCAN",  "Live signal feed"),
    ("Predict",     "02", "STOCK DETAIL", "Deep AI analysis"),
    ("Performance", "03", "PERFORMANCE",  "Backtest metrics"),
]

def render_sidebar() -> str:
    with st.sidebar:
        # ── Logo ──────────────────────────────────────────────────────────
        st.markdown("""
<div style="padding:1.6rem 1.2rem 1.2rem;border-bottom:2px solid #c8dcf5;
            background:linear-gradient(135deg,#e4eeff,#eaf2ff);">
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">
    <div style="width:40px;height:40px;
                background:linear-gradient(135deg,#1a6fc4,#0d5aaa);
                display:flex;align-items:center;justify-content:center;
                font-size:19px;border-radius:8px;
                box-shadow:0 4px 14px rgba(26,111,196,.35);flex-shrink:0;">⚡</div>
    <div>
      <div style="font-family:'Bebas Neue',sans-serif;font-size:1.3rem;
                  letter-spacing:.14em;color:#0a1628;line-height:1;">SWING SCANNER</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.46rem;
                  letter-spacing:.28em;color:#8aaccf;text-transform:uppercase;
                  margin-top:2px;">NSE · AI ENGINE v1.0</div>
    </div>
  </div>
  <div style="height:2px;background:linear-gradient(90deg,#1a6fc4,rgba(26,111,196,.1));
              border-radius:1px;"></div>
</div>
""", unsafe_allow_html=True)

        # ── API Status ────────────────────────────────────────────────────
        health = get_health()
        if health:
            ml  = health.get("model_loaded", False)
            mc  = "#0a9e6e" if ml else "#d97706"
            ms  = "MODEL READY" if ml else "NO MODEL LOADED"
            up  = int(health.get("uptime_secs", 0))
            ver = health.get("version", "?")
            st.markdown(f"""
<div style="padding:.8rem 1.2rem;background:rgba(10,158,110,.06);
            border-bottom:1px solid #c8dcf5;">
  <div style="display:flex;align-items:center;gap:7px;margin-bottom:4px;">
    <span class="dot-on"></span>
    <span style="font-family:'Share Tech Mono',monospace;font-size:.6rem;
                 letter-spacing:.1em;color:#0a9e6e;font-weight:500;">API ONLINE</span>
    <span style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
                 color:#8aaccf;margin-left:auto;">v{ver}</span>
  </div>
  <div style="font-family:'Share Tech Mono',monospace;font-size:.54rem;
               color:{mc};letter-spacing:.08em;">{ms}</div>
  <div style="font-family:'Share Tech Mono',monospace;font-size:.48rem;
               color:#8aaccf;margin-top:2px;">
    uptime {up//3600}h {(up%3600)//60}m {up%60}s</div>
</div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
<div style="padding:.8rem 1.2rem;background:rgba(212,43,79,.05);
            border-bottom:1px solid #c8dcf5;">
  <div style="display:flex;align-items:center;gap:7px;">
    <span class="dot-off"></span>
    <span style="font-family:'Share Tech Mono',monospace;font-size:.6rem;
                 letter-spacing:.1em;color:#d42b4f;font-weight:500;">API OFFLINE</span>
  </div>
  <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
               color:#8aaccf;margin-top:3px;">Run: python main.py serve</div>
</div>""", unsafe_allow_html=True)

        # ── Navigation label ──────────────────────────────────────────────
        st.markdown("""
<div style="padding:1rem 1.2rem .3rem;">
  <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
              letter-spacing:.26em;color:#8aaccf;text-transform:uppercase;">NAVIGATION</div>
</div>""", unsafe_allow_html=True)

        # ── Nav items — real st.button with overlay trick ──────────────────
        # FIX: use actual visible styled buttons, not hidden ones
        current = st.session_state.get("page", "Scan")
        for key, num, label, desc in PAGES:
            is_active = current == key
            if is_active:
                btn_style = """
                    background:rgba(26,111,196,.12)!important;
                    border:1.5px solid rgba(26,111,196,.3)!important;
                    border-left:3px solid #1a6fc4!important;
                    color:#1a6fc4!important;
                    border-radius:0 6px 6px 0!important;
                    font-family:'Share Tech Mono',monospace!important;
                    font-size:.68rem!important;
                    letter-spacing:.12em!important;
                    text-transform:uppercase!important;
                    padding:.75rem 1.2rem!important;
                    width:100%!important;
                    text-align:left!important;
                    box-shadow:none!important;
                    margin:2px 0!important;
                """
            else:
                btn_style = """
                    background:transparent!important;
                    border:1.5px solid transparent!important;
                    border-left:3px solid transparent!important;
                    color:#4a6a90!important;
                    border-radius:0 6px 6px 0!important;
                    font-family:'Share Tech Mono',monospace!important;
                    font-size:.68rem!important;
                    letter-spacing:.12em!important;
                    text-transform:uppercase!important;
                    padding:.75rem 1.2rem!important;
                    width:100%!important;
                    text-align:left!important;
                    box-shadow:none!important;
                    margin:2px 0!important;
                """

            # Inject per-button style override using unique class
            st.markdown(f"""
<style>
div[data-testid="stButton"] button[kind="secondary"]#nav_{key},
div[data-testid="stButton"]:has(button[key="nav_{key}"]) button {{
  {btn_style}
}}
</style>
<div style="display:flex;align-items:stretch;padding:1px 0;">
  <div style="width:3px;background:{'#1a6fc4' if is_active else 'transparent'};
              border-radius:0 2px 2px 0;flex-shrink:0;"></div>
  <div style="flex:1;padding:.1rem 0;"></div>
</div>
""", unsafe_allow_html=True)

            # The actual clickable button — styled via CSS above
            col1, col2 = st.columns([0.15, 0.85])
            with col1:
                st.markdown(f"""
<div style="padding:.8rem 0;text-align:center;
            font-family:'Share Tech Mono',monospace;font-size:.58rem;
            color:{'#1a6fc4' if is_active else '#8aaccf'};">{num}</div>
""", unsafe_allow_html=True)
            with col2:
                if st.button(
                    f"{'▶ ' if is_active else '  '}{label}\n{desc}",
                    key=f"nav_{key}",
                    use_container_width=True,
                ):
                    st.session_state.page = key
                    st.rerun()

        # ── Divider ───────────────────────────────────────────────────────
        st.markdown("""
<div style="margin:.8rem 1.2rem;height:1px;
            background:linear-gradient(90deg,transparent,#c8dcf5,transparent);"></div>
""", unsafe_allow_html=True)

        # ── Quick Predict ─────────────────────────────────────────────────
        st.markdown("""
<div style="padding:0 1.2rem .5rem;">
  <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
              letter-spacing:.24em;color:#8aaccf;text-transform:uppercase;
              margin-bottom:.7rem;">⚡ QUICK PREDICT</div>
</div>""", unsafe_allow_html=True)

        idx = NSE.index(st.session_state.get("selected_stock", "RELIANCE")) \
              if st.session_state.get("selected_stock", "RELIANCE") in NSE else 0
        stock = st.selectbox("", NSE, index=idx, key="sb_stk", label_visibility="collapsed")
        st.session_state.selected_stock = stock

        if st.button("⚡  ANALYSE NOW", use_container_width=True, key="sb_analyse"):
            st.session_state.page = "Predict"
            st.rerun()

        # ── Footer ────────────────────────────────────────────────────────
        st.markdown(f"""
<div style="margin-top:1.5rem;padding:.7rem 1.2rem;
            border-top:1px solid #c8dcf5;background:var(--bg1,#e4eeff);">
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <span style="font-family:'Share Tech Mono',monospace;font-size:.46rem;color:#8aaccf;">
      Swing Scanner v1.0</span>
    <div style="display:flex;align-items:center;gap:5px;">
      <div style="width:5px;height:5px;border-radius:50%;background:#1a6fc4;
                  animation:blink 2s infinite;"></div>
      <span style="font-family:'Share Tech Mono',monospace;font-size:.46rem;
                   color:#1a6fc4;">LIVE</span>
    </div>
  </div>
  <div style="font-family:'Share Tech Mono',monospace;font-size:.44rem;
               color:#8aaccf;margin-top:2px;">{datetime.now().strftime("%d %b %Y  %H:%M")}</div>
</div>""", unsafe_allow_html=True)

    return st.session_state.get("page", "Scan")
