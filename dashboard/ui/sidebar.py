import streamlit as st

NSE_STOCKS = [
    "RELIANCE","TCS","HDFCBANK","INFY","ICICIBANK",
    "HINDUNILVR","ITC","SBIN","BHARTIARTL","BAJFINANCE",
    "KOTAKBANK","LT","AXISBANK","ASIANPAINT","MARUTI",
    "SUNPHARMA","TITAN","ULTRACEMCO","WIPRO","NTPC",
]

_PAGES = [
    ("Scan",        "01", "MARKET SCAN",  "Live signal feed"),
    ("Predict",     "02", "PREDICT",      "Single stock AI"),
    ("Performance", "03", "PERFORMANCE",  "Strategy metrics"),
]

def render_sidebar() -> str:
    with st.sidebar:
        # Logo
        st.markdown("""
<div style="padding:1.6rem 1.4rem 1.4rem; border-bottom:1px solid #101828;">
  <div style="display:flex;align-items:center;gap:10px;margin-bottom:10px;">
    <div style="width:32px;height:32px;background:linear-gradient(135deg,#f0b429,#d4980a);display:flex;align-items:center;justify-content:center;font-size:15px;flex-shrink:0;">⚡</div>
    <div>
      <div style="font-family:'Bebas Neue',sans-serif;font-size:1.25rem;letter-spacing:0.12em;color:#edf2f8;line-height:1;">SWING SCANNER</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.5rem;letter-spacing:0.22em;color:#1a2d40;text-transform:uppercase;margin-top:2px;">NSE · AI SIGNAL ENGINE</div>
    </div>
  </div>
  <div style="height:1px;background:linear-gradient(90deg,#f0b429 0%,rgba(240,180,41,0.15) 50%,transparent 100%);opacity:0.6;"></div>
</div>
""", unsafe_allow_html=True)

        # Nav header
        st.markdown("""<div style="padding:1.2rem 1.4rem 0.4rem;">
  <div style="font-family:'Share Tech Mono',monospace;font-size:0.5rem;letter-spacing:0.24em;color:#1a2d40;text-transform:uppercase;">NAVIGATION</div>
</div>""", unsafe_allow_html=True)

        for key, num, label, desc in _PAGES:
            active = st.session_state.page == key
            bg     = "background:rgba(240,180,41,0.06);" if active else ""
            border = "border-left:2px solid #f0b429;" if active else "border-left:2px solid transparent;"
            lc     = "#f0b429" if active else "#7a9ab8"
            nc     = "#f0b429" if active else "#1a2d40"
            dc     = "rgba(240,180,41,0.5)" if active else "#1a2d40"

            st.markdown(f"""
<div style="padding:0.8rem 1.4rem;{bg}{border}cursor:pointer;margin:1px 0;transition:all 0.15s;position:relative;">
  <div style="display:flex;align-items:center;gap:12px;">
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.6rem;color:{nc};opacity:0.7;min-width:18px;">{num}</div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.72rem;letter-spacing:0.1em;color:{lc};">{label}</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.52rem;letter-spacing:0.08em;color:{dc};margin-top:1px;">{desc}</div>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

            # Invisible button overlays the styled div
            if st.button(label, key=f"nav_{key}", use_container_width=True):
                st.session_state.page = key
                st.rerun()

        # Divider
        st.markdown("""<div style="margin:1rem 1.4rem;height:1px;background:linear-gradient(90deg,transparent,#1a2840,transparent);"></div>""", unsafe_allow_html=True)

        # Quick predict
        st.markdown("""<div style="padding:0 1.4rem 0.5rem;">
  <div style="font-family:'Share Tech Mono',monospace;font-size:0.5rem;letter-spacing:0.22em;color:#1a2d40;text-transform:uppercase;margin-bottom:0.7rem;">QUICK PREDICT</div>
</div>""", unsafe_allow_html=True)

        with st.container():
            stock = st.selectbox("Stock", NSE_STOCKS,
                index=NSE_STOCKS.index(st.session_state.selected_stock)
                      if st.session_state.selected_stock in NSE_STOCKS else 0,
                label_visibility="collapsed", key="sb_stock")
            if stock != st.session_state.selected_stock:
                st.session_state.selected_stock = stock
            if st.button("⚡  RUN ANALYSIS", use_container_width=True, key="sb_run"):
                st.session_state.page = "Predict"
                st.rerun()

        # Footer
        st.markdown("""
<div style="position:fixed;bottom:0;left:0;width:250px;padding:0.7rem 1.4rem;background:#070c16;border-top:1px solid #101828;">
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.5rem;letter-spacing:0.12em;color:#1a2d40;">v1.0.0 · NSE EQUITIES</div>
    <div style="display:flex;align-items:center;gap:5px;">
      <div style="width:5px;height:5px;border-radius:50%;background:#f0b429;box-shadow:0 0 6px #f0b429;animation:blink 2s infinite;"></div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.5rem;letter-spacing:0.1em;color:#f0b429;">LIVE</div>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

    return st.session_state.page
