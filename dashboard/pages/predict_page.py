import streamlit as st
from api.client import get_prediction
from ui.charts import make_candlestick, make_probability_gauge

NSE_STOCKS = ["RELIANCE","TCS","HDFCBANK","INFY","ICICIBANK","HINDUNILVR","ITC","SBIN","BHARTIARTL","BAJFINANCE","KOTAKBANK","LT","AXISBANK","ASIANPAINT","MARUTI","SUNPHARMA","TITAN","ULTRACEMCO","WIPRO","NTPC"]

def _dc(d): return {"BULLISH":"#00e5a0","BEARISH":"#ff3358","NEUTRAL":"#ffaa00"}.get(d,"#7a9ab8")
def _di(d): return {"BULLISH":"▲","BEARISH":"▼","NEUTRAL":"—"}.get(d,"?")
def _cc(l): return {"High":"#00e5a0","Medium":"#ffaa00","Low":"#ff3358"}.get(l,"#7a9ab8")

def render_predict():
    st.markdown("<div class='page-title'>PREDICT</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-sub'>Single stock AI swing trade analysis</div>", unsafe_allow_html=True)
    st.markdown("<div class='gold-rule'></div>", unsafe_allow_html=True)

    c1,c2,c3 = st.columns([3,1,1])
    with c1:
        sel = st.selectbox("Select NSE Stock", NSE_STOCKS,
            index=NSE_STOCKS.index(st.session_state.selected_stock) if st.session_state.selected_stock in NSE_STOCKS else 0,
            key="pred_sel")
        st.session_state.selected_stock = sel
    with c2:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        st.button("⚡  PREDICT", use_container_width=True, key="pred_run")
    with c3:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        st.button("⟳  REFRESH", use_container_width=True, key="pred_ref")

    symbol = st.session_state.selected_stock

    # Candlestick
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    fig = make_candlestick(symbol)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})

    # Fetch prediction
    st.markdown("<div class='dim-rule'></div>", unsafe_allow_html=True)
    with st.spinner(""):
        pred = get_prediction(symbol)

    if not pred:
        _demo_pred(symbol)
        return

    direction  = pred.get("direction","NEUTRAL")
    bull_p     = pred.get("bullish_probability",0.5)
    bear_p     = 1.0 - bull_p
    conf_level = pred.get("confidence_level","Low")
    conf_score = pred.get("confidence_score",0.0)
    dc = _dc(direction)
    cc = _cc(conf_level)

    # Signal banner
    st.markdown(f"""
<div style="background:#0a1020;border:1px solid #1a2840;border-left:3px solid {dc};padding:1.2rem 1.5rem;margin-bottom:1.25rem;position:relative;overflow:hidden;">
  <div style="position:absolute;top:0;left:0;right:0;height:1px;background:linear-gradient(90deg,{dc},transparent 60%);opacity:0.4;"></div>
  <div style="display:flex;align-items:center;gap:2rem;flex-wrap:wrap;">
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.52rem;letter-spacing:0.2em;color:#334d66;margin-bottom:4px;">SIGNAL</div>
      <div style="font-family:'Bebas Neue',sans-serif;font-size:2.2rem;letter-spacing:0.06em;color:{dc};line-height:1;text-shadow:0 0 20px {dc}40;">{_di(direction)} {direction}</div>
    </div>
    <div style="width:1px;height:48px;background:#1a2840;"></div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.52rem;letter-spacing:0.2em;color:#334d66;margin-bottom:4px;">SYMBOL</div>
      <div style="font-family:'Bebas Neue',sans-serif;font-size:1.6rem;letter-spacing:0.08em;color:#edf2f8;">{pred.get('symbol','').replace('.NS','')}</div>
    </div>
    <div style="width:1px;height:48px;background:#1a2840;"></div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.52rem;letter-spacing:0.2em;color:#334d66;margin-bottom:4px;">DATE</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.85rem;color:#7a9ab8;">{pred.get('as_of_date','—')}</div>
    </div>
    <div style="width:1px;height:48px;background:#1a2840;"></div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.52rem;letter-spacing:0.2em;color:#334d66;margin-bottom:4px;">MODEL</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.75rem;color:#1a2d40;">{pred.get('model_version','—')}</div>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

    left, right = st.columns([1.5,1])
    with left:
        # Prob bars
        st.markdown(f"""
<div class="card" style="margin-bottom:1rem;">
  <div style="margin-bottom:1.2rem;">
    <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:5px;">
      <span style="font-family:'Share Tech Mono',monospace;font-size:0.58rem;letter-spacing:0.14em;color:#334d66;">▲ BULLISH PROBABILITY</span>
      <span style="font-family:'Share Tech Mono',monospace;font-size:1.1rem;color:#00e5a0;text-shadow:0 0 10px rgba(0,229,160,0.3);">{bull_p:.1%}</span>
    </div>
    <div class="pbar" style="height:6px;"><div class="pbar-bull" style="width:{bull_p*100:.1f}%"></div></div>
  </div>
  <div>
    <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:5px;">
      <span style="font-family:'Share Tech Mono',monospace;font-size:0.58rem;letter-spacing:0.14em;color:#334d66;">▼ BEARISH PROBABILITY</span>
      <span style="font-family:'Share Tech Mono',monospace;font-size:1.1rem;color:#ff3358;text-shadow:0 0 10px rgba(255,51,88,0.3);">{bear_p:.1%}</span>
    </div>
    <div class="pbar" style="height:6px;"><div class="pbar-bear" style="width:{bear_p*100:.1f}%"></div></div>
  </div>
  <div style="height:1px;background:linear-gradient(90deg,transparent,#1a2840,transparent);margin:1.2rem 0;"></div>
""", unsafe_allow_html=True)

        r1,r2,r3 = st.columns(3)
        em = pred.get("expected_move_pct",0.0)
        ec = "#00e5a0" if em>=0 else "#ff3358"
        risk = pred.get("risk_score",3)
        risk_colors = {1:"#00e5a0",2:"#69f0ae",3:"#ffaa00",4:"#ff6e00",5:"#ff3358"}
        risk_c = risk_colors.get(risk,"#7a9ab8")
        hold = pred.get("hold_days",3)

        r1.markdown(f"""<div style='text-align:center;'>
          <div class='lbl'>CONFIDENCE</div>
          <div class='val gold' style='font-size:1.1rem;'>{conf_level}</div>
          <div style='font-family:Share Tech Mono,monospace;font-size:0.65rem;color:{cc};'>{conf_score:.1%}</div>
        </div>""", unsafe_allow_html=True)
        r2.markdown(f"""<div style='text-align:center;'>
          <div class='lbl'>RISK LEVEL</div>
          <div class='val' style='color:{risk_c};font-size:1.1rem;'>{risk}/5</div>
          <div style='font-family:Share Tech Mono,monospace;font-size:0.65rem;color:{risk_c};'>{"█"*risk}{"░"*(5-risk)}</div>
        </div>""", unsafe_allow_html=True)
        r3.markdown(f"""<div style='text-align:center;'>
          <div class='lbl'>EXP MOVE</div>
          <div class='val' style='color:{ec};font-size:1.1rem;'>{"+" if em>=0 else ""}{em:.2f}%</div>
          <div style='font-family:Share Tech Mono,monospace;font-size:0.65rem;color:#334d66;'>HOLD {hold}D</div>
        </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Price targets
        cp = pred.get("current_price")
        tp = pred.get("target_price")
        sl = pred.get("stop_loss_price")
        if cp:
            tp_rr = f"{((tp-cp)/cp*100):+.2f}%" if tp else "—"
            sl_rr = f"{((sl-cp)/cp*100):+.2f}%" if sl else "—"
            st.markdown(f"""
<div style="background:#070c16;border:1px solid #101828;padding:1rem;margin-top:0.75rem;">
  <div style="font-family:'Share Tech Mono',monospace;font-size:0.52rem;letter-spacing:0.18em;color:#1a2d40;margin-bottom:0.75rem;">PRICE TARGETS</div>
  <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:0.5rem;text-align:center;">
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.5rem;color:#334d66;letter-spacing:0.1em;">CURRENT</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.9rem;color:#edf2f8;margin-top:3px;">&#8377;{cp:,.1f}</div>
    </div>
    <div style="border-left:1px solid #101828;border-right:1px solid #101828;">
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.5rem;color:#334d66;letter-spacing:0.1em;">TARGET</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.9rem;color:#00e5a0;margin-top:3px;">{'&#8377;'+f'{tp:,.1f}' if tp else '—'}</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.55rem;color:#00e5a0;opacity:0.6;">{tp_rr}</div>
    </div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.5rem;color:#334d66;letter-spacing:0.1em;">STOP LOSS</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.9rem;color:#ff3358;margin-top:3px;">{'&#8377;'+f'{sl:,.1f}' if sl else '—'}</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:0.55rem;color:#ff3358;opacity:0.6;">{sl_rr}</div>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

    with right:
        gauge = make_probability_gauge(bull_p)
        st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar":False})

    # Technicals
    st.markdown("<div class='dim-rule'></div>", unsafe_allow_html=True)
    st.markdown("<div style='font-family:Share Tech Mono,monospace;font-size:0.58rem;letter-spacing:0.18em;color:#334d66;text-transform:uppercase;margin-bottom:0.9rem;'>TECHNICAL INDICATORS</div>", unsafe_allow_html=True)
    tech = pred.get("technicals",{})

    def _m(col, lbl, val, lo=None, hi=None, sfx="", fmt=".1f"):
        v = f"{val:{fmt}}{sfx}" if val is not None else "—"
        col.metric(lbl, v)

    t1,t2,t3,t4 = st.columns(4)
    _m(t1,"RSI 14",        tech.get("rsi_14"))
    _m(t2,"ATR 14",        tech.get("atr_14"),     sfx=" pts")
    _m(t3,"Trend Strength",tech.get("trend_strength"), fmt=".3f")
    _m(t4,"Volume Spike",  tech.get("volume_spike"), sfx="x", fmt=".2f")
    t5,t6,t7,t8 = st.columns(4)
    _m(t5,"Momentum 3D",tech.get("momentum_3d"),fmt=".3f")
    _m(t6,"Momentum 5D",tech.get("momentum_5d"),fmt=".3f")
    _m(t7,"Volatility",  tech.get("volatility_score"),fmt=".3f")
    _m(t8,"MACD Hist",   tech.get("macd_histogram"),fmt=".3f")

    # Macro
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    st.markdown("<div style='font-family:Share Tech Mono,monospace;font-size:0.58rem;letter-spacing:0.18em;color:#334d66;text-transform:uppercase;margin-bottom:0.9rem;'>MACRO CONTEXT</div>", unsafe_allow_html=True)
    macro = pred.get("macro",{})
    m1,m2,m3,m4,m5 = st.columns(5)
    def _mv(v,sfx="%",fmt="+.2f"): return f"{v:{fmt}}{sfx}" if v is not None else "—"
    m1.metric("S&P 500",    _mv(macro.get("sp500_daily_return")))
    m2.metric("Crude Oil",  _mv(macro.get("crude_oil_return")))
    m3.metric("USD/INR",    _mv(macro.get("usdinr_return")))
    m4.metric("VIX Z-Score",_mv(macro.get("india_vix_zscore"),sfx="σ"))
    m5.metric("Global Bias",_mv(macro.get("global_market_bias"),sfx="",fmt="+.3f"))


def _demo_pred(symbol):
    import random; random.seed(hash(symbol)%999)
    bull_p = round(random.uniform(0.58,0.82),3)
    dc = "#00e5a0"; di = "▲"; direction = "BULLISH"
    st.markdown(f"""
<div style="background:#0a1020;border:1px solid #1a2840;border-left:3px solid {dc};padding:1.2rem 1.5rem;margin-bottom:1rem;">
  <div style="font-family:'Share Tech Mono',monospace;font-size:0.55rem;letter-spacing:0.14em;color:#ffaa00;margin-bottom:0.75rem;">⚠ DEMO DATA — API OFFLINE</div>
  <div style="font-family:'Bebas Neue',sans-serif;font-size:2rem;color:{dc};letter-spacing:0.06em;">{di} {direction}</div>
  <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:1rem;margin-top:1rem;">
    <div><div class='lbl'>BULL PROB</div><div class='val green'>{bull_p:.1%}</div></div>
    <div><div class='lbl'>BEAR PROB</div><div class='val red'>{1-bull_p:.1%}</div></div>
    <div><div class='lbl'>CONFIDENCE</div><div class='val gold'>HIGH</div></div>
    <div><div class='lbl'>RISK</div><div class='val amber'>2 / 5</div></div>
  </div>
</div>""", unsafe_allow_html=True)
