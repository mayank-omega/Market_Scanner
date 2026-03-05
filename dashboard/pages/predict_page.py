"""pages/predict_page.py — Fixed: cache_key uses sel directly, card divs properly closed"""
from __future__ import annotations
import streamlit as st
from api.client import get_prediction
from ui.charts import make_candlestick, make_gauge, make_rsi, make_macd

NSE = ["RELIANCE","TCS","HDFCBANK","INFY","ICICIBANK","HINDUNILVR","ITC","SBIN",
       "BHARTIARTL","BAJFINANCE","KOTAKBANK","LT","AXISBANK","ASIANPAINT","MARUTI",
       "SUNPHARMA","TITAN","ULTRACEMCO","WIPRO","NTPC"]

def _dc(d): return {"BULLISH":"#0a9e6e","BEARISH":"#d42b4f","NEUTRAL":"#d97706"}.get(d,"#4a6a90")
def _di(d): return {"BULLISH":"▲","BEARISH":"▼","NEUTRAL":"◆"}.get(d,"?")
def _cc(l): return {"High":"#0a9e6e","Medium":"#1a6fc4","Low":"#d97706"}.get(l,"#4a6a90")

def _interp(pred: dict) -> str:
    sym  = pred.get("symbol","?").replace(".NS","")
    d    = pred.get("direction","NEUTRAL")
    bull = pred.get("bullish_probability",.5)
    cl   = pred.get("confidence_level","Low")
    risk = pred.get("risk_score",3)
    em   = pred.get("expected_move_pct",0.)
    hold = pred.get("hold_days",3)
    rl   = {1:"very low",2:"low",3:"moderate",4:"elevated",5:"high"}.get(risk,"moderate")
    sgn  = "+" if em >= 0 else ""
    act  = {
        "BULLISH": f"expects an upside move of {sgn}{em:.2f}%",
        "BEARISH": f"expects a downside move of {sgn}{em:.2f}%",
        "NEUTRAL": f"detects no clear directional edge — expected move {sgn}{em:.2f}%",
    }.get(d,"")
    return (
        f"The model indicates a <strong>{cl.lower()}-confidence {d.lower()}</strong> setup "
        f"for <strong>{sym}</strong>. It {act} over <strong>{hold} trading days</strong>. "
        f"Bullish probability is <strong>{bull:.0%}</strong> with <strong>{rl} risk</strong>. "
        f"Manage position size accordingly and always confirm with your own analysis before trading."
    )

def render_predict():
    st.markdown("<div class='page-title'>STOCK DETAIL</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-sub'>Deep single-stock AI swing analysis</div>",
                unsafe_allow_html=True)
    st.markdown("<div class='sky-rule'></div>", unsafe_allow_html=True)

    # ── Controls ──────────────────────────────────────────────────────────
    c1, c2, c3 = st.columns([3, 1, 1])
    with c1:
        # FIX: use sel directly as cache key source, not session_state
        sel = st.selectbox(
            "Select NSE Stock", NSE,
            index=NSE.index(st.session_state.get("selected_stock","RELIANCE"))
                  if st.session_state.get("selected_stock","RELIANCE") in NSE else 0,
            key="pred_sel",
        )
        st.session_state.selected_stock = sel
    with c2:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        run = st.button("⚡  ANALYSE", use_container_width=True, key="pred_run")
    with c3:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        clear = st.button("⟳  REFRESH", use_container_width=True, key="pred_ref")

    # FIX: use sel (the widget value) not session_state for cache key
    symbol    = sel
    cache_key = f"pred_{symbol}"

    if run or clear:
        st.session_state.pop(cache_key, None)

    # ── Empty state (no run yet) ──────────────────────────────────────────
    if cache_key not in st.session_state and not run:
        st.plotly_chart(make_candlestick(symbol), use_container_width=True,
                        config={"displayModeBar": False})
        st.markdown("""
<div style="text-align:center;padding:2rem;border:1.5px dashed #c8dcf5;
            border-radius:8px;background:#f7faff;margin-top:.5rem;">
  <div style="font-family:'Bebas Neue',sans-serif;font-size:1.5rem;
               letter-spacing:.1em;color:#4a6a90;margin-bottom:.4rem;">
    Select a stock and press ANALYSE</div>
  <div style="font-family:'Share Tech Mono',monospace;font-size:.6rem;
               color:#8aaccf;letter-spacing:.14em;">
    LIVE CANDLESTICK PREVIEW SHOWN ABOVE</div>
</div>""", unsafe_allow_html=True)
        return

    # ── Fetch ─────────────────────────────────────────────────────────────
    if cache_key not in st.session_state:
        with st.spinner(f"Running AI inference for {symbol}..."):
            pred = get_prediction(symbol)
        if not pred:
            st.error("Could not fetch prediction. Is the API running? (python main.py serve)")
            return
        st.session_state[cache_key] = pred

    pred = st.session_state[cache_key]

    # Parse all fields
    d    = pred.get("direction","NEUTRAL")
    bull = pred.get("bullish_probability",.5)
    bear = 1 - bull
    cl   = pred.get("confidence_level","Low")
    cs   = pred.get("confidence_score",0.)
    risk = pred.get("risk_score",3)
    em   = pred.get("expected_move_pct",0.)
    hold = pred.get("hold_days",3)
    cp   = pred.get("current_price")
    tp   = pred.get("target_price")
    sl_p = pred.get("stop_loss_price")
    mv   = pred.get("model_version","—")
    dt   = str(pred.get("as_of_date","—"))
    tech = pred.get("technicals") or {}
    macro= pred.get("macro") or {}
    dc   = _dc(d)
    ec   = "#0a9e6e" if em >= 0 else "#d42b4f"
    rc   = {1:"#0a9e6e",2:"#22c55e",3:"#d97706",4:"#f04820",5:"#d42b4f"}.get(risk,"#4a6a90")

    # ── Candlestick chart ─────────────────────────────────────────────────
    st.plotly_chart(make_candlestick(symbol, d),
                    use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div class='dim-rule'></div>", unsafe_allow_html=True)

    # ── Signal banner ─────────────────────────────────────────────────────
    st.markdown(f"""
<div style="background:#ffffff;border:1.5px solid #c8dcf5;border-left:4px solid {dc};
            border-radius:0 8px 8px 0;padding:1.4rem 1.8rem;margin-bottom:1.4rem;
            box-shadow:0 3px 16px rgba(26,111,196,.08);">
  <div style="display:flex;align-items:center;gap:2.5rem;flex-wrap:wrap;">
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
                  letter-spacing:.22em;color:#8aaccf;margin-bottom:4px;">SIGNAL</div>
      <div style="font-family:'Bebas Neue',sans-serif;font-size:2.5rem;
                  letter-spacing:.07em;color:{dc};line-height:1;">
        {_di(d)} {d}</div>
    </div>
    <div style="width:1px;height:52px;background:#e4eeff;"></div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
                  letter-spacing:.22em;color:#8aaccf;margin-bottom:4px;">SYMBOL</div>
      <div style="font-family:'Bebas Neue',sans-serif;font-size:1.8rem;
                  letter-spacing:.08em;color:#0a1628;">
        {pred.get('symbol','').replace('.NS','')}</div>
    </div>
    <div style="width:1px;height:52px;background:#e4eeff;"></div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
                  letter-spacing:.22em;color:#8aaccf;margin-bottom:4px;">EXP MOVE</div>
      <div style="font-family:'Bebas Neue',sans-serif;font-size:1.8rem;
                  color:{ec};line-height:1;">
        {'+'if em>=0 else ''}{em:.2f}%</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
                  color:#8aaccf;">HOLD {hold} DAYS</div>
    </div>
    <div style="width:1px;height:52px;background:#e4eeff;"></div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
                  letter-spacing:.22em;color:#8aaccf;margin-bottom:4px;">DATE</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.92rem;
                  color:#1e3a5f;">{dt}</div>
    </div>
    <div style="width:1px;height:52px;background:#e4eeff;"></div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
                  letter-spacing:.22em;color:#8aaccf;margin-bottom:4px;">CONFIDENCE</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.92rem;
                  color:{_cc(cl)};font-weight:600;">{cl}  {cs:.1%}</div>
    </div>
    <div style="width:1px;height:52px;background:#e4eeff;"></div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
                  letter-spacing:.22em;color:#8aaccf;margin-bottom:4px;">MODEL</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.7rem;
                  color:#8aaccf;">{mv}</div>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

    # ── Prob bars + gauge ─────────────────────────────────────────────────
    left, right = st.columns([1.6, 1])

    with left:
        # FIX: all in one markdown block — no mixing st.columns inside html block
        st.markdown(f"""
<div class="card" style="margin-bottom:1rem;">
  <div style="margin-bottom:1.1rem;">
    <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px;">
      <span style="font-family:'Share Tech Mono',monospace;font-size:.56rem;
                   letter-spacing:.14em;color:#8aaccf;">▲ BULLISH PROBABILITY</span>
      <span style="font-family:'Share Tech Mono',monospace;font-size:1.1rem;
                   color:#0a9e6e;font-weight:600;">{bull:.1%}</span>
    </div>
    <div class="pbar" style="height:8px;">
      <div class="pbar-b" style="width:{bull*100:.1f}%"></div>
    </div>
  </div>
  <div>
    <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px;">
      <span style="font-family:'Share Tech Mono',monospace;font-size:.56rem;
                   letter-spacing:.14em;color:#8aaccf;">▼ BEARISH PROBABILITY</span>
      <span style="font-family:'Share Tech Mono',monospace;font-size:1.1rem;
                   color:#d42b4f;font-weight:600;">{bear:.1%}</span>
    </div>
    <div class="pbar" style="height:8px;">
      <div class="pbar-s" style="width:{bear*100:.1f}%"></div>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

        # Risk / confidence / hold — use st metrics (not inside html)
        r1, r2, r3 = st.columns(3)
        r1.metric("CONFIDENCE", cl, f"{cs:.1%}")
        r2.metric("RISK LEVEL", f"{risk}/5")
        r3.metric("HOLD PERIOD", f"{hold} days")

        # Price targets
        if cp:
            tp_pct = f"{((tp-cp)/cp*100):+.2f}%" if tp else "—"
            sl_pct = f"{((sl_p-cp)/cp*100):+.2f}%" if sl_p else "—"
            rr = f"{abs((tp-cp)/(cp-sl_p)):.1f}:1" if tp and sl_p and sl_p != cp else "—"
            st.markdown(f"""
<div style="background:#f7faff;border:1.5px solid #c8dcf5;border-radius:8px;
            padding:1.1rem 1.2rem;margin-top:.8rem;">
  <div style="font-family:'Share Tech Mono',monospace;font-size:.52rem;
              letter-spacing:.2em;color:#8aaccf;margin-bottom:.8rem;">PRICE TARGETS</div>
  <div style="display:grid;grid-template-columns:1fr 1px 1fr 1px 1fr 1px 1fr;
              gap:.5rem;text-align:center;">
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
                  color:#8aaccf;">CURRENT</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.95rem;
                  color:#0a1628;margin-top:3px;font-weight:500;">₹{cp:,.1f}</div>
    </div>
    <div style="background:#e4eeff;"></div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
                  color:#8aaccf;">TARGET</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.95rem;
                  color:#0a9e6e;margin-top:3px;font-weight:600;">
        {'₹'+f'{tp:,.1f}' if tp else '—'}</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.52rem;
                  color:#0a9e6e;">{tp_pct}</div>
    </div>
    <div style="background:#e4eeff;"></div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
                  color:#8aaccf;">STOP LOSS</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.95rem;
                  color:#d42b4f;margin-top:3px;font-weight:600;">
        {'₹'+f'{sl_p:,.1f}' if sl_p else '—'}</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.52rem;
                  color:#d42b4f;">{sl_pct}</div>
    </div>
    <div style="background:#e4eeff;"></div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
                  color:#8aaccf;">RISK:REWARD</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.95rem;
                  color:#1a6fc4;margin-top:3px;font-weight:600;">{rr}</div>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

    with right:
        st.plotly_chart(make_gauge(bull), use_container_width=True,
                        config={"displayModeBar": False})
        # Risk visual
        risk_colors = {1:"#0a9e6e",2:"#22c55e",3:"#d97706",4:"#f04820",5:"#d42b4f"}
        segs = "".join(
            f"<div style='flex:1;height:12px;border-radius:2px;margin:0 1px;"
            f"background:{risk_colors.get(risk,'#c8dcf5') if i<=risk else '#e4eeff'};'></div>"
            for i in range(1,6)
        )
        st.markdown(f"""
<div style="background:#f7faff;border:1.5px solid #c8dcf5;border-radius:8px;
            padding:.9rem 1.1rem;margin-top:-.5rem;">
  <div style="font-family:'Share Tech Mono',monospace;font-size:.52rem;
              letter-spacing:.2em;color:#8aaccf;margin-bottom:.5rem;">
    RISK LEVEL  {risk}/5</div>
  <div style="display:flex;gap:3px;">{segs}</div>
  <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
              color:{rc};margin-top:.4rem;">
    {['','VERY LOW','LOW','MODERATE','ELEVATED','HIGH'].get(risk,'')}</div>
</div>""", unsafe_allow_html=True)

    # ── Technical indicators ──────────────────────────────────────────────
    st.markdown("<div class='dim-rule'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-lbl'>TECHNICAL INDICATORS</div>", unsafe_allow_html=True)

    rsi_v  = tech.get("rsi_14")
    macd_v = tech.get("macd_histogram")
    atr    = tech.get("atr_14")
    mom3   = tech.get("momentum_3d")
    mom5   = tech.get("momentum_5d")
    vs     = tech.get("volume_spike")
    ts     = tech.get("trend_strength")
    vol_s  = tech.get("volatility_score")

    def _m(col, lbl, val, sfx="", fmt=".2f"):
        v = f"{val:{fmt}}{sfx}" if val is not None else "—"
        col.metric(lbl, v)

    t1,t2,t3,t4 = st.columns(4)
    _m(t1,"RSI 14",          rsi_v,  fmt=".1f")
    _m(t2,"ATR 14",          atr,    sfx=" pts")
    _m(t3,"TREND STRENGTH",  ts,     fmt=".3f")
    _m(t4,"VOLUME SPIKE",    vs,     sfx="x")

    t5,t6,t7,t8 = st.columns(4)
    _m(t5,"MOMENTUM 3D",  mom3,  fmt=".3f")
    _m(t6,"MOMENTUM 5D",  mom5,  fmt=".3f")
    _m(t7,"VOLATILITY",   vol_s, fmt=".3f")
    _m(t8,"MACD HIST",    macd_v,fmt=".4f")

    # Mini charts
    c_rsi, c_macd = st.columns(2)
    with c_rsi:
        if rsi_v is not None:
            st.plotly_chart(make_rsi(rsi_v), use_container_width=True,
                            config={"displayModeBar": False})
    with c_macd:
        if macd_v is not None:
            st.plotly_chart(make_macd(macd_v), use_container_width=True,
                            config={"displayModeBar": False})

    # ── Macro context ─────────────────────────────────────────────────────
    st.markdown("<div class='dim-rule'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-lbl'>MACRO CONTEXT</div>", unsafe_allow_html=True)

    def _mv(v, sfx="%", fmt="+.2f"):
        return f"{v:{fmt}}{sfx}" if v is not None else "—"

    m1,m2,m3,m4,m5 = st.columns(5)
    m1.metric("S&P 500",     _mv(macro.get("sp500_daily_return")))
    m2.metric("CRUDE OIL",   _mv(macro.get("crude_oil_return")))
    m3.metric("USD/INR",     _mv(macro.get("usdinr_return")))
    m4.metric("VIX Z-SCORE", _mv(macro.get("india_vix_zscore"), sfx="σ"))
    m5.metric("GLOBAL BIAS", _mv(macro.get("global_market_bias"), sfx="", fmt="+.3f"))

    # ── AI interpretation ─────────────────────────────────────────────────
    st.markdown("<div class='dim-rule'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-lbl'>MODEL INTERPRETATION</div>", unsafe_allow_html=True)
    st.markdown(f"""
<div style="background:#f7faff;border:1.5px solid #c8dcf5;border-left:4px solid #1a6fc4;
            border-radius:0 8px 8px 0;padding:1.4rem 1.6rem;
            font-size:.9rem;line-height:1.8;color:#1e3a5f;
            box-shadow:0 2px 8px rgba(26,111,196,.06);">
  {_interp(pred)}
</div>""", unsafe_allow_html=True)
