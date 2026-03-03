import streamlit as st
from api.client import get_scan, get_health

def _tag(d):
    if d=="BULLISH": return "<span class='tag-b'>▲ BULL</span>"
    if d=="BEARISH": return "<span class='tag-s'>▼ BEAR</span>"
    return "<span class='tag-n'>— NEUT</span>"

def _risk_bar(score):
    segs = ""
    colors = {1:"#00e5a0",2:"#69f0ae",3:"#ffaa00",4:"#ff6e00",5:"#ff3358"}
    for i in range(1,6):
        c = colors.get(score,"#1a2840") if i<=score else "#101828"
        segs += f"<div style='width:8px;height:8px;border-radius:50%;background:{c};margin:0 1px;'></div>"
    return f"<div style='display:flex;align-items:center;'>{segs}</div>"

def render_scan():
    health = get_health()
    api_ok = health is not None

    # ── Header ─────────────────────────────────────────────────────────
    hc1, hc2 = st.columns([3,1])
    with hc1:
        st.markdown("<div class='page-title'>MARKET SCAN</div>", unsafe_allow_html=True)
        st.markdown("<div class='page-sub'>AI-powered NSE swing trade signals · real-time feed</div>", unsafe_allow_html=True)
    with hc2:
        if api_ok:
            ml = health.get("model_loaded", False)
            mc = "#00e5a0" if ml else "#ffaa00"
            ms = "MODEL READY" if ml else "NO MODEL"
            st.markdown(f"""
<div style='text-align:right;padding-top:0.25rem;'>
  <div style='display:flex;align-items:center;justify-content:flex-end;gap:6px;'>
    <span class='dot-on'></span>
    <span style='font-family:Share Tech Mono,monospace;font-size:0.62rem;letter-spacing:0.1em;color:#00e5a0;'>API LIVE</span>
  </div>
  <div style='font-family:Share Tech Mono,monospace;font-size:0.52rem;color:{mc};letter-spacing:0.08em;margin-top:3px;'>{ms}</div>
  <div style='font-family:Share Tech Mono,monospace;font-size:0.48rem;color:#1a2d40;margin-top:2px;'>v{health.get("version","?")}</div>
</div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
<div style='text-align:right;padding-top:0.25rem;'>
  <div style='display:flex;align-items:center;justify-content:flex-end;gap:6px;'>
    <span class='dot-off'></span>
    <span style='font-family:Share Tech Mono,monospace;font-size:0.62rem;letter-spacing:0.1em;color:#ff3358;'>API OFFLINE</span>
  </div>
</div>""", unsafe_allow_html=True)

    st.markdown("<div class='gold-rule'></div>", unsafe_allow_html=True)

    # ── Filter bar ──────────────────────────────────────────────────────
    st.markdown("<div style='background:#0a1020;border:1px solid #101828;border-top:1px solid #1a2840;padding:1rem 1.25rem;margin-bottom:1.5rem;position:relative;'>", unsafe_allow_html=True)
    f1,f2,f3,f4,f5 = st.columns([1.4,1.8,1.8,1.8,1])
    with f1: top_n    = st.selectbox("RESULTS",        [10,20,30,50], index=1, key="sn")
    with f2: min_conf = st.selectbox("MIN CONFIDENCE", [0.50,0.55,0.60,0.65,0.70], index=1, key="sc", format_func=lambda x: f"{x:.0%}")
    with f3: sort_by  = st.selectbox("SORT BY",        ["confidence","expected_move","risk_score","symbol"], key="ss")
    with f4: direction= st.selectbox("DIRECTION",      ["ALL","BULLISH","BEARISH","NEUTRAL"], key="sd")
    with f5:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        st.button("⟳  SCAN", use_container_width=True, key="sbtn")
    st.markdown("</div>", unsafe_allow_html=True)

    # ── Fetch ───────────────────────────────────────────────────────────
    with st.spinner(""):
        data = get_scan(top_n=top_n, min_confidence=min_conf, sort_by=sort_by,
                        direction=None if direction=="ALL" else direction)

    if not data:
        st.markdown("""
<div style='border:1px solid rgba(255,51,88,0.15);background:rgba(255,51,88,0.03);padding:3.5rem;text-align:center;position:relative;'>
  <div style='position:absolute;top:0;left:0;right:0;height:1px;background:linear-gradient(90deg,transparent,rgba(255,51,88,0.4),transparent);'></div>
  <div style='font-family:Bebas Neue,sans-serif;font-size:1.8rem;letter-spacing:0.1em;color:#ff3358;margin-bottom:0.5rem;'>CANNOT CONNECT TO API</div>
  <div style='font-family:Share Tech Mono,monospace;font-size:0.6rem;color:#334d66;letter-spacing:0.12em;'>ENSURE FASTAPI IS RUNNING ON LOCALHOST:8000  ·  SHOWING DEMO DATA BELOW</div>
</div>""", unsafe_allow_html=True)
        _demo_table()
        return

    results = data.get("results", [])
    total   = data.get("total_scanned", 0)
    sigs    = data.get("total_signals", 0)
    bulls   = sum(1 for r in results if r["direction"]=="BULLISH")
    bears   = sum(1 for r in results if r["direction"]=="BEARISH")
    avg_c   = sum(r["confidence_score"] for r in results) / max(len(results),1)

    # ── KPI strip ───────────────────────────────────────────────────────
    for col,(lbl,val,cls) in zip(st.columns(5),[
        ("SCANNED",  str(total),       ""),
        ("SIGNALS",  str(sigs),        "gold"),
        ("BULLISH",  str(bulls),       "green"),
        ("BEARISH",  str(bears),       "red"),
        ("AVG CONF", f"{avg_c:.1%}",   "cyan"),
    ]):
        col.markdown(f"<div class='kpi-block'><div class='kl'>{lbl}</div><div class='kv {cls}'>{val}</div></div>", unsafe_allow_html=True)

    st.markdown("<div class='dim-rule'></div>", unsafe_allow_html=True)

    if not results:
        st.markdown("<div style='text-align:center;padding:2.5rem;font-family:Share Tech Mono,monospace;font-size:0.72rem;color:#334d66;letter-spacing:0.14em;'>NO SIGNALS MATCH CURRENT FILTERS</div>", unsafe_allow_html=True)
        return

    # ── Table ───────────────────────────────────────────────────────────
    rows = ""
    for r in results:
        tag   = _tag(r["direction"])
        risk  = _risk_bar(r["risk_score"])
        bull  = r["bullish_probability"]
        bear  = 1 - bull
        conf  = r["confidence_score"]
        cc    = "#f0b429" if conf>=0.7 else "#7a9ab8" if conf>=0.55 else "#334d66"
        em    = r["expected_move_pct"]
        ec    = "#00e5a0" if em>=0 else "#ff3358"
        es    = "+" if em>=0 else ""
        price = f"&#8377;{r['current_price']:,.1f}" if r.get("current_price") else "—"
        rsi   = r.get("rsi_14")
        rc    = "#ff3358" if rsi and rsi>70 else "#00e5a0" if rsi and rsi<30 else "#7a9ab8"
        rsi_s = f"{rsi:.1f}" if rsi else "—"
        sym   = r["symbol"].replace(".NS","")

        rows += f"""<tr style="border-bottom:1px solid #101828;" onmouseover="this.style.background='#0e1628'" onmouseout="this.style.background='transparent'">
  <td style="padding:0.8rem 0.9rem;width:36px;"><span style="font-family:'Share Tech Mono',monospace;font-size:0.6rem;color:#1a2d40;">{r['rank']:02d}</span></td>
  <td style="padding:0.8rem 0.9rem;">
    <div style="font-family:'Bebas Neue',sans-serif;font-size:1.05rem;letter-spacing:0.06em;color:#edf2f8;">{sym}</div>
    <div style="font-family:'Share Tech Mono',monospace;font-size:0.48rem;color:#1a2d40;letter-spacing:0.06em;margin-top:1px;">{r['symbol']}</div>
  </td>
  <td style="padding:0.8rem 0.9rem;">{tag}</td>
  <td style="padding:0.8rem 0.9rem;"><span style="font-family:'Share Tech Mono',monospace;font-size:0.85rem;color:{cc};">{conf:.1%}</span></td>
  <td style="padding:0.8rem 0.9rem;min-width:110px;">
    <div style="display:flex;gap:5px;align-items:center;margin-bottom:3px;">
      <span style="font-family:'Share Tech Mono',monospace;font-size:0.75rem;color:#00e5a0;">{bull:.0%}</span>
      <span style="color:#1a2d40;font-size:0.65rem;">/</span>
      <span style="font-family:'Share Tech Mono',monospace;font-size:0.75rem;color:#ff3358;">{bear:.0%}</span>
    </div>
    <div class="pbar"><div class="pbar-bull" style="width:{bull*100:.0f}%"></div></div>
  </td>
  <td style="padding:0.8rem 0.9rem;"><span style="font-family:'Share Tech Mono',monospace;font-size:0.85rem;color:{ec};">{es}{em:.2f}%</span></td>
  <td style="padding:0.8rem 0.9rem;"><span style="font-family:'Share Tech Mono',monospace;font-size:0.82rem;color:#7a9ab8;">{price}</span></td>
  <td style="padding:0.8rem 0.9rem;"><span style="font-family:'Share Tech Mono',monospace;font-size:0.82rem;color:{rc};">{rsi_s}</span></td>
  <td style="padding:0.8rem 0.9rem;">{risk}</td>
</tr>"""

    th = lambda t, gold=False: f"<th style='padding:0.6rem 0.9rem;text-align:left;font-family:Share Tech Mono,monospace;font-size:0.52rem;letter-spacing:0.18em;color:{'#f0b429' if gold else '#334d66'};font-weight:400;white-space:nowrap;'>{t}</th>"

    st.markdown(f"""
<div style="border:1px solid #101828;border-top:1px solid #1a2840;overflow-x:auto;position:relative;">
  <div style="position:absolute;top:0;left:0;right:0;height:1px;background:linear-gradient(90deg,#f0b429 0%,rgba(240,180,41,0.2) 40%,transparent 70%);"></div>
  <table style="width:100%;border-collapse:collapse;">
    <thead>
      <tr style="background:#0a1020;">
        {th('#')}{th('SYMBOL')}{th('SIGNAL')}{th('CONFIDENCE',True)}{th('BULL / BEAR')}{th('EXP MOVE')}{th('PRICE')}{th('RSI')}{th('RISK')}
      </tr>
    </thead>
    <tbody>{rows}</tbody>
  </table>
</div>
<div style="font-family:'Share Tech Mono',monospace;font-size:0.5rem;color:#1a2d40;letter-spacing:0.12em;margin-top:0.6rem;display:flex;justify-content:space-between;">
  <span>AS OF  {data.get('as_of_date','—')}  ·  {total} SYMBOLS SCANNED</span>
  <span>SORT: {sort_by.upper()}  ·  MIN CONF: {min_conf:.0%}  ·  DIRECTION: {direction}</span>
</div>
""", unsafe_allow_html=True)


def _demo_table():
    demo = [
        (1,"RELIANCE","RELIANCE.NS","BULLISH",0.78,3.2,2456.5,61.2,2),
        (2,"TCS","TCS.NS","BULLISH",0.71,2.1,3812.0,55.8,2),
        (3,"HDFCBANK","HDFCBANK.NS","NEUTRAL",0.52,0.8,1654.3,49.1,3),
        (4,"INFY","INFY.NS","BEARISH",0.37,-2.4,1487.0,38.7,3),
        (5,"SBIN","SBIN.NS","BULLISH",0.68,1.8,812.5,58.4,2),
    ]
    rows = ""
    for rank,sym,full,d,bull,em,price,rsi,risk in demo:
        tag = _tag(d)
        ec = "#00e5a0" if em>=0 else "#ff3358"
        es = "+" if em>=0 else ""
        rb = _risk_bar(risk)
        bear = 1-bull
        rows += f"""<tr style="border-bottom:1px solid #101828;">
  <td style="padding:0.8rem 0.9rem;"><span style="font-family:'Share Tech Mono',monospace;font-size:0.6rem;color:#1a2d40;">{rank:02d}</span></td>
  <td style="padding:0.8rem 0.9rem;"><div style="font-family:'Bebas Neue',sans-serif;font-size:1.05rem;letter-spacing:0.06em;color:#edf2f8;">{sym}</div><div style="font-family:'Share Tech Mono',monospace;font-size:0.48rem;color:#1a2d40;">{full}</div></td>
  <td style="padding:0.8rem 0.9rem;">{tag}</td>
  <td style="padding:0.8rem 0.9rem;"><span style="font-family:'Share Tech Mono',monospace;font-size:0.85rem;color:#f0b429;">{bull:.1%}</span></td>
  <td style="padding:0.8rem 0.9rem;"><div style="display:flex;gap:5px;"><span style="font-family:'Share Tech Mono',monospace;font-size:0.75rem;color:#00e5a0;">{bull:.0%}</span><span style="color:#1a2d40;">/</span><span style="font-family:'Share Tech Mono',monospace;font-size:0.75rem;color:#ff3358;">{bear:.0%}</span></div><div class='pbar'><div class='pbar-bull' style='width:{bull*100:.0f}%'></div></div></td>
  <td style="padding:0.8rem 0.9rem;"><span style="font-family:'Share Tech Mono',monospace;font-size:0.85rem;color:{ec};">{es}{em:.1f}%</span></td>
  <td style="padding:0.8rem 0.9rem;"><span style="font-family:'Share Tech Mono',monospace;font-size:0.82rem;color:#7a9ab8;">&#8377;{price:,.1f}</span></td>
  <td style="padding:0.8rem 0.9rem;"><span style="font-family:'Share Tech Mono',monospace;font-size:0.82rem;color:#7a9ab8;">{rsi}</span></td>
  <td style="padding:0.8rem 0.9rem;">{rb}</td>
</tr>"""

    th = lambda t, gold=False: f"<th style='padding:0.6rem 0.9rem;text-align:left;font-family:Share Tech Mono,monospace;font-size:0.52rem;letter-spacing:0.18em;color:{'#f0b429' if gold else '#334d66'};font-weight:400;'>{t}</th>"
    st.markdown(f"""
<div style="margin-top:1rem;border:1px solid #101828;border-top:1px solid #1a2840;overflow-x:auto;position:relative;">
  <div style="position:absolute;top:0;left:0;right:0;height:1px;background:linear-gradient(90deg,#f0b429,transparent 60%);"></div>
  <table style="width:100%;border-collapse:collapse;">
    <thead><tr style="background:#0a1020;">{th('#')}{th('SYMBOL')}{th('SIGNAL')}{th('CONFIDENCE',True)}{th('BULL/BEAR')}{th('EXP MOVE')}{th('PRICE')}{th('RSI')}{th('RISK')}</tr></thead>
    <tbody>{rows}</tbody>
  </table>
</div>""", unsafe_allow_html=True)
