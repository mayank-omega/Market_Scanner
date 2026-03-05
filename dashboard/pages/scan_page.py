"""pages/scan_page.py — Fixed: health imported at top, proper table styling"""
from __future__ import annotations
import streamlit as st
from api.client import get_scan, get_health

def _tag(d):
    if d == "BULLISH": return "<span class='tag-b'>▲ BULLISH</span>"
    if d == "BEARISH": return "<span class='tag-s'>▼ BEARISH</span>"
    return "<span class='tag-n'>◆ NEUTRAL</span>"

def _risk(score):
    colors = {1:"#0a9e6e", 2:"#22c55e", 3:"#d97706", 4:"#f04820", 5:"#d42b4f"}
    segs = ""
    for i in range(1, 6):
        c = colors.get(score, "#c8dcf5") if i <= score else "#dceeff"
        segs += f"<div class='risk-seg' style='background:{c};'></div>"
    return f"<div style='display:flex;gap:2px;'>{segs}</div>"

def _cc(conf):
    if conf >= .75: return "#0a9e6e"
    if conf >= .6:  return "#1a6fc4"
    return "#d97706"

def render_scan():
    # ── Header ────────────────────────────────────────────────────────────
    h1, h2 = st.columns([3, 1])
    with h1:
        st.markdown("<div class='page-title'>MARKET SCAN</div>", unsafe_allow_html=True)
        st.markdown("<div class='page-sub'>AI-powered NSE swing signals · live inference engine</div>",
                    unsafe_allow_html=True)
    with h2:
        health = get_health()
        if health:
            ml = health.get("model_loaded", False)
            mc = "#0a9e6e" if ml else "#d97706"
            ms = "MODEL READY" if ml else "NO MODEL"
            st.markdown(f"""
<div style="text-align:right;padding-top:.4rem;">
  <div class="api-live" style="display:inline-flex;margin-bottom:4px;">
    <span class="dot-on"></span>
    <span style="font-family:'Share Tech Mono',monospace;font-size:.6rem;
                 letter-spacing:.1em;color:#0a9e6e;">API ONLINE</span>
  </div><br>
  <span style="font-family:'Share Tech Mono',monospace;font-size:.52rem;
               color:{mc};">{ms}</span>
</div>""", unsafe_allow_html=True)
        else:
            st.markdown("""
<div style="text-align:right;padding-top:.4rem;">
  <div class="api-dead" style="display:inline-flex;">
    <span class="dot-off"></span>
    <span style="font-family:'Share Tech Mono',monospace;font-size:.6rem;
                 letter-spacing:.1em;color:#d42b4f;">API OFFLINE</span>
  </div>
</div>""", unsafe_allow_html=True)

    st.markdown("<div class='sky-rule'></div>", unsafe_allow_html=True)

    # ── Filters row ───────────────────────────────────────────────────────
    f1, f2, f3, f4, f5, f6 = st.columns([1.2, 1.8, 1.8, 1.8, 1.8, 1])
    with f1: top_n    = st.selectbox("RESULTS", [5, 10, 20, 50], index=2, key="sc_n")
    with f2: min_conf = st.selectbox("MIN CONFIDENCE",
                           [0.0, .50, .55, .60, .65, .70], index=0, key="sc_c",
                           format_func=lambda x: "ALL" if x == 0 else f"{x:.0%}")
    with f3: sort_by  = st.selectbox("SORT BY",
                           ["confidence", "expected_move", "risk_score", "symbol"], key="sc_s")
    with f4: direction= st.selectbox("DIRECTION",
                           ["ALL", "BULLISH", "BEARISH", "NEUTRAL"], key="sc_d")
    with f5: cl_filter= st.selectbox("CONF LEVEL",
                           ["ALL", "High", "Medium", "Low"], key="sc_cl")
    with f6:
        st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
        scan_btn = st.button("⟳  SCAN", use_container_width=True, key="sc_btn")

    # ── Fetch / cache ─────────────────────────────────────────────────────
    if scan_btn:
        st.session_state.pop("scan_cache", None)

    if "scan_cache" not in st.session_state:
        with st.spinner("Running inference across 20 NSE symbols..."):
            data = get_scan(
                top_n=top_n,
                min_confidence=min_conf,
                sort_by=sort_by,
                direction=None if direction == "ALL" else direction,
            )
        if data:
            st.session_state["scan_cache"] = data
        else:
            st.markdown("""
<div style="border:1.5px solid rgba(212,43,79,.2);background:rgba(212,43,79,.04);
            border-radius:8px;padding:3rem;text-align:center;margin-top:1rem;">
  <div style="font-family:'Bebas Neue',sans-serif;font-size:2.2rem;letter-spacing:.1em;
               color:#d42b4f;margin-bottom:.6rem;">CANNOT CONNECT TO API</div>
  <div style="font-family:'Share Tech Mono',monospace;font-size:.62rem;color:#4a6a90;
               letter-spacing:.12em;">START API:  python main.py serve  ·  THEN CLICK SCAN</div>
</div>""", unsafe_allow_html=True)
            return

    data = st.session_state.get("scan_cache")
    if not data:
        return

    results = data.get("results", [])

    # Local confidence level filter
    if cl_filter != "ALL":
        results = [r for r in results if r.get("confidence_level") == cl_filter]

    total = data.get("total_scanned", 0)
    sigs  = len(results)
    bulls = sum(1 for r in results if r.get("direction") == "BULLISH")
    bears = sum(1 for r in results if r.get("direction") == "BEARISH")
    neuts = sigs - bulls - bears
    avg_c = sum(r.get("confidence_score", 0) for r in results) / max(sigs, 1)
    avg_m = sum(r.get("expected_move_pct", 0) for r in results) / max(sigs, 1)

    # ── KPI strip ─────────────────────────────────────────────────────────
    for col, (lbl, val, cls) in zip(st.columns(6), [
        ("SCANNED",  str(total),       "b"),
        ("SIGNALS",  str(sigs),        "b"),
        ("BULLISH",  str(bulls),       "g"),
        ("BEARISH",  str(bears),       "r"),
        ("AVG CONF", f"{avg_c:.1%}",   "cy"),
        ("AVG MOVE", f"{avg_m:+.2f}%", "g" if avg_m >= 0 else "r"),
    ]):
        col.markdown(
            f"<div class='kpi'><div class='kl'>{lbl}</div><div class='kv {cls}'>{val}</div></div>",
            unsafe_allow_html=True)

    st.markdown("<div class='dim-rule'></div>", unsafe_allow_html=True)

    if not results:
        st.markdown("""
<div style="text-align:center;padding:3rem;font-family:'Share Tech Mono',monospace;
            font-size:.72rem;color:#4a6a90;letter-spacing:.14em;
            border:1.5px dashed #c8dcf5;border-radius:8px;background:#f7faff;">
    NO SIGNALS MATCH CURRENT FILTERS — try lowering MIN CONFIDENCE
</div>""", unsafe_allow_html=True)
        return

    # ── Signal table ──────────────────────────────────────────────────────
    st.markdown("<div class='section-lbl'>SIGNAL RANKINGS</div>", unsafe_allow_html=True)

    th = lambda t, hi=False: (
        f"<th style='padding:.6rem .9rem;text-align:left;"
        f"font-family:Share Tech Mono,monospace;font-size:.52rem;"
        f"letter-spacing:.2em;color:{'#1a6fc4' if hi else '#8aaccf'};"
        f"font-weight:400;border-bottom:2px solid #c8dcf5;white-space:nowrap;'>{t}</th>"
    )

    rows = ""
    for r in results:
        sym   = r.get("symbol", "").replace(".NS", "")
        full  = r.get("symbol", "")
        d     = r.get("direction", "NEUTRAL")
        bull  = r.get("bullish_probability", .5)
        bear  = 1 - bull
        conf  = r.get("confidence_score", 0)
        cl    = r.get("confidence_level", "Low")
        risk  = r.get("risk_score", 3)
        em    = r.get("expected_move_pct", 0)
        price = r.get("current_price")
        rsi   = r.get("rsi_14")
        vs    = r.get("volume_spike")
        ts    = r.get("trend_strength")
        rank  = r.get("rank", 0)

        ec  = "#0a9e6e" if em >= 0 else "#d42b4f"
        es  = "+" if em >= 0 else ""
        rc  = "#d42b4f" if rsi and rsi > 70 else "#0a9e6e" if rsi and rsi < 30 else "#4a6a90"
        vc  = "#d42b4f" if vs and vs > 2.5 else "#d97706" if vs and vs > 1.5 else "#4a6a90"
        tc  = "#0a9e6e" if ts and ts > .2 else "#d42b4f" if ts and ts < -.2 else "#4a6a90"
        cl_c = {"High": "#0a9e6e", "Medium": "#1a6fc4", "Low": "#d97706"}.get(cl, "#4a6a90")
        p_s  = f"₹{price:,.1f}" if price else "—"
        rsi_s= f"{rsi:.1f}" if rsi else "—"
        vs_s = f"{vs:.2f}x" if vs else "—"
        ts_s = f"{ts:+.3f}" if ts is not None else "—"

        rows += f"""
<tr onmouseover="this.style.background='#f0f6ff'"
    onmouseout="this.style.background='transparent'"
    style="border-bottom:1px solid #eaf2ff;cursor:pointer;">
  <td style="padding:.72rem .9rem;">
    <span style="font-family:'Share Tech Mono',monospace;font-size:.56rem;
                 color:#8aaccf;font-weight:500;">{rank:02d}</span>
  </td>
  <td style="padding:.72rem .9rem;">
    <div style="font-family:'Bebas Neue',sans-serif;font-size:1.1rem;
                letter-spacing:.06em;color:#0a1628;">{sym}</div>
    <div style="font-family:'Share Tech Mono',monospace;font-size:.44rem;
                color:#8aaccf;margin-top:1px;">{full}</div>
  </td>
  <td style="padding:.72rem .9rem;">{_tag(d)}</td>
  <td style="padding:.72rem .9rem;">
    <span style="font-family:'Share Tech Mono',monospace;font-size:.9rem;
                 color:{_cc(conf)};font-weight:500;">{conf:.1%}</span>
    <span style="font-family:'Share Tech Mono',monospace;font-size:.5rem;
                 color:{cl_c};border:1px solid {cl_c};padding:1px 6px;
                 margin-left:6px;border-radius:3px;">{cl}</span>
  </td>
  <td style="padding:.72rem .9rem;min-width:120px;">
    <div style="display:flex;gap:5px;margin-bottom:3px;">
      <span style="font-family:'Share Tech Mono',monospace;font-size:.78rem;
                   color:#0a9e6e;font-weight:500;">{bull:.0%}</span>
      <span style="color:#c8dcf5;">/</span>
      <span style="font-family:'Share Tech Mono',monospace;font-size:.78rem;
                   color:#d42b4f;font-weight:500;">{bear:.0%}</span>
    </div>
    <div class="pbar"><div class="pbar-b" style="width:{bull*100:.0f}%"></div></div>
  </td>
  <td style="padding:.72rem .9rem;">
    <span style="font-family:'Share Tech Mono',monospace;font-size:.9rem;
                 color:{ec};font-weight:500;">{es}{em:.2f}%</span>
  </td>
  <td style="padding:.72rem .9rem;">
    <span style="font-family:'Share Tech Mono',monospace;font-size:.84rem;
                 color:#1e3a5f;">{p_s}</span>
  </td>
  <td style="padding:.72rem .9rem;">
    <span style="font-family:'Share Tech Mono',monospace;font-size:.84rem;
                 color:{rc};">{rsi_s}</span>
  </td>
  <td style="padding:.72rem .9rem;">
    <span style="font-family:'Share Tech Mono',monospace;font-size:.8rem;
                 color:{vc};">{vs_s}</span>
  </td>
  <td style="padding:.72rem .9rem;">
    <span style="font-family:'Share Tech Mono',monospace;font-size:.8rem;
                 color:{tc};">{ts_s}</span>
  </td>
  <td style="padding:.72rem .9rem;">{_risk(risk)}</td>
</tr>"""

    st.markdown(f"""
<div style="border:1.5px solid #c8dcf5;border-radius:8px;overflow:hidden;
            box-shadow:0 2px 16px rgba(26,111,196,.07);overflow-x:auto;">
  <div style="height:3px;background:linear-gradient(90deg,#1a6fc4,rgba(26,111,196,.1));"></div>
  <table class="ss-table" style="width:100%;border-collapse:collapse;">
    <thead>
      <tr style="background:#eaf2ff;">
        {th('#')}{th('SYMBOL')}{th('SIGNAL')}{th('CONFIDENCE', True)}
        {th('BULL / BEAR')}{th('EXP MOVE')}{th('PRICE')}{th('RSI')}
        {th('VOL SPIKE')}{th('TREND')}{th('RISK')}
      </tr>
    </thead>
    <tbody style="background:#ffffff;">{rows}</tbody>
  </table>
</div>
<div style="font-family:'Share Tech Mono',monospace;font-size:.48rem;color:#8aaccf;
            letter-spacing:.1em;margin-top:.5rem;display:flex;justify-content:space-between;">
  <span>AS OF {data.get('as_of_date','—')}  ·  {total} SYMBOLS SCANNED  ·  {sigs} SIGNALS</span>
  <span>SORT: {sort_by.upper()}  ·  MIN CONF: {min_conf:.0%}  ·  DIR: {direction}</span>
</div>""", unsafe_allow_html=True)

    # ── Signal heatmap ────────────────────────────────────────────────────
    if results:
        st.markdown("<div style='margin-top:2rem;'><div class='section-lbl'>SIGNAL HEATMAP</div></div>",
                    unsafe_allow_html=True)
        n_show = min(len(results), 10)
        cols = st.columns(n_show)
        for col, r in zip(cols, results[:n_show]):
            sym  = r.get("symbol", "").replace(".NS", "")
            bull = r.get("bullish_probability", .5)
            d    = r.get("direction", "NEUTRAL")
            em   = r.get("expected_move_pct", 0)
            c    = "#0a9e6e" if d == "BULLISH" else "#d42b4f" if d == "BEARISH" else "#d97706"
            bg   = f"rgba{'(10,158,110,' if d=='BULLISH' else '(212,43,79,' if d=='BEARISH' else '(217,119,6,'}{bull*0.18:.2f})"
            col.markdown(f"""
<div style="background:{bg};border:1.5px solid {c};border-top:3px solid {c};
            padding:.6rem .3rem;text-align:center;border-radius:6px;
            box-shadow:0 2px 8px {bg};">
  <div style="font-family:'Bebas Neue',sans-serif;font-size:.95rem;
              letter-spacing:.05em;color:#0a1628;">{sym}</div>
  <div style="font-family:'Share Tech Mono',monospace;font-size:.62rem;
              color:{c};margin-top:2px;font-weight:600;">{bull:.0%}</div>
  <div style="font-family:'Share Tech Mono',monospace;font-size:.52rem;
              color:#4a6a90;margin-top:1px;">{'+'if em>=0 else ''}{em:.1f}%</div>
</div>""", unsafe_allow_html=True)

    # ── Bullish watchlist ─────────────────────────────────────────────────
    bull_syms = [r.get("symbol","").replace(".NS","")
                 for r in results if r.get("direction") == "BULLISH"]
    if bull_syms:
        st.markdown("<div style='margin-top:1.5rem;'><div class='section-lbl'>BULLISH WATCHLIST</div></div>",
                    unsafe_allow_html=True)
        chips = "".join(
            f"<span style='font-family:Share Tech Mono,monospace;font-size:.68rem;"
            f"color:#0a9e6e;background:rgba(10,158,110,.08);border:1.5px solid rgba(10,158,110,.3);"
            f"padding:.2rem .7rem;margin:.15rem;display:inline-block;border-radius:4px;"
            f"font-weight:500;'>{s}</span>"
            for s in bull_syms
        )
        st.markdown(
            f"<div style='margin-top:.5rem;'>{chips}"
            f"<span style='font-family:Share Tech Mono,monospace;font-size:.56rem;"
            f"color:#8aaccf;margin-left:.5rem;'>→ open STOCK DETAIL for full analysis</span>"
            f"</div>",
            unsafe_allow_html=True)
