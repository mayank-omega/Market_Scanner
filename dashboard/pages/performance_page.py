"""pages/performance_page.py — Fixed: perf_cache logic, sky-blue theme"""
from __future__ import annotations
import streamlit as st
from api.client import get_performance
from ui.charts import make_equity, make_win_donut, make_pnl_bars, make_monthly_heatmap

def _pct(v, dec=2):
    if v is None: return "—"
    return f"{'+'if v>=0 else ''}{v:.{dec}f}%"

def _inr(v):
    if v is None: return "—"
    return f"₹{v:,.0f}"

def _demo():
    return {
        "start_date":"2023-01-01","end_date":"2024-12-31",
        "calendar_days":730,"trading_days":504,
        "initial_capital":500_000,"final_equity":648_200,
        "total_return_pct":29.6,"annualised_return_pct":14.8,
        "total_trades":198,"winning_trades":124,"losing_trades":74,
        "win_rate":.626,"avg_win_pct":3.41,"avg_loss_pct":-1.92,
        "profit_factor":2.32,"expectancy_pct":.78,"avg_hold_days":3.9,
        "max_drawdown_pct":-12.8,"sharpe_ratio":1.61,"sortino_ratio":2.04,
        "calmar_ratio":2.44,"volatility_annual_pct":16.2,
        "total_costs":22_100,"cost_drag_pct":4.42,
        "per_symbol":[
            {"symbol":"RELIANCE.NS","trades":22,"wins":15,"win_rate":.682,"total_pnl":34_800,"avg_return":2.3,"best_trade":9.1,"worst_trade":-3.2},
            {"symbol":"TCS.NS",     "trades":18,"wins":12,"win_rate":.667,"total_pnl":26_400,"avg_return":2.1,"best_trade":7.2,"worst_trade":-2.9},
            {"symbol":"HDFCBANK.NS","trades":16,"wins":9, "win_rate":.563,"total_pnl":14_200,"avg_return":1.4,"best_trade":5.8,"worst_trade":-3.6},
            {"symbol":"INFY.NS",    "trades":20,"wins":9, "win_rate":.450,"total_pnl":-3_100,"avg_return":-.2,"best_trade":5.1,"worst_trade":-5.8},
            {"symbol":"SBIN.NS",    "trades":14,"wins":11,"win_rate":.786,"total_pnl":29_600,"avg_return":3.1,"best_trade":10.2,"worst_trade":-1.8},
            {"symbol":"BAJFINANCE.NS","trades":16,"wins":9,"win_rate":.563,"total_pnl":11_200,"avg_return":1.1,"best_trade":7.4,"worst_trade":-4.2},
            {"symbol":"MARUTI.NS",  "trades":12,"wins":8, "win_rate":.667,"total_pnl":18_900,"avg_return":2.2,"best_trade":8.4,"worst_trade":-2.1},
            {"symbol":"ICICIBANK.NS","trades":15,"wins":10,"win_rate":.667,"total_pnl":16_700,"avg_return":1.8,"best_trade":6.9,"worst_trade":-2.8},
        ],
    }

def render_performance():
    st.markdown("<div class='page-title'>PERFORMANCE</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-sub'>Backtested strategy metrics · walk-forward evaluation</div>",
                unsafe_allow_html=True)
    st.markdown("<div class='sky-rule'></div>", unsafe_allow_html=True)

    col_btn, _ = st.columns([1, 6])
    with col_btn:
        refresh = st.button("⟳  REFRESH", key="perf_ref")

    # FIX: pop and re-fetch only when refresh is clicked
    if refresh:
        st.session_state.pop("perf_cache", None)
        st.session_state.pop("perf_demo",  None)

    # FIX: correct if/else cache logic — fetch once, store, always load from cache
    if "perf_cache" not in st.session_state:
        with st.spinner("Loading performance data..."):
            perf_raw = get_performance()

        if perf_raw is None:
            perf = _demo()
            st.session_state["perf_demo"] = True
        else:
            perf = perf_raw
            st.session_state["perf_demo"] = False

        st.session_state["perf_cache"] = perf
    else:
        perf = st.session_state["perf_cache"]

    # Show demo warning banner
    if st.session_state.get("perf_demo", False):
        st.markdown("""
<div style="background:rgba(217,119,6,.06);border:1.5px solid rgba(217,119,6,.3);
            border-left:4px solid #d97706;border-radius:0 8px 8px 0;
            padding:.7rem 1rem;margin-bottom:1rem;">
  <span style="font-family:'Share Tech Mono',monospace;font-size:.56rem;
               color:#d97706;letter-spacing:.1em;">
    ⚠  DEMO DATA — /performance endpoint not connected · showing illustrative metrics
  </span>
</div>""", unsafe_allow_html=True)

    tr  = perf.get("total_return_pct",  0)
    ann = perf.get("annualised_return_pct", 0)
    sr  = perf.get("sharpe_ratio",       0)
    sor = perf.get("sortino_ratio",      0)
    mdd = perf.get("max_drawdown_pct",   0)
    fe  = perf.get("final_equity",       0)
    wr  = perf.get("win_rate",           0)
    cal = perf.get("calmar_ratio",       0)

    # ── KPI strip ─────────────────────────────────────────────────────────
    st.markdown("<div class='section-lbl'>KEY METRICS</div>", unsafe_allow_html=True)
    for col, (lbl, val, sub, cls) in zip(st.columns(6), [
        ("TOTAL RETURN",  _pct(tr),      f"{ann:.1f}% ann.",   "g" if tr  >= 0 else "r"),
        ("SHARPE RATIO",  f"{sr:.2f}",   "risk-adj return",    "g" if sr  >= 1 else "am"),
        ("SORTINO RATIO", f"{sor:.2f}",  "downside adjusted",  "g" if sor >=1.2 else "am"),
        ("MAX DRAWDOWN",  _pct(mdd),     "peak to trough",     "r"),
        ("FINAL EQUITY",  _inr(fe),      "from ₹5L capital",   "b"),
        ("WIN RATE",      f"{wr:.1%}",   f"calmar {cal:.2f}",  "g" if wr  >=.55 else "am"),
    ]):
        col.markdown(
            f"<div class='kpi'>"
            f"<div class='kl'>{lbl}</div>"
            f"<div class='kv {cls}'>{val}</div>"
            f"<div style='font-family:var(--mono);font-size:.48rem;color:var(--t3);"
            f"margin-top:3px;'>{sub}</div>"
            f"</div>",
            unsafe_allow_html=True)

    st.markdown("<div style='height:1.5rem'></div>", unsafe_allow_html=True)

    # ── Equity curve + win donut ───────────────────────────────────────────
    left, right = st.columns([2.3, 1])
    with left:
        st.plotly_chart(make_equity(perf), use_container_width=True,
                        config={"displayModeBar": False})
    with right:
        st.plotly_chart(make_win_donut(wr), use_container_width=True,
                        config={"displayModeBar": False})
        pf   = perf.get("profit_factor", 0)
        aw   = _pct(perf.get("avg_win_pct",  0))
        al   = _pct(perf.get("avg_loss_pct", 0))
        hold = perf.get("avg_hold_days", 0)
        exp  = _pct(perf.get("expectancy_pct", 0))
        st.markdown(f"""
<div style="background:#f7faff;border:1.5px solid #c8dcf5;border-radius:8px;
            padding:1rem 1.1rem;">
  <div style="display:grid;grid-template-columns:1fr 1fr;gap:.8rem;">
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;color:#8aaccf;">PROFIT FACTOR</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.95rem;color:#0891b2;font-weight:600;">{pf:.2f}x</div>
    </div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;color:#8aaccf;">EXPECTANCY</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.95rem;color:#0891b2;font-weight:600;">{exp}</div>
    </div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;color:#8aaccf;">AVG WIN</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.95rem;color:#0a9e6e;font-weight:600;">{aw}</div>
    </div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;color:#8aaccf;">AVG LOSS</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.95rem;color:#d42b4f;font-weight:600;">{al}</div>
    </div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;color:#8aaccf;">AVG HOLD</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.95rem;color:#0a1628;">{hold:.1f}D</div>
    </div>
    <div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.5rem;color:#8aaccf;">CALMAR RATIO</div>
      <div style="font-family:'Share Tech Mono',monospace;font-size:.95rem;color:#0a1628;">{cal:.2f}</div>
    </div>
  </div>
</div>""", unsafe_allow_html=True)

    # ── Monthly heatmap ───────────────────────────────────────────────────
    st.markdown("<div class='dim-rule'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-lbl'>MONTHLY RETURNS</div>", unsafe_allow_html=True)
    st.plotly_chart(make_monthly_heatmap(perf), use_container_width=True,
                    config={"displayModeBar": False})

    # ── Trade stats ───────────────────────────────────────────────────────
    st.markdown("<div class='dim-rule'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-lbl'>TRADE STATISTICS</div>", unsafe_allow_html=True)

    for col, (lbl, val) in zip(st.columns(6), [
        ("TOTAL TRADES", perf.get("total_trades",       0)),
        ("WINNERS",      perf.get("winning_trades",     0)),
        ("LOSERS",       perf.get("losing_trades",      0)),
        ("ANN VOL",      f"{perf.get('volatility_annual_pct', 0):.1f}%"),
        ("TOTAL COSTS",  _inr(perf.get("total_costs",   0))),
        ("COST DRAG",    f"{perf.get('cost_drag_pct',   0):.2f}%"),
    ]):
        col.metric(lbl, val)

    # ── Per-symbol breakdown ──────────────────────────────────────────────
    per_sym = perf.get("per_symbol", [])
    if isinstance(per_sym, dict):
        per_sym = list(per_sym.values())
    if per_sym:
        st.markdown("<div class='dim-rule'></div>", unsafe_allow_html=True)
        st.markdown("<div class='section-lbl'>PER-SYMBOL BREAKDOWN</div>", unsafe_allow_html=True)
        st.plotly_chart(make_pnl_bars(per_sym), use_container_width=True,
                        config={"displayModeBar": False})

    # ── Methodology cards ─────────────────────────────────────────────────
    st.markdown("<div class='dim-rule'></div>", unsafe_allow_html=True)
    st.markdown("<div class='section-lbl'>METHODOLOGY</div>", unsafe_allow_html=True)
    cards = [
        ("MODEL",
         "LightGBM classifier trained on 5-year NSE OHLCV history with walk-forward time-series cross-validation. No look-ahead bias."),
        ("FEATURES",
         "9 features per symbol: RSI, MACD histogram, ATR, momentum 3D/5D, volume spike, trend strength, volatility score, global macro composite."),
        ("EVALUATION",
         "Out-of-sample accuracy computed on unseen future data only. 5-fold expanding window. High confidence threshold filtering applied."),
        ("RISK MANAGEMENT",
         "Fixed-fractional position sizing. Max 2% portfolio risk per trade. Stops computed from ATR-based levels. No leverage used."),
    ]
    for col, (title, body) in zip(st.columns(4), cards):
        col.markdown(f"""
<div style="background:#ffffff;border:1.5px solid #c8dcf5;border-top:3px solid #1a6fc4;
            border-radius:0 0 8px 8px;padding:1.2rem;height:100%;
            box-shadow:0 2px 8px rgba(26,111,196,.06);">
  <div style="font-family:'Share Tech Mono',monospace;font-size:.54rem;letter-spacing:.18em;
              text-transform:uppercase;color:#1a6fc4;margin-bottom:.6rem;">{title}</div>
  <div style="font-size:.8rem;color:#4a6a90;line-height:1.65;">{body}</div>
</div>""", unsafe_allow_html=True)

    # Period footer
    sd = perf.get("start_date","—"); ed = perf.get("end_date","—")
    cd = perf.get("calendar_days",0); td = perf.get("trading_days",0)
    st.markdown(f"""
<div style="font-family:'Share Tech Mono',monospace;font-size:.48rem;color:#8aaccf;
            letter-spacing:.1em;margin-top:1rem;text-align:center;padding-top:1rem;
            border-top:1px solid #e4eeff;">
  PERIOD: {sd} → {ed}  ·  {cd} CALENDAR DAYS  ·  {td} TRADING DAYS  ·
  EDUCATIONAL USE ONLY — NOT INVESTMENT ADVICE
</div>""", unsafe_allow_html=True)
