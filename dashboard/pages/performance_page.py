import streamlit as st
from api.client import get_performance
from ui.charts import make_equity_curve, make_win_rate_donut, make_per_symbol_bar

def _fmt_pct(v, decimals=2):
    if v is None: return "---"
    s = "+" if v >= 0 else ""
    return f"{s}{v:.{decimals}f}%"

def _fmt_inr(v):
    if v is None: return "---"
    return f"Rs {v:,.0f}"

def render_performance():
    st.markdown("<div class='page-title'>Performance</div>", unsafe_allow_html=True)
    st.markdown("<div class='page-subtitle'>Backtested strategy metrics</div>", unsafe_allow_html=True)
    st.markdown("<div style='height:1px;background:linear-gradient(90deg,#00d4ff,transparent);margin:0.75rem 0 1.5rem;'></div>", unsafe_allow_html=True)

    with st.spinner("Loading performance data..."):
        perf = get_performance()

    if not perf:
        perf = _demo_perf()
        st.markdown("<div style='color:#ffcc00;font-size:0.7rem;letter-spacing:0.1em;margin-bottom:1rem;'>WARNING: DEMO DATA - API OFFLINE</div>", unsafe_allow_html=True)

    k1,k2,k3,k4,k5,k6 = st.columns(6)
    tr  = perf.get("total_return_pct",0)
    ann = perf.get("annualised_return_pct",0)
    sr  = perf.get("sharpe_ratio",0)
    sor = perf.get("sortino_ratio",0)
    mdd = perf.get("max_drawdown_pct",0)
    fe  = perf.get("final_equity",0)

    k1.metric("Total Return",  _fmt_pct(tr),  delta=f"{ann:.1f}% ann.")
    k2.metric("Sharpe Ratio",  f"{sr:.2f}",   delta="Good >1.0" if sr>=1 else "Below 1.0")
    k3.metric("Sortino Ratio", f"{sor:.2f}")
    k4.metric("Max Drawdown",  _fmt_pct(mdd))
    k5.metric("Final Equity",  _fmt_inr(fe))
    k6.metric("Win Rate",      f"{perf.get('win_rate',0):.1%}")

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)

    left, right = st.columns([2.2, 1])
    with left:
        fig_eq = make_equity_curve(perf)
        st.plotly_chart(fig_eq, use_container_width=True, config={"displayModeBar":False})
    with right:
        fig_wr = make_win_rate_donut(perf.get("win_rate",0.5))
        st.plotly_chart(fig_wr, use_container_width=True, config={"displayModeBar":False})

        pf   = perf.get("profit_factor",0)
        calm = perf.get("calmar_ratio",0)
        aw   = _fmt_pct(perf.get("avg_win_pct",0))
        al   = _fmt_pct(perf.get("avg_loss_pct",0))
        hold = perf.get("avg_hold_days",0)
        exp  = _fmt_pct(perf.get("expectancy_pct",0))

        st.markdown(f"""
        <div style='background:#0d1520;border:1px solid #1e2d3d;border-radius:2px;padding:1rem;font-family:JetBrains Mono,monospace;margin-top:0.5rem;'>
          <div style='display:grid;grid-template-columns:1fr 1fr;gap:0.75rem;'>
            <div><div style='font-size:0.58rem;color:#3d5a70;'>PROFIT FACTOR</div><div style='font-size:0.95rem;color:#00d4ff;'>{pf:.2f}x</div></div>
            <div><div style='font-size:0.58rem;color:#3d5a70;'>CALMAR</div><div style='font-size:0.95rem;color:#00d4ff;'>{calm:.2f}</div></div>
            <div><div style='font-size:0.58rem;color:#3d5a70;'>AVG WIN</div><div style='font-size:0.95rem;color:#00ff9d;'>{aw}</div></div>
            <div><div style='font-size:0.58rem;color:#3d5a70;'>AVG LOSS</div><div style='font-size:0.95rem;color:#ff4466;'>{al}</div></div>
            <div><div style='font-size:0.58rem;color:#3d5a70;'>AVG HOLD</div><div style='font-size:0.95rem;color:#e8f4f8;'>{hold:.1f}D</div></div>
            <div><div style='font-size:0.58rem;color:#3d5a70;'>EXPECTANCY</div><div style='font-size:0.95rem;color:#e8f4f8;'>{exp}</div></div>
          </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    st.markdown("<div style='font-size:0.65rem;letter-spacing:0.12em;color:#3d5a70;text-transform:uppercase;margin-bottom:0.75rem;'>Trade Statistics</div>", unsafe_allow_html=True)

    ts1,ts2,ts3,ts4,ts5,ts6 = st.columns(6)
    ts1.metric("Total Trades",   perf.get("total_trades",0))
    ts2.metric("Winning",        perf.get("winning_trades",0))
    ts3.metric("Losing",         perf.get("losing_trades",0))
    ts4.metric("Ann. Volatility",f"{perf.get('volatility_annual_pct',0):.1f}%")
    ts5.metric("Total Costs",    _fmt_inr(perf.get("total_costs",0)))
    ts6.metric("Cost Drag",      f"{perf.get('cost_drag_pct',0):.2f}%")

    st.markdown("<div style='height:1rem'></div>", unsafe_allow_html=True)
    per_sym = perf.get("per_symbol", [])
    if per_sym:
        if isinstance(per_sym, dict):
            per_sym = list(per_sym.values())
        fig_sym = make_per_symbol_bar(per_sym)
        st.plotly_chart(fig_sym, use_container_width=True, config={"displayModeBar":False})

    sd = perf.get("start_date","---")
    ed = perf.get("end_date","---")
    cd = perf.get("calendar_days",0)
    td = perf.get("trading_days",0)
    st.markdown(f"<div style='color:#3d5a70;font-size:0.62rem;letter-spacing:0.08em;margin-top:0.5rem;'>PERIOD {sd} to {ed} - {cd} CALENDAR DAYS - {td} TRADING DAYS</div>", unsafe_allow_html=True)


def _demo_perf():
    return {
        "start_date":"2023-01-01","end_date":"2024-01-01",
        "calendar_days":365,"trading_days":252,
        "initial_capital":500000,"final_equity":621500,
        "total_return_pct":24.3,"annualised_return_pct":24.3,
        "total_trades":142,"winning_trades":87,"losing_trades":55,
        "win_rate":0.613,"avg_win_pct":3.21,"avg_loss_pct":-1.87,
        "profit_factor":2.14,"expectancy_pct":0.68,"avg_hold_days":3.8,
        "max_drawdown_pct":-11.4,"sharpe_ratio":1.42,"sortino_ratio":1.89,
        "calmar_ratio":2.13,"volatility_annual_pct":17.1,
        "total_costs":18420,"cost_drag_pct":3.68,
        "per_symbol":[
            {"symbol":"RELIANCE.NS","trades":18,"wins":12,"win_rate":0.667,"total_pnl":28400,"avg_return":2.1,"best_trade":8.2,"worst_trade":-3.1},
            {"symbol":"TCS.NS","trades":14,"wins":9,"win_rate":0.643,"total_pnl":19200,"avg_return":1.9,"best_trade":6.4,"worst_trade":-2.8},
            {"symbol":"HDFCBANK.NS","trades":12,"wins":7,"win_rate":0.583,"total_pnl":11400,"avg_return":1.3,"best_trade":5.1,"worst_trade":-3.4},
            {"symbol":"INFY.NS","trades":16,"wins":8,"win_rate":0.500,"total_pnl":-2100,"avg_return":-0.2,"best_trade":4.8,"worst_trade":-5.2},
            {"symbol":"SBIN.NS","trades":11,"wins":8,"win_rate":0.727,"total_pnl":22800,"avg_return":2.8,"best_trade":9.1,"worst_trade":-1.9},
            {"symbol":"BAJFINANCE.NS","trades":13,"wins":7,"win_rate":0.538,"total_pnl":8700,"avg_return":0.9,"best_trade":7.2,"worst_trade":-4.1},
        ],
    }
