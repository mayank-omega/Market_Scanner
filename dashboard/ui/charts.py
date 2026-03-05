"""ui/charts.py — Sky-blue theme charts"""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Sky-blue palette
BG   = "#f0f6ff"
BG2  = "#ffffff"
BG3  = "#f7faff"
GRID = "#dceeff"
SKY  = "#1a6fc4"
SKY2 = "#0d5aaa"
GREEN= "#0a9e6e"
RED  = "#d42b4f"
CYAN = "#0891b2"
AMBER= "#d97706"
TEXT = "#4a6a90"
TEXT2= "#8aaccf"
MONO = "Share Tech Mono"

BASE = dict(
    paper_bgcolor=BG, plot_bgcolor=BG2,
    font=dict(family=MONO, color=TEXT, size=10),
    margin=dict(l=8, r=8, t=36, b=8),
)

def ax(**k):
    return dict(gridcolor=GRID, gridwidth=1, showgrid=True, zeroline=False,
                linecolor=GRID, tickcolor=TEXT2,
                tickfont=dict(size=9, color=TEXT2), **k)

_PRICES = {"RELIANCE":2850,"TCS":4000,"HDFCBANK":1720,"INFY":1550,"SBIN":840,
           "MARUTI":11500,"ICICIBANK":1100,"BAJFINANCE":7200,"KOTAKBANK":1900,
           "LT":3600,"WIPRO":480,"NTPC":380,"HINDUNILVR":2600,"ITC":470,
           "BHARTIARTL":1200,"AXISBANK":1150,"ASIANPAINT":3200,"SUNPHARMA":1650,
           "TITAN":3400,"ULTRACEMCO":11000}


def make_candlestick(symbol: str, direction: str = "NEUTRAL") -> go.Figure:
    np.random.seed(abs(hash(symbol)) % 9999)
    n = 90
    dates = pd.date_range(end=pd.Timestamp.today(), periods=n, freq="B")
    seed_p = _PRICES.get(symbol, 2000)
    c = seed_p * np.cumprod(1 + np.random.normal(.0006, .013, n))
    h = c * (1 + np.abs(np.random.normal(0, .007, n)))
    l = c * (1 - np.abs(np.random.normal(0, .007, n)))
    o = np.roll(c, 1); o[0] = c[0]
    vol = np.random.randint(800_000, 5_000_000, n)
    ema20 = pd.Series(c).ewm(span=20).mean().values
    ema50 = pd.Series(c).ewm(span=50).mean().values
    bm = pd.Series(c).rolling(20).mean().values
    bs = pd.Series(c).rolling(20).std().values
    bu = bm + 2 * bs; bd = bm - 2 * bs
    vc = [GREEN if c_ >= o_ else RED for c_, o_ in zip(c, o)]
    dc = GREEN if direction == "BULLISH" else RED if direction == "BEARISH" else SKY

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[.72, .28], vertical_spacing=.01)

    # BB fill
    fig.add_trace(go.Scatter(
        x=list(dates) + list(dates[::-1]),
        y=list(bu) + list(bd[::-1]),
        fill="toself", fillcolor="rgba(26,111,196,.04)",
        line=dict(color="rgba(0,0,0,0)"), showlegend=False, hoverinfo="skip"),
        row=1, col=1)

    fig.add_trace(go.Candlestick(
        x=dates, open=o, high=h, low=l, close=c, name=symbol,
        increasing=dict(line=dict(color=GREEN, width=1), fillcolor=GREEN),
        decreasing=dict(line=dict(color=RED, width=1), fillcolor=RED)),
        row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=ema20, name="EMA20",
        line=dict(color=SKY, width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=ema50, name="EMA50",
        line=dict(color=CYAN, width=1, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=bu, name="BB+2σ",
        line=dict(color="rgba(26,111,196,.4)", width=.8, dash="dash")), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=bd, name="BB-2σ",
        line=dict(color="rgba(26,111,196,.4)", width=.8, dash="dash")), row=1, col=1)
    fig.add_trace(go.Bar(x=dates, y=vol, marker_color=vc,
        marker_opacity=.45, showlegend=False), row=2, col=1)

    arr = "▲" if direction == "BULLISH" else "▼" if direction == "BEARISH" else "◆"
    fig.add_annotation(x=dates[-1], y=c[-1],
        text=f"  {arr} {direction}", showarrow=False,
        font=dict(family=MONO, size=11, color=dc), xanchor="left")

    fig.update_layout(
        **BASE,
        title=dict(text=f"{symbol}  ·  90D DAILY  ·  EMA20/50 + BOLLINGER BANDS",
                   x=.01, font=dict(size=11, color=TEXT, family=MONO)),
        height=480,
        xaxis=ax(rangeslider=dict(visible=False)),
        yaxis=ax(tickprefix="₹", side="right"),
        xaxis2=ax(rangeslider=dict(visible=False)),
        yaxis2=ax(title=dict(text="VOL", font=dict(size=8, color=TEXT2)), side="right"),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1,
                    bgcolor="rgba(255,255,255,.8)",
                    bordercolor=GRID, borderwidth=1,
                    font=dict(size=9, color=TEXT)),
    )
    fig.add_shape(type="line", xref="paper", yref="paper",
                  x0=0, y0=1, x1=.2, y1=1, line=dict(color=SKY, width=3))
    return fig


def make_gauge(bull_prob: float) -> go.Figure:
    color = GREEN if bull_prob >= .6 else RED if bull_prob < .4 else AMBER
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(bull_prob * 100, 1),
        delta=dict(reference=50, valueformat=".1f",
                   increasing=dict(color=GREEN), decreasing=dict(color=RED)),
        number=dict(suffix="%", font=dict(size=40, color="#0a1628", family=MONO)),
        gauge=dict(
            axis=dict(range=[0, 100], tickcolor=TEXT2,
                      tickfont=dict(size=8, color=TEXT2), nticks=6),
            bar=dict(color=color, thickness=.25),
            bgcolor="rgba(240,246,255,.5)",
            bordercolor=GRID, borderwidth=1,
            steps=[
                dict(range=[0,  40], color="rgba(212,43,79,.06)"),
                dict(range=[40, 60], color="rgba(217,119,6,.04)"),
                dict(range=[60,100], color="rgba(10,158,110,.06)"),
            ],
            threshold=dict(line=dict(color=SKY, width=2), thickness=.75, value=50),
        ),
        title=dict(text="BULLISH PROBABILITY",
                   font=dict(size=9, color=TEXT2, family=MONO)),
        domain=dict(x=[0, 1], y=[0, 1]),
    ))
    fig.update_layout(
        paper_bgcolor=BG2, plot_bgcolor=BG2,
        height=240, margin=dict(l=16, r=16, t=28, b=8),
        font=dict(family=MONO, color=TEXT),
    )
    return fig


def make_rsi(rsi_val: float) -> go.Figure:
    np.random.seed(42)
    n = 60
    vals = np.clip(50 + np.cumsum(np.random.randn(n) * 3), 10, 90)
    vals[-1] = rsi_val
    dates = pd.date_range(end=pd.Timestamp.today(), periods=n, freq="B")
    rc = RED if rsi_val > 70 else GREEN if rsi_val < 30 else SKY

    fig = go.Figure()
    fig.add_hrect(y0=70, y1=90, fillcolor="rgba(212,43,79,.05)", line_width=0)
    fig.add_hrect(y0=10, y1=30, fillcolor="rgba(10,158,110,.05)", line_width=0)
    fig.add_hline(y=70, line=dict(color="rgba(212,43,79,.4)", width=1, dash="dot"))
    fig.add_hline(y=30, line=dict(color="rgba(10,158,110,.4)", width=1, dash="dot"))
    fig.add_hline(y=50, line=dict(color=GRID, width=1))
    fig.add_trace(go.Scatter(x=dates, y=vals,
        line=dict(color=SKY, width=1.5),
        fill="tozeroy", fillcolor="rgba(26,111,196,.05)",
        showlegend=False))
    fig.add_trace(go.Scatter(x=[dates[-1]], y=[rsi_val],
        mode="markers", marker=dict(color=rc, size=9, symbol="circle"),
        showlegend=False))
    fig.add_annotation(x=dates[-1], y=rsi_val,
        text=f"  {rsi_val:.1f}", showarrow=False,
        font=dict(family=MONO, size=11, color=rc), xanchor="left")
    fig.update_layout(
        **BASE,
        title=dict(text="RSI 14", x=.01,
                   font=dict(size=10, color=TEXT, family=MONO)),
        height=170, yaxis=ax(range=[0, 100]), xaxis=ax(),
    )
    return fig


def make_macd(macd_val: float) -> go.Figure:
    np.random.seed(7)
    n = 40
    hist = np.random.normal(0, .5, n); hist[-1] = macd_val
    dates = pd.date_range(end=pd.Timestamp.today(), periods=n, freq="B")
    colors = [GREEN if h >= 0 else RED for h in hist]

    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color=GRID, width=1))
    fig.add_trace(go.Bar(x=dates, y=hist, marker_color=colors,
                         marker_opacity=.7, showlegend=False))
    fig.update_layout(
        **BASE,
        title=dict(text="MACD HISTOGRAM", x=.01,
                   font=dict(size=10, color=TEXT, family=MONO)),
        height=150, xaxis=ax(), yaxis=ax(),
    )
    return fig


def make_equity(perf: dict) -> go.Figure:
    np.random.seed(42)
    n = max(int(perf.get("trading_days", 180) or 180), 2)
    tr = perf.get("total_return_pct", 15.) / 100
    mu = (1 + tr) ** (1 / n) - 1
    vol = perf.get("volatility_annual_pct", 18.) / 100 / (252 ** .5)
    rets = np.random.normal(mu, vol, n)
    init = perf.get("initial_capital", 500_000)
    eq = init * np.cumprod(1 + rets)
    dates = pd.date_range(end=pd.Timestamp.today(), periods=n, freq="B")
    dd = (eq / np.maximum.accumulate(eq) - 1) * 100
    hwm = np.maximum.accumulate(eq)

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[.68, .32], vertical_spacing=.02)
    fig.add_trace(go.Scatter(x=dates, y=eq, name="Equity",
        line=dict(color=SKY, width=2),
        fill="tozeroy", fillcolor="rgba(26,111,196,.07)"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=hwm, name="High Water Mark",
        line=dict(color=TEXT2, width=1, dash="dot"), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=[dates[0], dates[-1]], y=[init, init],
        line=dict(color=AMBER, width=1, dash="dash"), name="Initial Capital"), row=1, col=1)
    fig.add_trace(go.Scatter(x=dates, y=dd, name="Drawdown",
        line=dict(color=RED, width=1),
        fill="tozeroy", fillcolor="rgba(212,43,79,.06)",
        showlegend=False), row=2, col=1)
    fig.update_layout(
        **BASE,
        title=dict(text="EQUITY CURVE  ·  DRAWDOWN",
                   x=.01, font=dict(size=11, color=TEXT, family=MONO)),
        height=430,
        xaxis=ax(), yaxis=ax(tickprefix="₹", side="right"),
        xaxis2=ax(), yaxis2=ax(ticksuffix="%", side="right",
                                zeroline=True, zerolinecolor=GRID),
        legend=dict(orientation="h", yanchor="bottom", y=1.01,
                    xanchor="right", x=1,
                    bgcolor="rgba(255,255,255,.8)", bordercolor=GRID,
                    borderwidth=1, font=dict(size=9, color=TEXT)),
    )
    fig.add_shape(type="line", xref="paper", yref="paper",
                  x0=0, y0=1, x1=.22, y1=1, line=dict(color=SKY, width=3))
    return fig


def make_win_donut(win_rate: float) -> go.Figure:
    wins = round(win_rate * 100, 1)
    fig = go.Figure(go.Pie(
        values=[wins, 100 - wins],
        labels=["Wins", "Losses"],
        hole=.76,
        marker=dict(colors=[GREEN, RED],
                    line=dict(color=BG2, width=4)),
        textinfo="none",
        hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
    ))
    fig.add_annotation(
        text=f"{wins}%<br><span style='font-size:9px;color:{TEXT2}'>WIN RATE</span>",
        x=.5, y=.5, showarrow=False,
        font=dict(size=28, color="#0a1628", family=MONO),
        align="center",
    )
    fig.update_layout(
        paper_bgcolor=BG2, plot_bgcolor=BG2,
        height=220, margin=dict(l=8, r=8, t=8, b=8),
        showlegend=False, font=dict(family=MONO, color=TEXT),
    )
    return fig


def make_pnl_bars(per_sym: list) -> go.Figure:
    if not per_sym:
        return go.Figure()
    syms  = [s["symbol"].replace(".NS", "") for s in per_sym]
    pnls  = [s["total_pnl"] for s in per_sym]
    wrs   = [s.get("win_rate", .5) for s in per_sym]
    colors = [GREEN if p >= 0 else RED for p in pnls]

    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=["P&L BY SYMBOL (₹)", "WIN RATE BY SYMBOL (%)"],
                        horizontal_spacing=.1)
    fig.add_trace(go.Bar(x=syms, y=pnls, marker_color=colors, marker_opacity=.8,
        text=[f"₹{p:,.0f}" for p in pnls], textposition="outside",
        textfont=dict(size=8, color=TEXT, family=MONO),
        showlegend=False), row=1, col=1)
    fig.add_trace(go.Bar(x=syms, y=[w * 100 for w in wrs],
        marker_color=[GREEN if w >= .55 else AMBER if w >= .45 else RED for w in wrs],
        marker_opacity=.8,
        text=[f"{w:.0%}" for w in wrs], textposition="outside",
        textfont=dict(size=8, color=TEXT, family=MONO),
        showlegend=False), row=1, col=2)
    fig.update_layout(
        **BASE,
        height=300,
        xaxis=ax(showgrid=False),
        yaxis=ax(tickprefix="₹", zeroline=True, zerolinecolor=GRID),
        xaxis2=ax(showgrid=False),
        yaxis2=ax(ticksuffix="%", zeroline=True, zerolinecolor=GRID),
    )
    for ann in fig.layout.annotations:
        ann.font = dict(size=9, color=TEXT, family=MONO)
    fig.add_shape(type="line", xref="paper", yref="paper",
                  x0=0, y0=1, x1=.12, y1=1, line=dict(color=SKY, width=3))
    return fig


def make_monthly_heatmap(perf: dict) -> go.Figure:
    np.random.seed(99)
    months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    years  = [2022, 2023, 2024]
    data   = [[np.random.normal(1.5, 4) for _ in months] for _ in years]

    fig = go.Figure(go.Heatmap(
        z=data, x=months, y=[str(y) for y in years],
        colorscale=[
            [0,   "rgba(212,43,79,.85)"],
            [.5,  "rgba(240,246,255,.5)"],
            [1,   "rgba(10,158,110,.85)"],
        ],
        zmid=0,
        text=[[f"{v:+.1f}%" for v in row] for row in data],
        texttemplate="%{text}",
        textfont=dict(size=10, family=MONO, color="#0a1628"),
        showscale=False,
        hoverongaps=False,
    ))
    fig.update_layout(
        **BASE,
        title=dict(text="MONTHLY RETURNS HEATMAP (SIMULATED)",
                   x=.01, font=dict(size=11, color=TEXT, family=MONO)),
        height=210,
        xaxis=dict(tickfont=dict(size=9, color=TEXT, family=MONO), showgrid=False),
        yaxis=dict(tickfont=dict(size=9, color=TEXT, family=MONO), showgrid=False),
    )
    return fig
