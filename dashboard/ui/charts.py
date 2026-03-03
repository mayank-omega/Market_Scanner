import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np

BG    = "#040810"
BG2   = "#0a1020"
GRID  = "#101828"
GRID2 = "#1a2840"
TEXT  = "#7a9ab8"
TEXT2 = "#334d66"
GOLD  = "#f0b429"
GREEN = "#00e5a0"
RED   = "#ff3358"
CYAN  = "#00cfff"
AMBER = "#ffaa00"

BASE = dict(
    paper_bgcolor=BG, plot_bgcolor=BG2,
    font=dict(family="Share Tech Mono, monospace", color=TEXT, size=10),
    margin=dict(l=8,r=8,t=36,b=8),
)

def _axis(**kw):
    return dict(gridcolor=GRID, gridwidth=1, showgrid=True, zeroline=False,
                linecolor=GRID2, linewidth=1, tickcolor=TEXT2, tickfont=dict(size=9,color=TEXT2), **kw)


def make_candlestick(symbol: str) -> go.Figure:
    np.random.seed(hash(symbol)%9999)
    n = 90
    dates = pd.date_range(end=pd.Timestamp.today(), periods=n, freq="B")
    close = np.cumprod(1 + np.random.normal(0.0008,0.016,n)) * 2400
    high  = close * (1 + np.abs(np.random.normal(0,0.007,n)))
    low   = close * (1 - np.abs(np.random.normal(0,0.007,n)))
    open_ = np.roll(close,1); open_[0]=close[0]
    vol   = np.random.randint(600_000,4_000_000,n)
    ema20 = pd.Series(close).ewm(span=20).mean().values
    ema50 = pd.Series(close).ewm(span=50).mean().values
    vol_c = [GREEN if c>=o else RED for c,o in zip(close,open_)]

    fig = make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[0.72,0.28],vertical_spacing=0.015)

    fig.add_trace(go.Candlestick(
        x=dates,open=open_,high=high,low=low,close=close,name=symbol,
        increasing=dict(line=dict(color=GREEN,width=1),fillcolor=GREEN),
        decreasing=dict(line=dict(color=RED,  width=1),fillcolor=RED),
    ),row=1,col=1)
    fig.add_trace(go.Scatter(x=dates,y=ema20,name="EMA20",line=dict(color=GOLD,width=1.2)),row=1,col=1)
    fig.add_trace(go.Scatter(x=dates,y=ema50,name="EMA50",line=dict(color=CYAN,width=1,dash="dot")),row=1,col=1)
    fig.add_trace(go.Bar(x=dates,y=vol,name="Vol",marker_color=vol_c,marker_opacity=0.45,showlegend=False),row=2,col=1)

    fig.update_layout(
        **BASE,
        title=dict(text=f"{symbol}  ·  90D  ·  DAILY", x=0.01,
                   font=dict(size=11,color=TEXT2,family="Share Tech Mono, monospace")),
        height=460,
        xaxis=_axis(rangeslider=dict(visible=False)),
        yaxis=_axis(tickprefix="₹"),
        xaxis2=_axis(rangeslider=dict(visible=False)),
        yaxis2=_axis(title=dict(text="VOL",font=dict(size=8,color=TEXT2))),
        legend=dict(orientation="h",yanchor="bottom",y=1.01,xanchor="right",x=1,
                    bgcolor="rgba(0,0,0,0)",font=dict(size=9,color=TEXT2)),
        showlegend=True,
    )
    # Gold top border via shape
    fig.add_shape(type="line",xref="paper",yref="paper",
                  x0=0,y0=1,x1=0.35,y1=1,
                  line=dict(color=GOLD,width=1.5))
    return fig


def make_probability_gauge(bull_prob: float) -> go.Figure:
    color = GREEN if bull_prob >= 0.5 else RED
    glow  = "rgba(0,229,160,0.15)" if bull_prob>=0.5 else "rgba(255,51,88,0.15)"
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=round(bull_prob*100,1),
        number=dict(suffix="%",font=dict(size=34,color="#edf2f8",family="Share Tech Mono")),
        gauge=dict(
            axis=dict(range=[0,100],tickcolor=TEXT2,tickfont=dict(size=8,color=TEXT2),nticks=6),
            bar=dict(color=color,thickness=0.22),
            bgcolor="rgba(0,0,0,0)",
            bordercolor=GRID2, borderwidth=1,
            steps=[
                dict(range=[0,40],  color="rgba(255,51,88,0.06)"),
                dict(range=[40,60], color="rgba(255,170,0,0.04)"),
                dict(range=[60,100],color="rgba(0,229,160,0.06)"),
            ],
            threshold=dict(line=dict(color=GOLD,width=2),thickness=0.75,value=50),
        ),
        title=dict(text="BULL PROBABILITY",font=dict(size=9,color=TEXT2,family="Share Tech Mono")),
        domain=dict(x=[0,1],y=[0,1]),
    ))
    fig.update_layout(
        paper_bgcolor=BG, plot_bgcolor=BG,
        height=210, margin=dict(l=16,r=16,t=24,b=8),
        font=dict(family="Share Tech Mono, monospace",color=TEXT),
    )
    return fig


def make_equity_curve(perf: dict) -> go.Figure:
    np.random.seed(42)
    n = max(perf.get("trading_days",180) or 180, 2)
    total_ret = perf.get("total_return_pct",15.0)/100
    daily_mu  = (1+total_ret)**(1/n)-1
    daily_vol = perf.get("volatility_annual_pct",18.0)/100/(252**0.5)
    returns   = np.random.normal(daily_mu,daily_vol,n)
    init      = perf.get("initial_capital",500000)
    equity    = init * np.cumprod(1+returns)
    dates     = pd.date_range(end=pd.Timestamp.today(),periods=n,freq="B")
    dd        = (equity/np.maximum.accumulate(equity)-1)*100

    fig = make_subplots(rows=2,cols=1,shared_xaxes=True,row_heights=[0.68,0.32],vertical_spacing=0.02)
    fig.add_trace(go.Scatter(x=dates,y=equity,name="Equity",
        line=dict(color=GOLD,width=1.8),fill="tozeroy",fillcolor="rgba(240,180,41,0.04)"),row=1,col=1)
    fig.add_trace(go.Scatter(x=[dates[0],dates[-1]],y=[init,init],name="Capital",
        line=dict(color=TEXT2,width=1,dash="dot")),row=1,col=1)
    fig.add_trace(go.Scatter(x=dates,y=dd,name="DD",
        line=dict(color=RED,width=1),fill="tozeroy",fillcolor="rgba(255,51,88,0.06)",showlegend=False),row=2,col=1)

    fig.update_layout(
        **BASE,
        title=dict(text="EQUITY CURVE  ·  DRAWDOWN",x=0.01,font=dict(size=11,color=TEXT2,family="Share Tech Mono, monospace")),
        height=400,
        xaxis=_axis(), yaxis=_axis(tickprefix="₹"),
        xaxis2=_axis(), yaxis2=_axis(ticksuffix="%"),
        legend=dict(orientation="h",yanchor="bottom",y=1.01,xanchor="right",x=1,
                    bgcolor="rgba(0,0,0,0)",font=dict(size=9,color=TEXT2)),
    )
    fig.add_shape(type="line",xref="paper",yref="paper",x0=0,y0=1,x1=0.3,y1=1,
                  line=dict(color=GOLD,width=1.5))
    return fig


def make_win_rate_donut(win_rate: float) -> go.Figure:
    wins = round(win_rate*100,1)
    fig = go.Figure(go.Pie(
        values=[wins,100-wins],
        labels=["Wins","Losses"],
        hole=0.74,
        marker=dict(colors=[GREEN,RED],line=dict(color=BG,width=3)),
        textinfo="none",
        hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
    ))
    fig.add_annotation(
        text=f"{wins}%<br><span style='font-size:9px;color:#334d66'>WIN RATE</span>",
        x=0.5,y=0.5,showarrow=False,
        font=dict(size=22,color="#edf2f8",family="Share Tech Mono"),align="center",
    )
    fig.update_layout(
        paper_bgcolor=BG,plot_bgcolor=BG,
        height=200,margin=dict(l=8,r=8,t=16,b=8),showlegend=False,
        font=dict(family="Share Tech Mono, monospace",color=TEXT),
    )
    return fig


def make_per_symbol_bar(per_symbol: list) -> go.Figure:
    if not per_symbol: return go.Figure()
    symbols = [s["symbol"].replace(".NS","") for s in per_symbol]
    pnls    = [s["total_pnl"] for s in per_symbol]
    colors  = [GREEN if p>=0 else RED for p in pnls]
    fig = go.Figure(go.Bar(
        x=symbols,y=pnls,
        marker_color=colors,marker_opacity=0.75,
        text=[f"₹{p:,.0f}" for p in pnls],textposition="outside",
        textfont=dict(size=8,color=TEXT2,family="Share Tech Mono"),
    ))
    fig.update_layout(
        **BASE,
        title=dict(text="P&L BY SYMBOL",x=0.01,font=dict(size=11,color=TEXT2,family="Share Tech Mono, monospace")),
        height=280,
        xaxis=_axis(showgrid=False),
        yaxis=_axis(tickprefix="₹",zeroline=True,zerolinecolor=GRID2,zerolinewidth=1),
        showlegend=False,
    )
    fig.add_shape(type="line",xref="paper",yref="paper",x0=0,y0=1,x1=0.2,y1=1,
                  line=dict(color=GOLD,width=1.5))
    return fig
