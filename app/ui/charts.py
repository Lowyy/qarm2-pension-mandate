"""Plotly chart builders. Each takes plain data and returns a figure; pages add the comments."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ui.style import AXIS, BAD, CASE_COLORS, COLORS, GOOD, GRID, INK, INK2, MUTED, SURFACE

SURFACE_GAP = dict(width=2, color=SURFACE)          # a 2px gap in the surface colour between touching marks
REFERENCE = dict(color=MUTED, width=1)               # T-bills, 0 and other reference lines


def _layout(fig: go.Figure, height: int = 360, title: str | None = None, **kw) -> go.Figure:
    fig.update_layout(
        height=height,
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15, color=INK)) if title else None,
        margin=dict(l=10, r=20, t=45 if title else 15, b=60),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font=dict(color=INK2),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0, title=None,
                    font=dict(color=INK2)),
        hoverlabel=dict(namelength=-1, bgcolor=SURFACE, bordercolor=AXIS, font=dict(color=INK)),
        bargap=0.25,
        **kw,
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, tickfont=dict(color=MUTED))
    return fig


def money_vs_risk(labels: list[str], money: list[float], risk: list[float], title: str,
                  height: int = 320) -> go.Figure:
    """Grouped horizontal bars: share of the money vs share of the risk."""
    fig = go.Figure()
    fig.add_bar(y=labels, x=money, name="Share of the money", orientation="h",
                marker=dict(color=COLORS["money"], line=SURFACE_GAP, cornerradius=4),
                text=[f"{v:.0%}" for v in money], textposition="outside",
                hovertemplate="%{y}: %{x:.1%} of the money<extra></extra>")
    fig.add_bar(y=labels, x=risk, name="Share of the risk", orientation="h",
                marker=dict(color=COLORS["risk"], line=SURFACE_GAP, cornerradius=4),
                text=[f"{v:.0%}" for v in risk], textposition="outside",
                hovertemplate="%{y}: causes %{x:.1%} of the risk<extra></extra>")
    fig.update_xaxes(tickformat=".0%", range=[0, max(max(money), max(risk)) * 1.18])
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height, title, barmode="group")


def funding_paths(paths: pd.DataFrame, title: str) -> go.Figure:
    fig = go.Figure()
    styles = {"At the return you need": dict(color=COLORS["money"], dash="dash"),
              "At the return expected (with our mandate)": dict(color=COLORS["Our mandate"])}
    for name, g in paths.groupby("path", sort=False):
        fig.add_scatter(x=g.year, y=g.funding_ratio, name=name, mode="lines+markers",
                        line=dict(width=2, **styles.get(name, {})), marker=dict(size=7),
                        hovertemplate="Year %{x}: %{y:.1%} funded<extra>" + name + "</extra>")
    fig.add_hline(y=1.0, line=REFERENCE,
                  annotation_text="Fully funded", annotation_position="top left")
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(title="Years from today", dtick=1)
    return _layout(fig, 340, title)


def hbar(labels: list[str], values: list[float], colors: list[str], title: str, fmt: str = "{:+.1%}",
         height: int = 300, xfmt: str = ".1%", hover: list[str] | None = None) -> go.Figure:
    fig = go.Figure(go.Bar(
        y=labels, x=values, orientation="h",
        marker=dict(color=colors, line=SURFACE_GAP, cornerradius=4),
        text=[fmt.format(v) for v in values], textposition="outside", cliponaxis=False,
        hovertext=hover or [fmt.format(v) for v in values], hoverinfo="text+y"))
    hi = max(max(values), 0)
    lo = min(min(values), 0)
    pad = (hi - lo) * 0.22 or 0.01
    fig.update_xaxes(tickformat=xfmt, range=[lo - (pad if lo < 0 else 0), hi + pad])
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, height, title, showlegend=False)


def size_rule(cands: dict[str, float], binding: str, title: str) -> go.Figure:
    labels = list(cands)
    vals = [min(v, 3.0) for v in cands.values()]
    colors = [COLORS["Our mandate"] if k == binding else COLORS["money"] for k in labels]
    names = {"volatility target": "Volatility target allows", "exposure cap": "Exposure cap allows",
             "beta limit": "Beta limit allows"}
    return hbar([names.get(k, k) for k in labels], vals, colors, title, fmt="{:.2f}×", xfmt=".2f",
                height=230)


def stacked_weights(df: pd.DataFrame, title: str) -> go.Figure:
    """df: index = sleeves, columns = portfolios. Horizontal stacked bars, one per portfolio."""
    fig = go.Figure()
    for sleeve in df.index:
        fig.add_bar(y=list(df.columns), x=df.loc[sleeve].values, name=sleeve, orientation="h",
                    marker=dict(color=COLORS.get(sleeve), line=SURFACE_GAP),
                    text=[f"{v:.0%}" if v >= 0.06 else "" for v in df.loc[sleeve].values],
                    textposition="inside", insidetextanchor="middle",
                    hovertemplate=sleeve + ": %{x:.1%} of the money<extra>%{y}</extra>")
    fig.update_xaxes(tickformat=".0%", title="Exposure, % of the money")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(legend_traceorder="normal")
    return _layout(fig, 330, title, barmode="stack")


def fan(fan_df: pd.DataFrame, size_m: float, title: str) -> go.Figure:
    m = fan_df.month / 12
    c = COLORS["Our mandate"]
    fig = go.Figure()
    fig.add_scatter(x=m, y=fan_df.p95, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=m, y=fan_df.p5, fill="tonexty", fillcolor="rgba(235,104,52,0.14)", line=dict(width=0),
                    name="9 futures in 10 end in this band", hoverinfo="skip")
    fig.add_scatter(x=m, y=fan_df.p75, line=dict(width=0), showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=m, y=fan_df.p25, fill="tonexty", fillcolor="rgba(235,104,52,0.30)", line=dict(width=0),
                    name="Half the futures end in this band", hoverinfo="skip")
    fig.add_scatter(x=m, y=fan_df.p50, line=dict(color=c, width=2.5), name="Middle future (median)",
                    customdata=np.stack([fan_df.p5, fan_df.p25, fan_df.p75, fan_df.p95], axis=1),
                    hovertemplate=("Year %{x:.1f}<br>Median: $%{y:.0f}M<br>Half between $%{customdata[1]:.0f}M "
                                   "and $%{customdata[2]:.0f}M<br>9 in 10 between $%{customdata[0]:.0f}M and "
                                   "$%{customdata[3]:.0f}M<extra></extra>"))
    fig.add_scatter(x=m, y=fan_df.objective, line=dict(color=INK2, width=1.5, dash="dot"),
                    name="Objective: T-bills + 2%", hovertemplate="Objective: $%{y:.0f}M<extra></extra>")
    fig.add_scatter(x=m, y=fan_df.tbills, line=dict(color=COLORS["money"], width=1.5, dash="dash"),
                    name="T-bills only", hovertemplate="T-bills: $%{y:.0f}M<extra></extra>")
    fig.update_yaxes(tickprefix="$", ticksuffix="M", title=f"Value of the ${size_m:.0f}M")
    fig.update_xaxes(title="Years from today", dtick=1)
    return _layout(fig, 420, title)


def outcome_hist(mandate: np.ndarray, bonds: np.ndarray, objective: float, title: str) -> go.Figure:
    lo, hi = np.quantile(np.concatenate([mandate, bonds]), [0.002, 0.998])
    bins = dict(start=lo, end=hi, size=(hi - lo) / 60)
    fig = go.Figure()
    fig.add_histogram(x=bonds, xbins=bins, name="Buying bonds instead", histnorm="probability",
                      marker=dict(color=COLORS["Bonds"], line=dict(width=0)), opacity=0.55,
                      hovertemplate="%{x:.1%}: %{y:.1%} of futures<extra>Bonds</extra>")
    fig.add_histogram(x=mandate, xbins=bins, name="Our mandate", histnorm="probability",
                      marker=dict(color=COLORS["Our mandate"], line=dict(width=0)), opacity=0.75,
                      hovertemplate="%{x:.1%}: %{y:.1%} of futures<extra>Our mandate</extra>")
    fig.add_vline(x=0, line=REFERENCE,
                  annotation_text="T-bills", annotation_position="top")
    fig.add_vline(x=objective, line=dict(color=INK2, width=1.5, dash="dot"),
                  annotation_text="Objective", annotation_position="top right")
    fig.update_xaxes(tickformat=".0%", title="Return a year over T-bills, over 5 years")
    fig.update_yaxes(tickformat=".0%", title="Share of futures")
    return _layout(fig, 360, title, barmode="overlay")


def case_bars(df: pd.DataFrame, case_keys: list[str], metrics: dict[str, str], title: str) -> go.Figure:
    """df: index = case labels, columns include metrics keys. Grouped bars, one colour per case."""
    fig = go.Figure()
    for label, ck in zip(df.index, case_keys):
        vals = [df.loc[label, m] for m in metrics]
        fig.add_bar(x=list(metrics.values()), y=vals, name=label,
                    marker=dict(color=CASE_COLORS[ck], line=SURFACE_GAP, cornerradius=4),
                    text=[f"{v:.0%}" for v in vals], textposition="outside", cliponaxis=False,
                    hovertemplate="%{x}: %{y:.0%}<extra>" + label + "</extra>")
    fig.update_yaxes(tickformat=".0%", range=[0, 1.12])
    return _layout(fig, 340, title, barmode="group")


def waterfall(items: list[str], values: list[float], title: str, total_label: str) -> go.Figure:
    fig = go.Figure(go.Waterfall(
        x=items + [total_label], y=values + [sum(values)],
        measure=["relative"] * len(values) + ["total"],
        text=[f"{v:+.2%}" for v in values] + [f"{sum(values):.2%}"], textposition="outside",
        increasing=dict(marker=dict(color=GOOD)), decreasing=dict(marker=dict(color=BAD)),
        totals=dict(marker=dict(color=COLORS["Our mandate"])),
        connector=dict(line=dict(color=AXIS, width=1)),
        hovertemplate="%{x}: %{y:+.2%}<extra></extra>", cliponaxis=False))
    fig.update_yaxes(tickformat=".1%")
    return _layout(fig, 360, title, showlegend=False)


def lines(df: pd.DataFrame, title: str, yfmt: str = ".0%", height: int = 380, log: bool = False,
          ytitle: str | None = None, hover_fmt: str = ":.1%") -> go.Figure:
    fig = go.Figure()
    for col in df.columns:
        main = col == "Our mandate"
        fig.add_scatter(x=df.index, y=df[col], name=col, mode="lines",
                        line=dict(color=COLORS.get(col), width=2.6 if main else 1.6),
                        hovertemplate="%{x|%d %b %Y}: %{y" + hover_fmt + "}<extra>" + col + "</extra>")
    fig.update_yaxes(tickformat=yfmt, type="log" if log else "linear", title=ytitle)
    return _layout(fig, height, title, hovermode="x unified")


def grouped_years(df: pd.DataFrame, cols: list[str], title: str) -> go.Figure:
    fig = go.Figure()
    for c in cols:
        fig.add_bar(x=df.index.astype(str), y=df[c], name=c,
                    marker=dict(color=COLORS.get(c), line=SURFACE_GAP, cornerradius=3),
                    hovertemplate="%{x}: %{y:+.1%}<extra>" + c + "</extra>")
    fig.update_yaxes(tickformat=".0%")
    return _layout(fig, 340, title, barmode="group")


def sharpe_ranges(rec: pd.DataFrame, title: str) -> go.Figure:
    ev_color = {"development": COLORS["money"], "sealed test": COLORS["Month-end strategy"],
                "mixed": INK2, "benchmark": COLORS["Equities"]}
    fig = go.Figure()
    for ev, g in rec.groupby("evidence", sort=False):
        fig.add_scatter(
            y=g.period, x=g.sharpe, mode="markers", name=ev.capitalize(),
            marker=dict(size=13, color=ev_color.get(ev, INK2), line=dict(width=2, color=SURFACE)),
            error_x=dict(type="data", symmetric=False, array=g.sharpe_hi - g.sharpe,
                         arrayminus=g.sharpe - g.sharpe_lo, thickness=2, width=6,
                         color=ev_color.get(ev, INK2)),
            customdata=np.stack([g.sharpe_lo, g.sharpe_hi], axis=1),
            hovertemplate="%{y}<br>Sharpe %{x:.2f}<br>95% range %{customdata[0]:.2f} to %{customdata[1]:.2f}"
                          "<extra></extra>")
    fig.add_vline(x=0, line=REFERENCE)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title="Sharpe ratio (dot) and its 95% range (line)")
    return _layout(fig, 330, title)


# Where each label goes, so close points never share the same spot: cash and bonds sit close together at the
# bottom left (labels below them, bonds' to the right), our mandate and the equities above theirs.
LABEL_SPOT = {"Sell them, hold cash": "bottom center", "Sell them, buy bonds": "bottom right",
              "Sell them, hire our mandate": "top center", "Keep the equities (today)": "top center"}


def risk_return_scatter(df: pd.DataFrame, highlight: str, title: str) -> go.Figure:
    fig = go.Figure()
    for name, r in df.iterrows():
        main = name == highlight
        fig.add_scatter(x=[r.volatility], y=[r.expected], mode="markers+text", name=name,
                        text=[name], textposition=LABEL_SPOT.get(name, "top center"),
                        textfont=dict(color=INK if main else INK2),
                        marker=dict(size=18 if main else 13,
                                    color=COLORS["Our mandate"] if main else COLORS["money"],
                                    line=dict(width=2, color=SURFACE)),
                        hovertemplate=name + "<br>Volatility %{x:.1%}<br>Expected T-bills + %{y:.2%}"
                                             "<extra></extra>")
    fig.update_xaxes(tickformat=".1%", title="Fund volatility (risk)")
    fig.update_yaxes(tickformat=".1%", title="Expected return over T-bills")
    pad_x = (df.volatility.max() - df.volatility.min()) * 0.25
    pad_y = (df.expected.max() - df.expected.min()) * 0.3
    fig.update_xaxes(range=[df.volatility.min() - pad_x, df.volatility.max() + pad_x])
    fig.update_yaxes(range=[df.expected.min() - pad_y, df.expected.max() + pad_y])
    return _layout(fig, 380, title, showlegend=False)
