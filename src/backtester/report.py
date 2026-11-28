"""The HTML report: one self-contained page per run, with plotly charts.

The page embeds plotly.js, so it opens offline and can be mailed as one file.
Charts follow the viewer's light or dark setting: figures are built here with
color roles ("@series1", "@grid"...) that the page's script resolves for the
current theme. The numbers behind every chart are also in the run folder
(daily.csv, equity.parquet, trades.csv).
"""

from __future__ import annotations

import html
import json
import math
from typing import Any

import pandas as pd
from plotly.offline import get_plotlyjs
from plotly.utils import PlotlyJSONEncoder

from backtester.config import Config
from backtester.engine import BacktestResult
from backtester.metrics import (
    Drawdown,
    Metrics,
    drawdowns,
    end_of_day,
    monthly_returns,
    pnl_by_entry_time,
    yearly_returns,
)
from backtester.sessions import NY

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MAX_TABLE_ROWS = 5000
DASH = "–"

# Light and dark values for each color role (the dataviz reference palette).
THEMES = {
    "light": {
        "surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781", "grid": "#e1e0d9",
        "axis": "#c3c2b7", "series1": "#2a78d6", "series2": "#eb6834", "pos": "#2a78d6", "neg": "#e34948",
        "mid": "#f0efec",
    },
    "dark": {
        "surface": "#1a1a19", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781", "grid": "#2c2c2a",
        "axis": "#383835", "series1": "#3987e5", "series2": "#d95926", "pos": "#3987e5", "neg": "#e66767",
        "mid": "#383835",
    },
}


def describe_execution(config: Config) -> str:
    """The settings a result depends on most, in one line."""
    ex = config.execution
    slip = ex.slippage
    fixed, percent = f"${slip.fixed:.2f}", f"{slip.percent * 100:g}%"
    option_slip = {"fixed": fixed, "percent": percent, "max": f"max({fixed}, {percent})",
                   "min": f"min({fixed}, {percent})"}[slip.model]
    missing = "rejected" if ex.missing_bar == "reject" else "filled at the model price"
    fill = {"close": "the step's close", "next_open": "the next step's open", "next_vwap": "the next step's VWAP"}
    return (
        f"{config.session.step} steps, fills at {fill[ex.fill_price]}, slippage {option_slip} a share "
        f"(${slip.stock_fixed:.2f} for stock), fees ${ex.option_commission + ex.option_fees:.2f} a contract, "
        f"orders with a missing bar {missing}"
    )


def render_report(result: BacktestResult, metrics: Metrics, info: dict[str, Any]) -> str:
    """The report page for one run. `info` is the run's run.json content."""
    equity = result.equity
    title = f"{result.strategy} on {result.underlying}"
    sessions = metrics.strategy.sessions
    figures: dict[str, dict[str, Any]] = {}
    sections: list[str] = []

    sub = (
        f"{result.start} to {result.end} · {sessions} sessions · run "
        f"{html.escape(info.get('started_at', '')[:16].replace('T', ' '))}"
        f" · {info.get('seconds', 0):.0f} s"
    )
    sections.append(f'<header><h1>{html.escape(title)}</h1><p class="sub">{sub}</p></header>')
    sections.append(_tiles(metrics, result.underlying))

    if not equity.empty:
        x = _times(equity)
        holidays = _holidays(equity)
        figures["equity"] = _equity_figure(equity, x, holidays, result.underlying)
        figures["drawdown"] = _drawdown_figure(equity, x, holidays, result.portfolio.initial_cash)
        sections.append(_card(
            "Equity and buy-and-hold",
            f'<div id="equity" class="chart tall"></div><p class="caption">Marked at the end of every step. '
            f"Buy-and-hold puts the initial cash in {html.escape(result.underlying)} at the first step and keeps "
            "its dividends as cash. Weekends, nights and holidays are left out of the time axis.</p>",
        ))
        sections.append(_card(
            "Drawdown",
            '<div id="drawdown" class="chart"></div><p class="caption">Fall from the running peak of the '
            "per-step equity, so drawdowns inside a session show.</p>",
        ))

    sections.append('<div class="grid2">' + _card("Returns and risk", _performance_table(metrics, result.underlying))
                    + _card("Trades", _trade_table(metrics, result)) + "</div>")

    eod = end_of_day(equity) if not equity.empty else pd.Series(dtype=float)
    initial = result.portfolio.initial_cash
    monthly = monthly_returns(eod, initial)
    if not monthly.empty:
        figures["monthly"] = _monthly_figure(monthly)
        height = 70 + 36 * len(monthly)
        sections.append(_card(
            "Monthly returns",
            f'<div id="monthly" class="chart" style="height:{height}px"></div>'
            + _yearly_table(eod, end_of_day(equity, "benchmark"), initial, result.underlying),
        ))

    if not equity.empty:
        figures["delta"] = _line_figure(equity, x, holidays, "delta", "%{y:,.1f} shares", ",~r")
        figures["vega"] = _line_figure(equity, x, holidays, "vega", "$%{y:,.0f} per vol point", "$,~r")
        sections.append(_card(
            "Portfolio delta and vega",
            '<h3>Delta, in shares</h3><div id="delta" class="chart short"></div>'
            '<h3>Vega, dollars per volatility point</h3><div id="vega" class="chart short"></div>'
            '<p class="caption">Summed over open option legs at each step; delta includes shares held. '
            "Legs with no IV use their payoff's delta and zero vega.</p>",
        ))

    closed = result.trades[result.trades["closed_at"].notna()] if not result.trades.empty else result.trades
    if not closed.empty:
        figures["pnl"] = _histogram_figure(closed)
        by_entry = pnl_by_entry_time(result.trades)
        if len(by_entry) > 1:
            figures["entry"] = _entry_figure(by_entry)
            entry_html = '<div id="entry" class="chart"></div>' + _entry_table(by_entry)
        else:
            entry_html = (
                f'<p class="lead">Every trade opened at the step ending {html.escape(by_entry.index[0])} New York '
                "time, so there's nothing to compare.</p>" + _entry_table(by_entry)
            )
        sections.append('<div class="grid2">'
                        + _card("Trade P&amp;L, net of fees", '<div id="pnl" class="chart"></div>')
                        + _card("P&amp;L by entry time", entry_html) + "</div>")

    sections.append(_card("Activity", _activity(result)))
    sections.append(_card("Settings and data", _settings(result, info)))
    sections.append(_trades_details(result))
    sections.append(_rejections_details(result))
    sections.append(_card("How the numbers are computed", _notes(result)))

    payload = json.dumps(figures, cls=PlotlyJSONEncoder, separators=(",", ":"))
    themes = json.dumps(THEMES)
    return _PAGE.format(
        title=html.escape(f"{title}, {result.start} to {result.end}"),
        css=_CSS,
        plotly=get_plotlyjs(),
        body="\n".join(sections),
        figures=payload.replace("</", "<\\/"),
        themes=themes,
        script=_SCRIPT,
    )


# Figures


def _times(equity: pd.DataFrame) -> list[str]:
    return list(pd.DatetimeIndex(equity["time"]).tz_convert(NY).strftime("%Y-%m-%d %H:%M"))


def _holidays(equity: pd.DataFrame) -> list[str]:
    """Weekdays inside the backtest with no session, to leave out of time axes."""
    sessions = set(equity["session"])
    first, last = min(sessions), max(sessions)
    days = pd.bdate_range(first, last)
    return [f"{d:%Y-%m-%d}" for d in days if d.date() not in sessions]


def _axis(**extra: Any) -> dict[str, Any]:
    axis = {
        "showgrid": True, "gridcolor": "@grid", "gridwidth": 1, "linecolor": "@axis", "zerolinecolor": "@axis",
        "tickfont": {"color": "@muted"}, "showline": False, "ticks": "",
    }
    axis.update(extra)
    return axis


def _time_axis(holidays: list[str]) -> dict[str, Any]:
    breaks: list[dict[str, Any]] = [{"bounds": ["sat", "mon"]}, {"bounds": [16.25, 9.5], "pattern": "hour"}]
    if holidays:
        breaks.append({"values": holidays})
    return _axis(type="date", showgrid=False, showline=True, rangebreaks=breaks, hoverformat="%Y-%m-%d %H:%M")


def _equity_figure(equity: pd.DataFrame, x: list[str], holidays: list[str], underlying: str) -> dict[str, Any]:
    strategy = equity["equity"].astype(float)
    benchmark = equity["benchmark"].astype(float)
    data = [
        {"type": "scatter", "mode": "lines", "name": "Strategy", "x": x, "y": strategy.round(2).tolist(),
         "line": {"color": "@series1", "width": 2}, "hovertemplate": "%{y:$,.0f}"},
        {"type": "scatter", "mode": "lines", "name": f"Buy-and-hold {underlying}", "x": x,
         "y": benchmark.round(2).tolist(), "line": {"color": "@series2", "width": 2}, "hovertemplate": "%{y:$,.0f}"},
    ]
    # Direct labels at the right end, nudged apart when the two end values are close.
    low, high = float(min(strategy.min(), benchmark.min())), float(max(strategy.max(), benchmark.max()))
    span = max(high - low, 1.0)
    ends = [(float(strategy.iloc[-1]), "Strategy"), (float(benchmark.iloc[-1]), "Buy-and-hold")]
    close = abs(ends[0][0] - ends[1][0]) < 0.06 * span
    annotations = []
    for value, label in ends:
        shift = 0
        if close:
            shift = 9 if value >= max(v for v, _ in ends) else -9
        annotations.append({
            "x": x[-1], "y": value, "text": label, "showarrow": False, "xanchor": "left", "xshift": 6,
            "yshift": shift, "font": {"color": "@ink2", "size": 12},
        })
    layout = {
        "xaxis": _time_axis(holidays), "yaxis": _axis(tickformat="$,.0f"), "hovermode": "x unified",
        "legend": {"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "font": {"color": "@ink2"}},
        "margin": {"l": 72, "r": 100, "t": 30, "b": 36}, "annotations": annotations,
    }
    return {"data": data, "layout": layout}


def _drawdown_figure(equity: pd.DataFrame, x: list[str], holidays: list[str], initial: float) -> dict[str, Any]:
    dd = drawdowns(equity["equity"].astype(float).reset_index(drop=True), initial)
    data = [{
        "type": "scatter", "mode": "lines", "name": "Drawdown", "x": x, "y": dd.round(6).tolist(),
        "fill": "tozeroy", "fillcolor": "@series1/0.14", "line": {"color": "@series1", "width": 1.5},
        "hovertemplate": "%{y:.2%}<extra></extra>",
    }]
    layout = {
        "xaxis": _time_axis(holidays), "yaxis": _axis(tickformat=".1%", rangemode="tozero"),
        "hovermode": "x unified", "showlegend": False, "margin": {"l": 72, "r": 24, "t": 10, "b": 36},
    }
    return {"data": data, "layout": layout}


def _monthly_figure(monthly: pd.DataFrame) -> dict[str, Any]:
    values = monthly.to_numpy(dtype=float) * 100
    finite = [abs(v) for row in values for v in row if math.isfinite(v)]
    limit = max(finite) if finite else 1.0
    digits = 2 if limit < 1 else 1  # small monthly returns need the second decimal

    def label(v: float) -> str:
        if not math.isfinite(v):
            return ""
        text = f"{v:+.{digits}f}%"
        return text[1:] if float(text[:-1]) == 0 else text  # no "-0.0%"

    z = [[round(v, 4) if math.isfinite(v) else None for v in row] for row in values]
    text = [[label(v) for v in row] for row in values]
    data = [{
        "type": "heatmap", "x": MONTHS, "y": [str(y) for y in monthly.index], "z": z, "text": text,
        "texttemplate": "%{text}", "textfont": {"size": 12}, "zmid": 0, "zmin": -limit, "zmax": limit,
        "colorscale": [[0, "@neg"], [0.5, "@mid"], [1, "@pos"]], "showscale": False, "xgap": 2, "ygap": 2,
        "hovertemplate": "%{x} %{y}: %{text}<extra></extra>", "hoverongaps": False,
    }]
    layout = {
        "xaxis": _axis(showgrid=False, side="top"), "yaxis": _axis(showgrid=False, autorange="reversed", type="category"),
        "margin": {"l": 52, "r": 10, "t": 30, "b": 10},
    }
    return {"data": data, "layout": layout}


def _line_figure(
    equity: pd.DataFrame, x: list[str], holidays: list[str], column: str, hover: str, tickformat: str
) -> dict[str, Any]:
    data = [{
        "type": "scatter", "mode": "lines", "name": column, "x": x, "y": equity[column].astype(float).round(3).tolist(),
        "line": {"color": "@series1", "width": 1.5}, "hovertemplate": hover + "<extra></extra>",
    }]
    layout = {
        "xaxis": _time_axis(holidays), "yaxis": _axis(tickformat=tickformat, zeroline=True, zerolinewidth=1),
        "hovermode": "x unified", "showlegend": False, "margin": {"l": 72, "r": 24, "t": 8, "b": 32},
    }
    return {"data": data, "layout": layout}


def _histogram_figure(closed: pd.DataFrame) -> dict[str, Any]:
    pnl = closed["net_pnl"].astype(float).round(2).tolist()
    data = [{
        "type": "histogram", "x": pnl, "nbinsx": 40, "name": "Trades",
        "marker": {"color": "@series1", "line": {"color": "@surface", "width": 2}},
        "hovertemplate": "%{x}: %{y} trades<extra></extra>",
    }]
    layout = {
        "xaxis": _axis(showgrid=False, tickformat="$,.0f", title={"text": "Net P&L per trade", "font": {"color": "@muted"}}),
        "yaxis": _axis(title={"text": "Trades", "font": {"color": "@muted"}}),
        "shapes": [{"type": "line", "x0": 0, "x1": 0, "yref": "paper", "y0": 0, "y1": 1,
                    "line": {"color": "@ink2", "width": 1}}],
        "showlegend": False, "bargap": 0.04, "margin": {"l": 56, "r": 16, "t": 10, "b": 48},
    }
    return {"data": data, "layout": layout}


def _entry_figure(by_entry: pd.DataFrame) -> dict[str, Any]:
    totals = by_entry["net_pnl"].astype(float)
    data = [{
        "type": "bar", "x": list(by_entry.index), "y": totals.round(2).tolist(),
        "marker": {"color": ["@pos" if v >= 0 else "@neg" for v in totals], "cornerradius": 4},
        "customdata": [[int(n), float(a), float(w)] for n, a, w in
                       zip(by_entry["trades"], by_entry["average"], by_entry["win_rate"])],
        "hovertemplate": "Entered %{x}: %{y:$,.0f} over %{customdata[0]} trades, "
                         "average %{customdata[1]:$,.2f}, %{customdata[2]:.0%} won<extra></extra>",
    }]
    layout = {
        "xaxis": _axis(showgrid=False, type="category", title={"text": "Entry step (New York)", "font": {"color": "@muted"}}),
        "yaxis": _axis(tickformat="$,.0f", zeroline=True), "showlegend": False, "bargap": 0.35,
        "margin": {"l": 64, "r": 16, "t": 10, "b": 48},
    }
    return {"data": data, "layout": layout}


# Tables and text


def _tiles(m: Metrics, underlying: str) -> str:
    s, b, t = m.strategy, m.benchmark, m.trades
    dd = s.max_drawdown
    tiles = [
        ("Total return", _pct(s.total_return), f"Buy-and-hold {_pct(b.total_return)}"),
        ("CAGR", _pct(s.cagr), f"Buy-and-hold {_pct(b.cagr)}"),
        ("Sharpe", _num(s.sharpe), f"Sortino {_num(s.sortino)} · buy-and-hold {_num(b.sharpe)}"),
        ("Max drawdown", _pct(dd.depth), f"{_duration_days(dd.days)} · buy-and-hold {_pct(b.max_drawdown.depth)}"),
        ("Trades", f"{t.count:,}", f"{_pct(t.win_rate, signed=False, digits=0)} won · profit factor {_num(t.profit_factor)}"),
    ]
    cells = "".join(
        f'<div class="tile"><div class="label">{label}</div><div class="value">{value}</div>'
        f'<div class="note">{html.escape(note)}</div></div>'
        for label, value, note in tiles
    )
    return f'<section class="tiles">{cells}</section>'


def _performance_table(m: Metrics, underlying: str) -> str:
    s, b = m.strategy, m.benchmark
    rows = [
        ("Final equity", _money(s.final), _money(b.final)),
        ("Total return", _pct(s.total_return), _pct(b.total_return)),
        ("CAGR", _pct(s.cagr), _pct(b.cagr)),
        ("Volatility, annualized", _pct(s.volatility, signed=False), _pct(b.volatility, signed=False)),
        ("Sharpe", _num(s.sharpe), _num(b.sharpe)),
        ("Sortino", _num(s.sortino), _num(b.sortino)),
        ("Max drawdown", _pct(s.max_drawdown.depth), _pct(b.max_drawdown.depth)),
        ("Max drawdown period", _drawdown_span(s.max_drawdown), _drawdown_span(b.max_drawdown)),
        ("Max drawdown length", _drawdown_length(s.max_drawdown), _drawdown_length(b.max_drawdown)),
        ("Longest under water", _duration_days(s.longest_drawdown_days), _duration_days(b.longest_drawdown_days)),
        ("Calmar", _num(s.calmar), _num(b.calmar)),
        ("Best day", _pct(s.best_day), _pct(b.best_day)),
        ("Worst day", _pct(s.worst_day), _pct(b.worst_day)),
        ("Time in market", _pct(m.time_in_market, signed=False, digits=0), "100%"),
    ]
    head = f'<tr><th></th><th class="num">Strategy</th><th class="num">Buy-and-hold {html.escape(underlying)}</th></tr>'
    body = "".join(f'<tr><td>{a}</td><td class="num">{b_}</td><td class="num">{c}</td></tr>' for a, b_, c in rows)
    return f"<table>{head}{body}</table>"


def _trade_table(m: Metrics, result: BacktestResult) -> str:
    t = m.trades
    holding = _holding(t.average_holding)
    rows = [
        ("Closed trades", f"{t.count:,}"),
        ("Open at the end", f"{t.open_positions:,}"),
        ("Won / lost", f"{t.wins:,} / {t.losses:,} ({_pct(t.win_rate, signed=False, digits=0)} won)"),
        ("Profit factor", _num(t.profit_factor)),
        ("Average trade", _money(t.average, signed=True)),
        ("Average win", _money(t.average_win, signed=True)),
        ("Average loss", _money(t.average_loss, signed=True)),
        ("Largest win", _money(t.largest_win, signed=True)),
        ("Largest loss", _money(t.largest_loss, signed=True)),
        ("Average holding time", holding),
        ("Net P&L of closed trades", _money(t.net_pnl, signed=True)),
        ("Fees in closed trades", _money(t.fees)),
        ("Slippage in closed trades", _money(t.slippage)),
        ("Dividends received", _money(result.portfolio.dividends)),
    ]
    body = "".join(f'<tr><td>{a}</td><td class="num">{b}</td></tr>' for a, b in rows)
    note = ('<p class="caption">Trades are option positions, net of fees. Shares bought, sold or delivered '
            "at settlement count in the returns, not here.</p>")
    return f"<table>{body}</table>{note}"


def _yearly_table(eod: pd.Series, benchmark_eod: pd.Series, initial: float, underlying: str) -> str:
    strategy, benchmark = yearly_returns(eod, initial), yearly_returns(benchmark_eod, initial)
    head = f'<tr><th>Year</th><th class="num">Strategy</th><th class="num">Buy-and-hold {html.escape(underlying)}</th></tr>'
    body = "".join(
        f'<tr><td>{year}</td><td class="num">{_pct(strategy[year])}</td><td class="num">{_pct(benchmark.get(year, math.nan))}</td></tr>'
        for year in strategy.index
    )
    return (f'<table class="narrow">{head}{body}</table><p class="caption">Each month and year is measured '
            "from the equity at the end of the one before; the first from the initial cash. Partial years and "
            "months cover only the sessions in the backtest.</p>")


def _entry_table(by_entry: pd.DataFrame) -> str:
    head = ('<tr><th>Entry step</th><th class="num">Trades</th><th class="num">Net P&amp;L</th>'
            '<th class="num">Average</th><th class="num">Won</th></tr>')
    body = "".join(
        f'<tr><td>{html.escape(str(k))}</td><td class="num">{int(r.trades):,}</td>'
        f'<td class="num">{_money(r.net_pnl, signed=True)}</td><td class="num">{_money(r.average, signed=True)}</td>'
        f'<td class="num">{_pct(r.win_rate, signed=False, digits=0)}</td></tr>'
        for k, r in by_entry.iterrows()
    )
    return f'<table class="narrow">{head}{body}</table>'


def _activity(result: BacktestResult) -> str:
    items = []
    closed = result.trades[result.trades["closed_at"].notna()] if not result.trades.empty else result.trades
    if not closed.empty:
        items.append(("Exits", _counts(closed["exit_reason"])))
    if not result.orders.empty:
        items.append(("Orders", _counts(result.orders["status"])))
        kinds = result.orders[result.orders["status"] == "rejected"]["kind"]
        if not kinds.empty:
            items.append(("Rejected orders by kind", _counts(kinds)))
    settled = result.events[result.events["kind"].isin(
        ["exercise", "assignment", "early_assignment", "expired", "cash_settlement"])]
    if not settled.empty:
        items.append(("Expiration (legs)", _counts(settled["kind"])))
    if not result.marks.empty:
        sources = result.marks["source"].value_counts(normalize=True)
        items.append(("Leg marks", ", ".join(f"{name} {share:.1%}" for name, share in sources.items())))
    model_fills = int((result.events["kind"] == "model_fill").sum()) if not result.events.empty else 0
    if model_fills:
        items.append(("Model-priced fills", f"{model_fills:,}"))
    if not items:
        return '<p class="lead">No orders.</p>'
    rows = "".join(f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td></tr>" for a, b in items)
    return (f"<table>{rows}</table><p class=\"caption\">A leg is marked at its bar close when it traded in the "
            "step (trade), else at BSM with its last IV (model), intrinsic at expiry, or its last close when it "
            "never had an IV (last_trade).</p>")


def _settings(result: BacktestResult, info: dict[str, Any]) -> str:
    config = result.config
    strategy = info.get("strategy", {})
    params = strategy.get("parameters", {})
    rows = [
        ("Strategy", f"{strategy.get('class', result.strategy)} from {strategy.get('file', '')}"),
        ("Parameters", ", ".join(f"{k}={v}" for k, v in params.items()) or DASH),
        ("Execution", describe_execution(config)),
        ("Initial cash", _money(config.backtest.initial_cash)),
        ("Pricing", f"BSM, risk-free rate "
                    f"{config.pricing.rates_csv or f'{config.pricing.risk_free_rate:.2%}'}, dividend yield "
                    f"{config.pricing.dividend_yield(result.underlying):.2%}"),
        ("Liquidity", f"min volume {config.execution.min_volume}, min trades {config.execution.min_trade_count}, "
                      f"volume cap {config.execution.max_volume_fraction or 'none'}"),
        ("Margin", "naked short calls allowed" if config.margin.naked_options else "cash account, defined risk only"),
        ("Early assignment", "on" if config.settlement.early_assignment else "off"),
    ]
    data = info.get("data", {})
    if data:
        months = data.get("months", {})
        rows.append(("Data", f"{data.get('cache_dir', '')}: {len(months)} cached month(s) "
                             f"{min(months, default=DASH)} to {max(months, default=DASH)}, settings fingerprint "
                             f"{', '.join(data.get('fingerprints', [])) or DASH}"))
        div = data.get("dividends", {})
        if div:
            rows.append(("Dividends", div.get("description", "")))
        splits = data.get("splits", {})
        if splits:
            rows.append(("Splits", splits.get("description", "")))
    rows.append(("Command", info.get("command", "")))
    body = "".join(f"<tr><td>{html.escape(a)}</td><td>{html.escape(str(b))}</td></tr>" for a, b in rows)
    return (f"<table>{body}</table><p class=\"caption\">The run folder has the full config (config.yaml), a copy "
            "of the strategy file and the data summary (run.json).</p>")


def _trades_details(result: BacktestResult) -> str:
    frames = [f for f in (result.trades, result.open_positions) if not f.empty]
    if not frames:
        return ""
    trades = pd.concat(frames, ignore_index=True)
    shown = trades.head(MAX_TABLE_ROWS)
    head = ('<tr><th>#</th><th>Opened</th><th>Closed</th><th>Tag</th><th>Entry legs</th><th>Exit legs</th>'
            '<th class="num">Entry</th><th class="num">Net P&amp;L</th><th>Exit</th></tr>')
    body = "".join(
        f"<tr><td>{int(r.position_id)}</td><td>{_ny(r.opened_at)}</td><td>{_ny(r.closed_at)}</td>"
        f"<td>{html.escape(str(r.tag))}</td><td class=\"legs\">{html.escape(str(r.legs))}</td>"
        f"<td class=\"legs\">{html.escape(str(r.exit_legs))}</td><td class=\"num\">{_money(r.entry_value, signed=True)}</td>"
        f"<td class=\"num\">{_money(r.net_pnl, signed=True)}</td><td>{html.escape(str(r.exit_reason or 'open'))}</td></tr>"
        for r in shown.itertuples()
    )
    more = f"<p class=\"caption\">First {MAX_TABLE_ROWS:,} of {len(trades):,}; all are in trades.csv.</p>" \
        if len(trades) > MAX_TABLE_ROWS else ""
    return (f'<details class="card"><summary>All trades ({len(trades):,})</summary>'
            f'<div class="scroll"><table class="small">{head}{body}</table></div>{more}</details>')


def _rejections_details(result: BacktestResult) -> str:
    orders = result.orders
    rejected = orders[orders["status"] == "rejected"] if not orders.empty else orders
    if rejected.empty:
        return ""
    shown = rejected.head(MAX_TABLE_ROWS)
    head = "<tr><th>Submitted</th><th>Kind</th><th>Tag</th><th>Reason</th></tr>"
    body = "".join(
        f"<tr><td>{_ny(r.submitted_at)}</td><td>{html.escape(str(r.kind))}</td><td>{html.escape(str(r.tag))}</td>"
        f"<td>{html.escape(str(r.message))}</td></tr>"
        for r in shown.itertuples()
    )
    return (f'<details class="card"><summary>Rejected orders ({len(rejected):,})</summary>'
            f'<div class="scroll"><table class="small">{head}{body}</table></div></details>')


def _notes(result: BacktestResult) -> str:
    notes = [
        "Volatility, Sharpe and Sortino come from end-of-day equity (the last step of each session), annualized "
        "with 252 sessions a year. CAGR counts years as sessions / 252.",
        "Sharpe and Sortino use a risk-free rate of 0: the engine pays no interest on cash, so the return over "
        "holding cash is the return itself. Sortino's downside deviation is measured against 0.",
        "Drawdowns use the per-step curve and a running peak that starts at the initial cash.",
        "Calmar is CAGR over the size of the max drawdown.",
        "Hourly bars don't show the path inside a step, and option bars have no bid or ask: fills are bar "
        "closes (or the configured price) moved by slippage. See the README's Limitations.",
    ]
    return "<ul class=\"notes\">" + "".join(f"<li>{html.escape(n)}</li>" for n in notes) + "</ul>"


def _card(title: str, inner: str) -> str:
    return f'<section class="card"><h2>{title}</h2>{inner}</section>'


# Formatting


def _finite(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _pct(x: Any, *, signed: bool = True, digits: int = 2) -> str:
    if not _finite(x):
        return DASH
    return f"{float(x):+.{digits}%}" if signed else f"{float(x):.{digits}%}"


def _num(x: Any, digits: int = 2) -> str:
    if x is not None and isinstance(x, float) and math.isinf(x):
        return "∞" if x > 0 else "−∞"
    return f"{float(x):.{digits}f}" if _finite(x) else DASH


def _money(x: Any, *, signed: bool = False) -> str:
    if not _finite(x):
        return DASH
    value = float(x)
    sign = "+" if signed and value > 0 else ("−" if value < 0 else "")
    return f"{sign}${abs(value):,.2f}"


def _duration_days(days: float) -> str:
    if not _finite(days) or days <= 0:
        return DASH
    return f"{days:,.0f} days" if days >= 2 else f"{days * 24:,.1f} hours"


def _holding(td: pd.Timedelta | None) -> str:
    if td is None or pd.isna(td):
        return DASH
    return _duration_days(td.total_seconds() / 86400)


def _drawdown_span(dd: Drawdown) -> str:
    """Peak to recovery, as New York dates."""
    if dd.depth >= 0 or dd.trough is None:
        return DASH
    start = _ny(dd.peak, "%Y-%m-%d") if dd.peak is not None else "start"
    end = _ny(dd.recovered, "%Y-%m-%d") if dd.recovered is not None else "not recovered"
    return f"{start} → {end}"


def _drawdown_length(dd: Drawdown) -> str:
    if dd.depth >= 0 or dd.trough is None:
        return DASH
    return f"{_duration_days(dd.days)}, {dd.sessions} sessions"


def _ny(ts: Any, fmt: str = "%Y-%m-%d %H:%M") -> str:
    if ts is None or pd.isna(ts):
        return ""
    return f"{pd.Timestamp(ts).tz_convert(NY):{fmt}}"


def _counts(values: pd.Series) -> str:
    return ", ".join(f"{name} {count:,}" for name, count in values.value_counts().items())


_CSS = """
:root { color-scheme: light; --page:#f9f9f7; --surface:#fcfcfb; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781;
  --grid:#e1e0d9; --border:rgba(11,11,11,0.10); }
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) { color-scheme: dark; --page:#0d0d0d; --surface:#1a1a19; --ink:#f0efec;
    --ink2:#c3c2b7; --muted:#898781; --grid:#2c2c2a; --border:rgba(255,255,255,0.10); }
}
:root[data-theme="dark"] { color-scheme: dark; --page:#0d0d0d; --surface:#1a1a19; --ink:#f0efec; --ink2:#c3c2b7;
  --muted:#898781; --grid:#2c2c2a; --border:rgba(255,255,255,0.10); }
* { box-sizing: border-box; }
body { margin: 0; background: var(--page); color: var(--ink);
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1200px; margin: 0 auto; padding: 32px 24px 64px; }
header h1 { font-size: 24px; font-weight: 600; margin: 0 0 4px; }
.sub { color: var(--ink2); margin: 0; }
h2 { font-size: 16px; font-weight: 600; margin: 0 0 12px; }
h3 { font-size: 13px; font-weight: 500; color: var(--ink2); margin: 8px 0 2px; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 16px 18px;
  margin-top: 16px; min-width: 0; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; margin-top: 20px; }
.tile { background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; }
.tile .label { color: var(--ink2); font-size: 13px; }
.tile .value { font-size: 28px; font-weight: 600; margin: 2px 0; }
.tile .note { color: var(--muted); font-size: 12.5px; }
.grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 0 16px; }
.chart { height: 340px; width: 100%; }
.chart.tall { height: 420px; }
.chart.short { height: 220px; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
table.narrow { width: auto; min-width: 360px; margin-top: 12px; }
table.small { font-size: 12.5px; }
th, td { text-align: left; padding: 6px 10px 6px 0; border-bottom: 1px solid var(--grid); vertical-align: top; }
th { color: var(--ink2); font-weight: 500; }
td:first-child { white-space: nowrap; }
td.legs, td.wrap { white-space: normal; }
.num { text-align: right; white-space: nowrap; }
td.legs { color: var(--ink2); min-width: 220px; }
.caption, .notes li { color: var(--ink2); font-size: 12.5px; }
.caption { margin: 8px 0 0; }
.lead { color: var(--ink2); }
details summary { cursor: pointer; font-weight: 600; }
details .scroll { max-height: 560px; overflow: auto; margin-top: 12px; }
"""

_SCRIPT = """
const DARK = window.matchMedia("(prefers-color-scheme: dark)");
function themeName() {
  const forced = document.documentElement.dataset.theme;
  if (forced === "light" || forced === "dark") return forced;
  return DARK.matches ? "dark" : "light";
}
function rgba(hex, alpha) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${alpha})`;
}
function resolve(value, theme) {
  if (typeof value === "string" && value.charAt(0) === "@") {
    const [name, alpha] = value.slice(1).split("/");
    const hex = theme[name];
    return hex === undefined ? value : (alpha ? rgba(hex, Number(alpha)) : hex);
  }
  if (Array.isArray(value)) return value.map(v => resolve(v, theme));
  if (value && typeof value === "object") {
    const out = {};
    for (const key in value) out[key] = resolve(value[key], theme);
    return out;
  }
  return value;
}
function render() {
  const theme = THEMES[themeName()];
  const base = {
    paper_bgcolor: theme.surface, plot_bgcolor: theme.surface,
    font: {family: 'system-ui, -apple-system, "Segoe UI", sans-serif', size: 12, color: theme.ink2},
    hoverlabel: {bgcolor: theme.surface, bordercolor: theme.axis, font: {color: theme.ink}},
  };
  for (const [id, figure] of Object.entries(FIGURES)) {
    const element = document.getElementById(id);
    if (!element) continue;
    const layout = Object.assign({}, base, resolve(figure.layout, theme));
    Plotly.react(element, resolve(figure.data, theme), layout,
      {displaylogo: false, responsive: true, modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"]});
  }
}
render();
DARK.addEventListener("change", render);
new MutationObserver(render).observe(document.documentElement, {attributes: true, attributeFilter: ["data-theme"]});
"""

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{css}</style>
<script>{plotly}</script>
</head>
<body>
<main>
{body}
</main>
<script>
const FIGURES = {figures};
const THEMES = {themes};
{script}
</script>
</body>
</html>
"""
