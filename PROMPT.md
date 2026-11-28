# Prompt: Options Backtesting Framework (Alpaca hourly data)

Build me a Python framework for backtesting options strategies on hourly data from Alpaca. It should be correct first and fast second. It's for research, not live trading: it must never place orders.

Before you write code, send me a short plan: the module layout, the main classes and how a strategy plugs in. Then build it in the milestones listed at the end, and stop after each one so I can review it.

## Data facts to design around (Alpaca)

- **Option bars:** `GET /v1beta1/options/bars` (alpaca-py: `OptionHistoricalDataClient` + `OptionBarsRequest`). Each bar has o/h/l/c, volume, trade count and VWAP. **Bars have no bid/ask**, so fills need a slippage model.
- **How intraday bars are built:** Alpaca builds hourly and 30-minute bars from minute bars. A bar's timestamp (UTC) is the **start** of its interval, so the bar stamped 10:00 covers 10:00–11:00 and is only known at 11:00. Hourly bars are aligned to the clock (9:00–10:00, 10:00–11:00…), not to the 9:30 open.
- **Stock bars include extended-hours trades.** A clock-aligned 9:00 hourly stock bar mixes pre-market prices (9:00–9:30) with the first half hour of the session. Index options with overnight sessions (e.g. SPX) can have trades outside 9:30–16:00 too.
- **So fetch 30-minute bars, not hourly ones.** Request `timeframe=30Min` for both options and the underlying, keep only regular-hours bars (9:30–16:00 ET), and aggregate them yourself into hourly steps aligned to the open: 9:30, 10:30, 11:30, 12:30, 13:30, 14:30, and 15:30 (a half-hour bar to 16:00). On early-close days the last step ends at 13:00. Make the step size a config setting (`30Min` or `1Hour`).
- **History starts in February 2024.** Reject any backtest that starts earlier and say why.
- **A bar only exists for an interval with trades.** Hourly gaps are far more common than daily ones: an illiquid strike may trade a few times a day or not at all. Handle missing bars on purpose; don't treat them as errors.
- **Contract universe:** `GET /v2/options/contracts` (alpaca-py: `TradingClient.get_option_contracts`). By default it returns only active contracts expiring before next weekend. Always set `expiration_date_gte`/`expiration_date_lte` explicitly, and query `status=inactive` too. Without the expired contracts the backtest has survivorship bias.
- **Bar requests take up to 100 symbols each and are paginated by `next_page_token`.** The limit counts total bars, not bars per symbol. A regular session has 13 thirty-minute bars per contract, up to 13× the daily volume, so respect rate limits (read the `X-RateLimit-*` headers and back off on 429).
- **Underlying prices:** `GET /v2/stocks/bars` with `adjustment=raw` and **`feed=sip`** set explicitly. Without a subscription the default feed can be IEX, which is one exchange's trades only. SIP history is free when the request ends at least 15 minutes ago. Strikes are not split-adjusted, so moneyness and settlement need raw prices. Also fetch raw daily bars for settlement and the buy-and-hold benchmark.
- **Historical IV and greeks:** don't count on Alpaca having them. Compute them yourself from option and underlying prices (section 2).
- **Keys:** read `APCA_API_KEY_ID` / `APCA_API_SECRET_KEY` from env or a `.env` file. Never hardcode or log them. Make the options data feed (`indicative` / `opra`) a config setting.

## Requirements

### 1. Data layer
- Download contracts and bars once, then cache them locally as Parquet (or DuckDB), partitioned by underlying, expiration and month. Re-runs should hit the cache and download only missing ranges.
- Keep the download small with two passes. First fetch **daily** option bars for contracts within a configurable DTE window (e.g. 0–90) and strike band (e.g. ±15% of spot). Then fetch **30-minute** bars only for contract-days that actually traded. Don't fetch the whole chain.
- Store timestamps in UTC and convert to `America/New_York` for session logic. Get DST changes right.
- Provide `get_chain(underlying, timestamp)`. It returns a DataFrame with symbol, type, strike, expiration, time to expiry, close, volume, VWAP, the time of the contract's last bar, underlying price, IV and greeks. It contains **only bars that had closed by that timestamp**.
- Use the NYSE trading calendar (`pandas_market_calendars` or `exchange_calendars`) for sessions, holidays and early closes.

### 2. Pricing and greeks
- Black-Scholes-Merton with continuous dividend yield: price, delta, gamma, theta, vega, rho.
- Time to expiry in fractional years, measured from the step's end time to 16:00 ET on the expiration date, so same-day (0DTE) contracts work. Below a configurable floor (e.g. 15 minutes), return NaN greeks instead of exploding values.
- An IV solver (Brent, with bounds). Return NaN instead of crashing when price < intrinsic, there's no solution, or the option's last trade is more than a configurable age older than the underlying price it would be paired with.
- Risk-free rate: a config constant, overridable by a CSV of daily rates (e.g. 3-month T-bill). Dividend yield per underlying, from config.
- Document that BS IV on American options is an approximation. Keep the pricer behind an interface so I can switch to a binomial or Bjerksund-Stensland model later.

### 3. Strategy API
- Event-driven, one step per hourly bar. A strategy subclasses `Strategy` and implements `on_bar(ctx)`, plus optional `on_session_open(ctx)` / `on_session_close(ctx)` hooks. `ctx` gives the timestamp, the step's index in the session, `is_first_bar` / `is_last_bar`, the chain, positions, cash, portfolio greeks and order methods.
- Helpers for picking contracts: by delta (`nearest_delta(0.30, "put")`), by DTE (`nearest_dte(45)`, where 0 means expiring today), by moneyness or strike, and by minimum volume.
- Orders can be multi-leg (verticals, iron condors, strangles, calendars, covered calls) and fill **atomically**: every leg fills or none do.
- Per-position exit rules, checked on every bar: profit target (% of credit or debit), stop loss, close at N DTE, close at a time of day, close at expiry. By default they trigger on the bar's close. Document that hourly bars don't show the path inside the bar.
- Positions in the underlying stock are supported, for covered calls, the wheel and assignment.

### 4. Execution and fill model (no look-ahead)
- A decision at the end of step *t* may use only bars that had closed by then.
- Fill-price modes: `close` (the decision bar's close, the default), `next_open` or `next_vwap` (the next bar's open or VWAP). Make it a config setting. A fill never carries over into the next session unless the config allows it.
- Slippage is pluggable: a fixed $ per contract, a % of price, or a min/max of both. The default should be conservative. Slippage always works against the trade.
- Commissions and fees per contract (OCC/regulatory), from config.
- A contract has no bar in the fill step: by default, **reject the order** and log it. An optional mode fills at the model price with extra slippage.
- Liquidity guard: skip contracts below a minimum volume or trade count for the bar, and optionally cap order size at a fraction of the bar's volume.

### 5. Position lifecycle
- **Mark-to-market every bar:** use the bar's close if the contract traded. Otherwise reprice with the last known IV and the current underlying price, and flag that mark as model-based.
- **Expiration:** after the last bar of the expiration day, settle at intrinsic value using the underlying's official close (the raw daily bar). For equity options, an ITM long becomes exercised shares and an ITM short becomes assigned shares; cash-settled index options (SPX, XSP) settle in cash. OTM contracts expire worthless. SPX AM-settled monthlies settle on the opening price; support that or document it as a limitation.
- Optional early-assignment rule for short ITM calls the day before ex-dividend (config, off by default).

### 6. Portfolio and margin
- Track cash, positions, realized and unrealized P&L, and portfolio greeks every bar.
- Simplified buying-power rules: defined-risk spreads reserve their max loss, cash-secured puts reserve strike × 100, covered calls require the shares. Reject undefined-risk short options unless margin mode is on in config.
- Reject orders that exceed buying power and log the reason.

### 7. Results and reporting
- An equity curve per bar plus metrics: total return, CAGR, volatility, Sharpe, Sortino, max drawdown and its duration, Calmar, win rate, profit factor, average win and loss, average holding time.
- Compute volatility, Sharpe and Sortino from **end-of-day** returns so annualization stays standard (252 days). Measure drawdown on the per-bar curve, so intraday drawdowns show up.
- A trade log (CSV/Parquet): entry and exit timestamps, legs, fill prices, slippage, fees, P&L, exit reason, and the greeks at entry.
- Plots: equity vs. buy-and-hold of the underlying, drawdown, monthly-returns heatmap, portfolio delta/vega over time, P&L distribution, and P&L by entry hour. Write them all to one self-contained HTML report per run.
- Each run saves its config and a data-range summary next to the results so it can be reproduced.

### 8. Example strategies (to prove the framework works)
1. **SPY put credit spread:** sell the 30-delta put, buy the 20-delta put, about 45 DTE, entered on the 10:30 bar. Close at 50% of max profit or at 21 DTE.
2. **SPY covered call:** hold 100 shares, sell the 30-delta call at about 30 DTE, roll at 21 DTE or on assignment.
3. **SPY long straddle:** ATM, about 30 DTE, held to 7 DTE, as a long-vol sanity check.
4. **SPY 0DTE iron condor:** on the 10:30 bar, sell the 10-delta put and call with $5 wings. Close when the loss reaches 2× the credit, or by 15:30 ET. This exercises same-day expiry and the intraday exit rules.

Make each one runnable from the CLI, e.g. `python -m backtester run strategies/put_spread.py --start 2024-03-01 --end 2025-12-31`.

### 9. Tests
- `pytest` with **offline fixtures**: unit tests must never call Alpaca.
- Cover BS prices and greeks against known values, IV round-trips, the time-to-expiry floor, settlement (ITM/OTM, calls/puts, exercise into shares), atomic multi-leg fills, rejection when a bar is missing, and buying-power checks.
- Session handling: pre-market and after-hours bars are dropped, 30-minute bars aggregate into the right hourly steps, DST changes in March and November, early-close days, and 0DTE expiry within the same session.
- A **look-ahead test**: changing any bar that closes after step *t* must not change any decision made at or before step *t*.
- One integration test that runs a full backtest on a small fixture dataset and checks an exact expected P&L.

## Tech choices
- Python 3.11+, `alpaca-py`, `pandas` (or `polars`), `numpy`, `scipy`, `pyarrow`, `plotly` (for the HTML report), `pydantic` for config, `typer` for the CLI, `pytest`.
- A `pyproject.toml`, type hints throughout, and a `README.md` with setup, the data-download command, how to write a strategy, and a **Limitations** section: hourly bars with no path inside the bar, no bid/ask, a bar's close may be the last trade from well before the bar ended, BS on American options, history from Feb 2024.
- Configs in YAML. Defaults that a backtest result depends on (bar size, slippage, fill mode, fees) appear in the report.

## Milestones (stop after each for review)
1. Project skeleton, config, and the Alpaca data layer with caching. A `download` command that fetches SPY contracts and 30-minute bars for one month, plus a summary of what was cached: bar counts, size on disk, and an estimate of the time and space needed for the full date range.
2. Session handling (regular-hours filter, hourly aggregation), the pricing and greeks module, the `get_chain(timestamp)` view, and their tests.
3. Backtest engine: portfolio, orders and fills, lifecycle and expiration, margin rules, and their tests, including the look-ahead test.
4. Strategy API and the 4 example strategies.
5. Metrics, trade log and HTML report, then a full run of the put-spread and 0DTE examples from 2024-03 to the latest available date, with a summary of the results.

## Don't
- Place or simulate live orders through Alpaca's trading endpoints.
- Use adjusted underlying prices for anything strike-related.
- Let extended-hours prices into session bars, prices, greeks or fills.
- Fill an order at a price the strategy couldn't have known at decision time.
- Swallow errors silently. Log every skipped, rejected or model-priced item with the reason.
