# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research-only framework for backtesting options strategies on Alpaca's historical intraday data. It reads market data and never places orders.

[PROMPT.md](PROMPT.md) is the spec. It was built in five milestones, each reviewed by the user before the next: 1 (data layer, cache, `download` and `summary`), 2 (session steps, BSM pricing and greeks, `get_chain`, the `chain` command), 3 (the backtest engine: orders and fills, portfolio, margin, marks, exit rules, expiration, the look-ahead test), 4 (contract-picking helpers on `Chain`, strategy parameters, the four example strategies in `strategies/`, the `run` command) and 5 (metrics, the trade log, the HTML report and the run folder). All five are done. SPY and NVDA are cached from 2024-02-01 to 2026-11-25 in `data/cache/<UNDERLYING>/`, with their cash dividends and splits. NVDA split 10-for-1 on 2024-06-10; the engine carries positions and shares through whole-number forward splits like that one, and stops with `SplitError` at any other kind if something is held.

## Commands

The project uses uv with Python 3.12. No linter or formatter is configured.

```bash
uv sync                                                    # install
uv run pytest                                              # all tests (offline, ~10s)
uv run pytest tests/test_cache.py::test_adjusted_contracts_are_flagged   # one test
uv run pytest -k download                                  # tests matching a name
uv run python -m backtester download -u SPY --start 2026-10-01 --end 2026-10-31
uv run python -m backtester summary -u SPY                 # what's cached, no network
uv run python -m backtester chain -u SPY --at "2026-10-15 10:30" --dte 30   # a chain from the cache
uv run python -m backtester run strategies/put_spread.py --start 2024-03-01 --end 2025-12-31 -p dte=30
```

`run` writes a folder under `results/` (`report.output_dir`, or `--out DIR`; `--no-save` skips it) with `report.html`, the trade log and what reproduces the run. It takes `--trades` to list trades, `--verbose` to log each rejection, exit and skipped entry, and `-s` to pick a class from a file with several. A full-range SPY run takes about 80 seconds; put it in the background. To look at a report in the app's browser pane, start the `results` static server from [.claude/launch.json](.claude/launch.json) (file:// URLs don't open there).

`download` takes `--force` to re-fetch covered months, `--verbose` for debug logs and `-c` for another YAML config. Put long downloads in the background and tee them to `data/logs/`. An interrupted download resumes from the last finished month.

## Rules from the spec

- Only read endpoints. The one Trading API call is `GET /v2/options/contracts`; never call order, position or account endpoints.
- Use raw (unadjusted) underlying prices for anything strike-related.
- Keep extended-hours prices out of session bars, pricing, greeks and fills. The raw cache keeps them; filter when reading.
- No look-ahead. A decision at a bar can only see bars that have closed, and fills can't use prices the strategy couldn't have known.
- Log every skipped, rejected or model-priced item with the reason.
- API keys come from the environment or the git-ignored `.env` (`APCA_API_KEY_ID`, `APCA_API_SECRET_KEY`). They're paper keys. Never print them or put them in error messages.

## Architecture

Downloading: `cli.py` → `config.py` → `data/client.py` → `data/download.py` → `data/cache.py`, with `data/summary.py` reporting on the cache. Reading: `data/market.py` (`MarketData`) → `sessions.py` + `pricing.py` + `rates.py`, from the cache only. Backtesting: `engine/engine.py` (`Backtest`, `Context`) drives a `Strategy` over `MarketData`, using `engine/orders.py`, `engine/fills.py`, `engine/portfolio.py`, `engine/margin.py` and `dividends.py`. `run.py` loads a strategy file for the `run` command and formats the summary. Reporting: `metrics.py` → `report.py` (HTML) and `results.py` (the run folder).

- **config.py**: pydantic models with `extra="forbid"`. [config/default.yaml](config/default.yaml) must stay equal to `Config()`'s defaults; a test checks it, so change both. `validate_date_range` rejects dates before `EARLIEST_OPTIONS_DATE` (2024-02-01) and clamps the end to yesterday in New York.
- **data/client.py**: `AlpacaClient` talks to Alpaca with httpx directly, not alpaca-py (which the spec lists). A `RateLimiter` spaces requests to `requests_per_minute` and waits for the reset when `X-RateLimit-Remaining` hits 0. `_get` retries 429, 5xx and network errors, and `_paginate` follows `next_page_token`. `corporate_actions` reads `/v1/corporate-actions` for any types, merged across pages and keyed like Alpaca's response (`cash_dividends`, `forward_splits`, `reverse_splits`). `sleep`, `monotonic`, `wall_clock` and `transport` can be injected for tests.
- **data/download.py**: `Downloader.download` works one calendar month at a time:
  1. Daily and 30-minute underlying bars (SIP feed, raw prices).
  2. Contracts, active and inactive, expiring within the DTE window, with strikes within ±`strike_band` of the month's low and high. They're merged into `contracts.parquet`.
  3. Pass 1: daily bars for every contract while it's inside its DTE window.
  4. `select_contract_days` keeps contract-days that traded and whose strike is inside the band around that day's range.
  5. Pass 2: 30-minute bars for the selected contracts, batched by expiration, at most 100 symbols a request.

  Before the months, `_corporate_actions` fetches cash dividends and splits for the whole range in one request, unless the manifest's dividend and split coverage both include it (`--force` fetches again). It widens the range so the coverage stays one unbroken span of ex-dates. A cache from before splits were downloaded has dividend coverage but no split coverage, so its next `download` makes just that one request.
- **data/cache.py**: one Parquet file per dataset per month (`data/cache/<UNDERLYING>/<dataset>/YYYY-MM.parquet`), plus `contracts.parquet`, `dividends.parquet`, `splits.parquet` and `manifest.json`. The manifest's `dividends` and `splits` sections (`ExDateCoverage`) are the spans of ex-dates each is complete for; `save_manifest` keeps them. Writes are atomic. The four datasets are `stock_bars_1Day`, `stock_bars_30Min`, `option_bars_1Day` and `option_bars_30Min`.
- **Fingerprint**: each month in the manifest records a fingerprint of `CACHE_SCHEMA_VERSION`, the intraday timeframe, the stock feed and the universe settings. Changing any of those re-downloads every month. A code fix that changes downloaded content doesn't change the fingerprint, so re-fetch the affected months with `--force`.
- **data/frames.py**: `BAR_SCHEMA` and `CONTRACT_SCHEMA` are the stored column types. `timestamp` is UTC and marks the start of the bar (Alpaca's convention); `date` is the New York date.
- **sessions.py**: the NYSE calendar (exchange_calendars `XNYS`), `Session`/`Step`, `regular_hours` (drops bars outside open..close, including after early closes) and `aggregate_steps`. Steps start at the open and are `session.step` long (`1Hour` or `30Min`); the last one is cut at the close. `step_at_or_before(ts)` snaps any time back to the last finished step, which before a session's first step ends is the previous session's close. Naive timestamps raise.
- **pricing.py**: `Pricer` protocol and `BlackScholesMerton` (continuous dividend yield), vectorized over NumPy arrays, plus a lockstep vectorized `brent` root finder for IV (checked against `scipy.optimize.brentq`). Greeks are per share: theta per calendar day, vega and rho per 1 point. NaN below the time-to-expiry floor, for prices below intrinsic, or with no root in the IV bounds.
- **data/market.py**: `MarketData.get_chain(underlying, timestamp)`. Per day it loads the month's regular-hours 30-minute bars (LRU caches of months and days), aggregates them into steps, joins `contracts.parquet`, and solves IV once per step bar against the underlying's close in the same 30-minute bar as the option's last trade (`last_bar_end`). A chain takes each contract's latest step bar that ended by the step, prices greeks at the step end with the underlying's price then, and sets IV and greeks to NaN with a `note` (`stale`, `expiring`, `below_intrinsic`, `no_underlying`, `no_solution`). Time to expiry runs to the session close on the expiration date (13:00 on early closes), which is stricter than the spec's flat 16:00. Days outside the manifest's coverage raise `DataNotCachedError`.
- **chain.py**: `Chain`, a `pd.DataFrame` subclass (`_constructor` returns `Chain`, so filters and `attrs` carry through) that `get_chain` returns. Filters (`puts()`, `nearest_dte()`, `traded_this_step()`...) return a Chain; pickers (`nearest_delta()`, `at_strike()`...) return a row or None. `traded_this_step()` uses `attrs["step_start"]`.
- **engine/strategy.py**: a strategy's parameters are its public, non-callable class attributes (`Strategy.parameters()`); `Strategy(**params)` overrides them and rejects unknown names. `run.parse_params` converts `-p` strings to each default's type.
- **strategies/**: the four examples, loaded by path (not a package). They only use contracts from `traded_this_step()` and skip expirations at or inside their own `close_at_dte`, so they don't churn. The covered call sells one call per 100 shares held, so it follows a split.
- **symbols.py**: building and parsing OCC symbols (`SPY261016P00726000`).
- **dividends.py**: `Dividends` comes from the cache by default, or from `backtest.dividends_csv`, which replaces it. `covers(underlying, day)` tells "no dividend" apart from "no data". The engine pays `between(previous session, this session)` at a session's first step, so an ex-date on a closed day isn't lost, and warns once when shares are held outside the coverage.
- **splits.py**: `Splits` (from the cache only) with the same coverage idea; `Split.converts` is true for whole-number forward splits. At a session's first step the engine's `_cross_split` handles every split in `between(previous session, this session)`. If it converts, `_convert_position` renames every leg (open and closed) to `occ_symbol(root, expiration, type, strike / ratio)` with quantity x ratio and entry price, mark and last close / ratio (IV and delta unchanged, gamma x ratio, theta/vega/rho / ratio), appends to `Position.splits`, and records the new contract's terms in `_split_contracts`, which `_contract` falls back to when the renamed symbol isn't cached; shares x ratio, average cost / ratio. Otherwise anything held raises `SplitError`, naming it and the safe dates. Either way pending orders are rejected, buy-and-hold's shares are multiplied by the ratio, `_last_spot` is divided by it, and a `split` event lists the conversions. `run()` warns once when the split data doesn't cover the backtest. The `run` command prints `SplitError` as a plain error.
- **engine/engine.py**: `Backtest(strategy, config, start, end).run()` → `BacktestResult` (DataFrames `equity`, `trades`, `open_positions`, `orders`, `fills`, `events`, `marks`). Each step: split check and dividends (first step), pending fills, mark, exit rules, strategy hooks, mark, settlement (last step), record. All data reads go through `_StepData`, built from `MarketData.option_bars(step)` (bars with `end <= step.end`), so nothing later is reachable. `Context` is what strategies see; `ctx.chain` is lazy.
- **Orders** (`engine/orders.py`): legs are signed ratios times the order quantity; a leg in the underlying's ticker is shares. Kinds: `open` (new `Position`), `close` (exempt from margin checks, rebuilt from the position's current legs at fill time), `adjust` (legs added to an existing position), `stock`. Every leg needs a bar in the fill step or the whole order is rejected. The margin check runs the fills on a `copy.deepcopy` of the portfolio first, then applies them to the real one.
- **Fills** (`engine/fills.py`): `close` mode fills at the decision step's bar close, `next_open`/`next_vwap` at the next step's bar; slippage is a pluggable object with `option()` and `stock()` methods, always against the trade and floored at 0.
- **engine/portfolio.py**: a `Position` is the option legs one opening order created; shares live at the portfolio level (`StockHolding`). `_trade` handles average price and realized P&L for adds, reductions and flips. `equity == initial_cash + realized + unrealized - fees + dividends` exactly; tests check it.
- **engine/margin.py**: cash-account buying power = cash − reserved. A position reserves its worst intrinsic loss at each short leg's expiration (longs expiring earlier don't count), evaluated at 0 and every strike; uncovered short calls need shares (allocated by position id) or are undefined risk (rejected unless `margin.naked_options`, which uses the CBOE naked rule).
- **Marks**: a leg that traded in the step uses its bar close (`trade`); otherwise BSM at its last known IV and the current spot (`model`), intrinsic at expiry, or the last close when no IV was ever known (`last_trade`). Greeks with no IV fall back to the payoff's delta.
- **Buy-and-hold**: the engine's `equity` frame has a `benchmark` column: the initial cash in shares at the first step's price, marked at each step's price, with dividends (same source and timing as the portfolio's) kept as cash, and its shares multiplied by the ratio at a split.
- **Settlement**: after a session's last step, expiring legs close at intrinsic against `MarketData.official_close` (the daily bar). In-the-money physical legs then trade shares at the official close (cost basis), so the option's P&L is realized at intrinsic. Settlement fills have `order_id=None`.

- **metrics.py**: `compute(result)` → `Metrics` (strategy and buy-and-hold `Performance`, `TradeStats`, time in market). Volatility, Sharpe and Sortino from end-of-day equity, annualized with 252; Sharpe and Sortino with a risk-free rate of 0 (cash earns no interest in the engine); CAGR with years = sessions / 252; drawdowns on the per-step curve with the running peak starting at the initial cash. Trade stats use closed positions' `net_pnl`.
- **engine `trades_frame`**: `legs` are the opening order's option fills, `exit_legs` every later fill of the position (closes, adjustments, settlement, delivered shares, in fill order), `exit_value` the later option fills' premium, `slippage` dollars over all option fills, `exit_underlying` the step's price (the official close at settlement), `splits` the splits it was converted through.
- **report.py**: `render_report` builds one self-contained page (plotly.js inline). Figures are plain plotly JSON dicts, not `go` objects, because colors are role tokens (`"@series1"`, `"@grid"`, `"@series1/0.14"`) that the page's script resolves for light or dark mode from `THEMES` (the dataviz skill's reference palette). Time axes hide nights, weekends and holidays with rangebreaks. `describe_execution` lives here.
- **results.py**: `save_run` writes the run folder: `trade_log` (closed and open positions, New York times), `daily.csv`, Parquet/CSV dumps, `metrics.json`, `config.yaml`, `run.json` (`run_info`: parameters, command, versions, `data_summary` of the cached months, fingerprints, contracts and dividends) and a copy of the strategy file.

## Alpaca data quirks

These have been confirmed against the real API:

- `/v2/options/contracts` only returns contracts expiring before next weekend unless you pass both expiration bounds. Expired contracts need `status=inactive`.
- Contracts that expired before 2024-04-29 have `multiplier: "0"`. `contracts_to_frame` uses `size` instead; without that, they look non-standard and get dropped.
- Option bars come only from trades. There's no bid/ask and no historical quotes endpoint, and a bar exists only for intervals with trades.
- SPY options trade from 07:30 ET and from 16:00 to 16:15. Extended-hours trades (condition `v`) show up in minute and 30-minute bars but not in daily OHLC, so some contract-days have intraday bars but no daily bar.
- About 40 of 1.9 million selected contract-days have a daily bar but no minute or 30-minute bars at Alpaca. That isn't a download bug.
- Alpaca's hourly bars are clock-aligned (9:00, 10:00…), so the 9:00 bar mixes pre-market trades with the open. That's why the cache stores 30-minute bars, which milestone 2 aggregates into steps starting at 9:30.
- Stock bars include extended hours. A regular session has 13 thirty-minute bars, and early closes end at 13:00.
- The official closing auction print lands in the 16:00 after-hours bar, so the last regular-hours close can differ from the daily bar's close (by $5.25 on 2025-04-09). Settle with the daily close.
- `/v1/corporate-actions` filters on the process date, which for a cash dividend is the payable date, about six weeks after the ex-date, and for a split is the ex-date. Its `limit` counts every type together. The download asks for process dates from 31 days before the range to 120 days after it, and keeps the ex-dates inside.
- The free plan allows 200 requests a minute; the config uses 190.
- Splits: prices stay raw, so NVDA's stock goes from 1,208.88 to 121.79 across its 10-for-1 split (2024-06-07 → 2024-06-10). OCC renamed the open contracts with strike / 10, and the new symbols reuse old ones: `NVDA240621C00120000` is the pre-split 120 call (deep in the money, ~$1,070) through 2024-06-07 and the renamed 1,200 call from 2024-06-10. Pre-split symbols above the new strikes just stop. Alpaca reports the split as a `forward_splits` record (old_rate 1, new_rate 10, ex-date 2024-06-10). Of 923 pre-split contracts that traded 2024-06-07 and expired later, 881 have their renamed symbol cached with strike = old / 10 (the other 42, old strikes 955-985, fell below the June strike band), and their 2024-06-10 prices are about a tenth of the old ones. Bars are read one session at a time, so a converted leg never sees its symbol's pre-split bars.
- Daily option bars dated Saturday 2024-06-01 exist for both SPY and NVDA, at odd prices. There are no 30-minute bars on weekends, so the engine never sees them.

## Tests

Tests never touch the network. [tests/fake_alpaca.py](tests/fake_alpaca.py) implements the four endpoints over `httpx.MockTransport`.

- Its data: the underlying is flat at 500. Expirations are Fridays from 2024-02-02, strikes run 400–600 and "today" is 2024-03-20. Dividends are SPY's real ones from 2023-12 to 2024-09. There are no splits unless a test passes `splits=[(ex_date, old_rate, new_rate)]`.
- It mimics real quirks: one adjusted `SPY1` contract, zero multipliers before `EARLY_MULTIPLIER_CUTOFF`, sparse trading via `trades_on`, corporate actions filtered on process date, and injected failures with `fail_first`/`fail_status`.
- When you find a new Alpaca quirk, add it to the fake.

`conftest.py`'s `make_client` records sleeps instead of sleeping and pins the wall clock, so rate-limit and retry tests run instantly. pytest filters a pandas 3.1 deprecation warning raised inside exchange_calendars.

[tests/market_fixture.py](tests/market_fixture.py) writes a tiny synthetic cache for `MarketData` and engine tests: two sessions around the March 2024 DST change (Friday 2024-03-08, Monday 2024-03-11), the underlying's k-th regular-hours bar closing at 500 + k each day, option bars priced with BSM at 20% vol (volume 10, 2 trades per 30-minute bar), daily bars whose close is the last regular close + `OFFICIAL_CLOSE_OFFSET` (0.50), and extended-hours bars at obviously wrong prices (999, 99) so leaks show. Its `mutate` and `mutate_daily` hooks drive the look-ahead tests in `test_market.py` and `test_engine.py`.

`build_market_cache(..., split=2)` makes Monday the ex-date of a 2-for-1 split (Monday's stock bars and official close halved, Monday's option bars under renamed symbols at half price); BSM scales with spot and strike, so `test_a_forward_split_carries_options_and_shares_through` checks that equity matches the unsplit run at every step. `build_market_cache(..., contracts=wide_contracts())` swaps in a fuller chain ($1 strikes near the money for this week and next, $5 strikes out to 49 days) for [tests/test_strategies.py](tests/test_strategies.py), which runs each example and the `run` command on it.

[tests/test_metrics.py](tests/test_metrics.py) checks metrics against hand-computed values (an intraday dip that end-of-day equity misses, a drawdown from the start that never recovers, monthly returns) and the engine's buy-and-hold curve. `test_strategies.py`'s run-command test checks the run folder's files, trade log, `run.json` and report; it passes `--out tmp_path` so nothing lands in `results/`.

[tests/test_engine.py](tests/test_engine.py) drives the engine with a `Script` strategy (actions keyed by New York step end) and computes expected prices from the fixture's own `option_price`, never from engine output. `test_full_backtest_exact_pnl` is the end-to-end integration test. Keep the look-ahead test's mutation mild (prices x1.3, stock +3): a big change makes later IVs unsolvable, which hides IV leaks. A planted one-hour leak in `option_bars` or `get_chain` makes it fail.

Performance: a full-range SPY backtest takes about a minute (~12 ms a step), mostly loading each day and solving IV. On pandas 3's Arrow-backed strings, `Series.isin` against a big index is very slow; use `Index.get_indexer`. Calling `.to_numpy()` on tz-aware datetimes boxes them into objects; use `.array`.
