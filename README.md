# Backtester

A research framework for backtesting options strategies on Alpaca's intraday data.
It reads market data only and never places orders.

**Status:** all five milestones of [PROMPT.md](PROMPT.md) are done: the data
layer and local cache, session steps, option pricing, the option-chain view, the
backtest engine, contract-picking helpers, four example strategies, the `run`
command, and metrics with an HTML report and trade log for every run.

## Setup

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 for the project if needed.

```bash
uv sync
```

```bash
cp .env.example .env
```

Then put your Alpaca keys in `.env` (it's git-ignored). Paper-account keys work
with the default `trading_base_url`. For live-account keys, set
`trading_base_url: https://api.alpaca.markets` in `config/default.yaml`.

## Download data

```bash
uv run python -m backtester download --underlying SPY --start 2026-10-01 --end 2026-10-31
```

This downloads a month at a time into `data/cache/SPY/`, then prints what's
cached and an estimate of the time and disk space the full range
(February 2024 to yesterday) would take. Months already cached with the same
settings are skipped, so an interrupted download resumes where it stopped.
`--force` downloads them again. The underlying's cash dividends and stock
splits for the whole range are fetched too, unless they're already cached.

### 5-minute bars

```bash
uv run python -m backtester download --underlying SPY --start 2024-02-01 --end 2026-11-28 --bars 5Min
```

`--bars 5Min` adds 5-minute stock and option bars to each month, for the steps
shorter than 30 minutes (see [Steps](#steps)). It reuses the month's contracts,
daily bars and choice of contract-days, so for a month that's already cached it
only fetches the underlying's 5-minute bars and pass 2 again at 5 minutes; a month
that isn't cached gets its normal download first. There are about three times as
many 5-minute bars as 30-minute ones (contracts don't trade in every 5 minutes).
For the full range (Feb 2024 to Nov 2026), SPY took 10,837 requests, 57 minutes
and 536 MB (41 million option bars, 2.9 times the 30-minute count), and NVDA 4,690
requests, 26 minutes and 236 MB (17 million, 3.6 times). If a month is downloaded again with
different settings, its 5-minute bars no longer match it and count as missing
until `--bars 5Min` runs again.

### VIX

```bash
uv run python -m backtester download-vix
```

Alpaca has no index levels, so this fetches Cboe's free daily VIX file (open,
high, low and close since 1990, about 9,300 rows) into
`data/cache/indexes/VIX.parquet`. It replaces the whole file, so run it again to
bring it up to date. Strategies read the closes as `ctx.vix` (see
[Write a strategy](#write-a-strategy)). Cboe's file also has rows for some days
NYSE is closed, from its holiday sessions; the file keeps them and backtests
skip them.

To see the cache without downloading anything:

```bash
uv run python -m backtester summary --underlying SPY
```

### What gets downloaded

For each month:

1. The underlying's daily and 30-minute bars: raw (not split-adjusted) prices, SIP feed.
2. Option contracts, **active and expired**, expiring inside the DTE window
   (default 0 to 90 days) with strikes inside the band (default ±15%) around the
   month's price range.
3. **Pass 1:** daily bars for every one of those contracts while it's inside the DTE window.
4. **Pass 2:** 30-minute bars, only for contracts that traded on a day when their
   strike was inside the band around that day's underlying range.
5. With `--bars 5Min`, the underlying's 5-minute bars and pass 2 again at 5 minutes.

Cash dividends (ex-date and amount per share) and stock splits (ex-date and
ratio) come from Alpaca's corporate-actions endpoint, one request for the whole range.

Bars are stored as Parquet, one file per dataset per month (`stock_bars_1Day`,
`stock_bars_30Min`, `option_bars_1Day`, `option_bars_30Min`, and with `--bars 5Min`
`stock_bars_5Min` and `option_bars_5Min`); contracts,
dividends and splits have one file each. Timestamps are UTC
and mark the start of each bar (Alpaca's convention); `date` is the New York
date. The raw cache keeps extended-hours bars; they're filtered out when the
data is read.

## Look at an option chain

```bash
uv run python -m backtester chain --underlying SPY --at "2026-10-15 10:30" --dte 30
```

This prints calls and puts side by side for the expiration nearest 30 days out,
as of the latest step that had ended by the given New York time. It reads the
cache only. `--expiration YYYY-MM-DD` picks an expiration, `--strikes N` how many
strikes to show on each side of the money, `--step` the step size (`--step 5Min`
for the chain as of the latest 5-minute step).

### Steps

A backtest moves in steps that start at the 9:30 open: with the default 1-hour
step, 9:30, 10:30, ..., 14:30 and a last half-hour step 15:30-16:00. On early-close
days the last step ends at 13:00. `session.step` (or `--step` on `run` and `chain`)
picks the size: `1Hour` (7 steps a day), `30Min` (13), `15Min` (26), `10Min` (39)
or `5Min` (78). `1Hour` and `30Min` steps are built from the cached 30-minute bars;
`15Min`, `10Min` and `5Min` from the 5-minute bars, which only months downloaded
with `--bars 5Min` have. Bars outside 9:30-16:00 New York time (or after an early
close) are dropped first. Shorter steps run more slowly: a backtest at 5-minute
steps does 11 times as many steps as at 1-hour ones, and the 0DTE condor over five
months of SPY took 52 seconds of CPU at 5 minutes against 12 at 1 hour.

Short steps also make fills stricter. Option bars come only from trades, and every
leg of an order needs a bar in its fill step, so a far wing that didn't trade in a
particular 5 minutes gets the whole order rejected. The order is tried again at
the next step. In that condor run, 35 closing orders were rejected for that reason
and one condor rode to expiration.

### What a chain contains

In Python:

```python
import pandas as pd
from backtester.config import load_config
from backtester.data.cache import Cache
from backtester.data.market import MarketData

config = load_config()
market = MarketData(Cache(config.data.cache_dir), config)
chain = market.get_chain("SPY", pd.Timestamp("2026-10-15 10:30", tz="America/New_York"))
```

The timestamp snaps back to the latest step that had ended by then. Before the
first step of a session ends, that's the previous session's close. The chain has
one row per contract that traded in that session up to then, from its latest
step bar. Columns: symbol, type, strike, expiration, dte, multiplier, bar_start,
last_bar_end, age, open/high/low/close, volume, trade_count, vwap (all of that
bar), underlying (price at the step end), tte, iv, delta, gamma, theta, vega,
rho and note. `chain.attrs` has as_of, session, step, underlying_price, rate and
dividend_yield.

How IV and greeks are computed:

- IV is solved (Black-Scholes-Merton, Brent's method) from each bar's close and
  the underlying's close in the same bar (30-minute, or 5-minute for shorter
  steps) as the option's last trade,
  with time to expiry from that bar's end.
- Greeks are priced at the chain's step end with that IV and the underlying's
  price then. Time to expiry runs to the close on the expiration date (16:00 New
  York time, 13:00 on early closes), in calendar years.
- Units are per share: delta and gamma per $1, theta per calendar day, vega per
  volatility point, rho per rate point.
- IV and greeks are NaN, and `note` says why, when the contract's last trade is
  more than `pricing.max_trade_age_minutes` old (`stale`), expiry is closer than
  `pricing.min_time_to_expiry_minutes` (`expiring`), the close is below intrinsic
  value (`below_intrinsic`), or no volatility in `iv_min`..`iv_max` fits
  (`no_solution`). With the defaults, about a quarter of SPY chain rows are
  `stale`: they didn't trade in the current hour.
- Rates come from `pricing.risk_free_rate` or a CSV (`pricing.rates_csv`, columns
  `date,rate` as decimals). Dividend yields are per underlying in
  `pricing.dividend_yields`.

## Run a backtest

```bash
uv run python -m backtester run strategies/put_spread.py --start 2024-03-01 --end 2025-12-31
```

`run` loads the `Strategy` subclass defined in the file, backtests it on the
cache (no network), prints a summary and writes a folder of results with an
HTML report (see [Reports](#reports)). The summary has P&L, CAGR, volatility,
Sharpe, Sortino, Calmar, the max drawdown, buy-and-hold of the underlying,
trades, exit reasons, filled and rejected orders, and how often legs were marked
at model prices. Options:

- `-p NAME=VALUE` overrides a strategy parameter; repeat it for more (`-p dte=30 -p quantity=2`).
- `--trades` lists every trade.
- `--verbose` logs each rejection, exit, settlement and skipped entry.
- `--out DIR` writes the results folder under `DIR` instead of `results/`
  (`report.output_dir`); `--no-save` only prints the summary.
- `--step 5Min` (or `10Min`, `15Min`, `30Min`, `1Hour`) overrides `session.step`.
- `-s NAME` picks the class when a file defines several; `-c` another config.

### Example strategies

In [strategies/](strategies/):

| File | What it does |
|---|---|
| `put_spread.py` | At 10:30, sell the 30-delta put and buy the 20-delta put nearest 45 days out. Close at half the credit or at 21 days to expiration. |
| `covered_call.py` | Hold 100 shares and sell the 30-delta call nearest 30 days out, one per 100 shares held. At 21 days an exit rule buys it back and a new one is sold (the roll); after assignment, buy the shares back. |
| `straddle.py` | At 10:30, buy the at-the-money call and put nearest 30 days out, and sell them at 7 days. |
| `zero_dte_condor.py` | At 10:30, sell the 10-delta put and call expiring today with $5 wings. Close at a loss of twice the credit, or at 15:30. With `-p max_vix=25`, skip days when VIX closed above 25 the session before. |

### Write a strategy

A strategy subclasses `Strategy` and implements `on_bar(ctx)`, which runs at the
end of every step. Its parameters are public class attributes, which `-p` (or
`PutSpread(dte=30)` in Python) overrides:

```python
import datetime as dt
from backtester.engine import ExitRules, Strategy, buy, sell

class PutSpread(Strategy):
    underlying = "SPY"
    short_delta = 0.30
    long_delta = 0.20
    dte = 45

    def on_bar(self, ctx):
        if ctx.clock != dt.time(10, 30) or ctx.positions:   # one spread at a time, entered at 10:30
            return
        puts = ctx.chain.puts().traded_this_step().nearest_dte(self.dte, within=10)
        short, long = puts.nearest_delta(self.short_delta), puts.nearest_delta(self.long_delta)
        if short is None or long is None or long.strike >= short.strike:
            return
        ctx.open([sell(short.symbol), buy(long.symbol)],
                 exit=ExitRules(profit_target=0.5, close_at_dte=21), tag="put spread")
```

From Python: `Backtest(PutSpread(dte=30), load_config(), start, end).run()` returns
the results described below.

`ctx` has the step's time (`time`, `time_ny`, `clock` for the New York time of
day, `session`, `step_index`, `is_first_bar`, `is_last_bar`), the `chain`,
`underlying_price`, `positions`, `shares`, `cash`, `equity`, `buying_power` and
portfolio `greeks`, and the order methods `open`, `close`, `adjust` (add or
remove legs of a position, e.g. a roll) and `trade_stock`. Legs are
`buy(symbol, n)` / `sell(symbol, n)`; a leg in the underlying's ticker trades
shares, so `[buy("SPY", 100), sell(call)]` is a buy-write. `on_session_open` and
`on_session_close` run on a session's first and last steps, before and after
`on_bar`.

`ctx.vix` is VIX's close on the NYSE session before the current one, and
`ctx.vix_history(n)` the last `n` closes before it (a Series indexed by date,
oldest first). VIX's close is set at 16:15, after the last step, so a session's
own close is never visible. They need `download-vix`. A backtest stops with an
error naming that command if the file is missing or ends before the session it
needs. A strategy that never reads them doesn't need the file.

### Picking contracts

`ctx.chain` is a `Chain`: the chain DataFrame described above, with helpers.
Filters return a smaller `Chain`, so they can be chained:

- `calls()`, `puts()`, `expiring(date)`, `dte_between(low, high)`
- `nearest_dte(days, within=None)`: the one expiration nearest `days` out (0 is
  today); ties go to the later one, and it's empty if none is within `within` days
- `strikes_between(low, high)`, `min_volume(n)`, `min_trades(n)`, `with_greeks()`
- `traded_this_step()`: contracts that traded in this step. With the default
  `close` fills an order fills at this step's bar, so any other contract gets
  the order rejected.

Pickers return one contract as a row (`.symbol`, `.strike`, `.delta`, ...) or `None`:

- `nearest_delta(0.30, "put")`: compares sizes, so 0.30 and -0.30 are the same.
  Without a type, a negative delta means puts and a positive one calls.
- `nearest_strike(strike, type)`, `nearest_moneyness(1.05, "call")` (strike over
  the underlying's price), `atm(type)`, `at_strike(strike, type)`
- `atm_strike()`: the strike nearest the money that has both a call and a put, for straddles

### Each step

At the end of every step the engine:

1. at a session's first step, carries held options and shares through a split
   (see [Splits](#splits)), then pays dividends on shares held overnight into an
   ex-date;
2. fills orders waiting from the previous step (`next_open` / `next_vwap`);
3. marks every leg to market;
4. checks each position's exit rules;
5. runs the strategy;
6. marks again, and after the last step of a session settles expiring legs;
7. records cash, equity, buying power, P&L and greeks.

The strategy only sees bars that had ended by the step's end. A test changes
every bar after a given step and checks that nothing decided up to then changes.

### Fills

- **Price** (`execution.fill_price`): `close` fills at the decision step's bar
  close; `next_open` and `next_vwap` at the next step's bar open or VWAP. A
  next-step order placed at a session's last step is rejected unless
  `execution.overnight_fills` is on.
- **All or nothing:** every leg of an order needs a bar in the fill step, or the
  whole order is rejected and logged. With `execution.missing_bar: model`, a leg
  without a bar fills at its BSM price (last known IV) with double slippage.
- **Slippage** always works against the trade: by default the larger of $0.03
  and 1% of the price per share, and $0.01 per share of stock. Pass any object
  with `option(price, qty)` and `stock(price, qty)` methods as `slippage=` to
  `Backtest` to replace it.
- **Fees:** `option_commission` + `option_fees` per contract (defaults $0 + $0.05)
  and `stock_commission` per share.
- **Liquidity:** each leg's fill bar needs `min_volume` contracts and
  `min_trade_count` trades; `max_volume_fraction` caps the order size at that
  share of a leg's bar volume.
- Closing orders that are rejected (a leg didn't trade) are tried again at the
  next step while the exit rule still holds.

### Marks, exits and expiration

- A leg that traded in the step is marked at its bar close. Otherwise it's
  repriced with BSM at its last known IV and the current underlying price, and
  the mark is flagged `model` in `result.marks` and counted in `result.equity`.
- `ExitRules` per position: `profit_target` and `stop_loss` as fractions of the
  entry credit or debit, `close_at_dte`, `close_at_time` (New York time on the
  expiration day, or every day with `close_at_time_every_day`) and
  `close_at_expiry` (close on the last step instead of settling). They trigger
  on the step's marks.
- After a session's last step, legs expiring that day settle at intrinsic value
  against the **official close** (the daily bar, which includes the closing
  auction). In-the-money SPY options turn into shares at the strike (a long call
  buys, a short put is assigned and buys, and so on); out-of-the-money ones
  expire. Underlyings in `settlement.cash_settled` settle in cash.
- `settlement.early_assignment` assigns short in-the-money calls at the close
  before an ex-dividend date when their time value is below the dividend.

### Dividends

Shares held overnight into an ex-date receive the dividend, credited at the
next session's first step (an ex-date on a closed day counts toward the next
session). The dividends are the ones `download` cached from Alpaca. To use your
own, set `backtest.dividends_csv` to a CSV with columns `underlying,ex_date,amount`;
it replaces the cache. If a backtest holds shares on dates the dividend data
doesn't cover, it logs a warning and pays nothing there.

### Splits

Prices stay raw across a split, as strikes need: NVDA's stock goes from
$1,208.88 to $121.79 across its 10-for-1 split on 2024-06-10. The engine carries
the portfolio through it the way OCC adjusts listed options. At the first step of
the ex-date's session:

- each option leg becomes ratio x as many contracts at the strike divided by the
  ratio, under the renamed symbol (`-1 NVDA240719P01130000` becomes
  `-10 NVDA240719P00113000`), with its entry price, mark and last close divided by
  the ratio;
- shares multiply by the ratio and their cost divides by it;
- buy-and-hold's shares multiply by the ratio;
- orders still waiting to fill (with `overnight_fills`) are rejected, since they
  name pre-split contracts.

Dollar values and P&L don't change, so equity carries straight through. Delta and
gamma are in shares, so they jump by the ratio. The trade log keeps the opening
fills under the old symbols and lists the splits a position went through.
Renamed symbols often meant another contract before the split
(`NVDA240621C00120000` was the deep in-the-money pre-split 120 call), but bars are
read one session at a time, so a converted leg never sees them. A renamed contract
outside the downloaded strike band has no bars: it's marked with the model and
settles at expiry like any leg that doesn't trade.

This works for whole-number forward splits (2-for-1, 10-for-1). After a reverse
split or a ratio like 3-for-2, OCC adjusts open contracts to non-standard
deliverables, which the cache leaves out, so a backtest that holds options or
shares across one stops with an error that names what it held and says to close
everything by the close before the ex-date or start on or after it. The splits
are the ones `download` cached; if they don't cover the backtest's dates, it
logs a warning, since a split there would go unnoticed.

A strategy that sizes by a fixed number of shares or contracts sees the
multiplied holdings after a split: the covered call example sells one call per
100 shares held, so it sells 10 after NVDA's split.

### Buying power

A simplified cash account. Buying power is cash minus what positions reserve,
the most their options can lose at expiry: a vertical reserves its width, a
short put strike x 100, an iron condor its wider wing, a calendar nothing beyond
its debit. Short calls need shares or long calls in the same position. Orders
that would exceed buying power, or leave short calls uncovered, are rejected and
logged. `margin.naked_options: true` allows uncovered calls and reserves the CBOE
naked requirement instead. Closing orders are never blocked.

### Results

`Backtest.run()` returns a `BacktestResult` with DataFrames: `equity` (one row
per step, with `benchmark`, buy-and-hold of the underlying), `trades` (closed
positions: legs in and out with fill prices, premiums, P&L, fees, slippage,
exit reason, the underlying's price and greeks at entry), `open_positions`,
`orders`, `fills`, `events` (rejections, exits, settlements, model-priced fills,
dividends) and `marks` (every open leg at every step with its price source).
`backtester.metrics.compute(result)` turns it into the report's metrics.

## Reports

Each `run` writes a folder such as
`results/PutSpread_2024-03-01_2026-11-25_20261127-153012/`:

| File | What's in it |
|---|---|
| `report.html` | The report: one self-contained page (plotly.js is inline, so it opens offline). |
| `trades.csv`, `trades.parquet` | The trade log: one row per position, closed or still open, in New York time. |
| `daily.csv` | End-of-day equity and buy-and-hold, daily returns, drawdown, cash, P&L, delta and vega. |
| `equity.parquet` | Every step: cash, equity, buying power, P&L, fees, greeks, buy-and-hold. |
| `fills.csv`, `orders.csv`, `events.csv`, `marks.parquet` | Every fill, order, event and leg mark. |
| `metrics.json` | The report's metrics. |
| `config.yaml`, `run.json`, `strategy.py` | What reproduces the run: the full config, a copy of the strategy file, and the strategy's parameters, the command, package versions and the cached months it read (with their settings fingerprints), contracts and dividends. |

The report has the headline numbers, equity against buy-and-hold, drawdown, a
monthly-returns heatmap with yearly returns, portfolio delta and vega over
time, the distribution of trade P&L, P&L by entry time, activity (exits,
orders, settlements, mark sources), the settings and data, and every trade and
rejected order. It follows the browser's light or dark setting.

The trade log's columns: `opened_at`, `closed_at` and `holding_days`; `legs`
(the opening fills, `-1 SPY240419P00485000 @ 2.31`) and `exit_legs` (every later
fill: closes, adjustments, settlement and the shares it delivered, in renamed
contracts after a split);
`entry_value` and `exit_value` (net premium, negative for a credit); `pnl`,
`fees`, `slippage` (dollars lost to slippage) and `net_pnl`; `exit_reason`; the
underlying's price at entry and exit (raw, so on either side of a split); `splits`
(the splits it was converted through); and the position's delta, gamma, theta,
vega and rho at entry (delta and gamma in shares, theta in dollars a day, vega
and rho in dollars a point).

How the metrics are computed:

- Volatility, Sharpe and Sortino come from end-of-day equity (each session's
  last step), annualized with 252 sessions. CAGR counts years as sessions / 252.
- Sharpe and Sortino use a risk-free rate of 0. The engine pays no interest on
  cash, so idle cash earns 0 here too and the return over holding cash is the
  return itself. Sortino's downside deviation is measured against 0.
- Drawdowns are measured on the per-step curve, so intraday drawdowns show,
  from a running peak that starts at the initial cash. The duration runs from
  the peak to the recovery (or the end of the backtest).
- Calmar is CAGR over the size of the max drawdown.
- Win rate, profit factor, average win and loss and holding time use closed
  positions' P&L net of fees. Shares (a covered call's stock, assignments) count
  in the returns but aren't trades.
- Buy-and-hold puts the initial cash in the underlying at the first step's
  price, marks it like the strategy's shares and keeps its dividends as cash.
  Its shares are multiplied by the ratio at a split.
- P&L by entry time groups trades by the New York time of the step they opened at.

## Settings

[config/default.yaml](config/default.yaml) lists every setting with its default.
Changing a universe setting, such as the DTE window or strike band, makes the
next download fetch affected months again.

## Tests

```bash
uv run pytest
```

The tests run against an in-memory fake of the Alpaca endpoints and never touch the network.

## Limitations

- Alpaca's options history starts in February 2024.
- Option bars have no bid/ask. Fills are a bar's close, open or VWAP plus
  slippage, so results depend a lot on the slippage setting. The 0DTE iron
  condor example on SPY from 2024-03 to 2026-11 makes +$1,396 with no slippage,
  loses $3,901 at $0.01 a share and loses $13,057 at the default max($0.03, 1%).
  Slippage also shrinks the credit, which tightens a stop set at a multiple of
  it: 92 of its 682 trades stopped out with no slippage, 235 at the default.
- A bar only exists for an interval with trades; illiquid strikes have gaps.
- Index options (SPX, XSP) aren't covered yet: Alpaca has no bars for the index itself.
- Bars don't show the path inside the bar, and a bar's close can be a trade from
  well before the bar ended (`last_bar_end` bounds it to the 30-minute interval).
- Deep in-the-money options can go hours or days without a trade. A close order
  with such a leg is rejected and tried again every step until it trades (a long
  straddle's put on 2025-03-28 didn't trade all day). `execution.missing_bar: model`
  fills it at the model price instead.
- Exit rules see only step closes. A stop or target touched and reversed inside
  a step doesn't trigger, and a 1-hour step can't exit between its start and end.
- IV and greeks use Black-Scholes-Merton, a European model, on American options.
  Deep in-the-money calls near ex-dividend dates and deep in-the-money puts are
  worth more than BSM says, and some deep in-the-money closes get no IV.
- The underlying's price at the last step is the last regular-hours trade, not
  the closing auction. They usually differ by cents, but on 2025-04-09 by $5.25.
  Settlement uses the official close from the daily bar; marks use the last trade.
- Buying power is a simplified cash account: no portfolio margin, no cross-position
  offsets, and no forced liquidation when an assignment leaves cash negative.
- Early assignment is only modeled for short calls before ex-dividend dates.
  Long options are never exercised early.
- Dividends are credited on the ex-date, not the payable date (about six weeks
  later for SPY). Alpaca can add a dividend late; `download --force` fetches
  them again.
- IV and greeks use a flat dividend yield (`pricing.dividend_yields`, 1.2% for
  SPY), not the actual dividends.
- Positions carry through whole-number forward splits only. A backtest that
  holds anything across a reverse split or a 3-for-2 stops with an error (see
  [Splits](#splits)).
- SPX-style AM-settled options (settled on the opening price) aren't supported.
- A few contract-days (about 40 of 1.9 million for SPY) have a daily bar at Alpaca
  but no intraday bars, so they never appear in a chain.
- Cash earns no interest. A strategy that leaves most of its cash idle would
  earn the T-bill rate on it in a real account (the put spread example reserves
  $1,383 of its $100,000 on average and $2,400 at most). Sharpe and Sortino use
  a risk-free rate of 0 to match.
