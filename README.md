# Stock Return Predictor

Pulls historical S&P 500 prices from yfinance, builds technical features,
trains a pooled Random Forest to predict next-trading-day returns, backtests
a long/short decile strategy against buy-and-hold, and stress-tests the
result with block-bootstrap Monte Carlo resampling.

## Setup

```bash
python3 -m venv venv
./venv/bin/pip install -r requirements.txt
```

## Run

**Command line:**

```bash
./venv/bin/python main.py                  # default: 50 tickers (config.py)
./venv/bin/python main.py --n-tickers 0     # full S&P 500 (slow, many downloads)
./venv/bin/python main.py --no-plot         # skip saving PNGs
```

Outputs go to `cache/`: `prices.parquet` (data cache), `equity_curve.png`,
`monte_carlo.png`.

**Streamlit UI:**

```bash
./venv/bin/streamlit run app.py
```

Opens a browser tab (default `http://localhost:8501`). Sidebar controls let
you adjust the universe size, date range, train/test split, RF
hyperparameters, long/short quantiles, transaction costs, and Monte Carlo
settings without touching code; click **Run pipeline**. Results are shown in
four tabs: Overview (metrics + performance table), Equity curve, Feature
importance, and Monte Carlo (outcome distributions + P(beat benchmark)).
Price data and the feature panel are cached in-session (and on disk in
`cache/prices.parquet`), so re-running with the same universe/date range is
fast; check "Force re-download" to bypass the disk cache.

## Pipeline

1. **`data.py`** — scrapes the S&P 500 ticker list from Wikipedia (falls back
   to a hardcoded list offline), downloads adjusted OHLCV via yfinance in
   batches, caches to parquet.
2. **`features.py`** — per ticker: price-vs-moving-average ratios (5/10/20/50d),
   lagged N-day returns (1/2/3/5/10d), rolling volatility (5/10/20d), volume
   z-score, 20d/60d momentum. All features are shifted to avoid lookahead;
   target is next-day return.
3. **`model.py`** — single chronological train/test split (`config.TRAIN_END`
   / `TEST_START`, not k-fold — shuffling time series leaks the future) and a
   pooled `RandomForestRegressor` (cross-sectional: all tickers share one
   model). Evaluated on MAE, R², Pearson IC, and daily cross-sectional rank IC
   (Spearman) — rank IC is the standard metric for this kind of stock-ranking
   model, since raw R² on daily returns is expected to be ~0.
4. **`backtest.py`** — each day, ranks all names by predicted return, goes
   long the top decile / short the bottom decile (equal-weighted,
   dollar-neutral), holds one day, pays a configurable transaction cost.
   Compares against SPY buy-and-hold over the same window.
5. **`monte_carlo.py`** — moving-block bootstrap (default block = 10 trading
   days, preserves short-horizon autocorrelation/vol clustering) resamples
   the realized daily-return series thousands of times to build a
   distribution of terminal returns, drawdowns, and Sharpe ratios, instead of
   trusting the one historical equity curve. Reports P(strategy beats
   buy-and-hold).

## Notes / known limitations

- The default RF config (shallow trees, `min_samples_leaf=50`) is
  intentionally conservative to avoid overfitting on noisy daily returns; IC
  is realistically small (~0.01-0.04), as is typical for daily equity
  prediction without alternative data.
- LSTM is not yet implemented — the panel in `features.py` would need to be
  reshaped into per-ticker sequences (sliding windows) rather than the flat
  cross-sectional rows the RF uses.
- Transaction costs are a flat bps-per-day estimate, not a market-impact
  model.
- `config.py` is the single place to change the universe size, date range,
  feature windows, RF hyperparameters, strategy quantiles, and Monte Carlo
  settings.
