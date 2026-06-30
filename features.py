"""Feature engineering: per-ticker technical features + next-day return target.

Builds a long-format panel (one row per ticker/date) suitable for a pooled,
cross-sectional model: the RF sees (ticker-agnostic) feature vectors and
learns a single mapping from features -> next-day return, applied across
all names at once.
"""
import numpy as np
import pandas as pd

import config


def _engineer_one(df: pd.DataFrame) -> pd.DataFrame:
    """Build features for a single ticker's price history (sorted by date)."""
    df = df.sort_values("date").reset_index(drop=True).copy()
    close = df["close"]
    ret1 = close.pct_change()
    df["ret_1d"] = ret1

    # Moving averages (price relative to MA, a scale-free signal)
    for w in config.MA_WINDOWS:
        ma = close.rolling(w).mean()
        df[f"px_over_ma{w}"] = close / ma - 1.0

    # Lagged returns: return over the N days ending "yesterday" (no lookahead)
    for lag in config.LAG_RETURNS:
        df[f"lag_ret_{lag}d"] = close.pct_change(lag).shift(1)

    # Rolling volatility of daily returns
    for w in config.VOL_WINDOWS:
        df[f"vol_{w}d"] = ret1.rolling(w).std().shift(1)

    # Rolling volume z-score
    vol_mean = df["volume"].rolling(20).mean()
    vol_std = df["volume"].rolling(20).std()
    df["volume_z20"] = ((df["volume"] - vol_mean) / vol_std).shift(1)

    # Momentum: cumulative return over last 20 days vs last 60 days
    df["mom_20d"] = close.pct_change(20).shift(1)
    df["mom_60d"] = close.pct_change(60).shift(1)

    # Target: next trading day's return (what we predict using only
    # information available as of the close of "today", i.e. all feature
    # columns above are already shifted to avoid lookahead).
    df["target_next_ret"] = ret1.shift(-1)

    return df


FEATURE_COLUMNS = (
    [f"px_over_ma{w}" for w in config.MA_WINDOWS]
    + [f"lag_ret_{lag}d" for lag in config.LAG_RETURNS]
    + [f"vol_{w}d" for w in config.VOL_WINDOWS]
    + ["volume_z20", "mom_20d", "mom_60d"]
)


def build_feature_panel(prices: pd.DataFrame) -> pd.DataFrame:
    """Apply per-ticker feature engineering and concat into one panel.

    `prices` must have columns: date, ticker, open, high, low, close, volume.
    """
    out = []
    for ticker, df in prices.groupby("ticker", sort=False):
        feat = _engineer_one(df)
        out.append(feat)
    panel = pd.concat(out, ignore_index=True)

    required = FEATURE_COLUMNS + ["target_next_ret"]
    panel = panel.dropna(subset=required).reset_index(drop=True)
    return panel


if __name__ == "__main__":
    import data

    tickers = data.get_sp500_tickers()
    prices = data.download_prices(tickers, config.START_DATE, config.END_DATE)
    panel = build_feature_panel(prices[prices["ticker"] != config.BENCHMARK])
    print(panel[["date", "ticker"] + FEATURE_COLUMNS + ["target_next_ret"]].tail())
    print(f"Panel rows: {len(panel)}, tickers: {panel['ticker'].nunique()}")
