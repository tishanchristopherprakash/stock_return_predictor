"""Long/short decile backtest from model predictions, vs buy-and-hold benchmark.

Each day, rank all names by predicted next-day return. Go long the top
decile (LONG_QUANTILE) and short the bottom decile (SHORT_QUANTILE), equal
weighted within each side, dollar-neutral overall. The position is held for
exactly one day (predictions are for next-day return), so this rebalances
daily and pays the corresponding transaction costs.
"""
import numpy as np
import pandas as pd

import config


def daily_long_short_returns(preds: pd.DataFrame) -> pd.Series:
    """Compute the daily return of an equal-weighted, dollar-neutral
    long top-decile / short bottom-decile strategy.

    `preds` needs columns: date, ticker, target_next_ret (realized next-day
    return), pred_ret (model prediction).
    """
    records = []
    for date, day in preds.groupby("date"):
        if len(day) < 2 * config.MIN_NAMES_PER_SIDE:
            continue
        hi = day["pred_ret"].quantile(config.LONG_QUANTILE)
        lo = day["pred_ret"].quantile(config.SHORT_QUANTILE)
        longs = day[day["pred_ret"] >= hi]
        shorts = day[day["pred_ret"] <= lo]
        if len(longs) < config.MIN_NAMES_PER_SIDE or len(shorts) < config.MIN_NAMES_PER_SIDE:
            continue

        long_ret = longs["target_next_ret"].mean()
        short_ret = shorts["target_next_ret"].mean()
        gross_ret = 0.5 * long_ret - 0.5 * short_ret

        # Transaction cost: full rebalance of both legs each day.
        cost = config.TRANSACTION_COST_BPS / 1e4
        net_ret = gross_ret - cost

        records.append((date, gross_ret, net_ret, len(longs), len(shorts)))

    out = pd.DataFrame(records, columns=["date", "gross_ret", "net_ret", "n_long", "n_short"])
    return out.set_index("date")


def buy_and_hold_benchmark(prices: pd.DataFrame, start: str, end: str | None = None) -> pd.Series:
    """Daily return series for the benchmark ticker over the given window."""
    bench = prices[prices["ticker"] == config.BENCHMARK].sort_values("date").copy()
    bench = bench[bench["date"] >= start]
    if end is not None:
        bench = bench[bench["date"] <= end]
    bench["ret"] = bench["close"].pct_change()
    return bench.set_index("date")["ret"].dropna()


def equity_curve(daily_returns: pd.Series, start_value: float = 1.0) -> pd.Series:
    return start_value * (1.0 + daily_returns).cumprod()


def performance_summary(daily_returns: pd.Series, periods_per_year: int = 252) -> dict:
    n = len(daily_returns)
    if n == 0:
        return {}
    total_return = (1 + daily_returns).prod() - 1
    ann_return = (1 + total_return) ** (periods_per_year / n) - 1
    ann_vol = daily_returns.std() * np.sqrt(periods_per_year)
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan
    curve = equity_curve(daily_returns)
    drawdown = curve / curve.cummax() - 1
    max_dd = drawdown.min()
    return {
        "total_return": total_return,
        "annualized_return": ann_return,
        "annualized_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "n_days": n,
    }


if __name__ == "__main__":
    import data
    import features
    import model as model_mod

    tickers = data.get_sp500_tickers()
    prices = data.download_prices(tickers, config.START_DATE, config.END_DATE)
    panel = features.build_feature_panel(prices[prices["ticker"] != config.BENCHMARK])
    train, test = model_mod.split_train_test(panel)
    rf = model_mod.train_model(train)
    preds = model_mod.predict(rf, test)

    strat = daily_long_short_returns(preds)
    print(strat.head())
    print(f"\nStrategy days: {len(strat)}")

    bench_ret = buy_and_hold_benchmark(prices, start=strat.index.min())

    print("\nLong/Short strategy (net of costs):")
    print(performance_summary(strat["net_ret"]))
    print("\nBuy & hold benchmark (SPY):")
    print(performance_summary(bench_ret))
