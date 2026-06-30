"""Monte Carlo evaluation via block bootstrap resampling of daily returns.

A single realized equity curve is one draw from a noisy process; it can look
good or bad by luck. Instead we resample the observed daily-return series
many times (with overlapping blocks to preserve short-horizon
autocorrelation/volatility clustering) and look at the *distribution* of
outcomes (terminal value, max drawdown, Sharpe) rather than one path.
"""
import numpy as np
import pandas as pd

import config


def block_bootstrap_paths(
    daily_returns: pd.Series,
    n_sims: int = config.MC_N_SIMS,
    block_size: int = config.MC_BLOCK_SIZE,
    horizon: int | None = config.MC_HORIZON_DAYS,
    seed: int = config.RANDOM_SEED,
) -> np.ndarray:
    """Return an (n_sims, horizon) array of bootstrapped daily returns.

    Uses the moving-block bootstrap: repeatedly sample a random contiguous
    block of `block_size` consecutive observed returns (with replacement
    across blocks) and concatenate until the target horizon is reached.
    """
    rng = np.random.default_rng(seed)
    r = daily_returns.dropna().values
    n_obs = len(r)
    horizon = horizon or n_obs
    n_blocks = int(np.ceil(horizon / block_size))
    max_start = n_obs - block_size
    if max_start < 0:
        raise ValueError("block_size larger than available return series")

    paths = np.empty((n_sims, n_blocks * block_size))
    for i in range(n_sims):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        blocks = [r[s : s + block_size] for s in starts]
        paths[i] = np.concatenate(blocks)
    return paths[:, :horizon]


def simulate_outcomes(paths: np.ndarray, periods_per_year: int = 252) -> pd.DataFrame:
    """Summary stats per simulated path: terminal return, max drawdown, sharpe."""
    growth = np.cumprod(1 + paths, axis=1)
    terminal = growth[:, -1] - 1
    running_max = np.maximum.accumulate(growth, axis=1)
    drawdown = growth / running_max - 1
    max_dd = drawdown.min(axis=1)

    n = paths.shape[1]
    ann_return = (1 + terminal) ** (periods_per_year / n) - 1
    ann_vol = paths.std(axis=1) * np.sqrt(periods_per_year)
    sharpe = np.divide(ann_return, ann_vol, out=np.full_like(ann_return, np.nan), where=ann_vol > 0)

    return pd.DataFrame({
        "terminal_return": terminal,
        "annualized_return": ann_return,
        "max_drawdown": max_dd,
        "sharpe": sharpe,
    })


def summarize(outcomes: pd.DataFrame) -> pd.DataFrame:
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    summary = outcomes.describe(percentiles=qs).T
    summary["prob_loss"] = (outcomes["terminal_return"] < 0).mean()
    return summary


def compare_strategy_vs_benchmark(
    strategy_returns: pd.Series,
    benchmark_returns: pd.Series,
    n_sims: int = config.MC_N_SIMS,
    block_size: int = config.MC_BLOCK_SIZE,
) -> dict:
    """Run MC for both return series over the same horizon and compare."""
    horizon = min(len(strategy_returns.dropna()), len(benchmark_returns.dropna()))
    strat_paths = block_bootstrap_paths(strategy_returns, n_sims, block_size, horizon)
    bench_paths = block_bootstrap_paths(benchmark_returns, n_sims, block_size, horizon)

    strat_outcomes = simulate_outcomes(strat_paths)
    bench_outcomes = simulate_outcomes(bench_paths)

    prob_strategy_beats_benchmark = (
        strat_outcomes["terminal_return"].values > bench_outcomes["terminal_return"].values
    ).mean()

    return {
        "strategy_outcomes": strat_outcomes,
        "benchmark_outcomes": bench_outcomes,
        "strategy_summary": summarize(strat_outcomes),
        "benchmark_summary": summarize(bench_outcomes),
        "prob_strategy_beats_benchmark": prob_strategy_beats_benchmark,
    }


def build_distribution_figure(result: dict):
    """Build the two-panel (terminal return, max drawdown) histogram figure."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].hist(result["strategy_outcomes"]["terminal_return"], bins=60, alpha=0.6, label="Strategy")
    axes[0].hist(result["benchmark_outcomes"]["terminal_return"], bins=60, alpha=0.6, label="Buy & Hold")
    axes[0].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set_title("Distribution of terminal returns\n(block-bootstrap Monte Carlo)")
    axes[0].set_xlabel("Total return over horizon")
    axes[0].legend()

    axes[1].hist(result["strategy_outcomes"]["max_drawdown"], bins=60, alpha=0.6, label="Strategy")
    axes[1].hist(result["benchmark_outcomes"]["max_drawdown"], bins=60, alpha=0.6, label="Buy & Hold")
    axes[1].set_title("Distribution of max drawdown")
    axes[1].set_xlabel("Max drawdown")
    axes[1].legend()

    fig.tight_layout()
    return fig


def plot_results(result: dict, out_path: str = "cache/monte_carlo.png"):
    fig = build_distribution_figure(result)
    fig.savefig(out_path, dpi=150)
    print(f"[monte_carlo] saved plot to {out_path}")


if __name__ == "__main__":
    import backtest
    import data
    import features
    import model as model_mod

    tickers = data.get_sp500_tickers()
    prices = data.download_prices(tickers, config.START_DATE, config.END_DATE)
    panel = features.build_feature_panel(prices[prices["ticker"] != config.BENCHMARK])
    train, test = model_mod.split_train_test(panel)
    rf = model_mod.train_model(train)
    preds = model_mod.predict(rf, test)

    strat = backtest.daily_long_short_returns(preds)
    bench_ret = backtest.buy_and_hold_benchmark(prices, start=strat.index.min())

    result = compare_strategy_vs_benchmark(strat["net_ret"], bench_ret)
    print("Strategy MC summary:\n", result["strategy_summary"])
    print("\nBenchmark MC summary:\n", result["benchmark_summary"])
    print(f"\nP(strategy beats buy & hold over horizon): {result['prob_strategy_beats_benchmark']:.3f}")

    plot_results(result)
