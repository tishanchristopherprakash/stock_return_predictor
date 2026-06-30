"""End-to-end pipeline: data -> features -> model -> backtest -> Monte Carlo.

Usage:
    venv/bin/python main.py [--n-tickers 50] [--no-plot]
"""
import argparse

import backtest
import config
import data
import features
import model as model_mod
import monte_carlo


def run(n_tickers: int | None, make_plot: bool) -> None:
    print(f"=== 1. Universe & data (n_tickers={n_tickers or 'ALL S&P 500'}) ===")
    tickers = data.get_sp500_tickers(n_tickers)
    prices = data.download_prices(tickers, config.START_DATE, config.END_DATE)
    print(f"Downloaded {len(prices)} rows across {prices['ticker'].nunique()} tickers "
          f"(incl. benchmark {config.BENCHMARK})")

    print("\n=== 2. Feature engineering ===")
    panel = features.build_feature_panel(prices[prices["ticker"] != config.BENCHMARK])
    print(f"Feature panel: {len(panel)} rows, {panel['ticker'].nunique()} tickers, "
          f"{len(features.FEATURE_COLUMNS)} features")

    print("\n=== 3. Train/test split & model ===")
    train, test = model_mod.split_train_test(panel)
    print(f"Train: {len(train)} rows ({train['date'].min().date()} - {train['date'].max().date()})")
    print(f"Test:  {len(test)} rows ({test['date'].min().date()} - {test['date'].max().date()})")
    rf = model_mod.train_model(train)
    preds = model_mod.predict(rf, test)
    metrics = model_mod.evaluate(preds)
    print("Model metrics on test set:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    print("\n=== 4. Backtest: long/short vs buy & hold ===")
    strat = backtest.daily_long_short_returns(preds)
    bench_ret = backtest.buy_and_hold_benchmark(prices, start=strat.index.min())

    strat_perf = backtest.performance_summary(strat["net_ret"])
    bench_perf = backtest.performance_summary(bench_ret)
    print(f"Strategy (net of {config.TRANSACTION_COST_BPS}bps/day costs):")
    for k, v in strat_perf.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    print(f"Buy & hold ({config.BENCHMARK}):")
    for k, v in bench_perf.items():
        print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    if make_plot:
        import matplotlib.pyplot as plt

        strat_curve = backtest.equity_curve(strat["net_ret"])
        bench_curve = backtest.equity_curve(bench_ret.reindex(strat_curve.index).fillna(0))
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(strat_curve.index, strat_curve.values, label="Long/Short strategy")
        ax.plot(bench_curve.index, bench_curve.values, label=f"Buy & hold ({config.BENCHMARK})")
        ax.set_title("Realized equity curve: strategy vs buy & hold")
        ax.legend()
        fig.tight_layout()
        fig.savefig(config.CACHE_DIR / "equity_curve.png", dpi=150)
        print(f"Saved equity curve plot to {config.CACHE_DIR / 'equity_curve.png'}")

    print("\n=== 5. Monte Carlo (block bootstrap) evaluation ===")
    mc_result = monte_carlo.compare_strategy_vs_benchmark(strat["net_ret"], bench_ret)
    print("Strategy outcome distribution (terminal_return, annualized_return, max_drawdown, sharpe):")
    print(mc_result["strategy_summary"][["mean", "std", "5%", "50%", "95%", "prob_loss"]])
    print("\nBenchmark outcome distribution:")
    print(mc_result["benchmark_summary"][["mean", "std", "5%", "50%", "95%", "prob_loss"]])
    print(f"\nP(strategy total return > buy & hold total return): "
          f"{mc_result['prob_strategy_beats_benchmark']:.3f}")

    if make_plot:
        monte_carlo.plot_results(mc_result, out_path=str(config.CACHE_DIR / "monte_carlo.png"))

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stock return predictor pipeline")
    parser.add_argument("--n-tickers", type=int, default=config.N_TICKERS,
                         help="Number of S&P 500 tickers to use (default from config.py). "
                              "Pass 0 for the full S&P 500 list.")
    parser.add_argument("--no-plot", action="store_true", help="Skip saving plots")
    args = parser.parse_args()

    n = None if args.n_tickers in (0, None) else args.n_tickers
    run(n_tickers=n, make_plot=not args.no_plot)
