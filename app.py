"""Streamlit UI for the stock return predictor pipeline.

Run with:
    ./venv/bin/streamlit run app.py
"""
import datetime as dt

import pandas as pd
import streamlit as st

import backtest
import config
import data
import features
import model as model_mod
import monte_carlo

st.set_page_config(page_title="Stock Return Predictor", layout="wide")


@st.cache_data(show_spinner=False)
def cached_tickers(n_tickers: int | None) -> list[str]:
    return data.get_sp500_tickers(n_tickers)


@st.cache_data(show_spinner=False)
def cached_prices(tickers: tuple[str, ...], start: str, end: str | None) -> pd.DataFrame:
    return data.download_prices(list(tickers), start, end)


@st.cache_data(show_spinner=False)
def cached_feature_panel(prices: pd.DataFrame) -> pd.DataFrame:
    return features.build_feature_panel(prices[prices["ticker"] != config.BENCHMARK])


st.title("Stock Return Predictor")
st.caption(
    "Random Forest next-day return prediction, long/short backtest vs buy & hold, "
    "and Monte Carlo (block bootstrap) robustness check."
)

with st.sidebar:
    st.header("Universe & data")
    n_tickers = st.slider("Number of S&P 500 tickers", 10, 200, config.N_TICKERS, step=10)
    date_range = st.date_input(
        "Price history window",
        value=(dt.date.fromisoformat(config.START_DATE), dt.date.today()),
    )
    start_date, end_date = date_range if len(date_range) == 2 else (date_range[0], dt.date.today())

    st.header("Train / test split")
    split_date = st.date_input(
        "Train ends / test starts at",
        value=dt.date.fromisoformat(config.TRAIN_END),
        min_value=start_date,
        max_value=end_date,
    )

    st.header("Random Forest")
    n_estimators = st.slider("n_estimators", 50, 800, config.RF_PARAMS["n_estimators"], step=50)
    max_depth = st.slider("max_depth", 2, 20, config.RF_PARAMS["max_depth"])
    min_samples_leaf = st.slider("min_samples_leaf", 5, 200, config.RF_PARAMS["min_samples_leaf"], step=5)

    st.header("Long/short strategy")
    long_q = st.slider("Long quantile (top X%)", 0.5, 0.95, config.LONG_QUANTILE, step=0.05)
    short_q = st.slider("Short quantile (bottom X%)", 0.05, 0.5, config.SHORT_QUANTILE, step=0.05)
    tcost_bps = st.number_input("Transaction cost (bps/day)", 0.0, 50.0, float(config.TRANSACTION_COST_BPS))

    st.header("Monte Carlo")
    mc_sims = st.slider("Number of simulations", 500, 10000, config.MC_N_SIMS, step=500)
    mc_block = st.slider("Block size (days)", 1, 40, config.MC_BLOCK_SIZE)

    st.divider()
    force_redownload = st.checkbox("Force re-download price data (ignore cache)", value=False)
    run_clicked = st.button("Run pipeline", type="primary", width="stretch")

if "result" not in st.session_state:
    st.session_state["result"] = None

if run_clicked:
    if short_q >= long_q:
        st.error("Short quantile must be lower than long quantile.")
        st.stop()

    if force_redownload:
        cache_file = config.CACHE_DIR / "prices.parquet"
        if cache_file.exists():
            cache_file.unlink()
        cached_prices.clear()

    # Push UI-controlled knobs into config so the pipeline functions (which
    # read config.* at call time) pick them up without needing every
    # function signature reworked.
    config.TRAIN_END = split_date.isoformat()
    config.TEST_START = (split_date + dt.timedelta(days=1)).isoformat()
    config.RF_PARAMS = dict(
        n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
        max_features="sqrt", n_jobs=-1, random_state=42,
    )
    config.LONG_QUANTILE = long_q
    config.SHORT_QUANTILE = short_q
    config.TRANSACTION_COST_BPS = tcost_bps

    progress = st.status("Running pipeline...", expanded=True)
    try:
        progress.write("Fetching ticker universe & price history...")
        tickers = cached_tickers(n_tickers)
        prices = cached_prices(tuple(tickers), start_date.isoformat(), end_date.isoformat())
        progress.write(f"Loaded {len(prices):,} rows across {prices['ticker'].nunique()} tickers.")

        progress.write("Engineering features...")
        panel = cached_feature_panel(prices)
        progress.write(f"Feature panel: {len(panel):,} rows, {len(features.FEATURE_COLUMNS)} features.")

        progress.write("Splitting train/test and training Random Forest...")
        train, test = model_mod.split_train_test(panel)
        if len(train) == 0 or len(test) == 0:
            progress.update(label="Failed: empty train or test set", state="error")
            st.error("Train or test set is empty — adjust the date range or split date.")
            st.stop()
        rf = model_mod.train_model(train)
        preds = model_mod.predict(rf, test)
        metrics = model_mod.evaluate(preds)
        progress.write(f"Trained on {len(train):,} rows, evaluated on {len(test):,} rows.")

        progress.write("Backtesting long/short strategy vs buy & hold...")
        strat = backtest.daily_long_short_returns(preds)
        if len(strat) == 0:
            progress.update(label="Failed: no tradeable days", state="error")
            st.error("No days had enough names on both sides — widen the universe or quantiles.")
            st.stop()
        bench_ret = backtest.buy_and_hold_benchmark(prices, start=strat.index.min())
        strat_perf = backtest.performance_summary(strat["net_ret"])
        bench_perf = backtest.performance_summary(bench_ret)

        progress.write("Running Monte Carlo block-bootstrap resampling...")
        mc_result = monte_carlo.compare_strategy_vs_benchmark(
            strat["net_ret"], bench_ret, n_sims=mc_sims, block_size=mc_block,
        )

        progress.update(label="Done.", state="complete")

        st.session_state["result"] = dict(
            tickers=tickers, prices=prices, panel=panel, rf=rf, preds=preds, metrics=metrics,
            strat=strat, bench_ret=bench_ret, strat_perf=strat_perf, bench_perf=bench_perf,
            mc_result=mc_result,
        )
    except Exception as e:
        progress.update(label=f"Failed: {e}", state="error")
        st.exception(e)
        st.stop()

result = st.session_state["result"]
if result is None:
    st.info("Configure parameters in the sidebar and click **Run pipeline** to get started.")
    st.stop()

tab_overview, tab_equity, tab_features, tab_mc = st.tabs(
    ["Overview", "Equity curve", "Feature importance", "Monte Carlo"]
)

with tab_overview:
    st.subheader("Model quality (test set)")
    m = result["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mean daily rank IC", f"{m['mean_daily_rank_ic']:.4f}")
    c2.metric("% days positive rank IC", f"{m['pct_days_positive_rank_ic']:.1%}")
    c3.metric("Pearson IC", f"{m['pearson_ic']:.4f}")
    c4.metric("MAE", f"{m['mae']:.4f}")

    st.subheader("Backtest performance")
    perf_df = pd.DataFrame({"Strategy (net of costs)": result["strat_perf"], "Buy & hold": result["bench_perf"]}).T
    st.dataframe(perf_df.style.format("{:.4f}"), width="stretch")

    st.caption(
        f"Universe: {len(result['tickers'])} tickers · "
        f"Test window: {result['strat'].index.min().date()} to {result['strat'].index.max().date()} · "
        f"{len(result['strat'])} tradeable days"
    )

with tab_equity:
    strat_curve = backtest.equity_curve(result["strat"]["net_ret"])
    bench_curve = backtest.equity_curve(result["bench_ret"].reindex(strat_curve.index).fillna(0))
    curve_df = pd.DataFrame({"Long/Short strategy": strat_curve, f"Buy & hold ({config.BENCHMARK})": bench_curve})
    st.line_chart(curve_df)

    dd = strat_curve / strat_curve.cummax() - 1
    st.caption("Strategy drawdown")
    st.line_chart(dd.rename("drawdown"))

with tab_features:
    importances = pd.Series(result["rf"].feature_importances_, index=features.FEATURE_COLUMNS)
    importances = importances.sort_values(ascending=True)
    st.bar_chart(importances)

with tab_mc:
    mc = result["mc_result"]
    st.metric("P(strategy total return > buy & hold)", f"{mc['prob_strategy_beats_benchmark']:.1%}")

    fig = monte_carlo.build_distribution_figure(mc)
    st.pyplot(fig)

    c1, c2 = st.columns(2)
    with c1:
        st.caption("Strategy outcome distribution")
        st.dataframe(mc["strategy_summary"][["mean", "std", "5%", "50%", "95%", "prob_loss"]].style.format("{:.4f}"))
    with c2:
        st.caption("Buy & hold outcome distribution")
        st.dataframe(mc["benchmark_summary"][["mean", "std", "5%", "50%", "95%", "prob_loss"]].style.format("{:.4f}"))
