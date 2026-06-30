"""Train a pooled Random Forest to predict next-day return, walk-forward.

A single chronological split (config.TRAIN_END / config.TEST_START) is used
rather than k-fold CV, since shuffling time-series rows across folds would
leak future information into training.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

import config
from features import FEATURE_COLUMNS


def split_train_test(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = panel[panel["date"] <= config.TRAIN_END]
    test = panel[panel["date"] >= config.TEST_START]
    return train, test


def train_model(train: pd.DataFrame) -> RandomForestRegressor:
    X = train[FEATURE_COLUMNS].values
    y = train["target_next_ret"].values
    model = RandomForestRegressor(**config.RF_PARAMS)
    model.fit(X, y)
    return model


def predict(model: RandomForestRegressor, df: pd.DataFrame) -> pd.DataFrame:
    out = df[["date", "ticker", "target_next_ret"]].copy()
    out["pred_ret"] = model.predict(df[FEATURE_COLUMNS].values)
    return out


def evaluate(preds: pd.DataFrame) -> dict:
    y_true = preds["target_next_ret"].values
    y_pred = preds["pred_ret"].values
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    ic = np.corrcoef(y_true, y_pred)[0, 1]  # information coefficient
    # Daily cross-sectional rank IC, the more standard metric for this kind
    # of pooled stock-ranking model.
    daily_ic = preds.groupby("date").apply(
        lambda d: d["target_next_ret"].corr(d["pred_ret"], method="spearman")
        if len(d) > 1 else np.nan
    )
    return {
        "mae": mae,
        "r2": r2,
        "pearson_ic": ic,
        "mean_daily_rank_ic": daily_ic.mean(),
        "pct_days_positive_rank_ic": (daily_ic > 0).mean(),
    }


if __name__ == "__main__":
    import data
    import features

    tickers = data.get_sp500_tickers()
    prices = data.download_prices(tickers, config.START_DATE, config.END_DATE)
    panel = features.build_feature_panel(prices[prices["ticker"] != config.BENCHMARK])

    train, test = split_train_test(panel)
    print(f"Train rows: {len(train)} ({train['date'].min().date()} - {train['date'].max().date()})")
    print(f"Test rows:  {len(test)} ({test['date'].min().date()} - {test['date'].max().date()})")

    model = train_model(train)
    preds = predict(model, test)
    metrics = evaluate(preds)
    print("Test metrics:", metrics)

    importances = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS).sort_values(ascending=False)
    print("\nFeature importances:")
    print(importances)
