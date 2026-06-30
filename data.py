"""Pull ticker universe and historical OHLCV data, with on-disk caching."""
import io
import time

import pandas as pd
import requests
import yfinance as yf

import config

SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def get_sp500_tickers(n: int | None = config.N_TICKERS) -> list[str]:
    """Scrape the current S&P 500 constituent list from Wikipedia.

    Falls back to a small hardcoded list if the network/scrape fails, so the
    pipeline can still run offline-ish for demos.
    """
    cache_file = config.CACHE_DIR / "sp500_tickers.csv"
    try:
        if cache_file.exists():
            tickers = pd.read_csv(cache_file)["ticker"].tolist()
        else:
            headers = {"User-Agent": "Mozilla/5.0"}
            resp = requests.get(SP500_WIKI_URL, headers=headers, timeout=20)
            resp.raise_for_status()
            tables = pd.read_html(io.StringIO(resp.text))
            df = tables[0]
            tickers = df["Symbol"].str.replace(".", "-", regex=False).tolist()
            pd.DataFrame({"ticker": tickers}).to_csv(cache_file, index=False)
    except Exception as e:
        print(f"[data] Wikipedia scrape failed ({e}); using fallback list.")
        tickers = [
            "AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "BRK-B", "JPM",
            "JNJ", "V", "PG", "UNH", "HD", "MA", "DIS", "BAC", "XOM", "PFE",
            "KO", "PEP", "CSCO", "ABBV", "CMCSA", "ADBE", "CRM", "NFLX",
            "INTC", "T", "VZ", "MRK",
        ]

    if n is not None:
        tickers = tickers[:n]
    return tickers


def download_prices(tickers: list[str], start: str, end: str | None) -> pd.DataFrame:
    """Download adjusted OHLCV for all tickers, return a long-format DataFrame.

    Columns: date, ticker, open, high, low, close, volume
    """
    wanted = sorted(set(tickers) | {config.BENCHMARK})
    cache_file = config.CACHE_DIR / "prices.parquet"
    if cache_file.exists():
        cached = pd.read_parquet(cache_file)
        cached_tickers = set(cached["ticker"].unique())
        if set(wanted) <= cached_tickers:
            return cached[cached["ticker"].isin(wanted)].copy()

    all_tickers = wanted
    frames = []
    batch_size = 20
    for i in range(0, len(all_tickers), batch_size):
        batch = all_tickers[i : i + batch_size]
        print(f"[data] downloading {i + 1}-{i + len(batch)} of {len(all_tickers)}: {batch}")
        try:
            raw = yf.download(
                batch, start=start, end=end, auto_adjust=True,
                group_by="ticker", progress=False, threads=True,
            )
        except Exception as e:
            print(f"[data] batch failed ({e}), retrying individually")
            raw = None

        if raw is None or raw.empty:
            for t in batch:
                try:
                    single = yf.download(t, start=start, end=end, auto_adjust=True, progress=False)
                    if single.empty:
                        continue
                    single = single.rename(columns=str.lower)
                    single["ticker"] = t
                    single = single.reset_index().rename(columns={"Date": "date"})
                    frames.append(single[["date", "ticker", "open", "high", "low", "close", "volume"]])
                except Exception as e2:
                    print(f"[data] skipping {t}: {e2}")
            continue

        for t in batch:
            try:
                sub = raw[t].rename(columns=str.lower).dropna(how="all")
                if sub.empty:
                    continue
                sub = sub.reset_index().rename(columns={"Date": "date"})
                sub["ticker"] = t
                frames.append(sub[["date", "ticker", "open", "high", "low", "close", "volume"]])
            except KeyError:
                print(f"[data] no data for {t}")
        time.sleep(0.5)

    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"]).dt.tz_localize(None)
    out = out.sort_values(["ticker", "date"]).reset_index(drop=True)
    out.to_parquet(cache_file, index=False)
    return out[out["ticker"].isin(wanted)].copy()


if __name__ == "__main__":
    tks = get_sp500_tickers()
    print(f"Universe: {len(tks)} tickers")
    prices = download_prices(tks, config.START_DATE, config.END_DATE)
    print(prices.tail())
    print(f"Rows: {len(prices)}, tickers with data: {prices['ticker'].nunique()}")
