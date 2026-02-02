from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except Exception:  # pragma: no cover
    yf = None


@dataclass(frozen=True)
class Panel:
    prices: pd.DataFrame
    rets: pd.DataFrame

def _to_bday_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    df = df.sort_index().asfreq("B")
    return df

def _download_series(ticker: str, start: str, end: str, price_field: str) -> pd.Series:
    if yf is None:
        raise ImportError("yfinance not available. Install it or use local CSVs.")
    px = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
    if price_field not in px.columns:
        raise ValueError(f"'{price_field}' missing for {ticker}. Columns: {list(px.columns)}")
    s = px[price_field].copy()
    s.index = pd.to_datetime(s.index)
    return s

def load_prices_yahoo(
    tickers: Dict[str, str],
    start: str,
    end: str,
    price_field: str = "Adj Close",
    cache_dir: str = "data/raw_cache",
) -> Panel:
    os.makedirs(cache_dir, exist_ok=True)
    series = []
    for asset, ticker in tickers.items():
        cache_path = os.path.join(cache_dir, f"{asset}.csv")
        if os.path.exists(cache_path):
            s = pd.read_csv(cache_path, index_col=0, parse_dates=True).iloc[:, 0]
        else:
            s = _download_series(ticker, start, end, price_field)
            s.to_csv(cache_path, header=True)
        s = s.rename(asset)
        series.append(s)

    prices = pd.concat(series, axis=1)
    prices = _to_bday_index(prices)

    # align timestamps across assets + handle missing values
    prices = prices.ffill(limit=5).dropna()

    rets = prices.pct_change().fillna(0.0)
    return Panel(prices=prices, rets=rets)

def load_prices_csvs(
    asset_to_csv: Dict[str, str],
    date_col: str = "Date",
    price_col: str = "Adj Close",
) -> Panel:
    series = []
    for asset, path in asset_to_csv.items():
        df = pd.read_csv(path)
        if date_col not in df.columns or price_col not in df.columns:
            raise ValueError(f"{path} must contain '{date_col}' and '{price_col}'")
        s = pd.Series(df[price_col].values, index=pd.to_datetime(df[date_col]), name=asset)
        series.append(s)

    prices = pd.concat(series, axis=1)
    prices = _to_bday_index(prices).ffill(limit=5).dropna()
    rets = prices.pct_change().fillna(0.0)
    return Panel(prices=prices, rets=rets)
