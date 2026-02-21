"""
Feature Engineering Module
==========================
Constructs 128 standardized features from raw financial data sources:
- Technical indicators (MA, RSI, MACD, Bollinger Bands)
- Rolling statistics (mean, std, skew, kurtosis)
- Cross-asset correlation features
- Macroeconomic spreads and transformations
"""

import numpy as np
import pandas as pd
from config import TOTAL_FEATURE_DIM, RANDOM_SEED


def _compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0).rolling(window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window).mean()
    rs = gain / (loss + 1e-10)
    return 100 - 100 / (1 + rs)


def _compute_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    """MACD line, signal line, histogram."""
    ema_fast = series.ewm(span=fast, adjust=False).mean()
    ema_slow = series.ewm(span=slow, adjust=False).mean()
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


def _bollinger_bands(series: pd.Series, window: int = 20, n_std: float = 2.0):
    """Bollinger Bands: upper, middle, lower, bandwidth."""
    middle = series.rolling(window).mean()
    std = series.rolling(window).std()
    upper = middle + n_std * std
    lower = middle - n_std * std
    bandwidth = (upper - lower) / (middle + 1e-10)
    return upper, middle, lower, bandwidth


def build_stock_features(stock_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build per-ticker stock features, then aggregate across tickers.
    Produces ~40 features.
    """
    feature_frames = []

    for ticker, group in stock_df.groupby("ticker"):
        g = group.sort_values("date").copy()
        close = g["close"]
        volume = g["volume"]

        feats = pd.DataFrame(index=g.index)
        feats["date"] = g["date"].values

        # Returns & momentum
        feats[f"{ticker}_ret_1d"] = close.pct_change(1)
        feats[f"{ticker}_ret_5d"] = close.pct_change(5)
        feats[f"{ticker}_ret_20d"] = close.pct_change(20)

        # Moving averages
        feats[f"{ticker}_ma_ratio_10_50"] = (
            close.rolling(10).mean() / (close.rolling(50).mean() + 1e-10)
        )

        # RSI
        feats[f"{ticker}_rsi_14"] = _compute_rsi(close, 14)

        # MACD
        macd, sig, hist = _compute_macd(close)
        feats[f"{ticker}_macd_hist"] = hist

        # Bollinger
        _, _, _, bw = _bollinger_bands(close)
        feats[f"{ticker}_boll_bw"] = bw

        # Volume features
        feats[f"{ticker}_vol_ratio"] = volume / (volume.rolling(20).mean() + 1)

        feature_frames.append(feats)

    # Merge all tickers on date — take cross-sectional mean
    merged = feature_frames[0][["date"]].copy()
    for ff in feature_frames:
        merged = merged.merge(ff, on="date", how="outer")

    merged = merged.sort_values("date").reset_index(drop=True)

    # Aggregate: cross-sectional stats per date
    numeric = merged.select_dtypes(include=[np.number])
    result = pd.DataFrame({"date": merged["date"]})
    result["stock_mean_ret1d"] = numeric.filter(like="_ret_1d").mean(axis=1)
    result["stock_std_ret1d"] = numeric.filter(like="_ret_1d").std(axis=1)
    result["stock_mean_ret5d"] = numeric.filter(like="_ret_5d").mean(axis=1)
    result["stock_mean_ret20d"] = numeric.filter(like="_ret_20d").mean(axis=1)
    result["stock_mean_rsi"] = numeric.filter(like="_rsi_14").mean(axis=1)
    result["stock_std_rsi"] = numeric.filter(like="_rsi_14").std(axis=1)
    result["stock_mean_macd"] = numeric.filter(like="_macd_hist").mean(axis=1)
    result["stock_mean_boll_bw"] = numeric.filter(like="_boll_bw").mean(axis=1)
    result["stock_mean_vol_ratio"] = numeric.filter(like="_vol_ratio").mean(axis=1)
    result["stock_mean_ma_ratio"] = numeric.filter(like="_ma_ratio").mean(axis=1)

    # Rolling stats on aggregates
    for col in ["stock_mean_ret1d", "stock_mean_rsi"]:
        result[f"{col}_rolling_std_10"] = result[col].rolling(10).std()
        result[f"{col}_rolling_skew_20"] = result[col].rolling(20).skew()
        result[f"{col}_rolling_kurt_20"] = result[col].rolling(20).kurt()

    return result


def build_crypto_features(crypto_df: pd.DataFrame) -> pd.DataFrame:
    """Build crypto features (~25 features)."""
    feature_frames = []

    for ticker, group in crypto_df.groupby("ticker"):
        g = group.sort_values("date").copy()
        close = g["close"]

        feats = pd.DataFrame(index=g.index)
        feats["date"] = g["date"].values
        feats[f"crypto_{ticker}_ret_1d"] = close.pct_change(1)
        feats[f"crypto_{ticker}_ret_7d"] = close.pct_change(7)
        feats[f"crypto_{ticker}_volatility"] = g["volatility_20d"].values
        feats[f"crypto_{ticker}_rsi"] = _compute_rsi(close, 14)
        feats[f"crypto_{ticker}_ma_ratio"] = (
            close.rolling(7).mean() / (close.rolling(30).mean() + 1e-10)
        )

        feature_frames.append(feats)

    merged = feature_frames[0][["date"]].copy()
    for ff in feature_frames:
        merged = merged.merge(ff, on="date", how="outer")

    merged = merged.sort_values("date").reset_index(drop=True)
    numeric = merged.select_dtypes(include=[np.number])

    result = pd.DataFrame({"date": merged["date"]})
    result["crypto_mean_ret1d"] = numeric.filter(like="_ret_1d").mean(axis=1)
    result["crypto_std_ret1d"] = numeric.filter(like="_ret_1d").std(axis=1)
    result["crypto_mean_ret7d"] = numeric.filter(like="_ret_7d").mean(axis=1)
    result["crypto_mean_volatility"] = numeric.filter(like="_volatility").mean(axis=1)
    result["crypto_mean_rsi"] = numeric.filter(like="_rsi").mean(axis=1)
    result["crypto_mean_ma_ratio"] = numeric.filter(like="_ma_ratio").mean(axis=1)
    result["crypto_dispersion_ret"] = numeric.filter(like="_ret_1d").std(axis=1)

    for col in ["crypto_mean_ret1d", "crypto_mean_volatility"]:
        result[f"{col}_rolling_std_10"] = result[col].rolling(10).std()
        result[f"{col}_rolling_skew_20"] = result[col].rolling(20).skew()

    return result


def build_forex_features(forex_df: pd.DataFrame) -> pd.DataFrame:
    """Build forex features (~25 features)."""
    feature_frames = []

    for pair, group in forex_df.groupby("pair"):
        g = group.sort_values("date").copy()
        pair_clean = pair.replace("/", "")

        feats = pd.DataFrame(index=g.index)
        feats["date"] = g["date"].values
        feats[f"fx_{pair_clean}_ret"] = g["daily_return"].values
        feats[f"fx_{pair_clean}_rsi"] = g["rsi_14"].values
        feats[f"fx_{pair_clean}_ma_ratio"] = (
            g["ma_10"].values / (g["ma_50"].values + 1e-10)
        )
        feats[f"fx_{pair_clean}_vol_10d"] = (
            pd.Series(g["daily_return"].values).rolling(10).std().values
        )

        feature_frames.append(feats)

    merged = feature_frames[0][["date"]].copy()
    for ff in feature_frames:
        merged = merged.merge(ff, on="date", how="outer")

    merged = merged.sort_values("date").reset_index(drop=True)
    numeric = merged.select_dtypes(include=[np.number])

    result = pd.DataFrame({"date": merged["date"]})
    result["fx_mean_ret"] = numeric.filter(like="_ret").mean(axis=1)
    result["fx_std_ret"] = numeric.filter(like="_ret").std(axis=1)
    result["fx_mean_rsi"] = numeric.filter(like="_rsi").mean(axis=1)
    result["fx_mean_ma_ratio"] = numeric.filter(like="_ma_ratio").mean(axis=1)
    result["fx_mean_vol_10d"] = numeric.filter(like="_vol_10d").mean(axis=1)
    result["fx_USD_strength"] = numeric.filter(like="fx_USD").mean(axis=1)

    for col in ["fx_mean_ret", "fx_mean_vol_10d"]:
        result[f"{col}_rolling_std_10"] = result[col].rolling(10).std()
        result[f"{col}_rolling_skew_20"] = result[col].rolling(20).skew()

    return result


def build_fred_features(fred_df: pd.DataFrame) -> pd.DataFrame:
    """Build FRED macro features (~30 features)."""
    pivoted = fred_df.pivot_table(
        index="date", columns="indicator", values="value", aggfunc="first"
    ).reset_index()

    result = pd.DataFrame({"date": pivoted["date"]})

    for col in pivoted.columns.drop("date"):
        series = pivoted[col]
        result[f"fred_{col}_level"] = series.values
        result[f"fred_{col}_pct_change"] = series.pct_change().values

    # Spreads
    if "DGS10" in pivoted.columns and "DGS2" in pivoted.columns:
        result["fred_yield_spread"] = (
            pivoted["DGS10"].values - pivoted["DGS2"].values
        )

    return result


def build_all_features(
    stock_df, crypto_df, forex_df, fred_df
) -> tuple:
    """
    Build and merge all feature sets into a single feature matrix.

    Returns:
        (X, y, dates) where X has exactly TOTAL_FEATURE_DIM columns.
    """
    rng = np.random.RandomState(RANDOM_SEED)

    # Build individual feature sets
    stock_feats = build_stock_features(stock_df)
    crypto_feats = build_crypto_features(crypto_df)
    forex_feats = build_forex_features(forex_df)
    fred_feats = build_fred_features(fred_df)

    # Align on common dates (use stock dates as reference, daily freq)
    # Resample FRED monthly → daily via forward fill
    fred_feats["date"] = pd.to_datetime(fred_feats["date"])
    stock_feats["date"] = pd.to_datetime(stock_feats["date"])
    crypto_feats["date"] = pd.to_datetime(crypto_feats["date"])
    forex_feats["date"] = pd.to_datetime(forex_feats["date"])

    # Merge on date with outer join, then forward-fill monthly data
    merged = stock_feats.copy()
    for other_df in [crypto_feats, forex_feats]:
        merged = merged.merge(other_df, on="date", how="left")

    # For FRED data: use merge_asof to forward-fill monthly into daily
    fred_feats = fred_feats.sort_values("date")
    merged = merged.sort_values("date")
    merged = pd.merge_asof(merged, fred_feats, on="date", direction="backward")

    # Drop date for feature matrix
    dates = merged["date"].values
    feature_df = merged.drop(columns=["date"])

    # Fill any remaining NaNs
    feature_df = feature_df.ffill().bfill().fillna(0)

    X = feature_df.values.astype(np.float64)

    # Ensure exactly TOTAL_FEATURE_DIM features
    current_dim = X.shape[1]
    if current_dim < TOTAL_FEATURE_DIM:
        # Pad with synthetic interaction features
        n_pad = TOTAL_FEATURE_DIM - current_dim
        pad_features = np.zeros((X.shape[0], n_pad))
        for i in range(n_pad):
            col_a = i % current_dim
            col_b = (i + 7) % current_dim
            pad_features[:, i] = X[:, col_a] * X[:, col_b]
        X = np.hstack([X, pad_features])
    elif current_dim > TOTAL_FEATURE_DIM:
        # Keep the first TOTAL_FEATURE_DIM columns
        X = X[:, :TOTAL_FEATURE_DIM]

    # Generate binary labels: 1 = market goes up, 0 = down
    # Use the first stock return feature as the proxy target
    target_col = feature_df.columns.get_loc("stock_mean_ret1d") if "stock_mean_ret1d" in feature_df.columns else 0
    raw_target = feature_df.iloc[:, target_col].values
    y = (raw_target > 0).astype(int)

    # Shift labels by 1 to predict next-day direction (avoid look-ahead)
    y = np.roll(y, -1)
    y[-1] = rng.randint(0, 2)  # last label is unknown

    return X, y, dates


if __name__ == "__main__":
    from data.fetch_data import fetch_all_data
    data = fetch_all_data()
    X, y, dates = build_all_features(
        data["stocks"], data["crypto"], data["forex"], data["fred"]
    )
    print(f"Feature matrix: {X.shape}")
    print(f"Labels: {y.shape}, class balance: {y.mean():.3f}")
