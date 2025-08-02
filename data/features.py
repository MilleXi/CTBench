import numpy as np
import pandas as pd
from typing import Dict, Union, List
from data.price_data_manager import PriceDataManager
import time
import math
import datetime
from typing import Dict, Union, List

def extract_hourly_features(
    m: PriceDataManager, 
    symbol: str, 
    ts: int
) -> Dict[str, Union[float, List[float]]]:
    """
    Extract various features for `symbol` at time `ts`.
    
    Windows for MA, returns, volatility: 72h, 24h, 8h, 1h
    Volume-based features for both base volume and quote volume over 72, 24, 8, 1 hours.
    num_trades mean over 72, 24, 8, 1 hours.
    taker_buy_quote_volume sum over 72, 24, 8, 1 hours.

    Returns a dict of features. For example:
    {
        "ma": [ma72, ma24, ma8, ma1],
        "returns": [ret72, ret24, ret8, ret1],
        "volatility": [vol72, vol24, vol8, vol1],
        "volume": [vol72, vol24, vol8, vol1],
        "quote_volume": [qvol72, qvol24, qvol8, qvol1],
        "num_trades": [trades72_mean, trades24_mean, trades8_mean, trades1_mean],
        "taker_buy_quote_volume": [tbqv72, tbqv24, tbqv8, tbqv1],
        "rsi14": rsi14,
        "bollinger20": [bb_lower, bb_mid, bb_upper],
    }
    """
    # Fetch 72 hours of data (largest window)
    from_ts = ts - 72 * 3600
    df = m.get_data_in_range(symbol, from_ts, ts, as_dataframe=True)
    
    if df is None or df.empty:
        # If no data, return an empty (or None-filled) feature dict
        return {}

    # Sort by timestamp (just to be safe)
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)

    # -- Windows we will compute for some features:
    windows = [72, 24, 8, 1]

    # ========== 1) Moving Averages ========== 
    ma_list = []
    for w in windows:
        ma_list.append(_rolling_mean(df["close"], window=w))

    # ========== 2) Simple Returns ==========
    ret_list = []
    for w in windows:
        ret_list.append(_window_return(df["close"], window=w))

    # ========== 3) Rolling Volatility ==========
    vol_list = []
    for w in windows[:-1]: # Skip the 1-hour window for volatility
        vol_list.append(_rolling_volatility(df["close"], window=w))

    # ========== 4) RSI (14-hour) ==========
    rsi14 = _rsi(df["close"], period=14)

    # ========== 5) Bollinger Bands (20-hour) ==========
    boll_mid = _rolling_mean(df["close"], window=20)
    boll_std20 = _rolling_std(df["close"], window=20)
    if boll_mid is not None and boll_std20 is not None:
        boll_upper = boll_mid + 2 * boll_std20
        boll_lower = boll_mid - 2 * boll_std20
    else:
        boll_upper, boll_lower = None, None

    # ========== 6) Volume (base) and Quote Volume (sums) over 72, 24, 8, 1 hours ==========
    volume_list = []
    quote_volume_list = []
    for w in windows:
        volume_list.append(_sum_last_n_bars(df["volume"], n=w))
        quote_volume_list.append(_sum_last_n_bars(df["quote_asset_volume"], n=w))

    # ========== 7) num_trades (mean over 72, 24, 8, 1 hours) ==========
    trades_mean_list = []
    for w in windows:
        trades_mean_list.append(_mean_last_n_bars(df["number_of_trades"], n=w))

    # ========== 8) taker_buy_quote_volume (sum over 72, 24, 8, 1 hours) ==========
    tbqv_list = []
    for w in windows:
        tbqv_list.append(_sum_last_n_bars(df["taker_buy_quote_asset_volume"], n=w))

    # Compile features into a dictionary
    features = {
        "ma": ma_list,  # [ma72, ma24, ma8, ma1]
        "returns": ret_list,  # [ret72, ret24, ret8, ret1]
        "volatility": vol_list,  # [vol72, vol24, vol8, vol1]
        "volume": volume_list,  # [vol72, vol24, vol8, vol1]
        "quote_volume": quote_volume_list,  # [qvol72, qvol24, qvol8, qvol1]
        "num_trades": trades_mean_list,  # [mean72, mean24, mean8, mean1]
        "taker_buy_quote_volume": tbqv_list,  # [tbqv72, tbqv24, tbqv8, tbqv1]
        "rsi14": rsi14,
        "bollinger20": [boll_lower, boll_mid, boll_upper],
    }
    
    return features



def extract_single_hourly_row(
    dt: datetime.datetime,
    forward_hours: int,
    symbol: str,
    manager: PriceDataManager,
    cg_client,  
    time_unit: str = "hours"
) -> dict:
    """
    This is basically your old `extract_single_row(...)`, just renamed
    to clarify it is for HOURLY logic. 
    """
    tstamp_s = int(time.mktime(dt.timetuple()))
    future_dt = dt + datetime.timedelta(hours=forward_hours)
    future_ts = int(time.mktime(future_dt.timetuple()))

    # 1. Get BTC's current & future prices to compute BTC log return
    current_btc_info = manager.get_price_info("BTCUSDT", tstamp_s)
    future_btc_info = manager.get_price_info("BTCUSDT", future_ts)
    if not current_btc_info or not future_btc_info:
        return None
    
    current_btc_price = current_btc_info["close"]
    future_btc_price = future_btc_info["close"]
    if current_btc_price <= 0 or future_btc_price <= 0:
        return None
    btc_log_return = math.log(future_btc_price / current_btc_price)

    # 2. Get current & future price info for the symbol
    current_price_info = manager.get_price_info(symbol, tstamp_s)
    future_price_info = manager.get_price_info(symbol, future_ts)
    if not current_price_info or not future_price_info:
        return None
    
    curr_close_price = current_price_info["close"]
    fut_close_price = future_price_info["close"]
    if curr_close_price <= 0 or fut_close_price <= 0:
        return None

    # 3. Compute log returns
    token_log_return = math.log(fut_close_price / curr_close_price)
    excess_log_return = token_log_return - btc_log_return

    # 4. Marketcap, FDV
    mkp = get_marketcap_usd(symbol, curr_close_price, tstamp_s, cg_client)
    fdv = get_fdv_usd(symbol, curr_close_price, tstamp_s, cg_client)
    if mkp <= 0 or fdv <= 0:
        return None
    ratio = mkp / fdv if fdv != 0 else None
    if ratio is None:
        return None

    # 5. Hourly features
    feats = extract_hourly_features(manager, symbol, tstamp_s)
    if not feats:
        return None

    # Flatten features into row
    row = _build_feature_row(
        dt, symbol,
        curr_close_price, fut_close_price,
        token_log_return, btc_log_return, excess_log_return,
        mkp, fdv, ratio,
        feats,
        prefix=""  # optional, or omit if you like
    )
    return row

# ------------------------------------------------------------
#  B) The new DAILY feature extractor and row function
# ------------------------------------------------------------

def extract_daily_features(
    m: PriceDataManager,
    symbol: str,
    day_ts: int,
) -> Dict[str, Union[float, List[float]]]:
    """
    Retrieve up to 60 daily bars for `symbol` up to `day_ts`,
    then compute rolling windows of 1, 7, 30, 60 days.
    """

    # 1) Grab 60 days worth of daily data up to (and including) day_ts
    from_ts = day_ts - 60 * 86400  # 60 days in seconds
    df_daily = m.get_data_in_range(symbol, from_ts, day_ts, as_dataframe=True)
    if df_daily is None or df_daily.empty:
        return {}

    # Sort ascending by timestamp, just in case
    df_daily.sort_values("timestamp", inplace=True)
    df_daily.reset_index(drop=True, inplace=True)

    # 2) Now each row in df_daily is already one day. We can directly
    #    compute rolling windows for the last row (the "current" day).
    #    We'll define a helper _compute_daily_technicals that does
    #    exactly what you need with windows = [1, 7, 30, 60].
    features = _compute_daily_technicals(df_daily)

    return features


def _compute_daily_technicals(df_daily: pd.DataFrame) -> Dict[str, Union[float, List[float]]]:
    """
    Similar to your original daily logic, but now `df_daily`
    is already daily bars, so we just do rolling for
    windows = [1, 7, 30, 60].
    """

    if df_daily.empty:
        return {}

    # We'll treat the *last row* in df_daily as "today"
    # and compute e.g. the last 7 rows for a 7-day window.
    windows = [60, 30, 7, 1]

    close = df_daily["close"]
    volume = df_daily["volume"]
    quote_vol = df_daily["quote_asset_volume"]
    trades = df_daily["number_of_trades"]
    tbqv = df_daily["taker_buy_quote_asset_volume"]

    # 1) MAs
    ma_list = [_rolling_mean(close, w) for w in windows]

    # 2) Returns
    ret_list = [_window_return(close, w) for w in windows]

    # 3) Volatility (skip the 1-day window for vol)
    vol_list = [_rolling_volatility(close, w) for w in windows[:-1]]  # 60,30,7

    # 4) RSI(14)
    rsi14 = _rsi(close, 14)

    # 5) Bollinger(20)
    boll_mid = _rolling_mean(close, 20)
    boll_std20 = _rolling_std(close, 20)
    if boll_mid is not None and boll_std20 is not None:
        boll_upper = boll_mid + 2*boll_std20
        boll_lower = boll_mid - 2*boll_std20
    else:
        boll_upper = boll_lower = None

    # 6) Volumes
    vol_base_list = [_sum_last_n_bars(volume, w) for w in windows]
    vol_quote_list = [_sum_last_n_bars(quote_vol, w) for w in windows]

    # 7) Trades (mean or sum?). 
    #    If your old code used sum or mean, replicate that here.
    trades_mean_list = [_mean_last_n_bars(trades, w) for w in windows]

    # 8) Taker-buy quote volume
    tbqv_list = [_sum_last_n_bars(tbqv, w) for w in windows]

    feats = {
        "ma": ma_list,  # [MA60, MA30, MA7, MA1]
        "returns": ret_list,  # [R60, R30, R7, R1]
        "volatility": vol_list,  # [VOL60, VOL30, VOL7]
        "volume": vol_base_list,  # ...
        "quote_volume": vol_quote_list,
        "num_trades": trades_mean_list,
        "taker_buy_quote_volume": tbqv_list,
        "rsi14": rsi14,
        "bollinger20": [boll_lower, boll_mid, boll_upper],
    }

    return feats


def extract_single_daily_row(
    dt: datetime.datetime,
    forward_days: int,
    symbol: str,
    manager: PriceDataManager,
    cg_client,
    time_unit: str = "days",
) -> dict:
    """
    For daily data, we define:
      - "today" = the daily candle at timestamp dt (which is 00:00 UTC for that calendar day).
      - "future" = the daily candle at dt + forward_days
      - features are derived from the last 60 daily bars ending at today's timestamp dt.
    """

    # 1) Convert dt to a daily timestamp (00:00). 
    #    We'll assume dt is already something like YYYY-MM-DD 00:00 UTC.
    day_ts = int(dt.timestamp())

    # Forward day's timestamp
    future_dt = dt + datetime.timedelta(days=forward_days)
    future_ts = int(future_dt.timestamp())

    # 2) BTC log return
    current_btc_info = manager.get_price_info("BTCUSDT", day_ts)
    future_btc_info = manager.get_price_info("BTCUSDT", future_ts)
    if not current_btc_info or not future_btc_info:
        print(f"Missing BTC daily data at {dt}, or future {future_dt}.")
        return None

    current_btc_price = current_btc_info["close"]
    future_btc_price = future_btc_info["close"]
    if current_btc_price <= 0 or future_btc_price <= 0:
        return None

    btc_log_return = math.log(future_btc_price / current_btc_price)

    # 3) Token prices
    current_token_info = manager.get_price_info(symbol, day_ts)
    future_token_info = manager.get_price_info(symbol, future_ts)
    if not current_token_info or not future_token_info:
        return None

    curr_close_price = current_token_info["close"]
    fut_close_price = future_token_info["close"]
    if curr_close_price <= 0 or fut_close_price <= 0:
        return None

    token_log_return = math.log(fut_close_price / curr_close_price)
    excess_log_return = token_log_return - btc_log_return

    # 4) Marketcap, FDV
    mkp = get_marketcap_usd(symbol, curr_close_price, day_ts, cg_client)
    fdv = get_fdv_usd(symbol, curr_close_price, day_ts, cg_client)
    if mkp <= 0 or fdv <= 0:
        return None

    ratio = mkp / fdv if fdv != 0 else None
    if ratio is None:
        return None

    # 5) Extract *daily* features from daily bars (no hourly aggregation now!)
    feats = extract_daily_features(manager, symbol, day_ts)
    if not feats:
        return None

    # 6) Build row
    row = _build_feature_row(
        dt,              # we label by the date dt
        symbol,
        curr_close_price,
        fut_close_price,
        token_log_return,
        btc_log_return,
        excess_log_return,
        mkp,
        fdv,
        ratio,
        feats,
        prefix=""        # or "daily_" if you prefer
    )
    return row

# ----------------------------------------------------------------
# Shared column-building logic (flatten out the feature dictionary)
# ----------------------------------------------------------------
def _build_feature_row(
    dt: datetime.datetime,
    symbol: str,
    curr_price: float,
    fut_price: float,
    token_log_return: float,
    btc_log_return: float,
    excess_log_return: float,
    marketcap: float,
    fdv: float,
    ratio: float,
    feats: dict,
    prefix: str = ""
) -> dict:
    """
    Flatten the features dict into a single row.  
    `feats` might have keys like 'ma', 'returns', 'volatility', etc.
    """
    # In the HOURLY version, feats might have 4 values [72h,24h,8h,1h].
    # In the DAILY version, feats might have [60d,30d,7d,1d].
    # Adjust your naming scheme accordingly, or just store them distinctly.
    #
    # The example below shows the same pattern as your original code,
    # but you can rename columns to "ma1d", "ma7d", "ma30d", "ma60d", etc. in the daily case.

    ma_list = feats.get("ma", [None]*4)
    returns_list = feats.get("returns", [None]*4)
    vol_list = feats.get("volatility", [None]*3)
    vol_base_list = feats.get("volume", [None]*4)
    vol_quote_list = feats.get("quote_volume", [None]*4)
    trades_list = feats.get("num_trades", [None]*4)
    tbqv_list = feats.get("taker_buy_quote_volume", [None]*4)
    boll = feats.get("bollinger20", [None, None, None])

    row = {
        "date": dt.strftime("%Y-%m-%d %H:%M:%S"),
        "symbol": symbol,
        "current_price": curr_price,
        "future_price": fut_price,
        "marketcap": marketcap,
        "fdv": fdv,
        "ratio": ratio,
        "token_log_return": token_log_return,
        "btc_log_return": btc_log_return,
        "excess_log_return": excess_log_return,
        # Examples of flattening.  You can rename differently for daily vs. hourly:
        f"{prefix}ma72": ma_list[0],
        f"{prefix}ma24": ma_list[1],
        f"{prefix}ma8":  ma_list[2],
        f"{prefix}ma1":  ma_list[3],
        f"{prefix}returns72": returns_list[0],
        f"{prefix}returns24": returns_list[1],
        f"{prefix}returns8":  returns_list[2],
        f"{prefix}returns1":  returns_list[3],
        f"{prefix}volatility72": vol_list[0],
        f"{prefix}volatility24": vol_list[1],
        f"{prefix}volatility8":  vol_list[2],
        f"{prefix}volume72":  vol_base_list[0],
        f"{prefix}volume24":  vol_base_list[1],
        f"{prefix}volume8":   vol_base_list[2],
        f"{prefix}volume1":   vol_base_list[3],
        f"{prefix}quote_volume72":  vol_quote_list[0],
        f"{prefix}quote_volume24":  vol_quote_list[1],
        f"{prefix}quote_volume8":   vol_quote_list[2],
        f"{prefix}quote_volume1":   vol_quote_list[3],
        f"{prefix}num_trades_72":   trades_list[0],
        f"{prefix}num_trades_24":   trades_list[1],
        f"{prefix}num_trades_8":    trades_list[2],
        f"{prefix}num_trades_1":    trades_list[3],
        f"{prefix}tbqv72":  tbqv_list[0],
        f"{prefix}tbqv24":  tbqv_list[1],
        f"{prefix}tbqv8":   tbqv_list[2],
        f"{prefix}tbqv1":   tbqv_list[3],
        f"{prefix}rsi14":   feats.get("rsi14", None),
        f"{prefix}boll_lower": boll[0],
        f"{prefix}boll_mid":   boll[1],
        f"{prefix}boll_upper": boll[2],
    }
    return row

# ----------------------------------------------------------------
# Reuse your original helper calculations. They are the same,
# except now "window" means "rows" in df_daily.
# ----------------------------------------------------------------
def _rolling_mean(series: pd.Series, window: int) -> Union[float, None]:
    if len(series) == 0:
        return None
    slice_ = series.iloc[-window:] if len(series) >= window else series
    return slice_.mean()

def _rolling_std(series: pd.Series, window: int) -> Union[float, None]:
    if len(series) == 0:
        return None
    slice_ = series.iloc[-window:] if len(series) >= window else series
    return slice_.std()

def _window_return(series: pd.Series, window: int) -> Union[float, None]:
    n = len(series)
    if n < 2:
        return None
    if window >= n:
        window = n - 1
    start_val = series.iloc[-window - 1]
    end_val = series.iloc[-1]
    if start_val == 0:
        return None
    return (end_val - start_val) / start_val

def _rolling_volatility(series: pd.Series, window: int) -> Union[float, None]:
    n = len(series)
    if n < 2:
        return None
    slice_ = series.iloc[-(window+1):] if n >= (window+1) else series
    returns = slice_.pct_change().dropna()
    if len(returns) == 0:
        return None
    return returns.std()

def _rsi(series: pd.Series, period: int = 14) -> Union[float, None]:
    if len(series) < 2:
        return None
    slice_ = series.iloc[-(period+1):] if len(series) > period else series
    diffs = slice_.diff().dropna()
    if len(diffs) == 0:
        return None
    gains = diffs.where(diffs > 0, 0.0)
    losses = -diffs.where(diffs < 0, 0.0)
    avg_gain = gains.mean()
    avg_loss = losses.mean()
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))

def _sum_last_n_bars(series: pd.Series, n: int) -> Union[float, None]:
    if len(series) == 0:
        return None
    slice_ = series.iloc[-n:] if len(series) >= n else series
    return slice_.sum()

def _mean_last_n_bars(series: pd.Series, n: int) -> Union[float, None]:
    if len(series) == 0:
        return None
    slice_ = series.iloc[-n:] if len(series) >= n else series
    return slice_.mean()

# ---------------------------------------------------------------
#  CoinGecko-related supply/marketcap helpers (unchanged)
# ---------------------------------------------------------------
_daily_circ_supply_cache = {}
_daily_max_supply_cache = {}

def _day_key_from_timestamp(timestamp_s: int) -> str:
    return datetime.datetime.utcfromtimestamp(timestamp_s).strftime("%Y-%m-%d")

def _get_scale(symbol: str) -> int:
    # Example scale logic
    if symbol.startswith("1000000"):
        return 1000000
    if symbol.startswith("1000"):
        return 1000
    if symbol.startswith("1M"):
        return 1000000
    return 1

def get_marketcap_usd(symbol: str, price: float, timestamp_s: int, cg_client) -> float:
    symbol_clean = symbol.replace("USDT", "").replace("USDC", "").replace("1000000", "").replace("1000", "")
    day_str = _day_key_from_timestamp(timestamp_s)
    if (symbol_clean, day_str) in _daily_circ_supply_cache:
        supply = _daily_circ_supply_cache[(symbol_clean, day_str)]
    else:
        supply = cg_client.get_circulating_supply(symbol_clean, timestamp_s)
        _daily_circ_supply_cache[(symbol_clean, day_str)] = supply
    scale = _get_scale(symbol)
    return price * supply / scale

def get_fdv_usd(symbol: str, price: float, timestamp_s: int, cg_client) -> float:
    symbol_clean = symbol.replace("USDT", "").replace("USDC", "").replace("1000000", "").replace("1000", "")
    day_str = _day_key_from_timestamp(timestamp_s)
    if (symbol_clean, day_str) in _daily_max_supply_cache:
        max_supply = _daily_max_supply_cache[(symbol_clean, day_str)]
    else:
        max_supply = cg_client.get_max_supply(symbol_clean, timestamp_s)
        _daily_max_supply_cache[(symbol_clean, day_str)] = max_supply
    scale = _get_scale(symbol)
    return price * max_supply / scale
