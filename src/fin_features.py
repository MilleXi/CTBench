import pandas as pd
import numpy as np

def rsi(series, window=14):
    """
    Compute the Relative Strength Index (RSI) for a price series.
    RSI window usually defaults to 14.
    """
    # Price changes
    delta = series.diff(1)
    
    # Separate gains and losses
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    
    # Use exponential moving average (EMA) or simple moving average (SMA).
    # Below, we use the SMA approach for clarity.
    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()
    
    # Calculate RSI
    rs = avg_gain / avg_loss
    rsi_val = 100 - (100 / (1 + rs))
    return rsi_val

def macd(series, n_fast=12, n_slow=26, n_signal=9):
    """
    Compute MACD (Moving Average Convergence/Divergence) using:
        - EMA fast window = n_fast
        - EMA slow window = n_slow
        - Signal line window = n_signal
    Returns MACD line, Signal line, and MACD Histogram.
    """
    ema_fast = series.ewm(span=n_fast, adjust=False).mean()
    ema_slow = series.ewm(span=n_slow, adjust=False).mean()
    
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=n_signal, adjust=False).mean()
    macd_hist = macd_line - signal_line
    
    return macd_line, signal_line, macd_hist

def stochastic_oscillator(high, low, close, k_window=14, d_window=3):
    """
    Compute the Stochastic Oscillator for a given series.
    Typically, the default window is 14 days for %K, 
    and a 3-day moving average for %D.
    """
    # Rolling min and max of the low and high
    rolling_low = low.rolling(k_window).min()
    rolling_high = high.rolling(k_window).max()
    
    # %K
    k_percent = 100 * (close - rolling_low) / (rolling_high - rolling_low)
    
    # %D
    d_percent = k_percent.rolling(d_window).mean()
    
    return k_percent, d_percent


def calculate_features_for_symbol(g):
    # ---------------- Rolling statistics on the close price ----------------
    # Calculate rolling means as intermediate steps
    rolling_mean_7 = g['close'].rolling(window=7).mean()
    rolling_mean_14 = g['close'].rolling(window=14).mean()
    rolling_mean_20 = g['close'].rolling(window=20).mean()

    # Calculate relative position to rolling means
    g['relative_mean_7'] = g['close'] / rolling_mean_7
    g['relative_mean_14'] = g['close'] / rolling_mean_14
    g['relative_mean_20'] = g['close'] / rolling_mean_20

    # ---------------- Bollinger Bands (7, 14, 20) ------------------------
    for bb_window in [7, 14, 20]:
        # Calculate rolling mean and std for the current window
        rolling_mean_bb = g['close'].rolling(window=bb_window).mean()
        rolling_std_bb = g['close'].rolling(window=bb_window).std()
        
        # Calculate Bollinger Bands (typically use 2*std)
        bollinger_upper = rolling_mean_bb + 2 * rolling_std_bb
        bollinger_lower = rolling_mean_bb - 2 * rolling_std_bb

        # Calculate relative position within Bollinger Bands
        # Handle potential division by zero if upper == lower (std is 0)
        band_width = bollinger_upper - bollinger_lower
        # Assign a neutral value (e.g., 0.5) or NaN when width is zero or close to it
        g[f'bollinger_{bb_window}'] = np.where(
            np.isclose(band_width, 0), 
            np.nan,  # Assign 0.5 when bandwidth is zero
            (g['close'] - bollinger_lower) / band_width
        )


    # ---------------- RSI (7, 14, 20) --------------------------------------------
    g['rsi_7'] = rsi(g['close'], window=7)
    g['rsi_14'] = rsi(g['close'], window=14)
    g['rsi_20'] = rsi(g['close'], window=20)


    # # Momentum (close_t / close_{t-n})
    g['momentum_7'] = g['close'] / g['close'].shift(7) - 1
    g['momentum_14'] = g['close'] / g['close'].shift(14) - 1
    g['momentum_20'] = g['close'] / g['close'].shift(20) - 1

    return g


def calculate_features_for_symbol2(g):
        # ---------------- Rolling statistics on the close price ----------------
        # Rolling means (7, 14, 24)
        g['rolling_mean_7'] = g['close'].rolling(window=7).mean()
        g['rolling_mean_14'] = g['close'].rolling(window=14).mean()
        g['rolling_mean_20'] = g['close'].rolling(window=24).mean()

        # Rolling standard deviations (7, 14, 24)
        g['rolling_std_7'] = g['close'].rolling(window=7).std()
        g['rolling_std_14'] = g['close'].rolling(window=14).std()
        g['rolling_std_20'] = g['close'].rolling(window=24).std()

        # ---------------- Bollinger Bands (typical 20-day, can adjust) --------
        # For variety, we’ll default to 20, but feel free to change.
        bb_window = 20
        g['rolling_mean_bb'] = g['close'].rolling(window=bb_window).mean()
        g['rolling_std_bb'] = g['close'].rolling(window=bb_window).std()
        # Bollinger typically use 2*std
        g['bollinger_upper'] = g['rolling_mean_bb'] + 2*g['rolling_std_bb']
        g['bollinger_lower'] = g['rolling_mean_bb'] - 2*g['rolling_std_bb']

        # ---------------- RSI (14) --------------------------------------------
        g['rsi_7'] = rsi(g['close'], window=7)
        g['rsi_14'] = rsi(g['close'], window=14)
        g['rsi_20'] = rsi(g['close'], window=20)
        # ---------------- MACD (12,26,9) --------------------------------------
        macd_line, signal_line, macd_hist = macd(g['close'], 12, 26, 9)
        g['macd_line'] = macd_line
        g['macd_signal'] = signal_line
        g['macd_hist'] = macd_hist

        # ---------------- Returns-based calculations --------------------------
        # The dataframe already has a 'returns' column (close_t / close_{t-1} - 1),
        # so let's just do some rolling returns, cumulative returns, etc.
        g['rolling_ret_7'] = g['returns'].rolling(7).sum()
        g['rolling_ret_14'] = g['returns'].rolling(14).sum()
        g['rolling_ret_20'] = g['returns'].rolling(24).sum()

        # Cumulative returns (assuming returns are close_{t}/close_{t-1} - 1)
        g['cumulative_ret'] = (1 + g['returns']).cumprod() - 1

        # # Momentum (close_t / close_{t-n})
        g['momentum_7'] = g['close'] / g['close'].shift(7) - 1
        g['momentum_14'] = g['close'] / g['close'].shift(14) - 1
        g['momentum_20'] = g['close'] / g['close'].shift(20) - 1
        return g

def extract_standard_financial_features(df):
    """
    Extract standard financial/technical features from a dataframe.

    The DataFrame is assumed to be indexed by (symbol, date), 
    with columns: 'open', 'close', 'returns'.

    Returns
    -------
    df : DataFrame
        Original DataFrame plus columns of standard technical features.
    """    

    # Group by symbol, apply feature calculations
    df = df.groupby(level='symbol', group_keys=False).apply(calculate_features_for_symbol2)

    return df
