import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from typing import Dict, Any
import torch
import yaml
import os
import time
import datetime
import math
from torch.utils.tensorboard import SummaryWriter

# Import your existing modules
from model.utils import create_sliding_windows
from src.utils import StandardScaler
from src.trade_sim import TradeSimulator
from data.features import get_marketcap_usd
from src.data_helpers import load_data
from src.benchmark import ModelType, save_to_file, load_from_file, _get_or_init_cg_client, compute_symbol_values, debug

warnings.filterwarnings('ignore')

# Fixed parameters
FIXED_PARAMS = {
    'window_size': 24,
    'look_back_days': 500, 
    'trading_days': 15,
    'post_model': ModelType.OU,
    'symbols_limit': 100,
    'trading_fee_with': 0.0003,  # Fee when use_fee is True
    'trading_fee_without': 0.0,  # Fee when use_fee is False
    'N_components': 8,
    'open_long_threshold': -1.25,
    'open_short_threshold': 1.25,
    'equity_jump_threshold': 0.2,
    'prefix': 'statistical_arbitrage'
}

# TensorBoard logging directory
TENSORBOARD_LOG_DIR = "performance_logs"
os.makedirs(TENSORBOARD_LOG_DIR, exist_ok=True)


def setup_device(config: Dict[str, Any]) -> torch.device:
    """Setup CUDA device based on configuration."""
    if config['cuda']['use_cuda'] and torch.cuda.is_available():
        device_id = config['cuda']['device_id']
        device = torch.device(f"cuda:{device_id}")
        print(f"Using CUDA device: {device}")
    else:
        device = torch.device("cpu")
        print("Using CPU device")
    return device


def estimate_ou_params_jump(series):
    """
    Estimate OU process parameters with jumps from a given series.
    We assume the process:
        dX = -alpha * (X - phi) dt + sigma dW + jump component
    and approximate the dynamics via:
        dX = a + b * X + error, with a = alpha * phi and b = -alpha.
    Then we identify jump events from the regression residuals using a robust threshold.
    lam: the jump intensity, estimated as the fraction of time steps where a jump was detected
    Returns: (theta, mu, sigma, Jmu, Jsigma, lam)
    """
    from sklearn.linear_model import LinearRegression
    X = series.values
    if len(X) < 2:
        return 0.0, np.mean(X), np.std(X), 0.0, 0.0, 0.0

    # Compute differences and lagged values
    dX = np.diff(X)
    X_lag = X[:-1]
    # Linear regression: dX = a + b * X_lag, where a = alpha * phi and b = -alpha.
    reg = LinearRegression().fit(X_lag.reshape(-1,1), dX)
    b = reg.coef_[0]
    a = reg.intercept_
    theta = -b
    mu = -a / b if b != 0 else np.mean(X)

    residuals = dX - reg.predict(X_lag.reshape(-1,1))
    
    med = np.median(residuals)
    mad = np.median(np.abs(residuals - med))
    # For a normally distributed variable, theory tells us that the median of the absolute deviations from the MAD
    # is approximately 0.6745 times the standard deviation. In other words, if the residuals were purely normal, then
    # MAD ≈ 0.6745 × σ. We use this to estimate the standard deviation of the residuals.
    sigma0 = mad / 0.6745 if mad > 0 else np.std(residuals)
    
    # Define threshold to detect jumps (e.g. 3 times the robust sigma)
    threshold = 3 * sigma0
    
    non_jump = residuals[np.abs(residuals) <= threshold]
    sigma = np.std(non_jump, ddof=1) if len(non_jump) > 1 else sigma0
    jump_resid = residuals[np.abs(residuals) > threshold]
    
    if len(jump_resid) > 0:
        Jmu = np.mean(jump_resid)
        Jsigma = np.std(jump_resid, ddof=1) if len(jump_resid) > 1 else 0.0
    else:
        Jmu, Jsigma = 0.0, 0.0

    lam = len(jump_resid) / len(residuals)
    
    return theta, mu, sigma, Jmu, Jsigma, lam


def estimate_ou_params_nojump(series):
    """
    Estimate OU parameters (theta, mu, sigma) from a given series.
    Using a simple linear regression method on differences.
    """
    from sklearn.linear_model import LinearRegression
    X = series.values
    if len(X) < 2:
        return 0.0, np.mean(X), np.std(X)
    dX = np.diff(X)
    X_lag = X[:-1]
    reg = LinearRegression().fit(X_lag.reshape(-1,1), dX)
    b = reg.coef_[0]
    a = reg.intercept_
    theta = -b
    mu = a / b if b != 0 else np.mean(X)
    residuals = dX - reg.predict(X_lag.reshape(-1,1))
    sigma = np.std(residuals)
    return theta, mu, sigma, 0, 0, 0


def compute_s_score(x, theta, mu, sigma, Jmu, Jsigma, lam):
    """
    Compute the s-score for the OU process with jumps.
    Here, we incorporate jump risk by calculating an effective volatility:
        effective_sigma = sqrt(sigma^2 + lam*(Jsigma^2 + Jmu^2))
    Then, the s-score is defined as:
        s = (x - mu) * sqrt(2 * theta) / effective_sigma, if alpha > 0.
    If effective_sigma is zero or alpha non-positive, fallback to a simple standardization.
    """
    effective_sigma = np.sqrt(sigma**2 + lam * (Jsigma**2 + Jmu**2))
    if effective_sigma == 0:
        return 0.0 
    if theta <= 0:
        return (x - mu) / effective_sigma
    return (x - mu) * np.sqrt(2 * theta) / effective_sigma


def log_equity_curve_to_tensorboard(log_dir: str, run_name: str, equity_data: list, 
                                   starting_time: datetime.datetime, frequency: str = 'hourly'):
    """Log equity curve to TensorBoard for visualization."""
    sanitized_run_name = run_name.replace('/', '_').replace('\\', '_').replace(':', '_').replace('.csv', '')
    writer = SummaryWriter(log_dir=os.path.join(log_dir, sanitized_run_name))
    
    print(f"Logging equity curve to TensorBoard: {os.path.join(log_dir, sanitized_run_name)}")

    unit = 60  # minutes
    if frequency == 'hourly':
        unit = 3600
    elif frequency == 'daily':
        unit = 86400
    else:
        raise ValueError(f"Invalid frequency: {frequency}")
        
    starting_step = int(starting_time.timestamp())
    
    # Check the format of the first element to ensure it's (datetime, value)
    if equity_data and isinstance(equity_data[0], tuple) and len(equity_data[0]) == 2 and isinstance(equity_data[0][0], datetime.datetime):
        for timestamp, equity_value in equity_data:
            # Convert datetime to seconds since epoch for TensorBoard step
            step = int(timestamp.timestamp()) 
            writer.add_scalar('Equity', equity_value, (step - starting_step) // unit)
    else:
        print(f"Warning: equity_data format is not as expected for TensorBoard logging. Skipping for run {run_name}")
        example_data = equity_data[:5] if equity_data else 'Empty list'
        print(f"Expected list of datetime, float tuples, got: {example_data}")

    writer.close()


def initialize_model(model_name: str, config: Dict[str, Any], num_features: int, scaler: StandardScaler):
    """
    Initialize the windowed model based on the model name.
    All models are assumed to be windowed models by default.
    """
    window_size = FIXED_PARAMS['window_size']
    device = setup_device(config)
    
    # Import the model class dynamically from the model folder
    try:
        # Assume the model class name follows convention: ModelNameModel
        module_name = f"model.{model_name}"
        class_name = f"{model_name}Model"
        
        # Import the module
        import importlib
        model_module = importlib.import_module(module_name)
        model_class = getattr(model_module, class_name)
        
        # Initialize with fixed parameters - specific parameters will be handled by each model
        dr_model = model_class(
            window_size=window_size,
            num_features=num_features,
            device=device,
            scaler=scaler,
        )
        
        print(f"Successfully initialized {model_name} model")
        return dr_model
        
    except ImportError as e:
        print(f"Error importing model {model_name}: {e}")
        raise
    except AttributeError as e:
        print(f"Error finding class {class_name} in module {module_name}: {e}")
        raise


def handle_windowed_strategy(
    simulator,
    test_data: pd.DataFrame,
    test_returns_scaled: pd.DataFrame,
    dr_model,
    ou_params: dict,
    model_name: str,
):
    """
    A bar-by-bar windowed approach that uses:
      - dr_model to reconstruct the *last bar* in each window
      - OU params for each symbol to transform the residual -> s-score
      - s-score -> signals -> trades
    Returns equity_curve: list of (timestamp, equity).
    """
    window_size = FIXED_PARAMS['window_size']
    open_long_threshold = FIXED_PARAMS['open_long_threshold']
    open_short_threshold = FIXED_PARAMS['open_short_threshold']
    equity_jump_threshold = FIXED_PARAMS['equity_jump_threshold']
    
    times = test_returns_scaled.index
    if len(times) < window_size + 1:
        print("Not enough test data for the requested window_size in handle_windowed_strategy().")
        return []

    equity_curve = []

    # Tracking prior iteration data for debug logs
    previous_equity = None
    previous_positions = None
    previous_weights = None
    previous_prices = None
    logged = False
    
    for i in range(window_size-1, len(times)):
        current_time = times[i]

        # 1) Update prices in the simulator
        current_prices_dict = {
            sym: test_data.loc[current_time, sym] for sym in test_data.columns
        }
        simulator.update_prices(current_prices_dict)

        # 2) Prepare the last `window_size` returns for the model
        input_window = test_returns_scaled.iloc[i - window_size + 1: i + 1]
        if not logged:
            print('Input window start/end times:', input_window.index[0], input_window.index[-1])
            print("Debug test - actual test data start time:", current_time)
            logged = True

        with torch.no_grad():
            window_tensor = torch.tensor(
                input_window.values,
                dtype=torch.float32,
                device=dr_model.device
            )
            
            start_infer_time = time.perf_counter()
            # Use the model's reconstruct_single_window method
            last_recon = dr_model.reconstruct_single_window(window_tensor)
            end_infer_time = time.perf_counter()
            print(f"One inference time: {end_infer_time - start_infer_time:.4f} s")

        # Actual vs reconstructed
        last_actual = input_window.iloc[-1, :].values  # shape=(D,)
        residual_np = last_actual - last_recon.cpu().numpy()

        # 3) Compute s-scores per symbol
        s_scores = {}
        symbols = test_data.columns
        for idx, sym in enumerate(symbols):
            x = residual_np[idx]
            alpha, phi, sigma, Jmu, Jsigma, lam = ou_params[sym]
            s = compute_s_score(x, alpha, phi, sigma, Jmu, Jsigma, lam)
            s_scores[sym] = s

        # 4) From s-scores -> signals (1 = long, -1=short, 0=flat)
        desired_sign = {}
        for sym, s in s_scores.items():
            if s < open_long_threshold:
                desired_sign[sym] = 1
            elif s > open_short_threshold:
                desired_sign[sym] = -1
            else:
                desired_sign[sym] = 0

        # Turn signs into raw signals for weighting
        raw_signals = {}
        for sym, s in s_scores.items():
            sign = desired_sign[sym]
            if sign == 1:
                raw_signals[sym] = abs(s)  # positive weight
            elif sign == -1:
                raw_signals[sym] = -abs(s)
            else:
                raw_signals[sym] = 0.0

        # Normalize the raw_signals => new_weights
        sum_abs = np.sum([abs(v) for v in raw_signals.values()])
        if sum_abs > 1e-9:
            new_weights = {sym: (val / sum_abs) for sym, val in raw_signals.items()}
        else:
            new_weights = {sym: 0.0 for sym in raw_signals.keys()}

        # 5) Allocate the portfolio per the new weights
        simulator.allocate_portfolio(new_weights, str(current_time))

        # 6) Record new equity
        total_val = simulator.get_total_value()
        equity_curve.append((current_time, total_val))
        debug(f"{model_name}, Equity at {current_time}: {total_val:.2f}")

        # Debug logging if equity jump > threshold from previous iteration
        if previous_equity is not None and previous_equity > 1e-9:
            gain_pct = (total_val - previous_equity) / previous_equity
            if gain_pct > equity_jump_threshold:
                debug("=== LARGE EQUITY JUMP DETECTED ===")
                debug(f"Time: {current_time}, Old Equity: {previous_equity:.2f}, "
                             f"New Equity: {total_val:.2f}, Gain %: {gain_pct*100:.1f}%")

                # Log previous positions, weights, prices
                debug(f"Previous positions (before this iteration): {previous_positions}")
                debug(f"Previous weights (raw_signals): {previous_weights}")
                debug(f"Previous prices: {previous_prices}")
                debug(f"Current prices: {current_prices_dict}")

                # Determine which symbols gained the most
                prev_values = compute_symbol_values(previous_positions, previous_prices)
                current_values = compute_symbol_values(simulator.get_current_positions(), current_prices_dict)

                gains = {}
                for sym in current_values.keys() | prev_values.keys():
                    old_val = prev_values.get(sym, 0.0)
                    new_val = current_values.get(sym, 0.0)
                    gains[sym] = new_val - old_val

                # Sort by largest gainsget_marketcap_usd
                sorted_gains = sorted(gains.items(), key=lambda x: x[1], reverse=True)
                debug("Symbol Gains Over Last Iteration:")
                for sym, g in sorted_gains:
                    debug(f"  {sym}: {g:.2f}")

        # Update "previous" data
        previous_equity = total_val
        previous_positions = simulator.get_current_positions()
        previous_weights = raw_signals
        previous_prices = current_prices_dict

    # Close out final positions
    final_equity = simulator.get_total_value()
    equity_curve.append((times[-1], final_equity))
    return equity_curve


def get_trading_fee(config: Dict[str, Any]) -> float:
    """Get trading fee based on configuration."""
    if config['trading']['use_fee']:
        return FIXED_PARAMS['trading_fee_with']
    else:
        return FIXED_PARAMS['trading_fee_without']


def backtest(config: Dict[str, Any]):
    """
    Main backtesting function that processes the entire strategy.
    """
    # Load data based on configuration
    combined_data = load_data(
        config['data']['start_date'], 
        config['data']['end_date'], 
        basename=os.path.basename(config['data']['data_path']),
        folder=config['data']['data_path'],
    )
    
    if combined_data.empty:
        print("No usable data after cleaning.")
        return

    # Initialize CoinGecko client
    coingecko_cli = _get_or_init_cg_client(config['api']['api_key'], 'localhost')
    
    # Fixed parameters
    window_size = FIXED_PARAMS['window_size']
    look_back_days = FIXED_PARAMS['look_back_days']
    trading_days = FIXED_PARAMS['trading_days']
    post_model = FIXED_PARAMS['post_model']
    symbols_limit = FIXED_PARAMS['symbols_limit']
    trading_fee = get_trading_fee(config)  # Get fee based on user choice
    N_components = FIXED_PARAMS['N_components']
    
    start_dt = pd.to_datetime(config['data']['start_date'])
    end_dt = pd.to_datetime(config['data']['end_date'])
    daily_periods = pd.date_range(start=start_dt, end=end_dt, freq='D')

    pnl_log = []
    equity_curve = []
    first_trading_start = None
    simulator = TradeSimulator(initial_cash=10000.0, margin_ratio=2, trade_fee_rate=trading_fee)

    # Generate curve file name
    curve_file_name = f"{FIXED_PARAMS['prefix']}_{int(time.time())}_top{symbols_limit}_fee{math.ceil(trading_fee*10000)}_equity_curve_" \
                      f"{config['model']['name']}_window{window_size}_{look_back_days}_{trading_days}_{post_model}_" \
                      f"{config['data']['start_date']}_{config['data']['end_date']}.csv"

    for i in range(0, len(daily_periods) - look_back_days - trading_days + 1, trading_days):
        if i + look_back_days + trading_days >= len(daily_periods):
            break

        lookback_start = daily_periods[i]
        lookback_end = daily_periods[i + look_back_days] - pd.Timedelta(hours=1)
        trading_start = daily_periods[i + look_back_days]
        trading_end = daily_periods[i + look_back_days + trading_days] - pd.Timedelta(hours=1)
        
        if trading_start > end_dt:
            break

        if first_trading_start is None:
            first_trading_start = trading_start

        # Prepare data for windowed models
        trading_start_adjusted = trading_start - pd.Timedelta(hours=window_size-1)
        test_data = combined_data[
            (combined_data.index >= trading_start_adjusted) & 
            (combined_data.index <= trading_end)
        ]
        train_data = combined_data[
            (combined_data.index >= lookback_start) & 
            (combined_data.index <= lookback_end)
        ]

        # 1) Coverage filter
        train_completeness = train_data.notna().mean()
        test_completeness = test_data.notna().mean()
        coverage_symbols = train_completeness[train_completeness >= 0.95].index.intersection(
            test_completeness[test_completeness >= 0.95].index
        )
        
        if len(coverage_symbols) == 0:
            print(f"Skipping iteration {i}: No symbols with sufficient data coverage.")
            continue

        # Market Cap filtering
        if symbols_limit > 0:
            symbol_marketcap_map = {}
            month_start = pd.Timestamp(year=lookback_start.year, month=lookback_start.month, day=1)
            timestamp_s = int(month_start.timestamp())
            
            if train_data.shape[0] == 0:
                print(f"Skipping iteration {i}: train_data is empty.")
                continue

            earliest_ts = train_data.index[0]
            earliest_prices = train_data.loc[earliest_ts]

            for sym in coverage_symbols:
                price = earliest_prices.get(sym, np.nan)
                if pd.isna(price) or price <= 0:
                    continue
                try:
                    mcap = get_marketcap_usd(sym, float(price), timestamp_s, coingecko_cli)
                    symbol_marketcap_map[sym] = mcap
                except Exception as e:
                    print(f"Could not get marketcap for {sym}: {e}")

            sorted_syms = sorted(symbol_marketcap_map.keys(),
                                key=lambda s: symbol_marketcap_map[s],
                                reverse=True)
            top_syms = sorted_syms[:symbols_limit]
            valid_symbols = coverage_symbols.intersection(top_syms)
            
            if len(valid_symbols) == 0:
                print(f"Skipping iteration {i}: No symbols left after market cap filtering.")
                continue
            valid_symbols = list(valid_symbols)
        else:
            valid_symbols = coverage_symbols

        train_data = train_data[valid_symbols].fillna(method='ffill')
        test_data = test_data[valid_symbols].fillna(method='ffill')

        if train_data.empty or test_data.empty:
            print(f"Skipping iteration {i}: Empty training or testing data after filtering.")
            continue
            
        print(f"Params: model={config['model']['name']}, days={look_back_days}-{trading_days}, "
              f"symbols={len(valid_symbols)}/{len(coverage_symbols)}, post_model={post_model}")

        # 2) Compute log-returns
        train_returns_raw = np.log(train_data).diff().dropna()
        test_returns_raw = np.log(test_data).diff().dropna()
        
        if train_returns_raw.empty or test_returns_raw.empty:
            print(f"Skipping iteration {i}: Empty returns data after filtering.")
            continue

        # 3) Scale returns
        scaler = StandardScaler()
        train_returns_scaled = pd.DataFrame(
            scaler.fit_transform(train_returns_raw),
            index=train_returns_raw.index,
            columns=train_returns_raw.columns
        )
        test_returns_scaled = pd.DataFrame(
            scaler.transform(test_returns_raw),
            index=test_returns_raw.index,
            columns=test_returns_raw.columns
        )

        print('Debug test data - test returns scaled start time:', test_returns_raw.index[0])

        # 4) Initialize and train the windowed model
        dr_model = initialize_model(
            config['model']['name'], 
            config, 
            len(valid_symbols), 
            scaler
        )

        # Train the model with windowed data
        data_array = train_returns_scaled.values.astype(np.float32)
        T, N = data_array.shape
        windows = create_sliding_windows(data_array, window_size)
        
        start_train_time = time.perf_counter()
        dr_model.fit(windows, N)
        end_train_time = time.perf_counter()
        print(f"Training time: {end_train_time - start_train_time:.2f} s")

        # 5) Compute training residuals and fit OU parameters
        train_windowed_resid = dr_model.compute_windowed_residuals_for_training(
            data=train_returns_scaled
        )

        # Fit OU parameters for each symbol's residual
        ou_params = {}
        for sym in train_windowed_resid.columns:
            series_sym = train_windowed_resid[sym].dropna()
            if post_model == ModelType.OU:
                ou_params[sym] = estimate_ou_params_nojump(series_sym)
            else:  # ModelType.JUMP
                ou_params[sym] = estimate_ou_params_jump(series_sym)

        # 6) Execute windowed trading strategy
        eq_curve_part = handle_windowed_strategy(
            simulator=simulator,
            test_data=test_data,
            test_returns_scaled=test_returns_scaled,
            dr_model=dr_model,
            ou_params=ou_params,
            model_name=config['model']['name'],
        )

        # Merge the partial equity curve into the main equity_curve
        if eq_curve_part:
            # Remove duplicates to avoid repeated timestamps
            if equity_curve and eq_curve_part:
                last_time_in_main = equity_curve[-1][0]
                eq_curve_part = [(t, eq) for (t, eq) in eq_curve_part if t != last_time_in_main]

            # Log to TensorBoard
            tb_run_name = os.path.basename(curve_file_name)
            log_equity_curve_to_tensorboard(TENSORBOARD_LOG_DIR, tb_run_name, eq_curve_part, first_trading_start)

            equity_curve.extend(eq_curve_part)

        # Compute the P&L of this segment
        if eq_curve_part:
            seg_start_val = eq_curve_part[0][1]
            seg_end_val = eq_curve_part[-1][1]
            pnl_period = seg_end_val - seg_start_val
            pnl_log.append({
                'Start_Date': trading_start,
                'End_Date': trading_end,
                'P&L': pnl_period
            })

    # Finally close out all positions
    simulator.close_positions('FINAL_CLOSE_ALL')
    final_equity = simulator.get_total_value()
    
    # Record final point if not included
    if equity_curve and equity_curve[-1][0] != end_dt:
        equity_curve.append((end_dt, final_equity))
    elif not equity_curve:
        # If no trades or no data
        equity_curve = [(end_dt, final_equity)]

    # Process results
    if pnl_log:
        pnl_df = pd.DataFrame(pnl_log)
        pnl_df['Cumulative_PnL'] = pnl_df['P&L'].cumsum()
        
        # Save and load equity curve
        save_to_file(curve_file_name, equity_curve)
        equity_curve = load_from_file(curve_file_name)
        equity_df = pd.DataFrame(equity_curve, columns=['Time', 'Equity'])
        equity_df.sort_values('Time', inplace=True)

        print("\nPreview of equity_df:\n", equity_df.head(5))

        # Plot results
        plt.figure(figsize=(12, 6))
        plt.plot(equity_df['Time'], equity_df['Equity'], label='Equity Curve (hourly)')
        plt.title('Equity Curve Over Time')
        plt.xlabel('Date')
        plt.ylabel('Net Liquidation Value')
        plt.legend()
        plt.show()

        final_pnl = pnl_df['Cumulative_PnL'].iloc[-1]
        print(f"Final cumulative P&L: {final_pnl:.4f}")
        print("\nPnL Log:")
        print(pnl_df)

        total_periods = len(pnl_df)
        total_pnl = pnl_df['P&L'].sum()
        avg_pnl = pnl_df['P&L'].mean() if total_periods > 0 else 0
        print("\nStrategy Performance Summary:")
        print(f"Total Periods: {total_periods}")
        print(f"Total P&L: {total_pnl:.4f}")
        print(f"Average P&L per Period: {avg_pnl:.4f}")

        print("\nTrade History:")
        trade_history = simulator.get_trade_history()
        trade_df = pd.DataFrame(trade_history)
        print(trade_df)
    else:
        print("No trading signals generated; no P&L changes.")


