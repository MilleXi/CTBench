import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import math
import yaml
import time
import datetime
import importlib
from typing import Dict, Any, List
import random
import string
import pickle
import torch
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from xgboost import XGBRegressor
from src.ls_collect_alphas import compute_alpha_for_ocr_df
from src.simulation import simulate_long_short_portfolio
from src.trade_sim import TradeSimulator
from model.utils import create_sliding_windows, split_by_kmeans
from data.features import get_marketcap_usd
from src.utils import load_returns, save_returns, StandardScaler
from src.data_helpers import load_data
from src.benchmark import ModelType, save_to_file, load_from_file, _get_or_init_cg_client

warnings.filterwarnings('ignore')

# Fixed parameters
FIXED_PARAMS = {
    'window_size': 24,
    'look_back_days': 500,
    'trading_days': 30,
    'symbols_limit': 100,
    'num_clusters': 5,
    'trading_fee': 0.0,  # Fee when use_fee is False
    'prefix_base': 'predictive_utility'
}

# TensorBoard logging directory
TENSORBOARD_LOG_DIR = "performance_logs"
os.makedirs(TENSORBOARD_LOG_DIR, exist_ok=True)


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
    if equity_data and isinstance(equity_data[0], tuple) and len(equity_data[0]) == 2:
        # Handle both datetime and timestamp formats
        if isinstance(equity_data[0][0], datetime.datetime):
            for timestamp, equity_value in equity_data:
                step = int(timestamp.timestamp()) 
                writer.add_scalar('Equity', equity_value, (step - starting_step) // unit)
        elif isinstance(equity_data[0][0], pd.Timestamp):
            for timestamp, equity_value in equity_data:
                step = int(timestamp.timestamp()) 
                writer.add_scalar('Equity', equity_value, (step - starting_step) // unit)
        else:
            # Assume it's already a timestamp or can be converted
            for timestamp, equity_value in equity_data:
                if hasattr(timestamp, 'timestamp'):
                    step = int(timestamp.timestamp())
                else:
                    step = int(timestamp)  # Assume it's already a timestamp
                writer.add_scalar('Equity', equity_value, (step - starting_step) // unit)
    else:
        print(f"Warning: equity_data format is not as expected for TensorBoard logging. Skipping for run {run_name}")
        example_data = equity_data[:5] if equity_data else 'Empty list'
        print(f"Expected list of datetime, float tuples, got: {example_data}")

    writer.close()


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


def get_trading_fee(config: Dict[str, Any]) -> float:
    return FIXED_PARAMS['trading_fee']


def generate_random_string(length=8):
    """Generates a random string of fixed length."""
    letters = string.ascii_uppercase + string.digits
    return ''.join(random.choice(letters) for _ in range(length))


def initialize_model(model_name: str, config: Dict[str, Any], window_size: int, 
                    num_features: int, scaler: StandardScaler):
    """
    Initialize the windowed model based on the model name.
    All models are assumed to be windowed models by default.
    """
    device = setup_device(config)
    
    # Import the model class dynamically from the models folder
    try:
        # Assume the model class name follows convention: ModelNameModel
        module_name = f"model.{model_name}"
        class_name = f"{model_name}Model"
        
        # Import the module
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


def process_generated_samples(generated_samples_scaled: np.ndarray,
                              scaler: StandardScaler,
                              start_date_str: str = '2023-01-01 00:00:00') -> List[pd.DataFrame]:
    """Process generated samples into DataFrames with price data."""
    if generated_samples_scaled.ndim != 3:
        raise ValueError("generated_samples_scaled must be a 3D array (num_samples, window_size, num_features)")

    num_samples, window_size, num_features = generated_samples_scaled.shape
    num_symbols = num_features

    print(f"Processing {num_samples} samples, window size {window_size}, {num_symbols} symbols.")

    # Generate unique symbol names for this batch
    symbol_names = [generate_random_string() for _ in range(num_symbols)]

    processed_dataframes = []

    # Generate base timestamps for one window
    base_timestamps = pd.date_range(start=start_date_str, periods=window_size, freq='H')

    for i in range(num_samples):
        sample_scaled = generated_samples_scaled[i]  # Shape (window_size, num_symbols)

        # 1. Inverse Scale Log Returns
        try:
            sample_log_returns_orig = scaler.inverse_transform(sample_scaled)  # Shape (window_size, num_symbols)
        except ValueError as e:
            print(f"Error during inverse_transform for sample {i}: {e}")
            print(f"Sample shape: {sample_scaled.shape}")
            continue  # Skip this sample if inverse transform fails

        # 2. Convert Log Returns to Prices
        initial_prices = np.ones(num_symbols)  # Start prices at 1.0 for simplicity
        prices_close = np.zeros((window_size, num_symbols))
        prices_open = np.zeros((window_size, num_symbols))

        # Calculate Close prices using log returns: P_t = P_{t-1} * exp(log_return_t)
        current_price = initial_prices.copy()
        for t in range(window_size):
            current_price *= np.exp(sample_log_returns_orig[t, :])
            prices_close[t, :] = current_price

        # Calculate Open prices: Open_t = Close_{t-1}
        prices_open[0, :] = initial_prices
        prices_open[1:, :] = prices_close[:-1, :]

        # 4. Structure into DataFrame
        # Create MultiIndex components
        dates = np.repeat(base_timestamps, num_symbols)
        symbols = np.tile(symbol_names, window_size)

        # Flatten data (row-major, like date changes fastest)
        open_flat = prices_open.flatten(order='C')
        close_flat = prices_close.flatten(order='C')

        df = pd.DataFrame({
            'date': dates,
            'symbol': symbols,
            'open': open_flat,
            'close': close_flat,
        })

        # Set MultiIndex like in ls_collect_alphas.py
        df.set_index(['date', 'symbol'], inplace=True)
        df.sort_index(inplace=True)

        df['returns'] = df.groupby(level='symbol')['close'].pct_change()
        # First return for each symbol will be NaN, fill with 0.0
        df['returns'] = df['returns'].fillna(0.0)

        df['ret_fwd'] = np.log(
            df.groupby(level='symbol')['close'].shift(-1) / df['close']
        )
        # Drop the last row for each symbol because the ret_fwd is NaN
        df.dropna(subset=['ret_fwd'], inplace=True)
        processed_dataframes.append(df)

    print(f"Finished processing {len(processed_dataframes)} generated samples into DataFrames.")
    return processed_dataframes


def train_xgboost_for_future_log_return(dfs, feature_file_name, model_name, file_id):
    """Train XGBoost model for predicting future log returns."""
    # Randomly split dfs into train and test, 95% train and 5% test
    train_dfs = dfs[:int(len(dfs) * 0.95)]
    test_dfs = dfs[int(len(dfs) * 0.95):]
    
    # Concatenate train_dfs and test_dfs into single dfs
    df_train = pd.concat(train_dfs)
    df_test = pd.concat(test_dfs)
    log_return_col = 'ret_fwd'
    
    if log_return_col not in df_train.columns:
        raise ValueError("Missing log_return_col in data.")
        
    df_train = df_train.dropna(subset=[log_return_col])
    df_test = df_test.dropna(subset=[log_return_col])
    df_train = df_train[np.isfinite(df_train[log_return_col])]
    print("Cleaned data set size:", len(df_train))

    if len(df_train) == 0 or len(df_test) == 0:
        raise ValueError("No data in train or test set after time-based split.")
        
    print('df train', df_train)
    y_train = df_train[log_return_col]
    y_test = df_test[log_return_col]

    features_to_exclude = ['date', 'symbol', 'future_price', log_return_col]
    X_train = df_train.drop(columns=features_to_exclude, errors='ignore')
    X_test = df_test.drop(columns=features_to_exclude, errors='ignore')
    print('x train', X_train)
    
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=50,
        random_state=42
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_test, y_test)],
        verbose=False
    )

    # Print feature importance
    feature_names = X_train.columns
    importances = model.feature_importances_
    feature_importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
    feature_importance_df = feature_importance_df.sort_values(by='importance', ascending=False)
    print("===== Feature Importances =====")
    print(feature_importance_df)
    
    # Save feature importance to a CSV file with structured directory
    feature_importances_base_dir = "feature_importances"
    feature_importances_dir = os.path.join(feature_importances_base_dir, model_name, file_id)
    os.makedirs(feature_importances_dir, exist_ok=True)
    feature_importance_df.to_csv(os.path.join(feature_importances_dir, f'{feature_file_name}.csv'), index=False)

    return model


def preprocess_test_data(df):
    """Compute features for test data."""
    df_reset = df.reset_index().rename(columns={'Open timestamp milliseconds': 'date'})
    df_long = df_reset.melt(id_vars='date', var_name='symbol', value_name='close')
    df_long['open'] = df_long.groupby('symbol')['close'].shift(1)
    df_long = df_long[['date', 'symbol', 'open', 'close']]
    df_long['returns'] = df_long.groupby('symbol')['close'].pct_change()
    df_long['returns'] = df_long['returns'].fillna(0.0)
    df_long = df_long.set_index(['date', 'symbol'])
    df_long['ret_fwd'] = np.log(
        df_long.groupby(level='symbol')['close'].shift(-1) / df_long['close']
    )

    alphas = compute_alpha_for_ocr_df(df_long, included_cols=['returns', 'ret_fwd', 'close'])
    return alphas.reset_index()


def save_xgboost_predictions(y_true, y_pred, timestamps, symbols, save_dir, filename):
    """Save XGBoost predictions for later evaluation."""
    os.makedirs(save_dir, exist_ok=True)
    
    prediction_data = {
        'y_true': y_true,
        'y_pred': y_pred,
        'timestamps': timestamps,
        'symbols': symbols
    }
    
    filepath = os.path.join(save_dir, f"{filename}.pkl")
    with open(filepath, 'wb') as f:
        pickle.dump(prediction_data, f)
    
    print(f"Saved XGBoost predictions to: {filepath}")


def gen_train_returns_windowed(train_returns_scaled_df: pd.DataFrame, window_size: int) -> np.ndarray:
    """Generate windowed training returns."""
    # Convert DataFrame to NumPy array
    train_returns_np = train_returns_scaled_df.to_numpy()

    # Calculate the number of resulting samples
    num_time_steps, num_features = train_returns_np.shape
    num_samples = num_time_steps - window_size + 1

    step = window_size // 2
    # Create the windowed array using list comprehension and NumPy
    if num_samples > 0:
        train_returns_windowed = np.array([
            train_returns_np[i:i + window_size, :]
            for i in range(0, num_samples, step)
        ])
    else:
        # Handle cases where the data is shorter than the window size
        train_returns_windowed = np.empty((0, window_size, num_features))

    print(f'Generated train_returns_windowed shape: {train_returns_windowed.shape}')
    return train_returns_windowed


def train_cluster_models_sequential(
        clustered_windows_list,
        model_name,
        config,
        window_size,
        num_features,
        scaler,
        total_initial_windows,
        limit_total,
        N
):
    """
    Train models for each cluster sequentially and collect generated samples.
    Returns the concatenated generated samples.
    """
    generated_samples_list = []
    
    for cluster_idx, cluster_windows in enumerate(clustered_windows_list):
        num_windows_in_cluster = cluster_windows.shape[0]
        if num_windows_in_cluster == 0:
            print(f"Skipping Cluster {cluster_idx}: No windows.")
            continue
            
        # Ensure total_initial_windows is not zero to avoid division by zero
        if total_initial_windows == 0:
            print("Warning: total_initial_windows is zero, cannot calculate proportions.")
            cluster_proportion = 1.0 / len(clustered_windows_list) if len(clustered_windows_list) > 0 else 0
        else:
            cluster_proportion = num_windows_in_cluster / total_initial_windows

        limit_cluster = max(1, int(round(limit_total * cluster_proportion)))
        print(f"Cluster {cluster_idx}: {num_windows_in_cluster} windows ({cluster_proportion:.2%}), target samples: {limit_cluster}.")
        
        print(f"Starting training for Cluster {cluster_idx} with {cluster_windows.shape[0]} windows...")
        
        # Create a new model instance for each cluster
        dr_model_cluster = initialize_model(model_name, config, window_size, num_features, scaler)
        
        start_train_time = time.perf_counter()
        dr_model_cluster.fit(cluster_windows, N)
        end_train_time = time.perf_counter()
        print(f"Cluster {cluster_idx} training time: {end_train_time - start_train_time:.2f} s")
        
        # Generate samples
        generated_samples_cluster = None
        try:
            generated_samples_cluster = dr_model_cluster.generate(limit_cluster)
            if generated_samples_cluster is None or generated_samples_cluster.shape[0] == 0:
                print(f"Warning: Model for cluster {cluster_idx} generated no samples.")
                generated_samples_cluster = None
        except Exception as e:
            print(f"Error generating samples for cluster {cluster_idx}: {e}")
            generated_samples_cluster = None

        if generated_samples_cluster is not None:
            generated_samples_list.append(generated_samples_cluster)
            
        print(f"Finished training and generation for Cluster {cluster_idx}.")

    if not generated_samples_list:
        print("No samples were generated by any cluster model.")
        return None

    try:
        generated_samples_final = np.concatenate(generated_samples_list, axis=0)
        print(f'Final concatenated generated samples shape: {generated_samples_final.shape}')
    except ValueError as e:
        print(f"Error concatenating generated samples: {e}")
        return None

    return generated_samples_final


def compute_features_sequential(processed_gen_dfs: List[pd.DataFrame]) -> List[pd.DataFrame]:
    """
    Compute alpha features for a list of DataFrames sequentially.
    """
    alphas_dfs_all = []
    total_dfs = len(processed_gen_dfs)
    
    if not processed_gen_dfs:
        print("Warning: No DataFrames to process.")
        return []

    print(f"Starting sequential alpha computation for {total_dfs} DataFrames...")

    try:
        for i, df in enumerate(processed_gen_dfs):
            if i % 100 == 0:
                print(f"  Processing DataFrame {i + 1}/{total_dfs}...")
            alpha_df = compute_alpha_for_ocr_df(df)
            alphas_dfs_all.append(alpha_df)
    except Exception as e:
        print(f"An error occurred during alpha computation: {e}")
        return []

    print(f"Finished sequential alpha computation. Computed alphas for {len(alphas_dfs_all)} DataFrames.")
    return alphas_dfs_all


def backtest(config: Dict[str, Any]):
    """
    Main backtesting function that processes the entire generation-based strategy.
    """
    # Load data based on configuration
    combined_data = load_data(
        config['data']['start_date'],
        config['data']['end_date'],
        folder=config['data']['data_path'],
        basename=os.path.basename(config['data']['data_path']),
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
    symbols_limit = FIXED_PARAMS['symbols_limit']
    num_clusters = FIXED_PARAMS['num_clusters']
    trading_fee = get_trading_fee(config)
    trading_strategy = config['trading']['strategy']
    model_name = config['model']['name']
    
    # Generate prefix with timestamp
    prefix = f"{FIXED_PARAMS['prefix_base']}_{int(time.time())}"
    file_id = prefix.split('_')[-1]  # Extract timestamp as file ID
    
    start_dt = pd.to_datetime(config['data']['start_date'])
    end_dt = pd.to_datetime(config['data']['end_date'])
    daily_periods = pd.date_range(start=start_dt, end=end_dt, freq='D')

    pnl_log = []
    equity_curve = []
    first_trading_start = None

    simulator = TradeSimulator(initial_cash=10000.0, margin_ratio=2, trade_fee_rate=trading_fee)

    # Generate curve file name
    curve_file_name = f"{prefix}_top{symbols_limit}_fee{math.ceil(trading_fee*10000)}_equity_curve_" \
                      f"{model_name}_{look_back_days}_{trading_days}_{trading_strategy}.csv"

    # Create directory for saving XGBoost predictions with new structure
    xgb_predictions_base_dir = "xgboost_predictions"
    xgb_predictions_dir = os.path.join(xgb_predictions_base_dir, model_name, file_id)
    os.makedirs(xgb_predictions_dir, exist_ok=True)

    for i in range(0, len(daily_periods) - look_back_days - trading_days + 1, trading_days):
        if i + look_back_days + trading_days >= len(daily_periods):
            break

        lookback_start = daily_periods[i]
        lookback_end = daily_periods[i + look_back_days] - pd.Timedelta(hours=1)
        trading_start = daily_periods[i + look_back_days]
        trading_end = daily_periods[i + look_back_days + trading_days] - pd.Timedelta(hours=1)
        
        if trading_start > end_dt:
            break

        # Track the first trading start time for TensorBoard logging
        if first_trading_start is None:
            first_trading_start = trading_start

        trading_start_adjusted = trading_start - pd.Timedelta(hours=window_size-1)
        test_data_original = combined_data[(combined_data.index >= trading_start) & (combined_data.index <= trading_end)]
        train_data = combined_data[(combined_data.index >= lookback_start) & (combined_data.index <= lookback_end)]
        test_data = combined_data[
            (combined_data.index >= trading_start_adjusted) & 
            (combined_data.index <= trading_end)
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
        test_data_original = test_data_original[valid_symbols].fillna(method='ffill')

        if train_data.empty or test_data.empty:
            print(f"Skipping iteration {i}: Empty training or testing data after filtering.")
            continue
            
        print(f"Params: model={model_name}, days={look_back_days}-{trading_days}, "
              f"symbols={len(valid_symbols)}/{len(coverage_symbols)}, strategy={trading_strategy}")

        # 2) Compute log-returns
        train_returns_raw = np.log(train_data).diff().dropna()
        test_returns_raw = np.log(test_data).diff().dropna()
        test_returns_raw_original = np.log(test_data_original).diff().dropna()
        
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
        print('Original test returns start time:', test_returns_raw_original.index[0])

        # 4) K-Means Clustering and Model Training (Sequential)
        data_array = train_returns_scaled.values.astype(np.float32)
        T, N = data_array.shape

        # Create sliding windows from the entire training data
        windows = create_sliding_windows(data_array, window_size)
        if windows is None or windows.shape[0] < num_clusters:
            print(f"Skipping iteration {i}: Not enough training windows ({windows.shape[0] if windows is not None else 0}) for clustering.")
            continue

        print(f'Total training windows shape: {windows.shape}')

        # Split windows into clusters using K-Means
        clustered_windows_list = split_by_kmeans(windows, k=num_clusters)
        if not clustered_windows_list:
            print(f"Skipping iteration {i}: K-Means clustering failed or returned no clusters.")
            continue

        # Determine total number of samples to generate
        total_initial_windows = windows.shape[0]
        sample_limit = 0  # Or your desired limit
        target_samples_total = len(train_returns_scaled) // window_size * 2
        if sample_limit > 0:
            limit_total = min(sample_limit, target_samples_total)
        else:
            limit_total = target_samples_total

        print(f"Target total generated samples: {limit_total}")
        ts = trading_start.strftime('%Y%m%d') + '_' + model_name + '_' + str(window_size) + '_' + str(num_clusters)
        
        # Create structured save path for saved_returns: saved_returns/model_name/file_id/
        saved_returns_base_dir = "saved_returns"
        save_path = os.path.join(saved_returns_base_dir, model_name, file_id)
        os.makedirs(save_path, exist_ok=True)
        loaded_from_disk = False
        
        if model_name == 'original':  # Directly use the original data to test
            train_returns_windowed = gen_train_returns_windowed(train_returns_scaled, window_size)
            generated_samples = train_returns_windowed
            print('Using original data to test')
        else:
            try:
                generated_samples, train_returns_windowed, _ = load_returns(save_path, ts)
                print(f'Loaded generated samples from disk for {ts}')
                loaded_from_disk = True
            except FileNotFoundError:
                print(f'No generated samples found for {ts}, training from scratch')
                generated_samples = train_cluster_models_sequential(
                    clustered_windows_list=clustered_windows_list,
                    model_name=model_name,
                    config=config,
                    window_size=window_size,
                    num_features=len(valid_symbols),
                    scaler=scaler,
                    total_initial_windows=total_initial_windows,
                    limit_total=limit_total,
                    N=N
                )
                train_returns_windowed = gen_train_returns_windowed(train_returns_scaled, window_size)

        if generated_samples is None or generated_samples.shape[0] == 0:
            print(f"Skipping iteration {i}: No samples generated from cluster models.")
            continue

        if model_name != 'original':
            save_returns(generated_samples, train_returns_windowed, scaler, save_path, timestamp=ts)

        # Process generated samples into DataFrames
        processed_gen_dfs = process_generated_samples(
            generated_samples,
            scaler
        )
        if not processed_gen_dfs:
            print(f"Skipping iteration {i}: No processed generated samples.")
            continue

        # Compute alpha features sequentially
        alphas_dfs = compute_features_sequential(processed_gen_dfs)
        if not alphas_dfs:
            print(f"Skipping iteration {i}: Alpha computation failed or yielded no results.")
            continue

        # Train XGBoost
        xgb_model = train_xgboost_for_future_log_return(alphas_dfs, ts + '_' + prefix, model_name, file_id)
        test_features = preprocess_test_data(test_data)
        
        # ===== NEW: Make predictions and save y_true, y_pred =====
        # Get features for prediction (exclude the target variable and unnecessary columns)
        features_to_exclude = ['date', 'symbol', 'future_price', 'ret_fwd']
        X_test_features = test_features.drop(columns=features_to_exclude, errors='ignore')
        
        # Make predictions
        y_pred = xgb_model.predict(X_test_features)
        
        # Get true values (ret_fwd) - these are the actual future returns we want to predict
        y_true = test_features['ret_fwd'].values
        
        # Get timestamps and symbols for evaluation
        timestamps = test_features['date'].values
        symbols = test_features['symbol'].values
        
        # Save XGBoost predictions for evaluation with new structure
        # Format: xgboost_predictions/model_name/file_id/filename.pkl
        prediction_filename = f"xgb_predictions_{ts}_{trading_start.strftime('%Y%m%d')}"
        
        save_xgboost_predictions(
            y_true=y_true,
            y_pred=y_pred,
            timestamps=timestamps,
            symbols=symbols,
            save_dir=xgb_predictions_dir,
            filename=prediction_filename
        )
        # ===== END NEW SECTION =====
        
        # Run trading simulation
        datatimes, portfolio_values = simulate_long_short_portfolio(
            xgb_model,
            simulator,
            test_features,
            start_date=trading_start.strftime('%Y-%m-%d'),
            end_date=trading_end.strftime('%Y-%m-%d'),
            frequency="hourly",
            symbols_set=valid_symbols,
            original_test_data=test_data,
            strategy=trading_strategy,
        )
        
        # Merge datetimes and portfolio_values into equity_curve
        eq_curve_part = list(zip(datatimes, portfolio_values))
        print('eq_curve_part last', eq_curve_part[-1])
        
        # Merge the partial equity curve into the main equity_curve
        if eq_curve_part:
            # Remove duplicates to avoid repeated timestamps
            if equity_curve and eq_curve_part:
                last_time_in_main = equity_curve[-1][0]
                eq_curve_part = [(t, eq) for (t, eq) in eq_curve_part if t != last_time_in_main]
            
            # Log to TensorBoard for this iteration
            if first_trading_start is not None:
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
        plt.title('Equity Curve Over Time - Generation-based Strategy')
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