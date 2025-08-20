import os
import glob
import re
import pandas as pd
import numpy as np
import yaml
import pickle
from typing import Dict, Any, List
from collections import defaultdict
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import spearmanr


def load_config(config_path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def compute_tail_metrics(returns, alpha=0.05):
    """
    Compute tail risk metrics: VaR and Expected Shortfall (ES).
    
    Parameters:
    -----------
    returns : pd.Series
        Series of returns
    alpha : float
        Significance level (default 0.05 for 95% confidence)
    
    Returns:
    --------
    dict: Dictionary containing VaR and ES values
    """
    if len(returns) == 0:
        return {'var': np.nan, 'es': np.nan}
    
    # Sort returns in ascending order
    sorted_returns = returns.sort_values()
    
    # Calculate VaR as the alpha-quantile (negative for losses)
    var = sorted_returns.quantile(alpha)
    
    # Calculate Expected Shortfall (ES) as the mean of returns below VaR
    tail_returns = sorted_returns[sorted_returns <= var]
    if len(tail_returns) > 0:
        es = tail_returns.mean()
    else:
        es = var  # Fallback if no returns below VaR
    
    return {
        'var': -var,  # Convert to positive value for loss representation
        'es': -es     # Convert to positive value for loss representation
    }


def compute_metrics(df, trading_frequency='hourly', alpha=0.05):
    """
    Compute performance metrics for a given equity DataFrame.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'Time' and 'Equity' columns
    trading_frequency : str
        'hourly' or 'daily' for annualization
    alpha : float
        Significance level for VaR and ES calculations
    
    Returns:
    --------
    dict: Dictionary containing all computed metrics
    """
    # Make a copy to avoid modifying original data
    df = df.copy()
    
    # Convert the Time column to datetime and sort by it
    df['Time'] = pd.to_datetime(df['Time'], errors='coerce')
    df.sort_values('Time', inplace=True)

    df['returns'] = df['Equity'].pct_change().fillna(0)

    # Annualization factor
    if trading_frequency == 'daily':
        ann_factor = 252
    elif trading_frequency == 'hourly':
        ann_factor = 8760
    else:
        ann_factor = 252

    # Sharpe Ratio
    mean_ret = df['returns'].mean()
    std_ret = df['returns'].std()
    sharpe = (mean_ret / std_ret) * np.sqrt(ann_factor) if std_ret and std_ret > 0 else np.nan

    # Maximum Drawdown
    df['cummax_equity'] = df['Equity'].cummax()
    df['drawdown'] = (df['Equity'] - df['cummax_equity']) / df['cummax_equity']
    max_drawdown = df['drawdown'].min()

    # CAGR
    start_equity = df['Equity'].iloc[0]
    end_equity = df['Equity'].iloc[-1]
    total_days = (df['Time'].iloc[-1] - df['Time'].iloc[0]).days
    total_years = total_days / 365.0 if total_days > 0 else 1e-9
    
    if start_equity > 0 and total_years > 0:
        cagr = (end_equity / start_equity) ** (1 / total_years) - 1
    else:
        cagr = np.nan

    # Compute tail risk metrics (VaR and Expected Shortfall)
    tail_metrics = compute_tail_metrics(df['returns'], alpha=alpha)

    return {
        'cagr': cagr,
        'sharpe': sharpe,
        'max_drawdown': max_drawdown,
        'var': tail_metrics['var'],
        'expected_shortfall': tail_metrics['es']
    }


def calc_ic_ir_cross_sectional(df):
    """
    Calculate Information Coefficient (IC) and Information Ratio (IR) for cross-sectional data.
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame with 'timestamp', 'y_true', and 'y_pred' columns
    Returns:
    --------
    tuple: (IC mean, IR)
    """
    ic_list = []
    for t, group in df.groupby("timestamp"):
        if group["y_true"].nunique() <= 1 or group["y_pred"].nunique() <= 1:
            continue
        ic, _ = spearmanr(group["y_true"], group["y_pred"])
        if not np.isnan(ic):
            ic_list.append(ic)

    if len(ic_list) == 0:
        return np.nan, np.nan

    ic_array = np.array(ic_list)
    ic_mean = np.mean(ic_array)
    ic_std = np.std(ic_array) + 1e-8  
    ir = ic_mean / ic_std
    return ic_mean, ir


def get_strategy_info_from_config(config: Dict[str, Any]) -> str:
    """
    Extract strategy information from config for XGBoost evaluation.
    """
    strategy_parts = []
    
    # Check predictive utility strategy
    if config.get('predictive_utility', {}).get('do_predictive_utility', False):
        pred_strategy = config.get('predictive_utility', {}).get('strategy', 'unknown')
        strategy_parts.append(f"predictive_utility_{pred_strategy}")
    
    # Check statistical arbitrage strategy
    if config.get('statistical_arbitrage', {}).get('do_statistical_arbitrage', False):
        strategy_parts.append("statistical_arbitrage")
    
    # Check model info
    model_name = config.get('model', {}).get('name', 'unknown_model')
    strategy_parts.append(model_name)
    
    return "_".join(strategy_parts) if strategy_parts else "unknown_strategy"


def evaluate_xgboost_predictions(config: Dict[str, Any]):
    """
    Evaluate XGBoost predictions with IC/IR metrics using new directory structure.
    Directory structure: xgboost_predictions/model_name/file_id/prediction_files.pkl
    """
    print(f"\n{'='*100}")
    print("XGBOOST PREDICTION EVALUATION")
    print(f"{'='*100}")
    
    predictions_base_dir = "xgboost_predictions"
    
    if not os.path.exists(predictions_base_dir):
        print(f"XGBoost predictions directory not found: {predictions_base_dir}")
        return
    
    # Check evaluation mode
    evaluate_by_year_flag = config['evaluation'].get('evaluate_by_year', False)
    
    # Collect all prediction results with metadata
    all_results = []
    
    # Traverse the new directory structure: model_name/file_id/prediction_files
    for model_name in sorted(os.listdir(predictions_base_dir)):
        model_path = os.path.join(predictions_base_dir, model_name)
        if not os.path.isdir(model_path):
            continue
            
        for file_id in sorted(os.listdir(model_path)):
            file_id_path = os.path.join(model_path, file_id)
            if not os.path.isdir(file_id_path):
                continue
            
            # Collect all prediction dataframes for this model/file_id combination
            prediction_dfs = []
            
            for pred_file in os.listdir(file_id_path):
                if pred_file.endswith('.pkl'):
                    result_path = os.path.join(file_id_path, pred_file)
                    
                    try:
                        with open(result_path, "rb") as f:
                            data = pickle.load(f)
                            df = pd.DataFrame(data)
                            
                            # Rename columns if necessary
                            if "timestamps" in df.columns:
                                df.rename(columns={"timestamps": "timestamp"}, inplace=True)
                            if "symbols" in df.columns:
                                df.rename(columns={"symbols": "symbol"}, inplace=True)
                                
                            df["timestamp"] = pd.to_datetime(df["timestamp"])
                            prediction_dfs.append(df)
                            
                    except Exception as e:
                        print(f"Error loading {result_path}: {e}")
                        continue
            
            if prediction_dfs:
                # Combine all predictions for this model/file_id
                combined_df = pd.concat(prediction_dfs, ignore_index=True)
                all_results.append({
                    'model_name': model_name,
                    'file_id': file_id,
                    'df': combined_df
                })
    
    if not all_results:
        print("No XGBoost prediction data found.")
        return
    
    if evaluate_by_year_flag:
        # Group results by year and display per-year metrics for each model/file_id
        print(f"\n{'Strategy':<25} {'Type':<20} {'File_ID':<12} {'Year':<6} {'MSE':<12} {'MAE':<8} {'IC':<8} {'IR':<8}")
        print("-" * 100)
        
        for result in all_results:
            model_name = result['model_name']
            file_id = result['file_id']
            df = result['df']
            
            # Group by year
            df['year'] = df['timestamp'].dt.year
            yearly_groups = df.groupby('year')
            
            for year, year_df in yearly_groups:
                y_true = year_df["y_true"].values
                y_pred = year_df["y_pred"].values
                
                # Remove NaN values
                valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred))
                y_true = y_true[valid_mask]
                y_pred = y_pred[valid_mask]
                year_df_clean = year_df[valid_mask].reset_index(drop=True)
                
                if len(y_true) == 0:
                    continue
                
                mse = mean_squared_error(y_true, y_pred)
                mae = mean_absolute_error(y_true, y_pred)
                ic, ir = calc_ic_ir_cross_sectional(year_df_clean)
                
                print(f"{model_name:<25} {'xgboost':<20} {file_id:<12} {year:<6} "
                      f"{mse:<12.6f} {mae:<8.6f} {ic:<8.4f} {ir:<8.4f}")
    else:
        # Display overall metrics for each model/file_id combination
        print(f"\n{'Strategy':<25} {'Type':<20} {'File_ID':<12} {'MSE':<12} {'MAE':<8} {'IC':<8} {'IR':<8}")
        print("-" * 100)
        
        for result in all_results:
            model_name = result['model_name']
            file_id = result['file_id']
            df = result['df']
            
            y_true = df["y_true"].values
            y_pred = df["y_pred"].values
            
            # Remove NaN values
            valid_mask = ~(np.isnan(y_true) | np.isnan(y_pred))
            y_true = y_true[valid_mask]
            y_pred = y_pred[valid_mask]
            df_clean = df[valid_mask].reset_index(drop=True)
            
            if len(y_true) == 0:
                print(f"{model_name:<25} {'xgboost':<20} {file_id:<12} No valid data")
                continue
            
            mse = mean_squared_error(y_true, y_pred)
            mae = mean_absolute_error(y_true, y_pred)
            ic, ir = calc_ic_ir_cross_sectional(df_clean)
            
            print(f"{model_name:<25} {'xgboost':<20} {file_id:<12} "
                  f"{mse:<12.6f} {mae:<8.6f} {ic:<8.4f} {ir:<8.4f}")
            
            

def parse_statistical_arbitrage_filename(filename):
    """
    Parse statistical arbitrage filename pattern:
    "statistical_arbitrage_1754836663_top100_fee0_equity_curve_ae_window1_500_15_OU_2020-01-01_2024-12-31.csv"
    
    Returns:
    --------
    dict: Parsed components or None if no match
    """
    match = re.search(r'statistical_arbitrage_(\d+)_top\d+_fee(\d+)_equity_curve_([a-zA-Z0-9_]+?)_\d+_\d+_OU_', 
                      os.path.basename(filename))
    
    if match:
        return {
            'file_id': match.group(1),
            'fee_level': match.group(2),
            'strategy': match.group(3),
            'strategy_type': 'statistical_arbitrage'
        }
    return None


def parse_predictive_utility_filename(filename):
    """
    Parse predictive utility filename pattern:
    "predictive_utility_1754836663_top100_fee0_equity_curve_coscigan_windowed_500_30_long_only_20.csv"
    
    Returns:
    --------
    dict: Parsed components or None if no match
    """
    match = re.search(r'predictive_utility_(\d+)_top\d+_fee(\d+)_equity_curve_([a-zA-Z0-9_]+)_\d+_\d+_([a-zA-Z_]+\d*)', 
                      os.path.basename(filename))
    
    if match:
        return {
            'file_id': match.group(1),
            'fee_level': match.group(2),
            'strategy': match.group(3), 
            'trading_strategy': match.group(4),
            'strategy_type': 'predictive_utility'
        }
    return None


def parse_filename(filename):
    """
    Try to parse filename with both patterns and return the result.
    
    Returns:
    --------
    dict: Parsed components or None if no match
    """
    # Try statistical arbitrage pattern first
    result = parse_statistical_arbitrage_filename(filename)
    if result:
        return result
    
    # Try predictive utility pattern
    result = parse_predictive_utility_filename(filename)
    if result:
        return result
    
    return None


def evaluate_full_period(config: Dict[str, Any]):
    """
    Evaluate strategies over the full time period.
    """
    file_pattern = config['evaluation']['file_pattern']
    alpha = config['evaluation']['alpha']
    trading_frequency = config['evaluation']['trading_frequency']
    
    # Find all equity curve files
    file_path_pattern = os.path.join(file_pattern)
    all_files = glob.glob(file_path_pattern)
    
    if not all_files:
        print(f"No files found matching pattern: {file_path_pattern}")
        return
    
    print(f"\n{'='*100}")
    print(f"FULL PERIOD EVALUATION (α={alpha}, frequency={trading_frequency})")
    print(f"{'='*100}")
    print(f"{'Strategy':<25} {'Type':<20} {'File_ID':<12} {'Fee':<6} {'CAGR(%)':<10} {'Sharpe':<8} {'MDD(%)':<8} {'VaR':<8} {'ES':<8}")
    print("-" * 100)
    
    for file_path in sorted(all_files):
        try:
            # Parse filename to extract metadata
            parsed = parse_filename(file_path)
            if not parsed:
                print(f"Warning: Could not parse filename {os.path.basename(file_path)}")
                continue
            
            # Load and process data
            df = pd.read_csv(file_path)
            if 'Time' not in df.columns or 'Equity' not in df.columns:
                print(f"Warning: Missing required columns in {os.path.basename(file_path)}")
                continue
            
            # Compute metrics
            metrics = compute_metrics(df, trading_frequency=trading_frequency, alpha=alpha)
            
            # Format output
            strategy_name = parsed['strategy']
            strategy_type = parsed['strategy_type']
            file_id = parsed['file_id']
            fee_str = f"fee{parsed['fee_level']}"
            
            # Handle additional strategy info for predictive utility
            if 'trading_strategy' in parsed:
                strategy_name = f"{strategy_name}_{parsed['trading_strategy']}"
            
            cagr_pct = metrics['cagr'] * 100 if not np.isnan(metrics['cagr']) else np.nan
            mdd_pct = abs(metrics['max_drawdown']) * 100 if not np.isnan(metrics['max_drawdown']) else np.nan
            
            print(f"{strategy_name:<25} {strategy_type:<20} {file_id:<12} {fee_str:<6} "
                  f"{cagr_pct:<10.4f} {metrics['sharpe']:<8.4f} {mdd_pct:<8.4f} "
                  f"{metrics['var']:<8.4f} {metrics['expected_shortfall']:<8.4f}")
            
        except Exception as e:
            print(f"Error processing {os.path.basename(file_path)}: {e}")
            continue


def evaluate_by_year(config: Dict[str, Any]):
    """
    Evaluate strategies year by year.
    """
    file_pattern = config['evaluation']['file_pattern']
    alpha = config['evaluation']['alpha']
    trading_frequency = config['evaluation']['trading_frequency']
    years = config['evaluation']['years']
    
    # Find all equity curve files
    file_path_pattern = os.path.join(file_pattern)
    all_files = glob.glob(file_path_pattern)
    
    if not all_files:
        print(f"No files found matching pattern: {file_path_pattern}")
        return
    
    print(f"\n{'='*100}")
    print(f"YEARLY EVALUATION (α={alpha}, frequency={trading_frequency})")
    print(f"{'='*100}")
    
    for year in years:
        print(f"\n{'='*80}")
        print(f"YEAR {year}")
        print(f"{'='*80}")
        print(f"{'Strategy':<25} {'Type':<20} {'File_ID':<12} {'Fee':<6} {'CAGR(%)':<10} {'Sharpe':<8} {'MDD(%)':<8} {'VaR':<8} {'ES':<8}")
        print("-" * 100)
        
        for file_path in sorted(all_files):
            try:
                # Parse filename to extract metadata
                parsed = parse_filename(file_path)
                if not parsed:
                    continue
                
                # Load and process data
                df = pd.read_csv(file_path)
                if 'Time' not in df.columns or 'Equity' not in df.columns:
                    continue
                
                df['Time'] = pd.to_datetime(df['Time'], errors='coerce')
                df.sort_values('Time', inplace=True)
                
                # Filter for the specific year
                df_year = df[df['Time'].dt.year == year].copy()
                
                if df_year.empty or len(df_year) <= 1:
                    continue
                
                # Compute metrics for this year
                metrics = compute_metrics(df_year, trading_frequency=trading_frequency, alpha=alpha)
                
                # Format output
                strategy_name = parsed['strategy']
                strategy_type = parsed['strategy_type']
                file_id = parsed['file_id']
                fee_str = f"fee{parsed['fee_level']}"
                
                # Handle additional strategy info for predictive utility
                if 'trading_strategy' in parsed:
                    strategy_name = f"{strategy_name}_{parsed['trading_strategy']}"
                
                cagr_pct = metrics['cagr'] * 100 if not np.isnan(metrics['cagr']) else np.nan
                mdd_pct = abs(metrics['max_drawdown']) * 100 if not np.isnan(metrics['max_drawdown']) else np.nan
                
                print(f"{strategy_name:<25} {strategy_type:<20} {file_id:<12} {fee_str:<6} "
                      f"{cagr_pct:<10.4f} {metrics['sharpe']:<8.4f} {mdd_pct:<8.4f} "
                      f"{metrics['var']:<8.4f} {metrics['expected_shortfall']:<8.4f}")
                
            except Exception as e:
                print(f"Error processing {os.path.basename(file_path)} for year {year}: {e}")
                continue

