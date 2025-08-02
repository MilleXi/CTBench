import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def generate_positions(symbol_scores, prices_dict, free_cash, strategy="long_short_50"):
    """
    Generate target positions based on symbol scores and strategy.
    
    Args:
        symbol_scores: List of tuples (symbol, score)
        prices_dict: Dictionary of symbol -> price
        free_cash: Available cash for allocation
        strategy: Strategy to use for position generation
            - "long_short_50": Long top 50%, short bottom 50%
            - "long_only": Long only top 20% (configurable)
            - "proportion": Allocate based on absolute score proportionally
    
    Returns:
        Dictionary of symbol -> target_quantity
    """
    if len(symbol_scores) < 2:
        return {}
    
    # Sort symbols by predicted score (highest first)
    symbol_scores.sort(key=lambda x: x[1], reverse=True)
    target_positions = {}
    
    if strategy == "long_short_50":
        # Long top 50%, short bottom 50%
        half_size = len(symbol_scores) // 2
        num_positions = min(50, half_size)
        
        top_n = symbol_scores[:num_positions]
        bottom_n = symbol_scores[-num_positions:]
        
        allocation_each = free_cash / 100.0
        
        # Long positions
        for sym, _ in top_n:
            if sym in prices_dict and prices_dict[sym] > 0:
                target_positions[sym] = allocation_each / prices_dict[sym]
        
        # Short positions
        for sym, _ in bottom_n:
            if sym in prices_dict and prices_dict[sym] > 0:
                target_positions[sym] = -allocation_each / prices_dict[sym]
    
    elif strategy.startswith("long_only"):
        # Extract percentage if specified (default 20%)
        if "_" in strategy and strategy.split("_")[-1].replace("%", "").isdigit():
            pct = int(strategy.split("_")[-1].replace("%", ""))
        else:
            pct = 20
        
        # Long only top X%
        num_positions = max(1, int(len(symbol_scores) * pct / 100))
        top_n = symbol_scores[:num_positions]
        
        allocation_each = free_cash / len(top_n) if top_n else 0
        
        for sym, _ in top_n:
            if sym in prices_dict and prices_dict[sym] > 0:
                target_positions[sym] = allocation_each / prices_dict[sym]
    
    elif strategy == "proportion":
        # Allocate based on absolute score proportionally
        # Positive scores = long, negative scores = short
        
        # Calculate total absolute score
        total_abs_score = sum(abs(score) for _, score in symbol_scores)
        
        if total_abs_score > 0:
            for sym, score in symbol_scores:
                if sym in prices_dict and prices_dict[sym] > 0:
                    # Allocation proportional to absolute score
                    allocation = free_cash * (abs(score) / total_abs_score)
                    
                    # Direction based on sign of score
                    if score > 0:
                        target_positions[sym] = allocation / prices_dict[sym]  # Long
                    elif score < 0:
                        target_positions[sym] = -allocation / prices_dict[sym]  # Short
    
    return target_positions

def simulate_long_short_portfolio(
    xgb_model,
    trade_simulator,
    all_preprocessed_df: pd.DataFrame,
    start_date="2023-01-01",
    end_date="2023-06-30",
    plot_filename="",
    frequency="hourly",
    symbols_set=None,
    price_manager= None,
    original_test_data=None,
    strategy="long_short_50", # "long_short_50", "long_only_20", "proportion"
):
    if not price_manager and not symbols_set:
        raise 'price_manager or symbols_set is required'
    
    verbose = False
    if verbose and original_test_data is not None:
        print('original_test_data', original_test_data.head())
        print('original_test_data', original_test_data.tail())
        print('original_test_data', original_test_data.index)
        print('original_test_data', original_test_data.columns)
    print('Trading from', start_date, 'to', end_date)
    # Step increment: 24 hours for daily steps, otherwise 1 hour.
    step_hours = 24 if frequency == "daily" else 1

    # Prepare the feature data (indexed by date and symbol)
    all_preprocessed_df['date'] = pd.to_datetime(all_preprocessed_df['date'], utc=True)
    all_preprocessed_df.sort_values(['date','symbol'], inplace=True)
    if 'ret_fwd' in all_preprocessed_df.columns:
        # all_preprocessed_df.drop(columns=['ret_fwd'], inplace=True)
        all_preprocessed_df.rename(columns={'ret_fwd': 'future_log_return'}, inplace=True)
    multi_df = all_preprocessed_df.set_index(['date','symbol'])
    
    # Get expected feature names from the model
    model_features = xgb_model.get_booster().feature_names
    if model_features is None: # Fallback for older XGBoost versions or if names not stored
            model_features = xgb_model.feature_names_in_

    # Create timezone-aware datetimes for start and end.
    dt_start = datetime.datetime.strptime(start_date, "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
    dt_end   = datetime.datetime.strptime(end_date,   "%Y-%m-%d").replace(tzinfo=datetime.timezone.utc)
    
    portfolio_values = []
    date_stamps = []
    
    current_dt = dt_start
    while current_dt <= dt_end:
        dt_tag = str(current_dt)
        timestamp_s = int(current_dt.timestamp())
        
        if symbols_set:
            symbols_available = symbols_set
        else:
            symbols_available = price_manager.get_available_symbols(timestamp_s)
        if not symbols_available:
            current_dt += datetime.timedelta(hours=step_hours)
            continue
        
        # Get current prices for the symbols.
        prices_dict = {}
        for sym in symbols_available:
            try:
                info = multi_df.loc[(current_dt, sym)]
                if info["close"] <= 0:
                    continue
                prices_dict[sym] = info["close"]
                if verbose and sym.lower() == 'btcusdt':
                    print('sym', sym, 'date', current_dt, timestamp_s, 'price', info["close"])
            except KeyError:
                # This symbol doesn't have data for this timestamp in multi_df
                continue
        if not prices_dict:
            current_dt += datetime.timedelta(hours=step_hours)
            continue
        
        # Update prices in the simulator.
        trade_simulator.update_prices(prices_dict)

        batch_features_list = []
        batch_symbols_list = []
        batch_actual_returns = [] # To store actual returns for debug info later

        symbols_to_process = list(prices_dict.keys()) # Create a list to iterate over
        for sym in symbols_to_process:
            try:
                row_series = multi_df.loc[(current_dt, sym)]
                if isinstance(row_series, pd.DataFrame):
                    row_series = row_series.iloc[0]

                row_df = row_series.to_frame().T
            except KeyError:
                print(f"Data disappeared for {sym} at {current_dt} between price check and feature retrieval.")
                prices_dict.pop(sym, None)
                continue

            # Prepare features, ensuring alignment with model's expected features
            # features_to_exclude = ["date", "symbol", "future_price", "future_log_return", "open", "close"]
            cols_to_use = [f for f in model_features if f in row_df.columns]
            X = row_df[cols_to_use]
            X = X.reindex(columns=model_features, fill_value=np.nan)

            if X.isnull().any().any():
                # Decide how to handle NaNs - Option 1: Skip symbol, Option 2: Impute (not shown here)
                nan_features = X.columns[X.isnull().any()].tolist()
                # print(f"Warning: NaN features found for {sym} at {current_dt}: {nan_features}. Skipping symbol for prediction.")
                prices_dict.pop(sym, None) # Remove symbol if features have NaN
                continue

            # Store features and symbol for batch prediction
            batch_features_list.append(X)
            batch_symbols_list.append(sym)
            # Store actual return for later debug info assembly
            batch_actual_returns.append(row_series.get("future_log_return", None))

        # --- Batch Feature Preparation --- END ---

        symbol_scores = []
        debug_info = []

        # --- Batch Prediction --- START ---
        if batch_features_list:
            # Concatenate all feature DataFrames
            batch_X = pd.concat(batch_features_list, ignore_index=True)

            try:
                # Make a single prediction call for the entire batch
                batch_preds = xgb_model.predict(batch_X)

                # Combine symbols with their predicted scores and actual returns
                for sym, pred_score, actual_return in zip(batch_symbols_list, batch_preds, batch_actual_returns):
                    symbol_scores.append((sym, pred_score))
                    debug_info.append((sym, pred_score, actual_return))

            except Exception as e:
                print(f"Error during batch prediction at {current_dt}: {e}")
                symbol_scores = [] # Clear scores as prediction failed
                debug_info = []

        # Compute and print cross-sectional metrics.
        preds = [item[1] for item in debug_info if item[2] is not None]
        acts  = [item[2] for item in debug_info if item[2] is not None]
        if len(preds) > 1 and verbose:
            corr = np.corrcoef(preds, acts)[0, 1]
            print(f"Correlation between predicted and actual returns: {corr:.4f}")
            preds_sign = np.array([1 if p > 0 else 0 for p in preds])
            acts_sign  = np.array([1 if a > 0 else 0 for a in acts])
            direction_accuracy = np.mean(preds_sign == acts_sign)
            print(f"Direction Accuracy: {direction_accuracy:.2%}")
        elif verbose:
            print("Not enough data to compute correlation and direction accuracy.")
        
        if len(symbol_scores) < 2:
            portfolio_values.append(trade_simulator.get_total_value())
            date_stamps.append(current_dt)
            current_dt += datetime.timedelta(hours=step_hours)
            continue
        
        # Generate target positions using the specified strategy
        free_cash = trade_simulator.get_free_cash()
        target_positions = generate_positions(symbol_scores, prices_dict, free_cash, strategy)
        
        # Retrieve the current positions from the simulator.
        current_positions = trade_simulator.get_current_positions()
        all_symbols = set(current_positions.keys()).union(set(target_positions.keys()))
        
        # --- Phase 1: Closing adjustments ---
        # If the current position's sign is opposite to the target, close the entire position.
        # Then if a symbol is held but should be reduced relative to the target, close only the excess.
        for sym in all_symbols:
            current_qty = current_positions.get(sym, {}).get('quantity', 0)
            target_qty = target_positions.get(sym, 0)
            
            # If reversing sign, close the entire position.
            if current_qty > 0 and target_qty < 0:
                trade_simulator.close_position(sym, current_qty, dt_tag)
            elif current_qty < 0 and target_qty > 0:
                trade_simulator.close_position(sym, abs(current_qty), dt_tag)
            else:
                # If no reversal is needed, then only close the excess.
                if target_qty == 0 and current_qty != 0:
                    trade_simulator.close_position(sym, abs(current_qty), dt_tag)
                elif target_qty > 0 and current_qty > target_qty:
                    trade_simulator.close_position(sym, current_qty - target_qty, dt_tag)
                elif target_qty < 0 and current_qty < target_qty:
                    trade_simulator.close_position(sym, target_qty - current_qty, dt_tag)
        
        # --- Phase 2: Opening adjustments ---
        # Refresh current positions after closing adjustments.
        current_positions = trade_simulator.get_current_positions()
        for sym in all_symbols:
            current_qty = current_positions.get(sym, {}).get('quantity', 0)
            target_qty = target_positions.get(sym, 0)
            if current_qty != target_qty:
                delta = target_qty - current_qty
                # For long positions: if additional units are needed.
                if delta > 0 and target_qty > 0:
                    trade_simulator.long(sym, delta, dt_tag)
                # For short positions: if additional units are needed.
                elif delta < 0 and target_qty < 0:
                    trade_simulator.short(sym, abs(delta), dt_tag)
        
        pv = trade_simulator.get_total_value()
        portfolio_values.append(pv)
        date_stamps.append(current_dt)
        
        current_dt += datetime.timedelta(hours=step_hours)
    
    if len(plot_filename) > 0 and portfolio_values:
        plt.figure(figsize=(10, 6))
        plt.plot(date_stamps, portfolio_values, marker='o')
        plt.title(f"Long/Short Portfolio Value Over Time ({frequency.capitalize()} Steps)")
        plt.xlabel("Date/Time")
        plt.ylabel("Portfolio Value (USD)")
        plt.grid(True)
        plt.savefig(plot_filename)
    
    # Return the simulation history for later overall plotting.
    return date_stamps, portfolio_values