from src.data_helpers import load_raw_data
from src.coin_gecko import CoinGeckoClient
from data.features import get_marketcap_usd, get_fdv_usd
import redis
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns # Add imports for plotting
from pandas.plotting import register_matplotlib_converters
register_matplotlib_converters() # Recommended for time series plots
from scipy.cluster import hierarchy
from scipy.spatial import distance
import numpy as np # <-- Add numpy import
import calendar # <-- Add calendar import for month names
import matplotlib.ticker as mtick # <-- Add ticker import for formatting
import yaml

def load_config(path="config/config.yaml"):
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def get_api_key(config):
    return config['api']['api_key']

redis_cli = redis.Redis(host="localhost", port=6379, db=0)
API_KEY = get_api_key(load_config("config/config.yaml"))
cg_client = CoinGeckoClient(api_key=API_KEY, redis_client=redis_cli)

# Helper function to format market cap
def format_market_cap(mc):
    if mc >= 1e12:  # Trillions
        return f"${mc / 1e12:.2f}T"
    elif mc >= 1e9:  # Billions
        return f"${mc / 1e9:.2f}B"
    elif mc >= 1e6:  # Millions
        return f"${mc / 1e6:.2f}M"
    elif mc == 0.0:
        return "$0.0" # Handle zero case explicitly
    else: # Less than a million
        return f"${mc:,.0f}" # Format with commas

def mkp_or_fdv(symbol, price, unix_time, cg_client):
    mkp = get_marketcap_usd(symbol, price, unix_time, cg_client)
    if mkp == 0.0:
        mkp = get_fdv_usd(symbol, price, unix_time, cg_client)
    if mkp == 0.0:
        print(f"Market cap or FDV for {symbol} is 0.0")
    return mkp

def rank_by_last_day_marketcap(df):
    # Get the last trading day row for each symbol (assuming the DataFrame is sorted by timestamp)
    last_day_df = df.groupby(level='symbol').last().copy()
    
    # Extract the maximum (i.e. last) timestamp for each symbol from the multi-index
    # Here we group by the 'symbol' level and extract the max of the 'Open timestamp milliseconds'
    last_timestamps = df.groupby(level='symbol').apply(lambda x: x.index.get_level_values(0).max())
    
    # Convert the timestamps to pandas datetime (in case they're not already)
    last_timestamps = pd.to_datetime(last_timestamps)
    
    # Compute market cap for each symbol using the helper function.
    # We assume that the 'Close' price is used for market cap calculation.
    marketcap = {}
    for symbol in last_day_df.index:
        price = last_day_df.loc[symbol, 'Close']
        # Convert timestamp to Unix time (seconds)
        unix_time = last_timestamps[symbol].timestamp()
        marketcap[symbol] = mkp_or_fdv(symbol, price, unix_time, cg_client)
    
    # Create a series from the market cap dictionary
    marketcap_series = pd.Series(marketcap, name='marketcap')
    
    # Rank symbols by market cap in descending order (highest market cap = rank 1)
    ranks = marketcap_series.rank(method='min', ascending=False)
    
    # Combine results into a DataFrame and sort by rank
    # Ensure the index is set to the symbol for easy lookup later
    result = pd.DataFrame({'marketcap': marketcap_series, 'rank': ranks}, index=marketcap_series.index)
    result = result.sort_values(by='rank')
    return result

def stats_by_marketcap(df, ranks_df):
    """
    Calculates return statistics for different market cap groups.
    Returns a formatted table with stats for top 10, middle 10, and bottom 10 tokens,
    including formatted market cap.
    """
    # Calculate Returns
    df['Return'] = df.groupby(level='symbol')['Close'].pct_change()
    returns_df = df[['Return']].dropna()

    # Get top 10, mid 10, and bottom 10 symbols
    n_symbols = len(ranks_df)
    num_each = 10  # We want 10 symbols in each group

    # Get the symbols for each group
    top_symbols = ranks_df.head(num_each).index.tolist()
    bottom_symbols = ranks_df.tail(num_each).index.tolist()
    
    # Calculate middle group (around median)
    median_rank_loc = n_symbols // 2
    mid_start = median_rank_loc - (num_each // 2)
    middle_symbols = ranks_df.iloc[mid_start:mid_start + num_each].index.tolist()

    # Create a dictionary to store stats for each symbol
    all_stats = {}

    # Function to calculate stats for a symbol
    def get_symbol_stats(symbol_returns, market_cap):
        return {
            'Market Cap': format_market_cap(market_cap), # Add formatted market cap
            'Mean': f"{symbol_returns.mean():.4%}",
            'Median': f"{symbol_returns.median():.4%}",
            'Min': f"{symbol_returns.min():.4%}",
            'Max': f"{symbol_returns.max():.4%}",
            'Std': f"{symbol_returns.std():.4%}"
        }

    # Calculate stats for each group
    for symbol in top_symbols + middle_symbols + bottom_symbols:
        symbol_data = returns_df[returns_df.index.get_level_values('symbol') == symbol]
        # Get the market cap from the ranks_df
        market_cap_value = ranks_df.loc[symbol, 'marketcap']
        all_stats[symbol] = get_symbol_stats(symbol_data['Return'], market_cap_value) # Pass market cap

    # Create DataFrame with the stats
    stats_df = pd.DataFrame.from_dict(all_stats, orient='index')

    # Ensure Market Cap is the first column if desired
    stats_df = stats_df[['Market Cap', 'Mean', 'Median', 'Min', 'Max', 'Std']]

    # Add a 'Group' column
    stats_df['Group'] = 'Bottom'  # Default value
    stats_df.loc[top_symbols, 'Group'] = 'Top'
    stats_df.loc[middle_symbols, 'Group'] = 'Middle'
    
    # Sort by group to keep them together
    group_order = {'Top': 0, 'Middle': 1, 'Bottom': 2}
    stats_df['Group_order'] = stats_df['Group'].map(group_order)
    stats_df = stats_df.sort_values('Group_order').drop('Group_order', axis=1)
    
    # Print the results with nice formatting
    print("\nReturn Statistics by Market Cap Groups:")
    print("=" * 80)
    print("Top 10 Market Cap Tokens:")
    print("-" * 80)
    print(stats_df[stats_df['Group'] == 'Top'].drop('Group', axis=1))
    print("\nMiddle 10 Market Cap Tokens:")
    print("-" * 80)
    print(stats_df[stats_df['Group'] == 'Middle'].drop('Group', axis=1))
    print("\nBottom 10 Market Cap Tokens:")
    print("-" * 80)
    print(stats_df[stats_df['Group'] == 'Bottom'].drop('Group', axis=1))
    
    return stats_df

# --- New Function for Plotting ---
def plot_overall_stats(df):
    """
    Generates summary plots for returns and volatility across all symbols.
    Plots are displayed one by one.

    Args:
        df (pd.DataFrame): DataFrame with price data, indexed by timestamp and symbol.
    """
    print("\nGenerating summary plots for all symbols...")

    # 1. Calculate Returns and Stats per Symbol
    print("Calculating returns and per-symbol statistics...")
    # Calculate hourly returns first
    returns_df = df.groupby(level='symbol')['Close'].pct_change()
    # Calculate mean return and volatility (std deviation of returns) for each symbol
    # Using .dropna() within the agg functions to handle symbols with insufficient data for std dev
    summary_stats = returns_df.groupby(level='symbol').agg(
        Mean_Return=lambda x: x.dropna().mean(),
        Volatility=lambda x: x.dropna().std()
    ).dropna() # Drop symbols where stats couldn't be calculated (e.g., only 1 price point)

    if summary_stats.empty:
        print("No summary statistics could be calculated. Check input data.")
        return

    print(f"Calculated stats for {len(summary_stats)} symbols.")

    # Filter out extreme outliers for better visualization (optional, adjust quantiles as needed)
    # This helps prevent plots from being squashed by a few extreme values
    vol_quantile = summary_stats['Volatility'].quantile(0.99)
    ret_quantile_high = summary_stats['Mean_Return'].quantile(0.99)
    ret_quantile_low = summary_stats['Mean_Return'].quantile(0.01)

    filtered_stats = summary_stats[
        (summary_stats['Volatility'] <= vol_quantile) &
        (summary_stats['Mean_Return'] <= ret_quantile_high) &
        (summary_stats['Mean_Return'] >= ret_quantile_low)
    ]
    print(f"Plotting with filtered stats for {len(filtered_stats)} symbols (removed potential outliers).")


    # Set plot style
    sns.set_theme(style="whitegrid")

    # --- Plot 1: Boxplot of Mean Returns ---
    print("Plotting: Boxplot of Mean Returns")
    plt.figure(figsize=(10, 6))
    sns.boxplot(y=filtered_stats['Mean_Return'])
    plt.title('Distribution of Mean Hourly Returns (Filtered)')
    plt.ylabel('Mean Hourly Return')
    # Consider plt.yscale('symlog') if range is still very large
    plt.tight_layout()
    plt.show() # Display the plot

    # --- Plot 2: Boxplot of Volatility ---
    print("Plotting: Boxplot of Volatility")
    plt.figure(figsize=(10, 6))
    sns.boxplot(y=filtered_stats['Volatility'])
    plt.title('Distribution of Hourly Volatility (Filtered)')
    plt.ylabel('Hourly Volatility (Std Dev)')
    # Consider plt.yscale('log') if range is still very large
    plt.tight_layout()
    plt.show() # Display the plot

    # --- Plot 3: Histogram of Mean Returns ---
    print("Plotting: Histogram of Mean Returns")
    plt.figure(figsize=(10, 6))
    sns.histplot(filtered_stats['Mean_Return'], bins=50, kde=True)
    plt.title('Histogram of Mean Hourly Returns (Filtered)')
    plt.xlabel('Mean Hourly Return')
    plt.ylabel('Number of Symbols')
    plt.tight_layout()
    plt.show() # Display the plot

    # --- Plot 4: Histogram of Volatility ---
    print("Plotting: Histogram of Volatility")
    plt.figure(figsize=(10, 6))
    sns.histplot(filtered_stats['Volatility'], bins=50, kde=True)
    plt.title('Histogram of Hourly Volatility (Filtered)')
    plt.xlabel('Hourly Volatility (Std Dev)')
    plt.ylabel('Number of Symbols')
    plt.tight_layout()
    plt.show() # Display the plot

    # --- Plot 5: Scatter Plot: Mean Return vs. Volatility ---
    print("Plotting: Scatter Plot (Return vs Volatility)")
    plt.figure(figsize=(10, 8))
    # Using alpha for potentially overlapping points
    sns.scatterplot(data=filtered_stats, x='Volatility', y='Mean_Return', alpha=0.5)
    plt.title('Mean Hourly Return vs. Hourly Volatility (Filtered)')
    plt.xlabel('Hourly Volatility (Std Dev)')
    plt.ylabel('Mean Hourly Return')
    plt.tight_layout()
    plt.show() # Display the plot

    print("Finished generating plots.")
# --- End of New Function ---

# --- Modified/New Ranking Function ---
def rank_at_timestamp(df, target_timestamp, cg_client, tolerance_days=1):
    """
    Ranks symbols by market cap based on the closest available data
    point *at or before* the target_timestamp, provided that data point
    is within a specified tolerance (e.g., on the same day).

    Args:
        df (pd.DataFrame): Price data.
        target_timestamp (pd.Timestamp): The timestamp to rank at (e.g., start of year).
        cg_client: CoinGecko client.
        tolerance_days (int): Maximum number of days before target_timestamp
                              for the last data point to be considered valid.
                              Default is 1 (must be on the same day or the day before).
    """
    print(f"Ranking symbols at or before {target_timestamp} (tolerance: {tolerance_days} days)...")
    # Filter data up to the target timestamp
    df_until_target = df[df.index.get_level_values(0) <= target_timestamp]

    if df_until_target.empty:
        print(f"Warning: No data available at or before {target_timestamp}. Cannot rank.")
        return pd.DataFrame() # Return empty dataframe

    # Find the latest timestamp *for each symbol* within the filtered data
    last_timestamps_idx = df_until_target.groupby(level='symbol').apply(
        lambda x: x.index.get_level_values(0).max()
    )

    if last_timestamps_idx.empty:
        print(f"Warning: Could not determine last timestamps for any symbol at or before {target_timestamp}.")
        return pd.DataFrame()

    marketcap = {}
    missing_symbols = []
    stale_symbols = [] # Track symbols with data too old

    # Define the earliest acceptable timestamp based on tolerance
    earliest_acceptable_ts = target_timestamp - pd.Timedelta(days=tolerance_days)

    # Iterate through the symbols and their corresponding last timestamps
    for symbol, timestamp in last_timestamps_idx.items():
        # --- Check if the timestamp is recent enough ---
        if timestamp < earliest_acceptable_ts:
            # print(f"Debug: Skipping {symbol}, last data {timestamp} is older than tolerance {earliest_acceptable_ts}")
            stale_symbols.append(symbol)
            continue
        # --- End Check ---

        try:
            # Retrieve the specific row using the full multi-index (timestamp, symbol)
            # Use .loc, but be prepared for potential duplicates if index isn't perfectly unique
            rows = df_until_target.loc[(timestamp, symbol)]
            # Ensure row is a Series (take first if duplicates exist)
            if isinstance(rows, pd.DataFrame):
                row = rows.iloc[0]
            else:
                row = rows # It's already a Series

            price = row['Close']
            unix_time = timestamp.timestamp() # Use the timestamp directly
            mc = mkp_or_fdv(symbol, price, unix_time, cg_client)
            if mc > 0: # Only include symbols with valid market cap
                marketcap[symbol] = mc
            else:
                # If mc is 0, it's treated as missing for ranking purposes
                missing_symbols.append(symbol)
        except KeyError:
             print(f"Warning: Could not locate row for {symbol} at {timestamp}. Skipping.")
             missing_symbols.append(symbol)
        except Exception as e:
            print(f"Error processing {symbol} at {timestamp}: {e}")
            missing_symbols.append(symbol)

    if not marketcap:
         print(f"Warning: No valid market caps found for {target_timestamp} within tolerance.")
         # Also report stale symbols if any exist
         unique_stale = list(set(stale_symbols))
         if unique_stale:
             print(f"Warning: {len(unique_stale)} symbols had data older than the {tolerance_days}-day tolerance (e.g., {unique_stale[:5]}{'...' if len(unique_stale)>5 else ''}).")
         return pd.DataFrame()

    # Report missing and stale symbols
    unique_missing = list(set(missing_symbols))
    if unique_missing:
        print(f"Warning: Could not determine market cap for {len(unique_missing)} valid-timestamp symbols at {target_timestamp} (e.g., {unique_missing[:5]}{'...' if len(unique_missing)>5 else ''}).")
    unique_stale = list(set(stale_symbols))
    if unique_stale:
        print(f"Warning: Skipped {len(unique_stale)} symbols with data older than the {tolerance_days}-day tolerance (e.g., {unique_stale[:5]}{'...' if len(unique_stale)>5 else ''}).")


    marketcap_series = pd.Series(marketcap, name='marketcap')
    ranks = marketcap_series.rank(method='min', ascending=False)
    result = pd.DataFrame({'marketcap': marketcap_series, 'rank': ranks}, index=marketcap_series.index)
    result = result.sort_values(by='rank')
    print(f"Successfully ranked {len(result)} symbols with recent data.")
    return result

# --- Modified Plotting Function (Plots only one group with average, symlog scale, text annotation, adjusted legend/labels) ---
def plot_yearly_performance_single_group(df_year_prices, symbols_in_group, group_name, year, num_requested):
    """
    Plots normalized cumulative returns (as % change from start) for selected tokens
    within a year for a SINGLE group (Top, Middle, or Bottom), including the group average.
    Uses a symmetric log scale for the y-axis. Adds text annotation for final avg return.
    Logs the final cumulative return for each plotted token. Shows only Average legend top-left.

    Args:
        df_year_prices (pd.DataFrame): DataFrame with 'Close' prices for the year,
                                       index=timestamp, columns=symbols.
        symbols_in_group (list): List of symbols belonging to this group.
        group_name (str): Name of the group ('Top', 'Middle', 'Bottom').
        year (int): The year being plotted.
        num_requested (int): The number of symbols requested per group (e.g., 20).
    """
    if df_year_prices.empty:
        print(f"No price data provided for {year}, group {group_name}. Skipping plot.")
        return
    if not symbols_in_group:
        print(f"No symbols provided for group {group_name}, year {year}. Skipping plot.")
        return

    plt.figure(figsize=(14, 8))
    sns.set_theme(style="whitegrid")
    processed_symbols = 0
    print(f"\n--- Plotting {group_name} Group for {year} ---") # Add separator for logs

    # Filter the list of symbols to only those present as columns in this year's data
    available_symbols = [s for s in symbols_in_group if s in df_year_prices.columns]

    if not available_symbols:
        print(f"Warning: None of the requested symbols for group {group_name} ({symbols_in_group}) exist in the data for {year}. Skipping plot.")
        plt.close() # Close the figure if created
        return

    # DataFrame to store normalized series for averaging
    normalized_group_df = pd.DataFrame(index=df_year_prices.index)
    min_return = 0 # Track min/max for potential scale adjustment
    max_return = 0

    # --- Plot Individual Symbols (Lighter Color, No Label) ---
    for symbol in available_symbols:
        price_series = df_year_prices[symbol].dropna()
        if not price_series.empty and price_series.iloc[0] != 0:
            # Normalize: Calculate % change relative to the start (iloc[0])
            normalized_series = ((price_series / price_series.iloc[0]) - 1) * 100
            # Store for averaging
            normalized_group_df[symbol] = normalized_series
            min_return = min(min_return, normalized_series.min())
            max_return = max(max_return, normalized_series.max())


            # --- Log Final Return ---
            final_return = normalized_series.iloc[-1]
            print(f"  {year} {group_name}: {symbol:<10} Final Cumulative Return: {final_return:+.2f}%")
            # --- End Log ---

            # Plot individual line (lighter color, lower alpha, NO LABEL)
            plt.plot(normalized_series.index, normalized_series.values,
                     # label=f"{symbol}", # REMOVED LABEL
                     alpha=0.4, linewidth=1.0, color='grey') # Example: light grey
            processed_symbols += 1
        elif price_series.empty:
             print(f"Warning: No price data for {symbol} in {year} after dropna for plotting.")
        elif price_series.iloc[0] == 0:
             print(f"Warning: First price for {symbol} in {year} is zero. Cannot normalize/plot.")

    if processed_symbols == 0:
         print(f"No symbols could be normalized and plotted for {group_name} group in {year} from the available list: {available_symbols}.")
         plt.close() # Close the empty figure
         return

    # --- Calculate and Plot Average (Darker Color) ---
    final_avg_return = None # Initialize
    if not normalized_group_df.empty:
        # Calculate mean across columns (symbols) for each row (timestamp)
        average_performance = normalized_group_df.mean(axis=1).dropna() # Dropna for average too

        if not average_performance.empty:
            min_return = min(min_return, average_performance.min())
            max_return = max(max_return, average_performance.max())

            # --- Log Final Average Return ---
            final_avg_return = average_performance.iloc[-1]
            print(f"  {year} {group_name}: {'AVERAGE':<10} Final Cumulative Return: {final_avg_return:+.2f}%")
            # --- End Log ---

            # Plot average line (darker color, thicker line)
            avg_color_map = {'Top': 'darkgreen', 'Middle': 'darkorange', 'Bottom': 'darkred'}
            avg_color = avg_color_map.get(group_name, 'black')
            plt.plot(average_performance.index, average_performance.values,
                     label=f"Average Return", # Keep label for average
                     color=avg_color, linewidth=2.5, linestyle='--')

            # --- Add Text Annotation for Final Average Value ---
            last_date = average_performance.index[-1]
            label_text = f"{final_avg_return:+.1f}%" # Format text
            # Place text slightly above/below the end point for visibility
            # Adjust vertical offset based on whether the value is positive or negative
            vertical_offset = 5 if final_avg_return > 0 else -5
            # Use Axes coordinates slightly for x to avoid edge overlap if possible
            ax = plt.gca()
            # Convert last date to numeric representation for positioning
            # Might need adjustments depending on matplotlib version
            # x_pos = mdates.date2num(last_date) # Requires import matplotlib.dates as mdates
            # Adjusted horizontal alignment to 'left' to maybe fit better near end
            plt.text(last_date, final_avg_return + vertical_offset, label_text,
                     fontsize=10, color=avg_color, fontweight='bold',
                     verticalalignment='center', horizontalalignment='left')
            # --- End Text Annotation ---


    # Add the group name back to the title for clarity
    # Title reflects requested number vs actual plotted
    # plt.title(f'Cumulative Return (%) in {year} ({group_name} {processed_symbols}/{num_requested}) with Average', fontsize=16)
    # --- Remove Axis Labels ---
    # plt.xlabel('Date', fontsize=12)
    # plt.ylabel('Cumulative Return (%)', fontsize=12)
    # Add a horizontal line at 0% for reference
    plt.axhline(0, color='black', linestyle=':', linewidth=0.8)

    # --- Apply Symmetric Log Scale ---
    # Adjust linthresh if needed - controls the range around zero that's linear.
    # Smaller values make the transition sharper. Base 10 is default.
    # Threshold should be positive. Let's set a reasonable default.
    linear_threshold = 100
    plt.yscale('symlog', linthresh=linear_threshold)
    # --- End Apply Scale ---

    # Optional: Set y-limits if auto-scaling is not ideal with symlog
    # This might be needed more often with text annotations added
    # buffer = abs(max_return - min_return) * 0.1 # Add 10% buffer
    # plt.ylim(min_return - buffer, max_return + buffer)


    # Ensure y-axis ticks are readable after symlog application
    ax = plt.gca() # Get current axes
    # ax.yaxis.set_major_formatter(mtick.PercentFormatter()) # May need import matplotlib.ticker as mtick

    # --- Adjust Legend ---
    # Show only average legend in top-left corner
    plt.legend(loc='upper left', fontsize=9)
    # --- End Legend Adjustment ---

    plt.tight_layout() # Use standard tight_layout without rect adjustment
    plt.show()

# --- Modified Function: Correlation Matrix ---
def plot_correlation_matrix(df, cg_client, N):
    """
    Calculates and plots the correlation matrix of hourly returns for the top N
    symbols by latest market cap. The matrix is sorted using hierarchical clustering.

    Args:
        df (pd.DataFrame): DataFrame with price data, indexed by timestamp and symbol.
        cg_client: CoinGecko client instance.
        N (int): The number of top market cap symbols to include.
    """
    print(f"\n--- Generating Correlation Matrix Plot for Top {N} Market Cap Symbols ---")

    # 1. Rank symbols by latest market cap
    print("Ranking symbols by latest market cap...")
    latest_ranks_df = rank_by_last_day_marketcap(df.copy()) # Use a copy

    if latest_ranks_df.empty:
        print("Warning: Could not rank symbols by market cap. Skipping correlation plot.")
        return
    if len(latest_ranks_df) < 2:
        print(f"Warning: Fewer than 2 symbols available ({len(latest_ranks_df)}). Cannot calculate correlation. Skipping plot.")
        return

    # Select top N symbols (or fewer if not enough available)
    actual_n = min(N, len(latest_ranks_df))
    if actual_n < N:
        print(f"Warning: Only {actual_n} symbols available with market cap data, using these.")
    if actual_n < 2:
        print(f"Warning: Fewer than 2 symbols selected ({actual_n}). Cannot calculate correlation. Skipping plot.")
        return

    top_symbols = latest_ranks_df.head(actual_n).index.tolist()
    print(f"Selected Top {len(top_symbols)} symbols: {top_symbols}")


    # 2. Calculate Hourly Returns for ALL symbols first (optimization later if needed)
    print("Calculating hourly returns...")
    returns = df.groupby(level='symbol')['Close'].pct_change()

    # 3. Pivot Returns Data
    print("Pivoting returns data...")
    returns_pivot = returns.unstack(level='symbol')

    # Drop columns/rows that are entirely NaN *before* filtering
    returns_pivot = returns_pivot.dropna(axis=1, how='all')
    returns_pivot = returns_pivot.dropna(axis=0, how='all')

    # 4. Filter for the selected top symbols that are available in the pivoted data
    available_symbols = [s for s in top_symbols if s in returns_pivot.columns]
    if not available_symbols:
        print(f"Warning: None of the selected top {len(top_symbols)} symbols have valid return data. Skipping correlation plot.")
        return
    if len(available_symbols) < 2:
        print(f"Warning: Only {len(available_symbols)} of the selected top symbols have valid return data. Need at least 2 for correlation. Skipping plot.")
        return

    if len(available_symbols) < len(top_symbols):
        print(f"Warning: Plotting correlation matrix for {len(available_symbols)} symbols out of {len(top_symbols)} selected, as some were missing sufficient return data.")

    returns_pivot_filtered = returns_pivot[available_symbols]
    num_symbols_plot = returns_pivot_filtered.shape[1] # Actual number being plotted
    print(f"Calculating correlation for {num_symbols_plot} symbols...")

    # 5. Calculate Correlation Matrix
    correlation_matrix = returns_pivot_filtered.corr()

    if correlation_matrix.empty:
        print("Warning: Correlation matrix calculation resulted in an empty DataFrame. Skipping plot.")
        return

    # 6. Clean Labels (Remove USDT suffix)
    cleaned_labels = [s.replace('USDT', '') for s in correlation_matrix.columns]

    # 7. Sort Correlation Matrix using Hierarchical Clustering
    print("Sorting correlation matrix using hierarchical clustering...")
    try:
        # Convert correlation to distance: higher abs(correlation) means smaller distance
        distance_matrix = 1 - np.abs(correlation_matrix.values)
        np.fill_diagonal(distance_matrix, 0) # Ensure diagonal distance is 0

        # Convert the square distance matrix to a condensed distance matrix (1D array)
        condensed_distance = distance.squareform(distance_matrix)

        # Perform hierarchical clustering using average linkage on the distance matrix
        # 'average' linkage tends to group items based on the average distance between clusters
        linkage_matrix = hierarchy.linkage(condensed_distance, method='average')

        # Get the optimal order for rows/columns based on clustering to minimize distances between neighbors
        optimal_order_indices = hierarchy.leaves_list(hierarchy.optimal_leaf_ordering(linkage_matrix, condensed_distance))

        # Reorder the original correlation matrix and labels based on the clustering order
        sorted_corr_matrix = correlation_matrix.iloc[optimal_order_indices, optimal_order_indices]
        sorted_labels = [cleaned_labels[i] for i in optimal_order_indices]
    except Exception as e:
         print(f"Warning: Could not perform hierarchical clustering ({e}). Plotting unsorted matrix.")
         # Fallback to original matrix and labels if clustering fails
         sorted_corr_matrix = correlation_matrix
         sorted_labels = cleaned_labels

    # 8. Plot Heatmap
    print("Plotting heatmap...")
    plt.figure(figsize=(10, 8)) # Adjust as needed
    sns.set_theme(style="white")

    sns.heatmap(sorted_corr_matrix, # Use the sorted matrix
                cmap='coolwarm',
                annot=True, # Annotations should be okay for N=20
                fmt=".2f",
                linewidths=.5,
                cbar=True,
                square=True,
                xticklabels=sorted_labels, # Use sorted & cleaned labels
                yticklabels=sorted_labels  # Use sorted & cleaned labels
               )

    plt.title(f'Hourly Return Correlation Matrix', fontsize=12) # Adjusted title
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)

    plt.tight_layout()
    plt.show()
    print("Finished generating correlation matrix.")
# --- End Correlation Matrix Function ---

# --- New Function: Correlation Distribution ---
def plot_correlation_distribution(df):
    """
    Calculates all pairwise hourly return correlations and plots their distribution.

    Args:
        df (pd.DataFrame): DataFrame with price data, indexed by timestamp and symbol.
    """
    print("\n--- Generating Pairwise Correlation Distribution Plot ---")

    # 1. Calculate Hourly Returns
    print("Calculating hourly returns...")
    returns = df.groupby(level='symbol')['Close'].pct_change()

    # 2. Pivot Returns Data
    print("Pivoting returns data...")
    returns_pivot = returns.unstack(level='symbol')

    # Drop columns/rows that are entirely NaN or have insufficient data for correlation
    returns_pivot = returns_pivot.dropna(axis=1, how='all')
    returns_pivot = returns_pivot.dropna(axis=0, how='all')
    # Further drop columns with too few non-NA values for reliable correlation
    min_periods_corr = 10 # Arbitrary threshold, adjust if needed
    returns_pivot = returns_pivot.dropna(axis=1, thresh=min_periods_corr)


    if returns_pivot.empty or returns_pivot.shape[1] < 2:
        print("Warning: Not enough valid symbol return data to calculate correlations. Skipping distribution plot.")
        return

    num_symbols = returns_pivot.shape[1]
    print(f"Calculating full correlation matrix for {num_symbols} symbols...")

    # 3. Calculate Full Correlation Matrix
    correlation_matrix = returns_pivot.corr()

    # Check if correlation calculation was successful
    if correlation_matrix.empty:
        print("Warning: Correlation matrix calculation resulted in an empty DataFrame. Skipping distribution plot.")
        return

    # 4. Extract Unique Pairwise Correlations (excluding self-correlation)
    print("Extracting unique pairwise correlations...")
    # Get the upper triangle of the matrix, excluding the diagonal (k=1)
    upper_triangle = correlation_matrix.where(np.triu(np.ones(correlation_matrix.shape), k=1).astype(bool))
    # Flatten the upper triangle into a Series and drop NaNs (which represent the lower triangle and diagonal)
    # Stack the matrix to get pairs, then rename the index levels before resetting
    all_correlations_series = upper_triangle.stack()
    all_correlations_series.index.names = ['Symbol_1', 'Symbol_2'] # Rename index levels
    all_correlations = all_correlations_series.reset_index() # Now reset index
    all_correlations.columns = ['Symbol_1', 'Symbol_2', 'Correlation'] # Assign final column names

    if all_correlations.empty:
        print("Warning: Could not extract any pairwise correlations. Skipping distribution plot.")
        return

    num_pairs = len(all_correlations)
    print(f"Extracted {num_pairs} unique pairwise correlation coefficients.")

    # 5. Plot Distributions
    print("Plotting correlation distribution...")
    # Adjust figsize for a single plot
    plt.figure(figsize=(8, 6)) # Changed from (12, 6)
    sns.set_theme(style="whitegrid")

    # Plot only the Histogram and Density Plot
    sns.histplot(all_correlations['Correlation'], bins=50, kde=True)
    plt.title(f'Distribution of Pairwise Correlations\n({num_pairs} pairs from {num_symbols} symbols)')
    plt.xlabel('Correlation Coefficient')
    plt.ylabel('Frequency / Density')

    # Set the x-axis limits
    plt.xlim(left=-0.25) # Set lower x-limit to -0.25 (upper limit auto-adjusts)


    plt.tight_layout() # Adjust layout to prevent overlap
    plt.show()
    print("Finished generating correlation distribution plots.")
# --- End Correlation Distribution Function ---

# --- MODIFIED Helper Function for Time Period Distribution Plots ---
def _plot_grouped_distribution(data, group_col, y_col, x_label, y_label, title, name_map=None, showfliers=False):
    """
    Helper function to create boxplots of a specified column (y_col)
    grouped by a time column (group_col).
    """
    plt.figure(figsize=(12, 7))
    sns.set_theme(style="whitegrid")

    # Ensure group_col is sorted correctly (important for hours, weekdays, months)
    # Handle potential non-numeric data in group_col before sorting
    try:
        sorted_groups = sorted(data[group_col].unique(), key=lambda x: float(x))
    except ValueError:
        print(f"Warning: Could not sort group column '{group_col}' numerically. Using default sort.")
        sorted_groups = sorted(data[group_col].unique())


    # Create the boxplot using the specified y_col
    sns.boxplot(x=group_col, y=y_col, data=data, order=sorted_groups, showfliers=showfliers,
                palette="vlag") # Use a specific palette

    # Apply custom labels (e.g., Mon, Tue... or Jan, Feb...) if a map is provided
    if name_map:
        ax = plt.gca()
        try:
            # Attempt to map tick values (potentially floats/ints) to names
            # Ensure tick text is cleaned before potential conversion/lookup
            tick_labels = []
            for tick in ax.get_xticklabels():
                text = tick.get_text()
                try:
                    # Try converting to int first (common for hours, days, months)
                    key = int(float(text))
                    tick_labels.append(name_map.get(key, text))
                except ValueError:
                    # Fallback if it's not a number or not in the map
                    tick_labels.append(name_map.get(text, text)) # Use original text if key not found
            ax.set_xticklabels(tick_labels)
        except Exception as e: # Catch broader exceptions during mapping
             print(f"Warning: Could not map all x-tick labels for {title}. Error: {e}")
             # Fallback: Try mapping original text directly if conversion failed
             ax.set_xticklabels([name_map.get(tick.get_text(), tick.get_text()) for tick in ax.get_xticklabels()])


    # plt.title(title, fontsize=16)
    plt.xlabel(x_label, fontsize=12)
    plt.ylabel(y_label, fontsize=12) # Use the provided y_label
    plt.xticks(rotation=0, fontsize=10) # Keep rotation 0 for readability
    plt.axhline(0, color='grey', linestyle='--', linewidth=0.8) # Add horizontal line at 0
    plt.tight_layout()
    plt.show()

# --- Existing Function: Volatility by Time Period (UPDATED TO USE NEW HELPER) ---
def plot_volatility_by_time_period(df):
    """
    Analyzes and plots the distribution of hourly returns (as a proxy for volatility)
    grouped by weekday, hour of the day, and month of the year using boxplots.
    Uses the _plot_grouped_distribution helper function.

    Args:
        df (pd.DataFrame): DataFrame with price data, indexed by timestamp and symbol.
                           Assumes a DatetimeIndex as the first level.
    """
    print("\n--- Analyzing Volatility by Time Period ---")

    # 1. Calculate Hourly Returns
    print("Calculating hourly returns...")
    returns = df.groupby(level='symbol')['Close'].pct_change().rename('Return')

    # 2. Prepare Data for Analysis
    print("Preparing data with time features...")
    returns_df = returns.reset_index()

    # --- FIX V2: Correctly identify, convert, THEN rename timestamp column ---
    original_ts_col_name = df.index.names[0]
    if original_ts_col_name is None:
        print("Warning: First index level is unnamed. Assuming it's the first column after reset_index.")
        # If index level 0 was unnamed, reset_index usually names it 'level_0'
        if 'level_0' in returns_df.columns:
            original_ts_col_name = 'level_0'
        else:
            # Fallback: take the actual first column name if 'level_0' isn't there
             original_ts_col_name = returns_df.columns[0]
             print(f"Warning: 'level_0' not found, using first column name '{original_ts_col_name}' as timestamp.")


    if original_ts_col_name not in returns_df.columns:
         print(f"Error: Expected original timestamp column '{original_ts_col_name}' not found after reset_index. Columns are: {returns_df.columns}. Aborting.")
         return

    # Convert the *original* column to datetime
    try:
        print(f"Attempting to convert column '{original_ts_col_name}' to datetime...")
        returns_df[original_ts_col_name] = pd.to_datetime(returns_df[original_ts_col_name], errors='coerce')

        # Rename the column to 'Timestamp' *after* successful conversion
        returns_df = returns_df.rename(columns={original_ts_col_name: 'Timestamp'})
        print("Timestamp column successfully converted and renamed to 'Timestamp'.")

        # Drop rows where timestamp conversion failed (resulted in NaT)
        original_count = len(returns_df)
        returns_df = returns_df.dropna(subset=['Timestamp']) # Use the new name 'Timestamp'
        if len(returns_df) < original_count:
            print(f"Warning: Dropped {original_count - len(returns_df)} rows due to invalid timestamps after conversion.")

    except KeyError:
         # This might happen if the identified original_ts_col_name is still wrong
         print(f"Error: Column '{original_ts_col_name}' not found during pd.to_datetime conversion attempt. DataFrame columns are: {returns_df.columns}. Aborting.")
         return
    except Exception as e:
        # Catch other potential errors during conversion/rename
        print(f"Error during timestamp processing (conversion/rename): {e}. Aborting volatility analysis.")
        return
    # --- END FIX V2 ---

    # Drop rows with NaN returns
    returns_df = returns_df.dropna(subset=['Return'])

    if returns_df.empty:
        print("Warning: No valid return data after processing. Skipping time period volatility plots.")
        return

    # Extract time features
    returns_df['Weekday'] = returns_df['Timestamp'].dt.weekday # Monday=0, Sunday=6
    returns_df['Hour'] = returns_df['Timestamp'].dt.hour     # 0-23
    returns_df['Month'] = returns_df['Timestamp'].dt.month    # 1-12

    print(f"Prepared data with {len(returns_df)} hourly return points.")

    # Filter out extreme return outliers for better visualization of the boxes
    q_low = returns_df['Return'].quantile(0.01)
    q_high = returns_df['Return'].quantile(0.99)
    returns_filtered = returns_df[(returns_df['Return'] >= q_low) & (returns_df['Return'] <= q_high)]
    print(f"Filtered returns for plotting volatility (between 1st and 99th percentile) -> {len(returns_filtered)} points.")


    # 3. Plot Volatility Distribution by Weekday (Using updated helper)
    print("Plotting volatility distribution by Weekday...")
    weekday_map = {0: 'Mon', 1: 'Tue', 2: 'Wed', 3: 'Thu', 4: 'Fri', 5: 'Sat', 6: 'Sun'}
    _plot_grouped_distribution(
        data=returns_filtered.copy(),
        group_col='Weekday',
        y_col='Return', # Plotting raw returns
        x_label='Day of Week',
        y_label='Hourly Return Distribution (Volatility)', # Specific label for volatility
        title='Distribution of Hourly Returns by Weekday (1st-99th Percentile)',
        name_map=weekday_map,
        showfliers=False # Keep hiding fliers for volatility view
    )

    # 4. Plot Volatility Distribution by Hour of Day (Using updated helper)
    print("Plotting volatility distribution by Hour of Day...")
    _plot_grouped_distribution(
        data=returns_filtered.copy(),
        group_col='Hour',
        y_col='Return',
        x_label='Hour of Day (UTC)',
        y_label='Hourly Return Distribution (Volatility)',
        title='Distribution of Hourly Returns by Hour of Day (1st-99th Percentile)',
        showfliers=False
    )

    # 5. Plot Volatility Distribution by Month (Using updated helper)
    print("Plotting volatility distribution by Month...")
    month_map = {i: calendar.month_abbr[i] for i in range(1, 13)}
    _plot_grouped_distribution(
        data=returns_filtered.copy(),
        group_col='Month',
        y_col='Return',
        x_label='Month of Year',
        y_label='Hourly Return Distribution (Volatility)',
        title='Distribution of Hourly Returns by Month (1st-99th Percentile)',
        name_map=month_map,
        showfliers=False
    )

    print("Finished generating time period volatility plots.")

# --- NEW Function: Mean Return by Time Period ---
def plot_mean_return_by_time_period(df):
    """
    Analyzes and plots the distribution of MEAN hourly returns per symbol,
    grouped by weekday, hour of the day, and month of the year using boxplots.
    Uses the _plot_grouped_distribution helper function.

    Args:
        df (pd.DataFrame): DataFrame with price data, indexed by timestamp and symbol.
                           Assumes a DatetimeIndex as the first level.
    """
    print("\n--- Analyzing Mean Return by Time Period ---")

    # 1. Calculate Hourly Returns
    print("Calculating hourly returns...")
    returns = df.groupby(level='symbol')['Close'].pct_change().rename('Return')

    # 2. Prepare Data with Time Features (Similar to volatility function)
    print("Preparing data with time features...")
    returns_df = returns.reset_index()

    # --- FIX V2: Correctly identify, convert, THEN rename timestamp column ---
    original_ts_col_name = df.index.names[0]
    if original_ts_col_name is None:
        print("Warning: First index level is unnamed. Assuming it's the first column after reset_index.")
        if 'level_0' in returns_df.columns:
            original_ts_col_name = 'level_0'
        else:
             original_ts_col_name = returns_df.columns[0]
             print(f"Warning: 'level_0' not found, using first column name '{original_ts_col_name}' as timestamp.")


    if original_ts_col_name not in returns_df.columns:
         print(f"Error: Expected original timestamp column '{original_ts_col_name}' not found after reset_index. Columns are: {returns_df.columns}. Aborting.")
         return

    # Convert the *original* column to datetime
    try:
        print(f"Attempting to convert column '{original_ts_col_name}' to datetime...")
        returns_df[original_ts_col_name] = pd.to_datetime(returns_df[original_ts_col_name], errors='coerce')

        # Rename the column to 'Timestamp' *after* successful conversion
        returns_df = returns_df.rename(columns={original_ts_col_name: 'Timestamp'})
        print("Timestamp column successfully converted and renamed to 'Timestamp'.")


        # Drop rows where timestamp conversion failed (resulted in NaT)
        original_count = len(returns_df)
        returns_df = returns_df.dropna(subset=['Timestamp']) # Use the new name 'Timestamp'
        if len(returns_df) < original_count:
            print(f"Warning: Dropped {original_count - len(returns_df)} rows due to invalid timestamps after conversion.")

    except KeyError:
         print(f"Error: Column '{original_ts_col_name}' not found during pd.to_datetime conversion attempt. DataFrame columns are: {returns_df.columns}. Aborting.")
         return
    except Exception as e:
        print(f"Error during timestamp processing (conversion/rename): {e}. Aborting mean return analysis.")
        return
    # --- END FIX V2 ---

    # Drop rows with NaN returns
    returns_df = returns_df.dropna(subset=['Return'])
    if returns_df.empty:
        print("Warning: No valid return data after processing. Skipping time period mean return plots.")
        return

    returns_df['Weekday'] = returns_df['Timestamp'].dt.weekday
    returns_df['Hour'] = returns_df['Timestamp'].dt.hour
    returns_df['Month'] = returns_df['Timestamp'].dt.month

    # 3. Calculate MEAN Return per Symbol per Time Period
    print("Calculating mean return per symbol per time period...")

    def calculate_mean_returns(group_by_col):
        # Group by the time period and symbol, then calculate mean return
        mean_returns = returns_df.groupby([group_by_col, 'symbol'])['Return'].mean()
        # Convert to DataFrame and reset index to make columns usable for plotting
        mean_returns_df = mean_returns.reset_index()
        mean_returns_df = mean_returns_df.rename(columns={'Return': 'Mean_Return'})
        mean_returns_filtered = mean_returns_df
        print(f"  - Filtered mean returns for {group_by_col} (1st-99th percentile) -> {len(mean_returns_filtered)} points.")
        return mean_returns_filtered

    mean_returns_weekday = calculate_mean_returns('Weekday')
    mean_returns_hour = calculate_mean_returns('Hour')
    mean_returns_month = calculate_mean_returns('Month')


    # 4. Plot Mean Return Distribution by Weekday
    print("Plotting mean return distribution by Weekday...")
    if not mean_returns_weekday.empty:
        weekday_map = {0: 'Mon', 1: 'Tue', 2: 'Wed', 3: 'Thu', 4: 'Fri', 5: 'Sat', 6: 'Sun'}
        _plot_grouped_distribution(
            data=mean_returns_weekday,
            group_col='Weekday',
            y_col='Mean_Return', # Plotting mean returns
            x_label='Day of Week',
            y_label='Mean Hourly Return (%)', # Specific label for mean return
            title='Distribution of Mean Hourly Returns by Weekday (Symbol Means, 1st-99th Percentile)',
            name_map=weekday_map,
            showfliers=False # Usually hide fliers for mean distributions too
        )
    else:
        print("Skipping weekday mean return plot due to no data.")

    # 5. Plot Mean Return Distribution by Hour of Day
    print("Plotting mean return distribution by Hour of Day...")
    if not mean_returns_hour.empty:
        _plot_grouped_distribution(
            data=mean_returns_hour,
            group_col='Hour',
            y_col='Mean_Return',
            x_label='Hour of Day (UTC)',
            y_label='Mean Hourly Return (%)',
            title='Distribution of Mean Hourly Returns by Hour of Day (Symbol Means, 1st-99th Percentile)',
            showfliers=False
        )
    else:
        print("Skipping hourly mean return plot due to no data.")


    # 6. Plot Mean Return Distribution by Month
    print("Plotting mean return distribution by Month...")
    if not mean_returns_month.empty:
        month_map = {i: calendar.month_abbr[i] for i in range(1, 13)}
        _plot_grouped_distribution(
            data=mean_returns_month,
            group_col='Month',
            y_col='Mean_Return',
            x_label='Month of Year',
            y_label='Mean Hourly Return (%)',
            title='Distribution of Mean Hourly Returns by Month (Symbol Means, 1st-99th Percentile)',
            name_map=month_map,
            showfliers=False
        )
    else:
        print("Skipping monthly mean return plot due to no data.")


    print("Finished generating time period mean return plots.")
from scipy.stats import norm

def plot_hourly_return_distribution(df):
    """
    Calculates and plots the histogram of all hourly returns across all symbols,
    and overlays a fitted Gaussian curve to highlight deviations from Normality.
    """
    df.index.set_names(['timestamp','symbol'], inplace=True)
    df = df.sort_index(level=['symbol','timestamp'])
    #print(df.index.names)
    # 1) compute returns
    all_returns = (
        df
        .groupby(level='symbol', group_keys=False)['Close']
        .apply(lambda x: np.log(x / x.shift(1)))
        .dropna()
    )
    if all_returns.empty:
        print("No returns to plot.")
        return
    print(all_returns)
    # optional: filter extremes for clarity
    q_low, q_high = all_returns.quantile([0.00001, 0.99999])
    all_returns = all_returns[(all_returns>=q_low)&(all_returns<=q_high)]
    returns = all_returns.values
    #print(returns)
    # 2) histogram bins
    bin_width = 0.005
    min_val = np.floor(-2.5/bin_width)*bin_width
    max_val = np.ceil(2.5/bin_width)*bin_width
    bins = np.arange(min_val, max_val + bin_width, bin_width)

    # 3) plot histogram
    plt.figure(figsize=(12,7))
    sns.set_theme(style="whitegrid")
    sns.histplot(returns, bins=bins, stat="count", kde=False, color="steelblue")
    plt.title('Distribution of All Hourly Returns')
    plt.xlabel('Hourly Return (%)')
    plt.ylabel('Count (Log scale)')
    plt.axvline(0, color='grey', linestyle='--', linewidth=0.8)
    ax = plt.gca()
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
    plt.xlim(-0.4, 0.4)
    plt.yscale('log')

    # 4) fit Gaussian
    mu, sigma = returns.mean(), returns.std()
    x = np.linspace(min_val, max_val, 1000)
    pdf = norm.pdf(x, loc=mu, scale=sigma)
    # scale PDF to match histogram counts:
    scale = len(returns) * bin_width
    pdf_counts = pdf * scale

    # 5) overlay
    mask = pdf_counts >= 1
    plt.plot(x[mask],
            pdf_counts[mask],
            color='red',
            linewidth=2,
            label=f'Normal($\\mu$={mu:.2%}, $\\sigma$={sigma:.2%})')
    plt.legend(loc='upper right')

    plt.tight_layout()
    plt.show()

# --- Orchestrating Function (Update Group Size to 50) ---
def analyze_yearly_performance(df, cg_client):
    """
    Analyzes and plots yearly performance for Top/Middle/Bottom market cap groups,
    generating separate plots for each group per year.
    """
    years = range(2020, 2025) # Up to 2024
    # --- Update Group Size ---
    num_each = 50 # Top/Middle/Bottom 50
    # Define tolerance for ranking staleness (e.g., 1 day)
    ranking_tolerance_days = 1

    for year in years:
        print(f"\n--- Analyzing Year: {year} ---")
        start_of_year = pd.Timestamp(f'{year}-01-01 00:00:00')
        end_of_year = pd.Timestamp(f'{year}-12-31 23:59:59')

        # 1. Rank at the start of the year using tolerance
        ranks_df = rank_at_timestamp(df, start_of_year, cg_client, tolerance_days=ranking_tolerance_days)

        # Check remains the same - need enough *ranked* symbols for at least one group
        if ranks_df.empty or len(ranks_df) < num_each:
            print(f"Warning: Insufficient recently ranked symbols ({len(ranks_df)}) for {year} to form groups of {num_each}. Skipping year.")
            continue

        # 2. Select Groups (ensure enough symbols for each group if possible)
        n_symbols = len(ranks_df)
        top_symbols = ranks_df.head(min(num_each, n_symbols)).index.tolist()
        bottom_symbols = ranks_df.tail(min(num_each, n_symbols)).index.tolist()

        # Middle group calculation requires careful boundary checks
        # Ensure enough symbols for 3 distinct groups if possible
        if n_symbols >= num_each * 3: # Need at least 150 symbols for 3 distinct groups of 50
             median_rank_loc = n_symbols // 2
             mid_start = max(0, median_rank_loc - (num_each // 2))
             # Ensure the slice gets exactly num_each elements if possible
             mid_start = max(num_each, mid_start) # Avoid overlap with top group
             mid_end = min(n_symbols - num_each, mid_start + num_each) # Avoid overlap with bottom group
             # Recalculate start based on potentially adjusted end
             mid_start = max(num_each, mid_end - num_each)

             middle_symbols = ranks_df.iloc[mid_start:mid_end].index.tolist()
             # Final check for length, might be less than num_each if range is squeezed
             if len(middle_symbols) < num_each:
                  print(f"Warning: Middle group for {year} has only {len(middle_symbols)} symbols due to boundary constraints.")

        elif n_symbols >= num_each * 2: # Can form top and bottom, maybe small middle
             # Try to get a middle group, might overlap or be small
             median_rank_loc = n_symbols // 2
             mid_start = max(0, median_rank_loc - (num_each // 2))
             mid_end = min(n_symbols, mid_start + num_each)
             mid_start = max(0, mid_end - num_each)
             middle_symbols = ranks_df.iloc[mid_start:mid_end].index.tolist()
             # Filter out any symbols already in top or bottom
             middle_symbols = [s for s in middle_symbols if s not in top_symbols and s not in bottom_symbols]
             if not middle_symbols:
                  print(f"Warning: Not enough symbols ({n_symbols}) to form distinct middle group for {year}. Skipping middle group plot.")
             else:
                   print(f"Warning: Middle group for {year} has only {len(middle_symbols)} symbols and might overlap.")

        else: # Not enough for 2 full groups
             print(f"Warning: Not enough symbols ({n_symbols}) to form distinct middle group for {year}. Skipping middle group plot.")
             middle_symbols = []


        print(f"Selected Groups for {year} (from recently ranked):") # Clarify print
        # Update print statements to reflect num_each
        print(f"  Top {len(top_symbols)}/{num_each}: {top_symbols}")
        if middle_symbols: print(f"  Mid {len(middle_symbols)}/{num_each}: {middle_symbols}")
        print(f"  Bot {len(bottom_symbols)}/{num_each}: {bottom_symbols}")


        # Combine all symbols needed for the year's plots
        selected_symbols = list(set(top_symbols + middle_symbols + bottom_symbols))

        if not selected_symbols:
             print(f"No symbols selected for {year}. Skipping plots.")
             continue

        # 3. Prepare Data Slice for the Year
        try:
            # Select data for the specific year and ONLY the selected symbols
            year_slice_df = df.loc[pd.IndexSlice[start_of_year:end_of_year, selected_symbols], :]
            if year_slice_df.empty:
                 print(f"Warning: No price data found for selected symbols in {year}. Skipping plots.")
                 continue
            # Keep only 'Close' and unstack symbols to columns
            df_year_prices = year_slice_df['Close'].unstack(level='symbol')
            # Ensure the index is DatetimeIndex
            df_year_prices.index = pd.to_datetime(df_year_prices.index)
            # Forward fill to handle potential missing hourly data within the year for plotting continuity
            df_year_prices = df_year_prices.ffill()

        except Exception as e:
            print(f"Error preparing data slice for {year}: {e}")
            continue


        # 4. Plot Each Group Separately, passing num_each for title
        if top_symbols:
             plot_yearly_performance_single_group(df_year_prices, top_symbols, 'Top', year, num_each)
        if middle_symbols:
             plot_yearly_performance_single_group(df_year_prices, middle_symbols, 'Middle', year, num_each)
        if bottom_symbols:
             plot_yearly_performance_single_group(df_year_prices, bottom_symbols, 'Bottom', year, num_each)
import yaml
import os
from typing import Dict, Any

config= load_config()
df = load_raw_data(
        config['data']['start_date'], 
        config['data']['end_date'], 
        basename=os.path.basename(config['data']['data_path']),
        folder=config['data']['data_path'],
    )
# df looks like:
#                                           Open      High       Low    Close       Volume
# Open timestamp milliseconds symbol                                                      
# 2020-01-01                  ADAUSDT   0.032850  0.032850  0.032700  0.03278  1166000.900
#                             ALGOUSDT  0.216400  0.216900  0.216200  0.21670    37561.720
#                             ANKRUSDT  0.001441  0.001446  0.001436  0.00144   299942.000
#                             ARPAUSDT  0.010280  0.010590  0.010230  0.01051  9172018.200
#                             ATOMUSDT  4.217000  4.231000  4.208000  4.21800     7577.123

# Replace the previous function calls with the new yearly analysis
# rk = rank_by_last_day_marketcap(df)
# print("Market Cap Ranking (Top 5 - End of Period):")
# print(rk.head()) # Print top 5 for brevity
# stats_results = stats_by_marketcap(df.copy(), rk)
# plot_overall_stats(df.copy())

# --- Call the new Yearly Analysis Function ---
# analyze_yearly_performance(df.copy(), cg_client)

# --- Call the modified Correlation Matrix Function ---
# Define N and call the function directly
# plot_correlation_matrix(df.copy(), cg_client, 20)

# --- Call the new Correlation Distribution Function ---
# plot_correlation_distribution(df.copy())

# --- Call the new Volatility by Time Period Function ---
# plot_volatility_by_time_period(df.copy())

# --- Call the NEW Mean Return by Time Period Function ---
#plot_mean_return_by_time_period(df.copy())

# --- Call the NEW Overall Hourly Return Distribution Function ---
plot_hourly_return_distribution(df.copy())


