import pandas as pd
import os

def load_data(start_date, end_date, folder="bn-price-1h", extra_cols=[]):
    # Create a unique cache file path based on folder and dates.
    # You might want to format start_date and end_date if they're datetime objects.
    if not os.path.exists("tmp"):
        os.makedirs("tmp")
    cache_file = os.path.join("tmp", f"combined_data_{folder}_{start_date}_{end_date}.pkl")
    
    # If cache exists, load and return the cached data.
    if os.path.exists(cache_file):
        print("Loading combined data from cache:", cache_file)
        combined_data = pd.read_pickle(cache_file)
        return combined_data
    
    cur_folder = os.getcwd()
    merged_1h_path = os.path.join(cur_folder, "data", folder)
    
    symbols = []
    symbol_data = {}
    
    for folder_name in os.listdir(merged_1h_path):
        folder_path = os.path.join(merged_1h_path, folder_name)
        if not os.path.isdir(folder_path):
            continue
    
        expected_csv_file = os.path.join(folder_path, f"{folder_name}.csv")
        if not os.path.exists(expected_csv_file):
            continue
    
        symbols.append(folder_name)
    
        df = pd.read_csv(
            expected_csv_file,
            usecols=['Open timestamp milliseconds', 'Close'] + extra_cols,
            dtype={'Close': 'float64', 'Open timestamp milliseconds': 'int64'}
        )
        df['Open timestamp milliseconds'] = pd.to_datetime(df['Open timestamp milliseconds'], unit='ms')
        df = df[(df['Open timestamp milliseconds'] >= start_date) & 
                (df['Open timestamp milliseconds'] <= end_date)]
        if df.empty:
            print(f"No data for {folder_name} in the specified date range. Skipping.")
            continue
        print(f"Loaded data for {folder_name}: {len(df)} rows.")
        d = df['Open timestamp milliseconds'].duplicated().sum()
        if d > 0:
            print("Duplicates:", d)
            df = df.drop_duplicates(subset=['Open timestamp milliseconds'])
        df.set_index('Open timestamp milliseconds', inplace=True)
        symbol_data[folder_name] = df
    
    if len(symbol_data) < 1:
        print("Not enough data.")
        exit()
    
    combined_data = pd.DataFrame()
    for symbol in symbols:
        if symbol in symbol_data:
            if combined_data.empty:
                combined_data = symbol_data[symbol].rename(columns={'Close': symbol})
            else:
                combined_data = combined_data.join(symbol_data[symbol]['Close'].rename(symbol), how='outer')
    
    combined_data.sort_index(inplace=True)
    #combined_data = combined_data.astype('float32')
    
    # Save the combined data to cache.
    combined_data.to_pickle(cache_file)
    
    print('Combined data shape:', combined_data.shape)
    print(combined_data.head())
    return combined_data

def load_raw_data(start_date, end_date, folder="bn-spot-price-1h"):
    # Create a unique cache file path based on folder and dates.
    # Using a slightly different name to distinguish from the old cache format.
    if not os.path.exists("tmp"):
        os.makedirs("tmp")
    cache_file = os.path.join("tmp", f"combined_data_raw_multiindex_{folder}_{start_date}_{end_date}.pkl")
    
    # If cache exists, load and return the cached data.
    if os.path.exists(cache_file):
        print("Loading combined data from cache:", cache_file)
        combined_data = pd.read_pickle(cache_file)
        return combined_data
    
    cur_folder = os.getcwd()
    merged_1h_path = os.path.join(cur_folder, "data", folder)
    
    all_symbol_dfs = [] # List to hold DataFrames for each symbol
    
    for folder_name in os.listdir(merged_1h_path):
        folder_path = os.path.join(merged_1h_path, folder_name)
        if not os.path.isdir(folder_path):
            continue
    
        expected_csv_file = os.path.join(folder_path, f"{folder_name}.csv")
        if not os.path.exists(expected_csv_file):
            continue
        
        # Load the required OHLCV columns
        df = pd.read_csv(
            expected_csv_file,
            usecols=['Open timestamp milliseconds', 'Open', 'High', 'Low', 'Close', 'Volume'],
            dtype={
                'Open timestamp milliseconds': 'int64',
                'Open': 'float64', 
                'High': 'float64', 
                'Low': 'float64', 
                'Close': 'float64', 
                'Volume': 'float64' # Ensure Volume is float
            }
        )
        df['Open timestamp milliseconds'] = pd.to_datetime(df['Open timestamp milliseconds'], unit='ms')
        df = df[(df['Open timestamp milliseconds'] >= start_date) & 
                (df['Open timestamp milliseconds'] <= end_date)]
        
        if df.empty:
            print(f"No data for {folder_name} in the specified date range. Skipping.")
            continue
            
        print(f"Loaded data for {folder_name}: {len(df)} rows.")
        d = df['Open timestamp milliseconds'].duplicated().sum()
        if d > 0:
            print("Duplicates:", d)
            df = df.drop_duplicates(subset=['Open timestamp milliseconds'])
        
        # Add symbol column before setting index
        df['symbol'] = folder_name 
        df.set_index(['Open timestamp milliseconds', 'symbol'], inplace=True) # Set MultiIndex
        all_symbol_dfs.append(df) # Add the DataFrame to the list
    
    if not all_symbol_dfs: # Check if the list is empty
        print("Not enough data.")
        exit()
    
    # Concatenate all symbol DataFrames
    combined_data = pd.concat(all_symbol_dfs)
    
    combined_data.sort_index(inplace=True) # Sort by the MultiIndex (time, then symbol)
    # combined_data = combined_data.astype('float32') # Optional: uncomment if needed
    
    # Save the combined data to cache.
    combined_data.to_pickle(cache_file)
    
    print('Combined data shape:', combined_data.shape)
    print(combined_data.head())
    return combined_data


def read_binance_csv(filename: str, columns: list):
    """
    Reads a Binance-like CSV that may or may not have a header row.
    1. Checks the first line to decide if it's a header.
    2. Reads with appropriate skiprows.
    3. Assigns column names.
    4. Ensures timestamp column is numeric.
    """
    if not os.path.exists(filename):
        raise FileNotFoundError(f"{filename} not found.")
    
    with open(filename, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()

    maybe_header_words = ["time", "open", "high", "low", "close", "volume"]
    if any(word in first_line.lower() for word in maybe_header_words):
        skip = 1
    else:
        skip = 0
    df = pd.read_csv(filename, header=None, names=columns, dtype={"Open timestamp milliseconds": "int64"}, skiprows=skip)
    
    return df

def load_and_merge_csvs(base_path, symbol, start_year, start_month, end_year, end_month, interval='1m'):
    # Define column headers
    columns = [
        "Open timestamp milliseconds", "Open", "High", "Low", "Close", "Volume", 
        "Close time", "Quote asset volume", "Number of trades", 
        "Taker buy base asset volume", "Taker buy quote asset volume", "Ignore"
    ]
    
    # Create a list to hold dataframes
    dataframes = []
    
    # Loop through each month and year within the specified range
    current_year, current_month = start_year, start_month
    while (current_year < end_year) or (current_year == end_year and current_month <= end_month):
        # Manually construct the file name
        file_name = f"{base_path}/{symbol}-{interval}-{current_year}-{current_month:02d}.csv"
        if not os.path.exists(file_name):
            #print(f"File {file_name} not found. Skipping.")
            pass
        else:
            try:
                df = read_binance_csv(file_name, columns)
                # From 2025 onwards, timestamps are in microseconds
                if df["Open timestamp milliseconds"].max() > 1e14:
                    df["Open timestamp milliseconds"] = (df["Open timestamp milliseconds"] / 1000).astype(int)
                dataframes.append(df)
            except pd.errors.ParserError as e:
                print(f"Error parsing file {file_name}: {e}")
                raise

        # Move to the next month
        if current_month == 12:
            current_year += 1
            current_month = 1
        else:
            current_month += 1

    # Concatenate all dataframes
    if dataframes:
        merged_df = pd.concat(dataframes, ignore_index=True)
        # Sort by 'Open timestamp milliseconds' (assuming this is the open time)
        merged_df = merged_df.sort_values(by="Open timestamp milliseconds")
        # Reset the index after sorting
        merged_df.reset_index(drop=True, inplace=True)
        return merged_df
    else:
        print("No files found for the specified symbol and date range.")
        return pd.DataFrame()