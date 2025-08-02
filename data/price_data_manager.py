import os
import csv
import bisect
from typing import Dict, List, Optional, Union
import pandas as pd

class PriceDataManager:
    """
    Manages in-memory price data for multiple symbols with efficient queries.
    """

    def __init__(self, base_folder: str = "data/bn-price-1h"):
        """
        Initialize the manager by loading all CSVs from the specified base folder.
        """
        self.data: Dict[str, Dict[str, List[float]]] = {}
        self.available_time_range: Dict[str, (int, int)] = {}
        self._load_data(base_folder)

    def _load_data(self, base_folder: str):
        """
        Loads CSV files from subfolders, but only the file that exactly
        matches the subfolder name (e.g., subfolder=ETHUSDT => loads ETHUSDT.csv).
        """
        for folder_name in os.listdir(base_folder):
            folder_path = os.path.join(base_folder, folder_name)
            if not os.path.isdir(folder_path):
                # Skip if it's not a directory
                continue

            # The expected CSV file is exactly folder_name + ".csv"
            expected_csv_file = os.path.join(folder_path, f"{folder_name}.csv")
            if not os.path.exists(expected_csv_file):
                # Skip subfolders without the exactly-named CSV
                continue

            # Load data for that symbol
            self._load_csv_for_symbol(folder_name, expected_csv_file)

    def _load_csv_for_symbol(self, symbol: str, csv_file: str):
        """
        Given a symbol and its corresponding CSV file,
        parse and store OHLCV data in memory.
        """
        timestamps = []
        opens = []
        highs = []
        lows = []
        closes = []
        volumes = []
        close_times = []
        quote_volumes = []
        num_trades = []
        taker_buy_base_volumes = []
        taker_buy_quote_volumes = []

        with open(csv_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                # If there's a header row, skip it.
                if i == 0 and row[0].lower().startswith("open time"):
                    continue

                # Parse columns
                open_ts_ms = int(row[0])   # 'Open timestamp milliseconds'
                open_ts_sec = open_ts_ms // 1000

                o = float(row[1])
                h = float(row[2])
                l = float(row[3])
                c = float(row[4])
                v = float(row[5])

                # Optional columns
                close_t = int(row[6]) if len(row) > 6 else 0
                quote_v = float(row[7]) if len(row) > 7 else 0.0
                n_trades = int(row[8]) if len(row) > 8 else 0
                taker_buy_base = float(row[9]) if len(row) > 9 else 0.0
                taker_buy_quote = float(row[10]) if len(row) > 10 else 0.0

                timestamps.append(open_ts_sec)
                opens.append(o)
                highs.append(h)
                lows.append(l)
                closes.append(c)
                volumes.append(v)
                close_times.append(close_t)
                quote_volumes.append(quote_v)
                num_trades.append(n_trades)
                taker_buy_base_volumes.append(taker_buy_base)
                taker_buy_quote_volumes.append(taker_buy_quote)

        # Store in memory
        self.data[symbol] = {
            "timestamps": timestamps,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
            "close_time": close_times,
            "quote_asset_volume": quote_volumes,
            "number_of_trades": num_trades,
            "taker_buy_base_asset_volume": taker_buy_base_volumes,
            "taker_buy_quote_asset_volume": taker_buy_quote_volumes,
        }

        # Record the min -> max time for quick availability checks
        if timestamps:
            self.available_time_range[symbol] = (timestamps[0], timestamps[-1])

    def get_price_info(self, symbol: str, query_timestamp_s: int) -> Optional[dict]:
        """
        Return OHLCV info for `symbol` at or before `query_timestamp_s` (in seconds).
        """
        if symbol not in self.data:
            return None

        symbol_data = self.data[symbol]
        timestamps = symbol_data["timestamps"]

        # Binary search to find the rightmost position <= query_timestamp_s
        idx = bisect.bisect_right(timestamps, query_timestamp_s) - 1
        if idx < 0:
            return None  # no data at/before this time

        return {
            "timestamp": timestamps[idx],
            "open": symbol_data["open"][idx],
            "high": symbol_data["high"][idx],
            "low": symbol_data["low"][idx],
            "close": symbol_data["close"][idx],
            "volume": symbol_data["volume"][idx],
            "close_time": symbol_data["close_time"][idx],
            "quote_asset_volume": symbol_data["quote_asset_volume"][idx],
            "number_of_trades": symbol_data["number_of_trades"][idx],
            "taker_buy_base_asset_volume": symbol_data["taker_buy_base_asset_volume"][idx],
            "taker_buy_quote_asset_volume": symbol_data["taker_buy_quote_asset_volume"][idx],
        }

    def get_available_symbols(self, query_timestamp_s: int) -> List[str]:
        """
        Returns list of symbols whose data range covers the query_timestamp_s.
        i.e., min_time <= query_timestamp_s <= max_time
        """
        result = []
        for symbol, (start_s, end_s) in self.available_time_range.items():
            if start_s <= query_timestamp_s <= end_s:
                result.append(symbol)
        return result

    def get_data_in_range(
        self, symbol: str, from_ts: int, to_ts: int, as_dataframe: bool=False
    ) -> Optional[Union['pd.DataFrame', Dict[str, List]]]:
        """
        Return all price data rows for `symbol` whose timestamp is in [from_ts, to_ts].
        If `as_dataframe=True`, return a Pandas DataFrame (requires pandas installed).
        Otherwise return a dict of arrays, e.g.:
            {
                "timestamps": [...],
                "open": [...],
                "high": [...],
                ...
            }

        :param symbol: e.g. 'BTCUSDT'
        :param from_ts: start timestamp (inclusive), in seconds
        :param to_ts: end timestamp (inclusive), in seconds
        :param as_dataframe: whether to return a pandas DataFrame or a dict of lists
        :return: DataFrame or dict of arrays containing the filtered data, or None if symbol not found
        """
        if symbol not in self.data:
            return None

        symbol_data = self.data[symbol]
        timestamps = symbol_data["timestamps"]

        # Find left index where timestamps >= from_ts
        left_idx = bisect.bisect_left(timestamps, from_ts)

        # Find right index where timestamps <= to_ts
        # We can find insertion point for to_ts, then subtract 1
        right_idx = bisect.bisect_right(timestamps, to_ts) - 1

        if left_idx >= len(timestamps) or right_idx < 0 or left_idx > right_idx:
            # No overlapping data in this range
            if as_dataframe:
                return pd.DataFrame()  # return empty DataFrame

        # Slice the arrays
        slice_data = {}
        for key, arr in symbol_data.items():
            # e.g. arr[left_idx : right_idx+1]
            slice_data[key] = arr[left_idx : right_idx+1]

        if as_dataframe:
            # Build a Pandas DataFrame
            df = pd.DataFrame(slice_data)
            # For convenience, rename columns or reorder if desired
            # (example: rename 'timestamps' -> 'timestamp')
            df.rename(columns={"timestamps": "timestamp"}, inplace=True)
            return df
        else:
            return slice_data


import time
from datetime import datetime

def example_usage():
    # Instantiate the manager
    manager = PriceDataManager(base_folder="data/bn-price-1h")

    # Let's pick a sample timestamp. 
    # For instance, "2024-03-03 16:59:00" in UTC => convert to Unix timestamp in seconds.
    sample_dt = datetime(2024, 3, 3, 16, 59)
    sample_ts = int(time.mktime(sample_dt.timetuple()))

    print(f"Sample datetime: {sample_dt} => timestamp={sample_ts}")

    # 1) Check which symbols have data covering this timestamp:
    available_syms = manager.get_available_symbols(sample_ts)
    print(f"Symbols available at {sample_dt}: {available_syms}")

    # 2) Let's say we want to get price info for BTCUSDT at that same time
    symbol = "BTCUSDT"
    price_info = manager.get_price_info(symbol, sample_ts)
    if price_info is None:
        print(f"No data for {symbol} at {sample_dt}")
    else:
        print(f"Data for {symbol} at or before {sample_dt} (timestamp={price_info['timestamp']}):")
        print(price_info)

    # 3) Another query for a different symbol and a different time
    symbol2 = "ETHUSDT"
    dt2 = datetime(2024, 3, 5, 10, 30)  # 2024-03-05 10:30
    ts2 = int(time.mktime(dt2.timetuple()))
    
    price_info2 = manager.get_price_info(symbol2, ts2)
    if price_info2 is None:
        print(f"No data for {symbol2} at {dt2}")
    else:
        print(f"Data for {symbol2} at or before {dt2} (timestamp={price_info2['timestamp']}):")
        print(price_info2)

if __name__ == "__main__":
    example_usage()
