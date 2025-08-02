import pandas as pd
import numpy as np
import redis
from src.coin_gecko import CoinGeckoClient

def _get_or_init_cg_client(api_key: str, redis_host: str, redis_port: int = 6379, redis_db: int = 0) -> CoinGeckoClient:
    _cg_client = CoinGeckoClient(
        api_key=api_key,
        redis_client=redis.Redis(host=redis_host, port=redis_port, db=redis_db)
    )
    return _cg_client

def save_to_file(filename: str, curve: list):
    """
    Save a list of (time, equity) tuples into a CSV file.
    """
    equity_df = pd.DataFrame(curve, columns=['Time', 'Equity'])
    equity_df.to_csv(filename, index=False)
    print(f"Equity curve saved to {filename}")

def load_from_file(filename: str) -> list:
    """
    Load the equity curve from a CSV file and return
    it as a list of (time, equity) tuples.
    """
    equity_df = pd.read_csv(filename, parse_dates=['Time'])
    # Convert the DataFrame back to list of tuples if desired
    equity_curve = list(zip(equity_df['Time'], equity_df['Equity']))
    print(f"Equity curve loaded from {filename}")
    return equity_curve

class ModelType:
    NSDE = 'NSDE'
    NLNSDE = 'NLNSDE'
    OU = 'OU'
    JUMP = 'JUMP'

def compute_symbol_values(positions_snapshot, prices_snapshot):
    """
    Compute approximate 'mark-to-market value' per symbol at the given snapshot.
      - For a long: locked_margin + unrealized_pnl
      - For a short: locked_margin + unrealized_pnl
    (Ignoring fees for the moment.)
    """
    if not positions_snapshot or not prices_snapshot:
        return {}

    symbol_values = {}
    for sym, pos_data in positions_snapshot.items():
        qty = pos_data['quantity']
        avg_cost = pos_data['avg_cost']
        locked_margin = pos_data['locked_margin']
        price = prices_snapshot.get(sym, 0.0)
        if price <= 0:
            # If missing or invalid price, skip
            continue

        if qty > 0:
            unreal_pnl = (price - avg_cost) * qty
        else:
            unreal_pnl = (avg_cost - price) * abs(qty)

        symbol_values[sym] = locked_margin + unreal_pnl

    return symbol_values

def debug(*args):
    print(*args) 