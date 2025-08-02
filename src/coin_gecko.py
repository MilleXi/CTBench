import json
import time
import requests
import redis
from datetime import datetime, timedelta
from datetime import timezone

class CoinGeckoClient:
    """
    A simple CoinGecko Pro API client that:
      - Uses Redis to cache GET responses.
      - Retries on rate-limits (429) and 5xx errors.
      - Restricts coin price data to USD only (if market_data is included).
      - For get_coin_data, creates a daily-based Redis key so the cache refreshes daily.
    """

    def __init__(
        self, 
        api_key: str, 
        redis_client: redis.Redis,
        base_url: str = "https://pro-api.coingecko.com/api/v3"
    ):
        """
        :param api_key:      Your CoinGecko Pro API key.
        :param redis_client: A Redis client (from 'import redis').
        :param base_url:     The base URL for the CoinGecko Pro API (optional).
        """
        self.api_key = api_key
        self.base_url = base_url
        self.redis_client = redis_client
        
        # Headers for each request
        self.headers = {
            "accept": "application/json",
            "x-cg-pro-api-key": self.api_key
        }
    def get_coins_list(
        self,
        include_platform: bool = True,
        status: str = "active",
        max_retries: int = 5,
        retry_delay: int = 5
    ) -> dict:
        """
        Get the list of all supported coins, along with platform data if requested.
        The result is cached for one month (30 days) in Redis.
        
        Equivalent to:
          GET /coins/list?include_platform=true&status=active
        
        :param include_platform: Whether to include platform contract addresses.
        :param status:           "active" or "inactive" coins, etc. (defaults to "active")
        :param max_retries:      Max number of retry attempts
        :param retry_delay:      Seconds to wait between retries
        
        :return: A list of coins, each coin is a dict with keys: id, symbol, name, platforms, etc.
        """
        endpoint = "/coins/list"
        # Build query params
        params = {
            "include_platform": str(include_platform).lower(),  # true/false
            "status": status
        }
        
        # For monthly caching, derive e.g. "2025-01"
        month_str = datetime.utcnow().strftime('%Y-%m')
        
        # Construct a Redis key for monthly caching
        # e.g. "coingecko:/coins/list:true:active:2025-01"
        redis_key = f"coingecko:{endpoint}:{include_platform}:{status}:{month_str}"
        
        # We'll store for 30 days = 2,592,000 seconds
        one_month_in_seconds = 30 * 24 * 60 * 60
        
        # Make the request
        data = self._make_request(
            redis_key=redis_key,
            endpoint=endpoint,
            params=params,
            max_retries=max_retries,
            retry_delay=retry_delay,
            redis_expire=one_month_in_seconds
        )
        return data if data else {}

    def get_coin_market_chart_range(
        self,
        coin_id: str,
        vs_currency: str,
        from_timestamp: int,
        to_timestamp: int,
        interval: str = "daily",
        precision: str = "full",
        max_retries: int = 5,
        retry_delay: int = 5
    ) -> dict:
        """
        Fetch historical chart data within a time range for a particular coin, 
        with caching & retry logic.
        
        API docs:
          GET /coins/{id}/market_chart/range

        :param coin_id:        e.g. "bitcoin"
        :param vs_currency:    e.g. "usd"
        :param from_timestamp: UNIX timestamp (seconds)
        :param to_timestamp:   UNIX timestamp (seconds)
        :param interval:       e.g. "daily", "hourly"
        :param precision:      e.g. "full", "hundredths"
        :param max_retries:    Max number of retry attempts
        :param retry_delay:    Seconds to wait between retries

        :return: dict with {prices, market_caps, total_volumes} in the requested vs_currency.
        """
        endpoint = f"/coins/{coin_id}/market_chart/range"
        params = {
            "vs_currency": vs_currency,
            "from": from_timestamp,
            "to": to_timestamp,
            "interval": interval,
            "precision": precision,
        }
        # Construct a Redis key that uniquely identifies this request
        # (No daily-based key needed here, since this is purely historical data.)
        redis_key = f"coingecko:{endpoint}:{coin_id}:{vs_currency}:{from_timestamp}:{to_timestamp}:{interval}:{precision}"
        
        response_data = self._make_request(
            redis_key=redis_key,
            endpoint=endpoint,
            params=params,
            max_retries=max_retries,
            retry_delay=retry_delay
        )
        # response_data will be a Python dict if successful, or None if failed.
        return response_data or {}

    def get_coin_data(
        self,
        coin_id: str,
        localization: bool = False,
        tickers: bool = False,
        market_data: bool = True,
        community_data: bool = False,
        developer_data: bool = False,
        sparkline: bool = False,
        max_retries: int = 5,
        retry_delay: int = 5
    ) -> dict:
        """
        Fetch data for a specific coin by its ID, with caching & retry logic.
        Post-process to keep only USD price info in 'market_data'.

        Uses a daily-based Redis key so that real-time price data
        doesn't stay cached forever.

        API docs:
          GET /coins/{id}

        :param coin_id:         e.g. "bitcoin"
        :param localization:    Include localized languages? (true/false)
        :param tickers:         Include ticker data? (true/false)
        :param market_data:     Include market data? (true/false)
        :param community_data:  Include community data? (true/false)
        :param developer_data:  Include developer data? (true/false)
        :param sparkline:       Include sparkline data (7 days)? (true/false)
        :param max_retries:     Max number of retry attempts
        :param retry_delay:     Seconds to wait between retries

        :return: dict containing coin data, with price-related fields restricted to 'usd' only.
        """
        endpoint = f"/coins/{coin_id}"
        params = {
            "localization": str(localization).lower(),
            "tickers": str(tickers).lower(),
            "market_data": str(market_data).lower(),
            "community_data": str(community_data).lower(),
            "developer_data": str(developer_data).lower(),
            "sparkline": str(sparkline).lower(),
        }
        
        # If you prefer daily, you could do: datetime.utcnow().strftime('%Y-%W-%d')
        today_str = (datetime.utcnow() - timedelta(days=3)).strftime('%Y-%m')

        redis_key = (
            f"coingecko:{endpoint}:{coin_id}:{today_str}:"
            f"{localization}:{tickers}:{market_data}:"
            f"{community_data}:{developer_data}:{sparkline}"
        )
        
        data = self._make_request(
            redis_key=redis_key,
            endpoint=endpoint,
            params=params,
            max_retries=max_retries,
            retry_delay=retry_delay
        )
        if not data:
            return {}
        
        # If market_data is included, filter to USD only.
        if market_data and "market_data" in data:
            self._filter_to_usd(data["market_data"])
        
        return data
    

    # This function handles some obscure maps  
    def _id_map(self, symbol: str) -> str:
        """
        Internal method to map a symbol to a CoinGecko coin 'id'.
        This is a simple example and could be expanded.
        """
        symbol_lower = symbol.lower()
        d =   {
            'luna2': 'terra-luna-2',
            'lunc': 'terra-luna',
            'dydx': 'dydx',
            'beamx': 'beam',
            'ronin': 'ronin',
            'dodox': 'dodo',
            'neiroeth': 'neiro-on-eth',
            'velodrome': 'velodrome-finance',
            'cocos': 'cocos-bcx',
            'rndr': 'render-token',
            'tomo': 'tomochain',
            'bttc': 'bittorrent',
            'raysol': 'raydium',
            'myro': 'myro',
            'ftt': 'ftx-token',
            'any': 'anyswap',
            'high': 'highstreet',
            'euri': 'eurite',
        }
        if symbol in d:
            return d[symbol]
        return None

    def get_id_by_symbol(self, symbol: str) -> str:
        """
        Find the CoinGecko coin 'id' given a coin 'symbol'.
        
        1) Call get_coins_list() (monthly cached).
        2) Filter coins whose symbol matches (case-insensitive).
        3) If no matches, return None (or raise an exception).
        4) If exactly one match, return its 'id'.
        5) If multiple matches, call get_coin_data() for each id to fetch market cap,
           return the id of the coin with the largest market cap. If missing/None, treat as 0.

        :param symbol: The coin symbol, e.g. 'btc' or 'eth'.
        :return: The coin 'id' with largest market cap if multiple are found; 
                 or the single ID if there's exactly one match.
                 Returns None if no match found.
        """
        symbol_lower = symbol.lower()
        id = self._id_map(symbol_lower)
        if id:
            return id

        # 1) Get list of coins (monthly cached).
        coins_list = self.get_coins_list()

        # 2) Filter for matches
        matches = [c for c in coins_list if c.get("symbol", "").lower() == symbol_lower]

        # 3) Check how many matches
        if not matches:
            print(f"No coin found with symbol '{symbol}'")
            return None

        # If exactly one, return it
        if len(matches) == 1:
            return matches[0]["id"]

        # 4) If multiple, we check which has largest market cap
        largest_mc_id = None
        largest_mc_val = 0.0

        for coin in matches:
            coin_id = coin["id"]
            # Call get_coin_data() to get market cap
            data = self.get_coin_data(coin_id=coin_id)
            # Safely extract the market_cap["usd"], if present
            market_cap_usd = 0.0
            try:
                market_cap_usd = data["market_data"]["market_cap"].get("usd", 0.0)
                if market_cap_usd is None:
                    market_cap_usd = 0.0
            except KeyError:
                pass  # no market_data, treat as 0

            if market_cap_usd > largest_mc_val:
                largest_mc_val = market_cap_usd
                largest_mc_id = coin_id
        
        return largest_mc_id  # could be None if all have 0
    
    def _filter_to_usd(self, market_data: dict) -> None:
        """
        Removes all currency data except for 'usd' in price-related fields of 'market_data'.
        Modifies in-place.
        """
        price_fields = [
            "current_price", "ath", "ath_change_percentage", "ath_date",
            "atl", "atl_change_percentage", "atl_date",
            "market_cap", "fully_diluted_valuation", "total_volume",
            "price_change_24h_in_currency",
            "price_change_percentage_24h_in_currency",
            "price_change_percentage_7d_in_currency",
            "price_change_percentage_14d_in_currency",
            "price_change_percentage_30d_in_currency",
            "price_change_percentage_60d_in_currency",
            "price_change_percentage_200d_in_currency",
            "price_change_percentage_1y_in_currency",
            "market_cap_change_24h_in_currency",
            "market_cap_change_percentage_24h_in_currency"
        ]
        
        for field in price_fields:
            if field in market_data and isinstance(market_data[field], dict):
                only_usd = market_data[field].get("usd")
                if only_usd is not None:
                    market_data[field] = {"usd": only_usd}
                else:
                    market_data[field] = {}

    def _make_request(
        self,
        redis_key: str,
        endpoint: str,
        params: dict = None,
        max_retries: int = 5,
        retry_delay: int = 5,
        redis_expire: int = None
    ) -> dict:
        """
        Internal method to:
          1) Check Redis cache by redis_key.
          2) If not cached, make a GET request with retry logic.
          3) Store successful responses in Redis (optionally with expiration).
          4) Return parsed JSON as a dict.
        """
        # 1) Check Redis
        cached_data = self.redis_client.get(redis_key)
        if cached_data is not None:
            try:
                return json.loads(cached_data)
            except json.JSONDecodeError:
                pass  # corrupt cache or not JSON; will fetch fresh

        # 2) Make request with retries
        url = f"{self.base_url}{endpoint}"
        for attempt in range(1, max_retries + 1):
            try:
                response = requests.get(url, params=params, headers=self.headers, timeout=10)
                
                # Handle rate limit (429)
                if response.status_code == 429:
                    print("Rate limit encountered. Waiting before retrying...")
                    time.sleep(retry_delay)
                    continue
                
                # Handle server errors (5xx)
                if response.status_code >= 500:
                    print(f"Server error {response.status_code}, attempt {attempt} of {max_retries}. "
                          f"Retrying in {retry_delay}s...")
                    time.sleep(retry_delay)
                    continue
                
                # Handle unexpected non-200
                if response.status_code != 200:
                    print(f"Unexpected status code {response.status_code}: {response.text}")
                    return None
                
                data = response.json()
                
                # 3) Store in Redis with optional expiration
                # If redis_expire is set, the key will expire after that many seconds
                self.redis_client.set(redis_key, json.dumps(data), ex=redis_expire)
                
                return data
            except requests.exceptions.RequestException as e:
                print(f"RequestException on attempt {attempt}: {e}. Retrying in {retry_delay}s...")
                time.sleep(retry_delay)
        
        # If all retries failed
        print("Failed to retrieve data after multiple attempts.")
        return None
    
    def get_circulating_supply(self, symbol: str, timestamp_s: int) -> float:
        """
        Compute circulating supply = market_cap / price at the closest data point 
        (on or before `timestamp_s`) for the year in which `timestamp_s` falls.

        :param symbol:      e.g. 'btc'
        :param timestamp_s: The UNIX timestamp (in seconds).
        :return: Circulating supply as a float (0.0 if not found).
        """
        # 1) Determine the year from timestamp_s
        dt = datetime.utcfromtimestamp(timestamp_s)
        year = dt.year
        
        # For simplicity, fetch data from Jan 1 of that year to Jan 1 of the next year
        year_start = datetime(year, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        next_year_start = datetime(year + 1, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
        
        from_ts = int(year_start.timestamp())
        to_ts = int(next_year_start.timestamp()) - 1  # up to Dec 31 23:59:59

        # 2) Look up the corresponding CoinGecko ID
        gecko_id = self.get_id_by_symbol(symbol)
        if not gecko_id:
            return 0.0  # or raise an exception if preferred

        # 3) Call get_coin_market_chart_range
        chart_data = self.get_coin_market_chart_range(
            coin_id=gecko_id,
            vs_currency="usd",
            from_timestamp=from_ts,
            to_timestamp=to_ts,
            interval="daily",
            precision="full"
        )
        # chart_data has { "prices": [[t_ms, price], ...], "market_caps": [[t_ms, mc], ...], ... }

        prices = chart_data.get("prices", [])
        market_caps = chart_data.get("market_caps", [])

        if not prices or not market_caps:
            return 0.0  # no data available for that year

        # 4) Find the data point (time_in_ms, price) and (time_in_ms, market_cap)
        #    that is closest but <= timestamp_s * 1000
        target_ms = timestamp_s * 1000
        closest_price = self._find_closest_value(prices, target_ms)
        closest_mcap = self._find_closest_value(market_caps, target_ms)

        if closest_price is None or closest_price <= 0 or closest_mcap is None or closest_mcap <= 0:
            return 0.0
        
        # 5) supply = market_cap / price
        supply = closest_mcap / closest_price
        return supply

    def get_max_supply(self, symbol: str, timestamp_s: int) -> float:
        """
        Return the coin's max_supply from CoinGecko.
        (timestamp_s is unused but included per the function signature.)

        :param symbol:      e.g. 'btc'
        :param timestamp_s: The UNIX timestamp (not used for max_supply in this example)
        :return: max_supply as reported by CoinGecko (0.0 if missing).
        """
        gecko_id = self.get_id_by_symbol(symbol)
        if not gecko_id:
            return 0.0
        
        coin_data = self.get_coin_data(gecko_id)
        # coin_data might look like: { "id": "bitcoin", "market_data": {... "max_supply": 21000000.0 } }
        market_data = coin_data.get("market_data", {})
        max_supply =  market_data.get("total_supply") or  market_data.get("max_supply")
        if max_supply is None:
            return 0.0
        return float(max_supply)

    # -------------------------------------------------
    # Internal helper method to find the data point 
    # in a [ [t_ms, val], ...] series that is 
    # closest to but <= target_ms 
    # -------------------------------------------------
    def _find_closest_value(self, series: list, target_ms: int) -> float:
        """
        series: a list of [time_in_milliseconds, value].
        Return the 'value' for the data point with the greatest time_in_milliseconds
        that is still <= target_ms. If none is <= target_ms, return None.
        """
        # We'll do a simple linear approach. For big datasets, you might want binary search.
        chosen_val = None
        chosen_time = None
        
        for (t_ms, val) in series:
            if t_ms <= target_ms:
                # If it's closer in time, update
                if (chosen_time is None) or (t_ms > chosen_time):
                    chosen_time = t_ms
                    chosen_val = val
        
        return chosen_val



# -----------------
# Example Usage
# -----------------
if __name__ == "__main__":
    # Replace with your actual Pro API key
    API_KEY = "CG-3zfnL6zb9Eoeen6nn4Vcx9xv"
    
    # Create a Redis client. Adjust host/port as needed.
    r_client = redis.Redis(host="localhost", port=6379, db=0)
    
    # Instantiate the CoinGeckoClient
    client = CoinGeckoClient(api_key=API_KEY, redis_client=r_client)
    
    # 1) Get historical chart data for Bitcoin in USD
    # chart_data = client.get_coin_market_chart_range(
    #     coin_id="bitcoin",
    #     vs_currency="usd",
    #     from_timestamp=1609459200,  # 2021-01-01
    #     to_timestamp=1640908800,    # 2021-12-31
    # )
    # print("\nHistorical Chart Data (USD):")
    # print(chart_data)
    print(client.get_circulating_supply("REZ", 1722016000))
    print(client.get_circulating_supply("REZ", 1738022400))