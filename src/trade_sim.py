from abc import ABC, abstractmethod
from typing import Dict, List, Any

class ITradeSimulator(ABC):
    """
    ITradeSimulator defines the contract for a trading simulation engine.

    Implementations should handle:
      - Tracking of free/locked margin for leveraged trades
      - Opening, closing, and forced liquidation of positions
      - Maintenance of realized and unrealized PnL
      - Updating live prices and recalculating margin usage

    Users do NOT need to know implementation specifics (databases, internal logic, etc.),
    only these methods and exceptions:

    Exceptions expected:
    - InsufficientMarginError
    - InvalidQuantityError
    """

    @abstractmethod
    def update_prices(self, prices: Dict[str, float]) -> None:
        """
        Update the internal record of current prices.
        
        :param prices: A dictionary {symbol: float_price}.
        :raises ValueError: if any price is non-positive or symbol is missing for an existing position.
        """
        pass

    @abstractmethod
    def long(self, symbol: str, quantity: float, datetime_tag: str) -> None:
        """
        Open or increase a long position on 'symbol'.

        :param symbol: The asset symbol to trade.
        :param quantity: Number of units to buy (must be > 0).
        :param datetime_tag: A string to tag this trade (e.g. timestamp).
        :raises InvalidQuantityError: if quantity <= 0.
        :raises ValueError: if symbol doesn't exist or you try to flip from short to long.
        :raises InsufficientMarginError: if not enough margin/equity to open the position.
        """
        pass

    @abstractmethod
    def short(self, symbol: str, quantity: float, datetime_tag: str) -> None:
        """
        Open or increase a short position on 'symbol'.

        :param symbol: The asset symbol to trade.
        :param quantity: Number of units to sell short (must be > 0).
        :param datetime_tag: A string to tag this trade (e.g. timestamp).
        :raises InvalidQuantityError: if quantity <= 0.
        :raises ValueError: if symbol doesn't exist or you try to flip from long to short.
        :raises InsufficientMarginError: if not enough margin/equity to open the position.
        """
        pass

    @abstractmethod
    def close_position(self, symbol: str, quantity: float, datetime_tag: str) -> None:
        """
        Close part (or all) of an existing position in 'symbol'.

        :param symbol: Asset symbol to close.
        :param quantity: Number of units to close (must be > 0, <= position size).
        :param datetime_tag: A string to tag this trade (e.g. timestamp).
        :raises ValueError: if no open position for 'symbol'.
        :raises InvalidQuantityError: if quantity <= 0 or > open position size.
        """
        pass

    @abstractmethod
    def close_positions(self, datetime_tag) -> None:
        """
        Close all open positions fully.
        This will realize PnL and free all locked margin.
        """
        pass

    @abstractmethod
    def get_total_value(self) -> float:
        """
        Return the total liquidation value if all positions were closed at the current prices.

        :return: Liquidation value as a float.
        """
        pass

    @abstractmethod
    def get_trade_history(self) -> List[Dict[str, Any]]:
        """
        Return a list of trade records, each typically containing:
          { 'datetime': str, 'symbol': str, 'action': str, 'quantity': float, 'price': float }

        :return: List of dictionary items describing trades performed so far.
        """
        pass

    @abstractmethod
    def get_free_cash(self) -> float:
        """
        Return the current free/withdrawable cash at the latest price.
        
        :return: float
        """
        pass

    @abstractmethod
    def get_current_positions(self) -> Dict[str, Dict[str, float]]:
        """
        Return a snapshot of the currently open positions, in the format:
           {
             'SYM': {
               'quantity': float,
               'avg_cost': float,
               'locked_margin': float
             },
             ...
           }
        :return: dict of symbol->(info dict).
        """
        pass

class InsufficientMarginError(Exception):
    """Raised when there is not enough margin/equity to open or maintain a position."""
    pass

class InvalidQuantityError(Exception):
    """Raised when an invalid or excessive quantity is requested for a close."""
    pass


class TradeSimulator(ITradeSimulator):
    def __init__(self, initial_cash, margin_ratio, trade_fee_rate=0.000):
        """
        :param initial_cash: float, the starting amount of cash (withdrawable).
        :param margin_ratio: int (>=1), e.g. 2 => 2x leverage
        :param trade_fee_rate: float, the fraction to charge on each trade (0.0005 = 0.05%)
        """
        if initial_cash < 0:
            raise ValueError("initial_cash cannot be negative.")
        if not isinstance(margin_ratio, int) or margin_ratio < 1:
            raise ValueError("margin_ratio (leverage) must be an integer >= 1.")
        if trade_fee_rate < 0:
            raise ValueError("trade_fee_rate cannot be negative.")

        self.initial_cash = float(initial_cash)
        self.cash = float(initial_cash)  # This is "free" or "withdrawable" cash at the moment
        self.margin_ratio = margin_ratio
        self.trade_fee_rate = trade_fee_rate

        # positions[symbol] = {
        #   'quantity': float (>0 => long, <0 => short),
        #   'avg_cost': float,
        #   'locked_margin': float  (the margin locked at the current price)
        # }
        self.positions = {}
        self.current_prices = {}
        self.trade_history = []

    def update_prices(self, prices):
        """
        Update the internal record of current prices, then:
          1) Re-calc each position’s locked_margin based on the *new* current_price
             and adjust self.cash up/down accordingly.
          2) Force liquidation if total_margin_usage > _get_total_equity().
        """
        for symbol, price in prices.items():
            if price <= 0:
                raise ValueError(f"Price for {symbol} must be > 0.")
            self.current_prices[symbol] = float(price)

        # Ensure that all open-position symbols have a price
        for symbol in self.positions:
            if symbol not in self.current_prices:
                raise ValueError(f"Missing current price for open-position symbol '{symbol}'.")

        # 1) Re-sync locked_margin on all positions
        self._sync_locked_margins()

        # 2) Possibly force liquidation
        self._force_liquidation_if_necessary()

    def long(self, symbol, quantity, datetime_tag):
        """
        Open or increase a long position, checking if margin_needed + fee <= _get_total_equity().
        Then subtract (margin_needed + fee) from self.cash and record locked_margin.

        Updated to automatically close any existing short before going long.
        """
        if quantity <= 0:
            raise InvalidQuantityError("Quantity must be positive for a long trade.")
        if symbol not in self.current_prices:
            raise ValueError(f"No current price found for symbol '{symbol}'.")

        # -- NEW: If we're currently short, close it fully before going long --
        if symbol in self.positions and self.positions[symbol]['quantity'] < 0:
            # Close out the existing short
            short_qty = abs(self.positions[symbol]['quantity'])
            self.close_position(symbol, short_qty, datetime_tag)

        price = self.current_prices[symbol]
        notional = quantity * price
        margin_needed = notional / self.margin_ratio
        fee = notional * self.trade_fee_rate
        total_needed = margin_needed + fee  # Must cover margin + fee

        # Check if we have enough equity
        if total_needed > self.get_free_cash():
            raise InsufficientMarginError("Not enough equity to open a long position (margin + fee).")

        if symbol in self.positions:
            pos = self.positions[symbol]
            existing_qty = pos['quantity']
            existing_cost = pos['avg_cost']
            # Since we closed any short above, existing_qty should be >= 0
            # Weighted average cost
            new_qty = existing_qty + quantity
            new_avg_cost = ((existing_qty * existing_cost) + (quantity * price)) / new_qty

            # Because price might have changed since last sync, re-sync old locked first:
            old_locked = pos['locked_margin']
            additional_margin = margin_needed
            new_locked = old_locked + additional_margin

            pos['quantity'] = new_qty
            pos['avg_cost'] = new_avg_cost
            pos['locked_margin'] = new_locked
        else:
            self.positions[symbol] = {
                'quantity': quantity,
                'avg_cost': price,
                'locked_margin': margin_needed
            }

        # Deduct the margin requirement + fee from cash
        self.cash -= total_needed

        self.trade_history.append({
            'datetime': datetime_tag,
            'symbol': symbol,
            'action': 'long',
            'quantity': quantity,
            'price': price,
            'fee': fee
        })

    def short(self, symbol, quantity, datetime_tag):
        """
        Open or increase a short position; margin_needed + fee <= _get_total_equity().

        Updated to automatically close any existing long before going short.
        """
        if quantity <= 0:
            raise InvalidQuantityError("Quantity must be positive for a short trade.")
        if symbol not in self.current_prices:
            raise ValueError(f"No current price found for symbol '{symbol}'.")

        # -- NEW: If we're currently long, close it fully before going short --
        if symbol in self.positions and self.positions[symbol]['quantity'] > 0:
            # Close out the existing long
            long_qty = abs(self.positions[symbol]['quantity'])
            self.close_position(symbol, long_qty, datetime_tag)

        price = self.current_prices[symbol]
        notional = quantity * price
        margin_needed = notional / self.margin_ratio
        fee = notional * self.trade_fee_rate
        total_needed = margin_needed + fee

        if total_needed > self.get_free_cash():
            raise InsufficientMarginError("Not enough equity to open a short position (margin + fee).")

        if symbol in self.positions:
            pos = self.positions[symbol]
            existing_qty = pos['quantity']
            existing_cost = pos['avg_cost']
            # Since we closed any long above, existing_qty should be <= 0
            new_qty = existing_qty - quantity  # more negative
            old_abs = abs(existing_qty)
            new_abs = abs(new_qty)
            new_avg_cost = ((old_abs * existing_cost) + (quantity * price)) / (old_abs + quantity)

            old_locked = pos['locked_margin']
            additional_margin = margin_needed
            new_locked = old_locked + additional_margin

            pos['quantity'] = new_qty
            pos['avg_cost'] = new_avg_cost
            pos['locked_margin'] = new_locked
        else:
            self.positions[symbol] = {
                'quantity': -quantity,
                'avg_cost': price,
                'locked_margin': margin_needed
            }

        # Deduct margin + fee from cash
        self.cash -= total_needed

        self.trade_history.append({
            'datetime': datetime_tag,
            'symbol': symbol,
            'action': 'short',
            'quantity': quantity,
            'price': price,
            'fee': fee
        })

    def close_position(self, symbol, quantity=None, datetime_tag=''):
        """
        Close part or all of an existing position. 
        Realize PnL, free up margin, and charge a fee on the notional of the closed quantity.
        """
        if symbol not in self.positions or self.positions[symbol]['quantity'] == 0:
            raise ValueError(f"No open position to close for '{symbol}'.")

        if quantity <= 0:
            raise InvalidQuantityError("Close quantity must be positive.")

        pos_qty = self.positions[symbol]['quantity']
        avg_cost = self.positions[symbol]['avg_cost']
        locked = self.positions[symbol]['locked_margin']
        price = self.current_prices[symbol]

        abs_qty = abs(pos_qty)
        if quantity is None:
            # Close the entire position
            quantity = abs_qty
        if quantity > abs_qty:
            raise InvalidQuantityError(f"Cannot close {quantity}, only {abs_qty} open.")

        fraction = quantity / abs_qty  # fraction of the position being closed
        notional = quantity * price
        fee = notional * self.trade_fee_rate

        if pos_qty > 0:
            # long
            realized_pnl = (price - avg_cost) * quantity
            freed_margin = locked * fraction
            new_qty = pos_qty - quantity
            action_label = 'close_long'
        else:
            # short
            realized_pnl = (avg_cost - price) * quantity
            freed_margin = locked * fraction
            new_qty = pos_qty + quantity
            action_label = 'close_short'

        # Update the locked margin for the remaining position
        self.positions[symbol]['locked_margin'] = locked - freed_margin

        # Realized PnL and freed margin go back to cash, but we subtract the fee
        self.cash += (realized_pnl + freed_margin - fee)

        # Update quantity or remove position if fully closed
        if abs(new_qty) < 1e-15:
            del self.positions[symbol]
        else:
            self.positions[symbol]['quantity'] = new_qty

        self.trade_history.append({
            'datetime': datetime_tag,
            'symbol': symbol,
            'action': action_label,
            'quantity': quantity,
            'price': price,
            'fee': fee
        })

    def close_positions(self, datetime_tag):
        """ Close all positions fully. """
        symbols = list(self.positions.keys())
        for sym in symbols:
            qty = abs(self.positions[sym]['quantity'])
            self.close_position(sym, qty, datetime_tag)

    def get_total_value(self):
        """
        Return total cash if we were to liquidate everything at current prices.
        i.e. leftover cash + sum(freed_margin + realized PnL if we closed).
        (Original logic)
        """
        liquidation_value = self.cash
        for sym, pos in self.positions.items():
            qty = abs(pos['quantity'])
            p = self.current_prices[sym]
            avg_c = pos['avg_cost']
            fm = (qty * p) / self.margin_ratio  # "would be freed" if closed
            if pos['quantity'] > 0:
                pnl = (p - avg_c) * qty
            else:
                pnl = (avg_c - p) * qty
            liquidation_value += (fm + pnl)
        return liquidation_value

    def get_trade_history(self):
        return self.trade_history
    
    def get_free_cash(self) -> float:
        """
        Return how much equity is still available to use (i.e., withdrawable or
        able to be allocated for new positions). This equals:
            total_equity - total_margin_usage
        """
        eq = self.get_total_value()
        mu = self._get_total_margin_usage()
        free = eq - mu

        # If you'd like to enforce that "free cash" never reports negative
        # (sometimes helpful in boundary checks), you could do:
        # free = max(0.0, free)

        return free

    def get_current_positions(self) -> Dict[str, Dict[str, float]]:
        """
        Snapshot of open positions: {symbol: {quantity, avg_cost, locked_margin}, ...}
        """
        # Return a *copy* so the caller can’t mutate directly
        result = {}
        for sym, pos in self.positions.items():
            result[sym] = {
                'quantity': pos['quantity'],
                'avg_cost': pos['avg_cost'],
                'locked_margin': pos['locked_margin']
            }
        return result
    
    def allocate_portfolio(self, weights: Dict[str, float], datetime_tag: str) -> None:
        """
        Adjust the portfolio to allocate funds according to the given weights.
        A positive weight indicates a long position and a negative indicates a short.
        Weights do not need to be normalized. This function will:
          1. Normalize the weights.
          2. Compute desired notional allocations using the current total value.
          3. Compute desired quantities per symbol.
          4. First pass: Reduce or close any existing positions that are over-sized,
             reversed, or not in the desired weights (to free up margin).
          5. Second pass: Open or add to positions to reach the target.
        """
        # Normalize the weights
        total_weight = sum(abs(w) for w in weights.values())
        normalized_weights = {sym: (w / total_weight) if total_weight > 1e-9 else 0.0
                              for sym, w in weights.items()}
        self._sync_locked_margins()
        current_equity = self.get_total_value()
        position_limit = current_equity * 0.05
        # Compute desired quantity for each symbol
        desired_quantities = {}
        for sym, norm_w in normalized_weights.items():
            if sym not in self.current_prices or self.current_prices[sym] <= 0:
                continue
            price = self.current_prices[sym]
            notional = norm_w * current_equity
            desired_quantities[sym] = min(position_limit, notional) / price

        # First Pass:
        # 1. Close any positions that are not in the desired weights.
        for sym in list(self.positions.keys()):
            if sym not in weights:
                self.long_exactly(sym, 0.0, datetime_tag)
        #self._sync_locked_margins()
        #print('Log curret_positions 1:', current_equity, self.get_total_value())

        # 2. For symbols that are in the desired portfolio:
        #    a. If current and desired positions are reversed, fully close.
        #    b. If the current position exceeds the desired (even in same direction), reduce it.
        for sym, desired_qty in desired_quantities.items():
            current_qty = self.positions.get(sym, {}).get('quantity', 0.0)
            # If position exists and signs are reversed, close it first.
            if current_qty * desired_qty <= 0:
                self.long_exactly(sym, 0.0, datetime_tag)
            else:
                # For long positions: if current > desired, reduce.
                if desired_qty > 0 and current_qty > desired_qty + 1e-9:
                    self.long_exactly(sym, desired_qty, datetime_tag)
                # For short positions: if current (more negative) is less than desired, reduce.
                elif desired_qty < 0 and current_qty < desired_qty - 1e-9:
                    self.short_exactly(sym, abs(desired_qty), datetime_tag)
        #self._sync_locked_margins()
        #print('Log curret_positions 2:', current_equity, self.get_total_value())
        # Second Pass: Increase positions if current is below target.
        for sym, desired_qty in desired_quantities.items():
            current_qty = self.positions.get(sym, {}).get('quantity', 0.0)
            try:
                if desired_qty > 0 and current_qty < desired_qty - 1e-9:
                    self.long_exactly(sym, desired_qty, datetime_tag)
                elif desired_qty < 0 and current_qty > desired_qty + 1e-9:
                    self.short_exactly(sym, abs(desired_qty), datetime_tag)
            except InsufficientMarginError as e:
                print(f"[{datetime_tag}] MarginError adjusting {sym} => desired_qty {desired_qty}: {e}, free cash: {self.get_free_cash()}, required_amount: {self.current_prices[sym] * abs(desired_qty) / self.margin_ratio}")
                pass

    # ----------------------------------------------------------------
    # INTERNAL HELPERS
    # ----------------------------------------------------------------

    def _get_unrealized_pnl(self):
        """Sum of unrealized PnL across all open positions."""
        total = 0.0
        for sym, pos in self.positions.items():
            qty = pos['quantity']
            p = self.current_prices[sym]
            avg_c = pos['avg_cost']
            if qty > 0:
                total += (p - avg_c) * qty
            else:
                total += (avg_c - p) * abs(qty)
        return total

    def _get_total_margin_usage(self):
        """
        Summation of (|qty| * current_price / margin_ratio) for all positions.
        (Original logic)
        """
        usage = 0.0
        for sym, pos in self.positions.items():
            q = abs(pos['quantity'])
            p = self.current_prices[sym]
            usage += (q * p) / self.margin_ratio
        return usage

    def _get_total_equity(self):
        """
        Original "piecewise" definition from the test harness:
          1) If total_unrealized_pnl == 0:
               equity = leftover_cash + total_margin_usage
          2) If total_unrealized_pnl > 0:
               equity = leftover_cash + total_unrealized_pnl
          3) If total_unrealized_pnl < 0:
               equity = initial_cash + total_unrealized_pnl
        """
        unreal = self._get_unrealized_pnl()
        mu = self._get_total_margin_usage()

        # Very small unrealized PnL => treat as 0
        if abs(unreal) < 1e-9:
            return self.cash + mu
        elif unreal > 0:
            return self.cash + unreal
        else:
            return self.initial_cash + unreal

    def _sync_locked_margins(self):
        """
        Re-calculate each position's required margin = (abs(qty)*current_price)/margin_ratio,
        see how it differs from the previously stored locked_margin, and adjust self.cash up/down.
        
        This ensures self.cash is always "free cash at current price," so we can
        check if we have enough for new positions, etc.
        """
        for sym, pos in self.positions.items():
            old_locked = pos.get('locked_margin', 0.0)
            new_locked = (abs(pos['quantity']) * self.current_prices[sym]) / self.margin_ratio
            delta = new_locked - old_locked
            # If delta > 0 => we need more margin => reduce free cash
            # If delta < 0 => we free margin => increase free cash
            self.cash -= delta
            pos['locked_margin'] = new_locked

    def _force_liquidation_if_necessary(self):
        """
        If total_margin_usage > _get_total_equity(), forcibly close
        positions (largest usage first) until usage <= equity or all closed.
        (Same as original)
        """
        while True:
            mu = self._get_total_margin_usage()
            eq = self.get_total_value()

            if mu <= eq or not self.positions:
                break

            # Close the biggest usage
            symbol_to_close = None
            max_usage = 0.0
            for sym, pos in self.positions.items():
                q = abs(pos['quantity'])
                p = self.current_prices[sym]
                usage = (q * p) / self.margin_ratio
                if usage > max_usage:
                    max_usage = usage
                    symbol_to_close = sym

            # Force-close the entire position for that symbol
            pos_qty = abs(self.positions[symbol_to_close]['quantity'])
            self.close_position(symbol_to_close, pos_qty, "FORCED_LIQUIDATION")

    def long_exactly(self, symbol, quantity, datetime_tag):
        """
        Adjust the position on `symbol` so that we end up with exactly `quantity` long units.
          - If currently short, close out the entire short first.
          - If current long size > desired quantity, partially close the difference.
          - If current long size < desired quantity, open more long for the difference.
          - If desired quantity = 0, fully close out any existing position.
        """
        old_pos = self.positions.get(symbol, {'quantity': 0.0})
        old_qty = old_pos['quantity']

        # If we are short, close the entire short before going long
        if old_qty < 0:
            self.close_position(symbol, abs(old_qty), datetime_tag)
            old_qty = 0.0

        # Now old_qty >= 0
        if abs(old_qty - quantity) < 1e-9:
            # Already at the desired quantity within float tolerance; do nothing
            return
        elif old_qty > quantity:
            # Need to close partial. E.g. old_qty=10, quantity=7 => close 3
            amount_to_close = old_qty - quantity
            self.close_position(symbol, amount_to_close, datetime_tag)
        else:
            # old_qty < quantity => Need to open more. E.g. old_qty=5, quantity=8 => long 3 more
            amount_to_open = quantity - old_qty
            if amount_to_open > 1e-9:  # Avoid tiny rounding issues
                self.long(symbol, amount_to_open, datetime_tag)


    def short_exactly(self, symbol, quantity, datetime_tag):
        """
        Adjust the position on `symbol` so that we end up with exactly `quantity` short units.
          - If currently long, close out the entire long first.
          - If current short size > desired quantity, partially close the difference.
          - If current short size < desired quantity, open more short for the difference.
          - If desired quantity = 0, fully close out any existing position.
        """
        old_pos = self.positions.get(symbol, {'quantity': 0.0})
        old_qty = old_pos['quantity']

        # If we are long, close the entire long before going short
        if old_qty > 0:
            self.close_position(symbol, abs(old_qty), datetime_tag)
            old_qty = 0.0

        # Now old_qty <= 0
        desired_short_qty = -quantity  # Because our internal position is negative for shorts
        if abs(old_qty - desired_short_qty) < 1e-9:
            # Already at the desired short quantity within float tolerance
            return
        elif old_qty < desired_short_qty:
            # E.g. old_qty = -10, desired_short_qty = -7 => we are "too short" => need to close partial
            amount_to_close = abs(desired_short_qty - old_qty)
            self.close_position(symbol, amount_to_close, datetime_tag)
        else:
            # old_qty > desired_short_qty => need to short more
            # e.g. old_qty=-5, desired_short_qty=-8 => short more 3
            amount_to_open = abs(old_qty - desired_short_qty)
            if amount_to_open > 1e-9:
                self.short(symbol, amount_to_open, datetime_tag)