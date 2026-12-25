from __future__ import annotations

import heapq
import math
from collections import deque
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from itertools import count
from typing import Protocol, cast

import polars as pl

from limen.backtest.trade_contract import BPS, EXIT_SETTINGS, ExecutionEvent, JsonValue, TradeInputs, TradePolicy, step_count

INTENT_COLUMNS = {'order_id': pl.String, 'order_type': pl.String, 'limit_price': pl.Float64, 'quantity': pl.Float64, 'filled_quantity': pl.Float64}
FILL_COLUMNS = {'order_type': pl.String, 'limit_price': pl.Float64}
_REQUIRED = {'order_id': pl.String, 'side': pl.String, 'limit_price': pl.Float64, 'active_at_ns': pl.Int64, 'expires_at_ns': pl.Int64, 'trade_through_bps': pl.Float64}
_OPTIONAL = {'quantity': pl.Float64, 'equity_share': pl.Float64, 'close_after_ns': pl.List(pl.Int64)}
_REFUSED = ('prediction_mode', 'notional_rate', 'signal_change_bps', 'flat_threshold', 'execution_lag_seconds', 'barrier_spec', 'timer_phase_utc_seconds', *EXIT_SETTINGS)
_SETTINGS = ('maker_fee_bps', 'max_volume_share')
_ROUNDING = 1e-12


class OrderAccount(Protocol):
    policy: TradePolicy
    prefix: str
    quantity: float
    rate: float
    pending: dict[str, JsonValue] | None
    intents: list[dict[str, JsonValue]]

    def equity(self, price: float) -> float: ...

    def fill(self, new_quantity: float, price: float, event: ExecutionEvent) -> None: ...


def validate_orders(inputs: TradeInputs, policy: TradePolicy) -> None:
    orders = inputs.orders
    if orders is None:
        unused = [name for name in _SETTINGS if getattr(policy, name) is not None]
        if unused:
            raise ValueError(f'A run without orders does not take {", ".join(unused)}')
        return
    known = {**_REQUIRED, **_OPTIONAL}
    wrong = [name for name, dtype in orders.schema.items() if known.get(name) != dtype]
    wrong.extend(name for name in _REQUIRED if name not in orders.columns)
    if wrong:
        raise ValueError(f'Orders have missing, unknown or wrongly typed columns {wrong}; they require {_REQUIRED} and take {_OPTIONAL}')
    size, wait = pl.coalesce('quantity', 'equity_share'), pl.element()
    rules = {
        'needs an order_id of its own': pl.col('order_id').is_not_null() & pl.col('order_id').is_unique(),
        'must have the side buy or sell': pl.col('side').is_in(['buy', 'sell']),
        'needs either a quantity or an equity_share': pl.col('quantity').is_null() != pl.col('equity_share').is_null(),
        'needs a positive, finite size': size.is_finite() & (size > 0),
        'needs a positive, finite limit_price': pl.col('limit_price').is_finite() & (pl.col('limit_price') > 0),
        'must become active inside the run': pl.col('active_at_ns').is_between(inputs.partition_start_ns, inputs.partition_end_ns),
        'must expire after it becomes active': pl.col('expires_at_ns') > pl.col('active_at_ns'),
        'needs a trade_through_bps from 0 to below 10000': pl.col('trade_through_bps').is_between(0, BPS, closed='left'),
        'needs waiting times of 0 or more in close_after_ns': pl.col('close_after_ns').is_null() | pl.col('close_after_ns').list.eval(wait.is_not_null() & (wait >= 0)).list.all(),
    }
    complete = _complete(orders)
    for problem, fine in rules.items():
        broken = complete.filter(~fine.fill_null(False))
        if broken.height:
            raise ValueError(f'Order {broken["order_id"][0]} {problem}')
    if policy.maker_fee_bps is None:
        raise ValueError('Orders require maker_fee_bps, the fee that their fills pay')
    refused = ['targets'] if inputs.signals.height else []
    refused.extend(item.name for item in fields(policy) if item.name in _REFUSED and getattr(policy, item.name) != item.default)
    if refused:
        raise ValueError(f'A run with orders does not take {", ".join(refused)}')
    if policy.max_volume_share is not None:
        volume = pl.col('volume')
        if 'volume' not in inputs.observations.columns or not inputs.observations.select((volume.is_finite() & (volume >= 0)).fill_null(False).all()).item():
            raise ValueError('max_volume_share requires a finite, nonnegative volume in every observation')


def _steps(quantity: float, step: float) -> int:
    # From 2**52 on a float is always whole, and step_count would take the next one, which is too many.
    steps = quantity / step
    return int(steps) if steps.is_integer() else step_count(quantity, step)


def _complete(orders: pl.DataFrame) -> pl.DataFrame:
    return orders.with_columns(pl.lit(None, dtype=dtype).alias(name) for name, dtype in _OPTIONAL.items() if name not in orders.columns)


@contextmanager
def _named(order_id: str, time_ns: int) -> Iterator[None]:
    try:
        yield
    except ValueError as error:
        raise ValueError(f'Order {order_id} at {time_ns}: {error}') from error


@dataclass(eq=False)
class LimitOrder:
    order_id: str
    side: int
    limit: float
    # The market must trade beyond this price, which is at least a rounding error away from a touch.
    edge: float
    active_ns: int
    expires_ns: int
    waits: list[int]
    intent: dict[str, JsonValue]
    size: int
    filled: int = 0


@dataclass(eq=False)
class OrderBook:
    """The orders of one run, with sizes and the position counted in whole quantity steps."""

    waiting: deque[dict[str, object]]
    resting: list[LimitOrder] = field(default_factory=list[LimitOrder])
    # When each part of a lot is due, in what order it was filled, its steps and its order.
    closes: list[tuple[int, int, int, str]] = field(default_factory=list[tuple[int, int, int, str]])
    sequence: Iterator[int] = field(default_factory=count)
    position: int = 0
    # What the orders may still take from the bar that completed last.
    left: float = math.inf

    @classmethod
    def of(cls, orders: pl.DataFrame) -> OrderBook:
        return cls(deque(_complete(orders).sort('active_at_ns', maintain_order=True).iter_rows(named=True)))

    def starts(self, before_ns: int) -> bool:
        return bool(self.waiting) and cast(int, self.waiting[0]['active_at_ns']) < before_ns

    def place(self, account: OrderAccount, price: float, before_ns: int) -> None:
        """Place the orders that became active before a moment, sized with what was known until then."""
        product, fee = account.policy.product, cast(float, account.policy.maker_fee_bps) / BPS
        while self.starts(before_ns):
            row = self.waiting.popleft()
            order_id, active_ns, limit = cast(str, row['order_id']), cast(int, row['active_at_ns']), cast(float, row['limit_price'])
            side, share = 1 if row['side'] == 'buy' else -1, cast(float | None, row['equity_share'])
            quantity = cast(float, row['quantity']) if share is None else share * account.equity(price) * account.rate / (limit * (1 + share * fee))
            size = _steps(quantity, product.quantity_step)
            intent = _intent(account, 'order', order_id, active_ns, side * size * product.quantity_step, limit)
            if size == 0 or size * product.quantity_step * limit < product.min_notional:
                intent['status'] = 'no_fill'
                continue
            edge = limit * (1 - side * (cast(float, row['trade_through_bps']) / BPS + _ROUNDING))
            self.resting.append(LimitOrder(order_id, side, limit, edge, active_ns, cast(int, row['expires_at_ns']), cast(list[int] | None, row['close_after_ns']) or [], intent, size))

    def match(self, account: OrderAccount, bar: Mapping[str, object], event: ExecutionEvent) -> None:
        """Fill the orders a completed bar traded through."""
        for _, order in self.reach(account, bar, event):
            if steps := self.steps(order):
                self.fill(account, order, steps, event)

    def reach(self, account: OrderAccount, bar: Mapping[str, object], event: ExecutionEvent) -> list[tuple[float, LimitOrder]]:
        """Find the orders a completed bar traded through, the nearest to its open first, and expire those whose time is over."""
        end_ns = cast(int, bar['end_ns'])
        # A price recorded at one moment counts as the last nanosecond before it: too early for an order that becomes active then.
        start_ns = min(cast(int, bar['start_ns']), end_ns - 1)
        opening, high, low = (cast(float, bar[name]) for name in ('open', 'high', 'low'))
        reached: list[LimitOrder] = []
        resting = [order for order in self.resting if order.filled < order.size]
        for order in resting:
            beyond = low < order.edge if order.side > 0 else high > order.edge
            if beyond and end_ns > order.active_ns and start_ns < order.expires_ns:
                if start_ns < order.active_ns or end_ns > order.expires_ns:
                    raise ValueError(f'Order {order.order_id} at {event.time_ns}: the bar from {start_ns} to {end_ns} traded through it but lies only partly inside its life, so finer execution evidence is required')
                reached.append(order)
        share, step = account.policy.max_volume_share, account.policy.product.quantity_step
        self.left = math.inf if share is None else _steps(share * cast(float, bar['volume']), step)
        for order in resting:
            # What it still fills in this bar, its last one, replaces this state.
            if end_ns >= order.expires_ns and order.filled == 0:
                order.intent['status'] = 'expired'
        self.resting = [order for order in resting if end_ns < order.expires_ns]
        return [(order.side * (opening - order.limit) / opening, order) for order in sorted(reached, key=lambda order: order.side * (opening - order.limit))]

    def steps(self, order: LimitOrder) -> int:
        return int(min(order.size - order.filled, self.left))

    def refuse(self, order: LimitOrder) -> None:
        """Let nothing more of an order fill. What it has filled stays."""
        order.size = order.filled
        if order.filled == 0:
            order.intent['status'] = 'refused'

    def due(self, time_ns: float) -> bool:
        return bool(self.closes) and self.closes[0][0] <= time_ns

    def close(self, account: OrderAccount, price: float, event: ExecutionEvent, recorded_ns: float) -> None:
        """Run the scheduled closes that were due when the last price was recorded, at that price."""
        while self.due(recorded_ns):
            due_ns, _, steps, order_id = heapq.heappop(self.closes)
            quantity = steps * account.policy.product.quantity_step
            intent = _intent(account, 'scheduled_close', order_id, due_ns, quantity, None)
            self._trade(account, intent, steps, price, event)
            intent['filled_quantity'] = quantity

    def finish(self, account: OrderAccount, price: float, end_ns: int) -> None:
        """Note what the run ends too early for: orders just placed, and closes that no price came after."""
        self.place(account, price, end_ns + 1)
        while self.due(end_ns):
            due_ns, _, steps, order_id = heapq.heappop(self.closes)
            _ = _intent(account, 'scheduled_close', order_id, due_ns, steps * account.policy.product.quantity_step, None)

    def fill(self, account: OrderAccount, order: LimitOrder, steps: int, event: ExecutionEvent) -> None:
        self._trade(account, order.intent, order.side * steps, order.limit, event)
        self.left -= steps
        before, order.filled = order.filled, order.filled + steps
        order.intent['filled_quantity'] = order.side * order.filled * account.policy.product.quantity_step
        order.intent['status'] = 'filled' if order.filled == order.size else 'partly_filled'
        parts = len(order.waits)
        for index, wait in enumerate(order.waits):
            # The steps are dealt out from the last wait to the first, so the parts stay equal when an order fills in pieces.
            part = (order.filled + index) // parts - (before + index) // parts
            if part:
                heapq.heappush(self.closes, (event.time_ns + wait, next(self.sequence), -order.side * part, order.order_id))

    def _trade(self, account: OrderAccount, intent: dict[str, JsonValue], steps: int, price: float, event: ExecutionEvent) -> None:
        policy, position = account.policy, self.position + steps
        with _named(cast(str, intent['order_id']), event.time_ns):
            if position < 0 and policy.product.kind == 'cash_spot':
                raise ValueError('Cash spot cannot sell more than it holds')
            account.pending = intent
            if self.position * position < 0:
                account.fill(0.0, price, event)
            account.fill(position * policy.product.quantity_step, price, event)
            account.pending = None
            exposure = abs(account.quantity) * price / account.rate / account.equity(price)
            if position * steps > 0 and exposure > policy.max_exposure * (1 + _ROUNDING):
                raise ValueError(f'The fill takes the position to {exposure} of equity, above max_exposure {policy.max_exposure}')
        self.position = position


def _intent(account: OrderAccount, reason: str, order_id: str, time_ns: int, quantity: float, limit: float | None) -> dict[str, JsonValue]:
    intent: dict[str, JsonValue] = {
        'intent_id': f'{account.prefix}:intent:{len(account.intents)}', 'episode_id': None, 'requested_at_ns': time_ns,
        'target': None, 'reason': reason, 'status': 'pending', 'order_id': order_id,
        'order_type': 'market' if limit is None else 'limit', 'limit_price': limit, 'quantity': quantity, 'filled_quantity': 0.0,
    }
    account.intents.append(intent)
    return intent


__all__: list[str] = []
