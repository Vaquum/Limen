from __future__ import annotations

import heapq
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import groupby
from typing import TypeAlias, cast

from limen.backtest._event_clock import clock_batches
from limen.backtest._event_plan import EventPlan, event_plan
from limen.backtest._limit_orders import OrderBook
from limen.backtest.funding_adapter import FundingAdapter
from limen.backtest.trade_contract import BPS, ExecutionEvent, JsonValue, ProductSpec, TradeInputs, TradePolicy
from limen.backtest.trade_execution import Account, funding_source


@contextmanager
def named(name: str, time_ns: int) -> Iterator[None]:
    try:
        yield
    except ValueError as error:
        raise ValueError(f'{name} at {time_ns}: {error}') from error


@dataclass(eq=False)
class Instrument:
    name: str
    inputs: TradeInputs
    plan: EventPlan
    adapter: FundingAdapter | None
    account: Account
    targets: dict[str, object]
    previous_ns: int
    # Its own value when last converted and at its last ledger row, and the shared equity at that row.
    converted: float
    recorded: float
    shared: float = 0.0
    price: float = 0.0
    # The event of its price, and the last moment at which any of its prices arrived.
    seen: ExecutionEvent | None = None
    arrived_ns: int | None = None
    active: dict[str, object] | None = None
    # Quantity it holds in the contract it is held against.
    leg: float = 0.0
    returns: list[float] = field(default_factory=list[float])

    @property
    def product(self) -> ProductSpec:
        return self.account.policy.product

    @property
    def unit(self) -> float:
        return self.price / self.account.rate

    @property
    def exposure(self) -> float:
        return self.account.quantity * self.price / self.account.rate

    @property
    def target(self) -> float:
        return cast(float, cast(dict[str, JsonValue], self.account.pending)['target'])

    def priced(self, time_ns: int) -> bool:
        return self.arrived_ns == time_ns

    def due(self, time_ns: int) -> bool:
        return self.priced(time_ns) and self.account.pending is not None and self.account.recorded[0] >= self.account.ready_at_ns

    def costs(self, change: float) -> tuple[float, float]:
        slip, fee = self.account.policy.slip_bps / BPS, self.account.policy.fee_bps / BPS
        return abs(change) * (1 + math.copysign(slip, change)) * fee, abs(change) * slip


Rows: TypeAlias = list[tuple[Instrument, tuple[ExecutionEvent, ...]]]


def open_instrument(name: str, inputs: TradeInputs, policy: TradePolicy) -> Instrument:
    with named(name, inputs.partition_start_ns):
        plan, adapter = event_plan(inputs, policy), funding_source(inputs, policy)
    initial = inputs.initial_equity
    targets = {str(row['row_id']): cast(object, row['target']) for row in inputs.signals.iter_rows(named=True)}
    orders = None if inputs.orders is None else OrderBook.of(inputs.orders)
    return Instrument(name, inputs, plan, adapter, Account(policy, initial, plan.binding[:16], pooled=True, orders=orders), targets, inputs.partition_start_ns, initial, initial)


def moments(items: list[Instrument]) -> Iterator[tuple[int, Rows]]:
    def clock(index: int) -> Iterator[tuple[int, int, tuple[ExecutionEvent, ...]]]:
        item = items[index]
        for batch in clock_batches(item.plan, item.account.policy, item.inputs.partition_start_ns, item.inputs.partition_end_ns):
            time_ns, group = cast(tuple[int, tuple[ExecutionEvent, ...]], batch)
            yield time_ns, index, group

    for time_ns, rows in groupby(heapq.merge(*map(clock, range(len(items)))), key=lambda row: row[0]):
        yield time_ns, [(items[index], group) for _, index, group in rows]


def bar_by_bar(rows: Rows) -> Iterator[Rows]:
    """Split a moment into the bars that end now, one at a time for each instrument, and the opening prices after them."""
    ended = [[event for event in group if event.observation_phase == 'close'] for _, group in rows]
    for index in range(max(1, *map(len, ended))):
        yield [(item, (*(event for event in group if index == 0 and event.kind == 'funding'), *bars[index:index + 1])) for (item, group), bars in zip(rows, ended, strict=True)]
    yield [(item, tuple(event for event in group if event.observation_phase == 'open')) for item, group in rows]


__all__: list[str] = []
