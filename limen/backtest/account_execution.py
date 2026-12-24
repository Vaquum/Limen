from __future__ import annotations

import heapq
import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from itertools import groupby
from typing import TypeAlias, cast

import polars as pl

from limen.backtest._event_clock import clock_batches
from limen.backtest._event_plan import EventPlan, event_plan
from limen.backtest.funding_adapter import FundingAdapter
from limen.backtest.trade_contract import BPS, EXIT_SETTINGS, ExecutionEvent, JsonValue, ProductSpec, TradeInputs, TradeLedger, TradePolicy, contract_digest, finite_number, json_value
from limen.backtest.trade_execution import Account, drawdown, funding_source, observe, observed_price, trade_ledger, whole_steps

_ROUNDING = 1e-12
_SIZING_ROUNDS = 100


@dataclass(frozen=True)
class AccountPolicy:
    currency: str
    max_gross: float = 1.0
    against: Mapping[str, str] = field(default_factory=dict[str, str])
    conversions: Mapping[str, str] = field(default_factory=dict[str, str])

    def __post_init__(self) -> None:
        if not self.currency or finite_number(self.max_gross, 'max_gross') <= 0:
            raise ValueError('A shared account requires its currency and a positive gross exposure limit')


@dataclass(frozen=True)
class AccountLedger:
    equity: pl.DataFrame
    ledgers: Mapping[str, TradeLedger]
    conversions: pl.DataFrame
    metrics: Mapping[str, float]
    contract_digest: str


@contextmanager
def _at(name: str, time_ns: int) -> Iterator[None]:
    try:
        yield
    except ValueError as error:
        raise ValueError(f'{name} at {time_ns}: {error}') from error


@dataclass(eq=False)
class _Instrument:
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
    seen: ExecutionEvent | None = None
    active: dict[str, object] | None = None
    # Quantity it holds in the contract it is held against.
    leg: float = 0.0
    returns: list[float] = field(default_factory=list[float])

    @property
    def product(self) -> ProductSpec:
        return self.account.policy.product

    @property
    def exposure(self) -> float:
        return self.account.quantity * self.price / self.account.rate

    @property
    def target(self) -> float:
        return cast(float, cast(dict[str, JsonValue], self.account.pending)['target'])

    def priced(self, time_ns: int) -> bool:
        return self.seen is not None and self.seen.time_ns == time_ns

    def costs(self, change: float) -> tuple[float, float]:
        slip, fee = self.account.policy.slip_bps / BPS, self.account.policy.fee_bps / BPS
        return abs(change) * (1 + math.copysign(slip, change)) * fee, abs(change) * slip


_Rows: TypeAlias = list[tuple[_Instrument, tuple[ExecutionEvent, ...]]]


@dataclass(eq=False)
class _Book:
    policy: AccountPolicy
    initial: float
    end_ns: int
    items: dict[str, _Instrument]
    legs: dict[str, list[_Instrument]]
    path: list[dict[str, JsonValue]] = field(default_factory=list[dict[str, JsonValue]])
    conversions: list[dict[str, JsonValue]] = field(default_factory=list[dict[str, JsonValue]])

    def step(self, time_ns: int, rows: _Rows) -> None:
        self.observe(time_ns, rows)
        # Checked before anything trades, so that an order cannot hide what the new prices did.
        equity = self.solvent(time_ns)
        ended = [item for item, _ in rows if item.inputs.partition_end_ns == time_ns < self.end_ns]
        closing = [item for item in ended if item.account.quantity != 0]
        margin = math.fsum(self.margins().values()) if closing else 0.0
        for item in closing:
            self.require_prices(item, time_ns)
            item.account.force_exit(time_ns, 'delisted')
            self.execute(item, time_ns, 0.0)
        for item, group in rows:
            for event in group:
                if event.kind == 'signal':
                    with _at(item.name, time_ns):
                        item.account.accept_signal(item.targets[str(event.source_row_id)], time_ns)
        due = [item for item, _ in rows if item not in ended and item.priced(time_ns) and item.account.pending is not None and time_ns >= item.account.ready_at_ns]
        if due:
            for item in due:
                self.require_prices(item, time_ns)
            self.convert(time_ns)
            self.trade(due, time_ns)
        if due or closing:
            self.trade_legs(time_ns, [*due, *closing])
            if due and any(item.account.last_fill_ns == time_ns for item in self.items.values() if item not in closing):
                self.check_gross(time_ns, due)
                self.check_margin(time_ns)
            elif closing:
                # A delisting is no order. It stops the run only if the legs it leaves alone need margin that is not there.
                self.check_margin(time_ns, margin)
            equity = self.solvent(time_ns)
        self.record(time_ns, rows, equity)

    def equity(self) -> float:
        profits = [item.account.value(item.price) - self.initial for item in self.items.values()]
        total = math.fsum(profits)
        for item, profit in zip(self.items.values(), profits, strict=True):
            item.account.outside = total - profit
        return self.initial + total

    def quoted(self, currency: str) -> list[_Instrument]:
        return [item for item in self.items.values() if item.product.quote_currency == currency]

    def observe(self, time_ns: int, rows: _Rows) -> None:
        for item, group in rows:
            quote = item.product.quote_currency
            prices = [observed_price(item.plan, event) for event in group if event.kind == 'observation']
            if prices and self.policy.conversions.get(quote) == item.name:
                for held in self.quoted(quote):
                    held.account.rate = prices[-1]
        for item, group in rows:
            with _at(item.name, time_ns):
                item.active, item.price, seen = observe(item.account, item.plan, item.adapter, item.active, item.previous_ns, item.price, time_ns, group)
            item.previous_ns, item.seen = time_ns, seen or item.seen

    def require_prices(self, item: _Instrument, time_ns: int) -> None:
        parts = [item]
        if item.name in self.policy.against:
            leg = self.items[self.policy.against[item.name]]
            if not leg.priced(time_ns):
                raise ValueError(f'{item.name} at {time_ns}: {leg.name} has no price at this moment, so the leg cannot trade')
            parts.append(leg)
        for part in parts:
            quote = part.product.quote_currency
            if quote != self.policy.currency and self.items[self.policy.conversions[quote]].seen is None:
                raise ValueError(f'{part.name} at {time_ns}: no conversion price has been recorded for {quote} yet')

    def execute(self, item: _Instrument, time_ns: int, quantity: float | None = None) -> None:
        """Move a position to a quantity, or without one only close it if its target is on the other side."""
        _ = self.equity()
        event = replace(cast(ExecutionEvent, item.seen), time_ns=time_ns)
        with _at(item.name, time_ns):
            if quantity is None:
                item.account.close_opposite(item.price, event)
            else:
                item.account.fill(quantity, item.price, event)
                item.account.pending = None
        if item.name in self.policy.against:
            leg = self.items[self.policy.against[item.name]]
            item.leg = -item.exposure * leg.account.rate / leg.price

    def convert(self, time_ns: int) -> None:
        for currency, name in self.policy.conversions.items():
            source, quoted = self.items[name], self.quoted(currency)
            amount = math.fsum(item.account.value(item.price) - item.converted for item in quoted)
            for item in quoted:
                account = item.account
                if account.quantity != 0:
                    account.cash += account.quantity * (item.price - account.basis) / account.rate
                    account.basis = item.price
            if amount != 0:
                fee, slippage = source.costs(amount)
                source.account.cash -= fee + slippage
                self.conversions.append({'time_ns': time_ns, 'currency': currency, 'price': source.price, 'amount': amount, 'fee': fee, 'slippage': slippage})
            for item in quoted:
                item.converted = item.account.value(item.price)

    def trade(self, due: list[_Instrument], time_ns: int) -> None:
        for item in due:
            self.execute(item, time_ns)
        opening = [item for item in due if item.target != 0]
        for item in due:
            if item not in opening:
                self.execute(item, time_ns, 0.0)
        for item, quantity in zip(opening, self.sizes(opening, time_ns), strict=True):
            self.execute(item, time_ns, quantity)

    def sizes(self, opening: list[_Instrument], time_ns: int) -> list[float]:
        # Every position ends at its weight of the equity left after the costs of the whole set.
        equity = after = self.equity()
        for _ in range(_SIZING_ROUNDS):
            values = {item.name: item.target * after for item in opening}
            costs = [sum(item.costs(values[item.name] - item.exposure)) for item in opening]
            costs.append(self.leg_costs(values))
            left = equity - math.fsum(costs)
            if math.isclose(left, after, rel_tol=1e-15):
                sizes: list[float] = []
                for index, item in enumerate(opening):
                    with _at(item.name, time_ns):
                        sizes.append(item.account.sized(item.price, item.target, math.fsum((*costs[:index], *costs[index + 1:]))))
                return sizes
            after = left
        raise ValueError(f'Costs at {time_ns} are too high to size {", ".join(item.name for item in opening)}')

    def leg_costs(self, values: Mapping[str, float]) -> float:
        total = 0.0
        for name, held in self.legs.items():
            leg = self.items[name]
            unit = leg.price / leg.account.rate
            change, step = math.fsum(-values[item.name] if item.name in values else item.leg * unit for item in held) - leg.exposure, leg.product.quantity_step * unit
            # Rounding to whole steps can add up to one step to what the contract trades, on either side.
            total += max(sum(leg.costs(change + step)), sum(leg.costs(change - step)))
        return total

    def trade_legs(self, time_ns: int, ordered: list[_Instrument]) -> None:
        for name, held in self.legs.items():
            # A leg that was too small to trade waits for the next of these orders, which come with a price for its contract.
            if not any(item in ordered for item in held):
                continue
            leg = self.items[name]
            quantity = whole_steps(math.fsum(item.leg for item in held), leg.product.quantity_step)
            if quantity != leg.account.quantity:
                leg.account.intent(quantity * leg.price / leg.account.rate / self.equity(), time_ns, 'leg')
                self.execute(leg, time_ns)
                self.execute(leg, time_ns, quantity)

    def exposures(self) -> dict[str, float]:
        return {item.name: abs(item.exposure) for item in self.items.values() if item.name not in self.legs}

    def margins(self) -> dict[str, float]:
        return {item.name: abs(item.exposure) * (1.0 if item.product.kind == 'cash_spot' else item.product.initial_margin_fraction) for item in self.items.values()}

    def check_gross(self, time_ns: int, due: list[_Instrument]) -> None:
        equity, exposures = self.equity(), self.exposures()
        gross = math.fsum(exposures.values())
        # An order below its minimum size can leave a position above its target. Only that part is excused.
        unfilled = [(item.name, cast(float, item.account.intents[-1]['target'])) for item in due if item.account.intents[-1]['status'] == 'no_fill']
        excess = math.fsum(max(0.0, exposures[name] - abs(target) * equity) for name, target in unfilled)
        if gross > (self.policy.max_gross * equity + excess) * (1 + _ROUNDING):
            raise ValueError(f'Gross exposure {gross / equity} at {time_ns} is above the limit {self.policy.max_gross}; the largest position is {max(exposures, key=exposures.__getitem__)}')

    def check_margin(self, time_ns: int, allowed: float = 0.0) -> None:
        equity, margins = self.equity(), self.margins()
        if math.fsum(margins.values()) > max(equity, allowed) * (1 + _ROUNDING):
            raise ValueError(f'The positions at {time_ns} require {math.fsum(margins.values())} {self.policy.currency} and the account has {equity}; {max(margins, key=margins.__getitem__)} requires the most. Spot is paid in full, and a perpetual requires its initial_margin_fraction, which is 1.0 unless its ProductSpec declares the margin of the venue')

    def solvent(self, time_ns: int) -> float:
        equity = self.equity()
        required = math.fsum(abs(item.exposure) * item.product.maintenance_margin_fraction for item in self.items.values())
        if not math.isfinite(equity) or equity <= 0 or equity < required:
            worst = min(self.items.values(), key=lambda item: item.account.value(item.price))
            raise ValueError(f'Nonpositive shared equity or maintenance margin breach at {time_ns}: equity={equity}, required={required}; {worst.name} has lost the most')
        return equity

    def record(self, time_ns: int, rows: _Rows, equity: float) -> None:
        before = cast(float, self.path[-1]['equity']) if self.path else self.initial
        self.path.append({'time_ns': time_ns, 'equity': equity, 'gross_exposure': math.fsum(self.exposures().values()) / equity})
        for item, group in rows:
            item.account.record(time_ns, item.price, group[-1].event_id, any(event.kind == 'signal' for event in group))
            item.account.states[-1]['absolute_exposure'] = abs(item.exposure) / equity
            value = item.account.value(item.price)
            item.returns.append((value - item.recorded) / (item.shared if item.returns else before))
            item.recorded, item.shared = value, equity

    def ledger(self, item: _Instrument) -> TradeLedger:
        ledger = trade_ledger(item.account, self.initial, item.plan.binding)
        paid = [row for row in self.conversions if self.policy.conversions[str(row['currency'])] == item.name]
        fees, slippage = (math.fsum(cast(float, row[name]) for row in paid) for name in ('fee', 'slippage'))
        return replace(
            ledger,
            states=ledger.states.with_columns(pl.Series('net_return', item.returns, dtype=pl.Float64)),
            funding=ledger.funding.with_columns(pl.lit(self.policy.currency).alias('currency')),
            metrics={**ledger.metrics, 'fees': ledger.metrics['fees'] + fees, 'slippage': ledger.metrics['slippage'] + slippage, 'gross_pnl': ledger.metrics['gross_pnl'] + fees + slippage},
        )


def _validate(instruments: Mapping[str, tuple[TradeInputs, TradePolicy]], policy: AccountPolicy) -> None:
    if len({inputs.initial_equity for inputs, _ in instruments.values()}) != 1:
        raise ValueError('Every instrument must start from the same balance')
    unknown = {*policy.against, *policy.against.values(), *policy.conversions.values()} - set(instruments)
    if unknown:
        raise ValueError(f'The account policy names instruments that were not supplied: {sorted(unknown)}')
    end_ns = max(inputs.partition_end_ns for inputs, _ in instruments.values())
    for currency, name in policy.conversions.items():
        inputs, trade = instruments[name]
        if (trade.product.base_currency, trade.product.quote_currency) != (policy.currency, currency):
            raise ValueError(f'{name} does not give the price of {policy.currency} in {currency}')
        if inputs.partition_end_ns < end_ns:
            raise ValueError(f'{name} ends before the account, which needs its price')
    for name, (inputs, trade) in instruments.items():
        refused = [setting for setting in EXIT_SETTINGS if getattr(trade, setting) is not None]
        if inputs.orders is not None:
            refused.append('orders')
        if refused:
            raise ValueError(f'{name}: a shared account does not run {", ".join(refused)}')
        quote = trade.product.quote_currency
        if quote == policy.currency:
            continue
        if quote not in policy.conversions:
            raise ValueError(f'{name} is quoted in {quote}, which has no conversion price')
        if trade.product.kind == 'cash_spot' and inputs.signals.height:
            raise ValueError(f'{name}: spot must be quoted in the account currency')
    for name, leg in policy.against.items():
        inputs, trade = instruments[leg]
        if trade.product.kind != 'linear_perpetual' or inputs.signals.height or leg in policy.against:
            raise ValueError(f'{leg} carries the leg of {name}, so it must be a linear perpetual without targets or a leg of its own')
        if inputs.partition_end_ns < instruments[name][0].partition_end_ns:
            raise ValueError(f'{leg} carries the leg of {name}, so it must not end before it')


def _open(name: str, inputs: TradeInputs, policy: TradePolicy) -> _Instrument:
    with _at(name, inputs.partition_start_ns):
        plan, adapter = event_plan(inputs, policy), funding_source(inputs, policy)
    initial = inputs.initial_equity
    targets = {str(row['row_id']): cast(object, row['target']) for row in inputs.signals.iter_rows(named=True)}
    return _Instrument(name, inputs, plan, adapter, Account(policy, initial, plan.binding[:16]), targets, inputs.partition_start_ns, initial, initial)


def _moments(items: list[_Instrument]) -> Iterator[tuple[int, _Rows]]:
    def clock(index: int) -> Iterator[tuple[int, int, tuple[ExecutionEvent, ...]]]:
        item = items[index]
        for batch in clock_batches(item.plan, item.account.policy, item.inputs.partition_start_ns, item.inputs.partition_end_ns):
            time_ns, group = cast(tuple[int, tuple[ExecutionEvent, ...]], batch)
            yield time_ns, index, group

    for time_ns, rows in groupby(heapq.merge(*map(clock, range(len(items)))), key=lambda row: row[0]):
        yield time_ns, [(items[index], group) for _, index, group in rows]


def account_execution(instruments: Mapping[str, tuple[TradeInputs, TradePolicy]], policy: AccountPolicy) -> AccountLedger:
    _validate(instruments, policy)
    items = {name: _open(name, *pair) for name, pair in instruments.items()}
    initial = next(iter(items.values())).inputs.initial_equity
    legs = {leg: [items[name] for name, contract in policy.against.items() if contract == leg] for leg in policy.against.values()}
    book = _Book(policy, initial, max(item.inputs.partition_end_ns for item in items.values()), items, legs)
    for time_ns, rows in _moments(list(items.values())):
        book.step(time_ns, rows)
    equity = pl.DataFrame(book.path, schema={'time_ns': pl.Int64, 'equity': pl.Float64, 'gross_exposure': pl.Float64})
    equity = equity.with_columns((pl.col('equity') / pl.col('equity').shift(1).fill_null(initial) - 1).alias('net_return'))
    conversions = pl.DataFrame(book.conversions, schema={'time_ns': pl.Int64, 'currency': pl.String, 'price': pl.Float64, 'amount': pl.Float64, 'fee': pl.Float64, 'slippage': pl.Float64})
    ledgers = {name: book.ledger(item) for name, item in items.items()}
    ending = float(equity['equity'][-1])
    fees, slippage, funding = (math.fsum(ledger.metrics[name] for ledger in ledgers.values()) for name in ('fees', 'slippage', 'funding_pnl'))
    metrics = {'total_return': ending / initial - 1, 'ending_equity': ending, 'max_drawdown': drawdown(equity, initial), 'net_pnl': ending - initial, 'gross_pnl': ending - initial + fees + slippage - funding, 'fees': fees, 'slippage': slippage, 'funding_pnl': funding}
    digest = contract_digest({'account': json_value(policy), 'instruments': {name: item.plan.binding for name, item in items.items()}})
    return AccountLedger(equity, ledgers, conversions, metrics, digest)


__all__ = ['AccountLedger', 'AccountPolicy', 'account_execution']
