from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import cast

import polars as pl

from limen.backtest._account_instruments import Instrument, Rows, bar_by_bar, moments, named, open_instrument
from limen.backtest._limit_orders import LimitOrder, OrderBook
from limen.backtest.trade_contract import BPS, EXIT_SETTINGS, ExecutionEvent, JsonValue, TradeInputs, TradeLedger, TradePolicy, contract_digest, finite_number, json_value
from limen.backtest.trade_execution import drawdown, newest_price, observe, observed_price, trade_ledger, whole_steps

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


@dataclass(eq=False)
class _Book:
    policy: AccountPolicy
    initial: float
    end_ns: int
    items: dict[str, Instrument]
    legs: dict[str, list[Instrument]]
    orders: list[tuple[Instrument, OrderBook]]
    path: list[dict[str, JsonValue]] = field(default_factory=list[dict[str, JsonValue]])
    conversions: list[dict[str, JsonValue]] = field(default_factory=list[dict[str, JsonValue]])

    def step(self, time_ns: int, rows: Rows) -> None:
        self.place(time_ns)
        filled: list[Instrument] = []
        for part in bar_by_bar(rows) if self.orders else (rows,):
            self.observe(time_ns, part)
            filled.extend(self.match(time_ns, part))
        for item in filled:
            self.set_leg(item)
        # Checked before anything trades at these prices, so that a trade cannot hide what they did.
        equity, needed = self.solvent(time_ns), self.needed()
        ended = [item for item, _ in rows if item.inputs.partition_end_ns == time_ns < self.end_ns]
        closing = [item for item in ended if item.account.quantity != 0]
        for item in closing:
            self.require_prices(item, time_ns)
            item.account.force_exit(time_ns, 'delisted')
            self.execute(item, time_ns, 0.0)
        # Where a price was recorded before this moment, what was already due trades before new targets replace it.
        late = [row for row in rows if row[0].due(time_ns) and row[0].account.recorded[0] < time_ns]
        self.accept(time_ns, [row for row in rows if row not in late])
        due = [item for item, _ in rows if item not in ended and item.due(time_ns)]
        scheduled = [(item, orders) for item, orders in self.orders if orders.due(item.account.recorded[0]) and item.priced(time_ns) and item not in ended]
        trading = [*filled, *(item for item, _ in scheduled), *due]
        if trading:
            for item in trading:
                self.require_prices(item, time_ns)
            self.convert(time_ns)
            for item, orders in scheduled:
                _ = self.equity()
                with named(item.name, time_ns):
                    orders.close(item.account, item.price, cast(ExecutionEvent, item.seen), item.account.recorded[0])
                self.set_leg(item)
            if due:
                self.trade(due, time_ns)
        if trading or closing:
            self.trade_legs(time_ns, [*trading, *closing])
            # Where no target fills, the run stops only if the book now needs more than there is and than it did.
            gross, margin = (0.0, 0.0) if any(item.account.last_fill_ns == time_ns for item in due) else needed
            self.check_gross(time_ns, due, gross)
            self.check_margin(time_ns, self.equity(), self.margins({}), margin)
            equity = self.solvent(time_ns)
        self.accept(time_ns, late)
        self.record(time_ns, rows, equity)

    def accept(self, time_ns: int, rows: Rows) -> None:
        for item, group in rows:
            for event in group:
                if event.kind == 'signal':
                    with named(item.name, time_ns):
                        item.account.accept_signal(item.targets[str(event.source_row_id)], time_ns)

    def place(self, before_ns: int) -> None:
        for item, orders in self.orders:
            if orders.starts(before_ns):
                self.require_prices(item, before_ns, now=False)
                with named(item.name, before_ns):
                    orders.place(item.account, item.price, before_ns)

    def match(self, time_ns: int, rows: Rows) -> list[Instrument]:
        """Fill the orders that completed bars traded through, the nearest to the open of its bar first, or refuse those the account cannot carry."""
        line: list[tuple[float, Instrument, OrderBook, LimitOrder, ExecutionEvent]] = []
        for item, orders, event in [(item, item.account.orders, event) for item, group in rows for event in group if item.account.orders is not None and event.observation_phase == 'close']:
            with named(item.name, time_ns):
                reached = orders.reach(item.account, item.plan.observations[str(event.source_row_id)], event)
            line.extend((distance, item, orders, order, event) for distance, order in reached)
        # Limits at the same distance count as equal, whatever their rounding errors.
        nearest, equal = -math.inf, dict[float, float]()
        for distance in sorted(row[0] for row in line):
            nearest = equal[distance] = nearest if distance <= nearest + _ROUNDING else distance
        filled: list[Instrument] = []
        for _, item, orders, order, event in sorted(line, key=lambda row: equal[row[0]]):
            steps = orders.steps(order)
            if steps and self.carries(item, orders.position, order.side * steps, order.limit, time_ns):
                with named(item.name, time_ns):
                    orders.fill(item.account, order, steps, event)
                self.set_leg(item)
                filled.append(item)
            elif steps:
                orders.refuse(order)
        return filled

    def carries(self, item: Instrument, position: int, change: int, price: float, time_ns: int) -> bool:
        """Whether the account can hold what a fill at this price leaves, with every leg at what its positions then ask for."""
        if item.product.kind == 'cash_spot' and position + change < 0:
            return True  # Its fill stops the run.
        account, unit = item.account, item.product.quantity_step * price / item.account.rate
        before, after = ({item.name: steps * unit} for steps in (position, position + change))
        _ = self.equity()
        fee = abs(change) * unit * cast(float, account.policy.maker_fee_bps) / BPS
        left, margins = account.value(price) + account.outside - fee - self.leg_costs(after), self.margins({**after, **self.leg_values(after)})
        if position * change < 0 and abs(change) <= abs(position):
            # A position that only becomes smaller is never refused, but it can leave the leg of another one alone.
            self.check_margin(time_ns, left, margins, math.fsum(self.margins({**before, **self.leg_values(before)}).values()))
            return True
        exposures = {**self.exposures(), item.name: abs(after[item.name])}
        limits = ((margins, 1.0), (exposures, self.policy.max_gross), ({item.name: exposures[item.name]}, account.policy.max_exposure))
        return all(math.fsum(needed.values()) <= limit * left * (1 + _ROUNDING) for needed, limit in limits)

    def finish(self) -> None:
        self.place(self.end_ns + 1)
        for item, orders in self.orders:
            if item.inputs.partition_end_ns == self.end_ns:
                orders.finish(item.account, item.price, self.end_ns)

    def equity(self) -> float:
        profits = [item.account.value(item.price) - self.initial for item in self.items.values()]
        total = math.fsum(profits)
        for item, profit in zip(self.items.values(), profits, strict=True):
            item.account.outside = total - profit
        return self.initial + total

    def quoted(self, currency: str) -> list[Instrument]:
        return [item for item in self.items.values() if item.product.quote_currency == currency]

    def observe(self, time_ns: int, rows: Rows) -> None:
        for item, group in rows:
            quote = item.product.quote_currency
            newest = newest_price(item.account, item.plan, group)
            if newest is not None and self.policy.conversions.get(quote) == item.name:
                for held in self.quoted(quote):
                    held.account.rate = observed_price(item.plan, newest)
            if any(event.kind == 'observation' for event in group):
                item.arrived_ns = time_ns
        for item, group in rows:
            with named(item.name, time_ns):
                item.active, item.price, seen = observe(item.account, item.plan, item.adapter, item.active, item.previous_ns, item.price, time_ns, group)
            item.previous_ns, item.seen = time_ns, seen or item.seen

    def require_prices(self, item: Instrument, time_ns: int, *, now: bool = True) -> None:
        parts = [item]
        if item.name in self.policy.against:
            leg = self.items[self.policy.against[item.name]]
            if not (leg.priced(time_ns) if now else leg.seen):
                raise ValueError(f'{item.name} at {time_ns}: {leg.name} has no price {"at this moment" if now else "yet"}, so the leg cannot trade')
            if now and leg.account.recorded[0] < item.account.recorded[0]:
                raise ValueError(f'{item.name} at {time_ns}: the price of {leg.name} was recorded before that of {item.name}, so the leg cannot trade')
            parts.append(leg)
        for part in parts:
            quote = part.product.quote_currency
            if quote != self.policy.currency and self.items[self.policy.conversions[quote]].seen is None:
                raise ValueError(f'{part.name} at {time_ns}: no conversion price has been recorded for {quote} yet')

    def execute(self, item: Instrument, time_ns: int, quantity: float | None = None) -> None:
        """Move a position to a quantity, or without one only close it if its target is on the other side."""
        _ = self.equity()
        event = replace(cast(ExecutionEvent, item.seen), time_ns=time_ns)
        with named(item.name, time_ns):
            if quantity is None:
                item.account.close_opposite(item.price, event)
            else:
                item.account.fill(quantity, item.price, event)
                item.account.pending = None
        self.set_leg(item)

    def set_leg(self, item: Instrument) -> None:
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

    def trade(self, due: list[Instrument], time_ns: int) -> None:
        for item in due:
            self.execute(item, time_ns)
        opening = [item for item in due if item.target != 0]
        for item in due:
            if item not in opening:
                self.execute(item, time_ns, 0.0)
        for item, quantity in zip(opening, self.sizes(opening, time_ns), strict=True):
            self.execute(item, time_ns, quantity)

    def sizes(self, opening: list[Instrument], time_ns: int) -> list[float]:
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
                    with named(item.name, time_ns):
                        sizes.append(item.account.sized(item.price, item.target, math.fsum((*costs[:index], *costs[index + 1:]))))
                return sizes
            after = left
        raise ValueError(f'Costs at {time_ns} are too high to size {", ".join(item.name for item in opening)}')

    def leg_values(self, values: Mapping[str, float]) -> dict[str, float]:
        """What the leg contracts should hold in account currency, with some of the positions at these values."""
        units = {name: self.items[name].unit for name in self.legs}
        return {name: math.fsum(-values[item.name] if item.name in values else item.leg * units[name] for item in held) for name, held in self.legs.items()}

    def leg_costs(self, values: Mapping[str, float]) -> float:
        total = 0.0
        for name, wanted in self.leg_values(values).items():
            leg = self.items[name]
            change, step = wanted - leg.exposure, leg.product.quantity_step * leg.unit
            # Rounding to whole steps can add up to one step to what the contract trades, on either side.
            total += max(sum(leg.costs(change + step)), sum(leg.costs(change - step)))
        return total

    def trade_legs(self, time_ns: int, ordered: list[Instrument]) -> None:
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

    def margins(self, values: Mapping[str, float]) -> dict[str, float]:
        """The initial margin of every instrument, with some of them at other values than they have."""
        return {name: abs(values.get(name, item.exposure)) * (1.0 if item.product.kind == 'cash_spot' else item.product.initial_margin_fraction) for name, item in self.items.items()}

    def needed(self) -> tuple[float, float]:
        """The gross exposure and the margin of the book. Where orders fill, legs that wait for their trade count at what they will hold, if that is more."""
        wanted = self.leg_values({}) if self.orders else {}
        legs = {name: max(abs(value), abs(self.items[name].exposure)) for name, value in wanted.items()}
        return math.fsum(self.exposures().values()), math.fsum(self.margins(legs).values())

    def check_gross(self, time_ns: int, due: list[Instrument], allowed: float) -> None:
        equity, exposures = self.equity(), self.exposures()
        gross = math.fsum(exposures.values())
        # An order below its minimum size can leave a position above its target. Only that part is excused.
        unfilled = [(item.name, cast(float, item.account.intents[-1]['target'])) for item in due if item.account.intents[-1]['status'] == 'no_fill']
        excess = math.fsum(max(0.0, exposures[name] - abs(target) * equity) for name, target in unfilled)
        if gross > max(self.policy.max_gross * equity + excess, allowed) * (1 + _ROUNDING):
            raise ValueError(f'Gross exposure {gross / equity} at {time_ns} is above the limit {self.policy.max_gross}; the largest position is {max(exposures, key=exposures.__getitem__)}')

    def check_margin(self, time_ns: int, equity: float, margins: Mapping[str, float], allowed: float) -> None:
        if math.fsum(margins.values()) > max(equity, allowed) * (1 + _ROUNDING):
            raise ValueError(f'The positions at {time_ns} require {math.fsum(margins.values())} {self.policy.currency} and the account has {equity}; {max(margins, key=margins.__getitem__)} requires the most. Spot is paid in full, and a perpetual requires its initial_margin_fraction, which is 1.0 unless its ProductSpec declares the margin of the venue')

    def solvent(self, time_ns: int) -> float:
        equity = self.equity()
        required = math.fsum(abs(item.exposure) * item.product.maintenance_margin_fraction for item in self.items.values())
        if not math.isfinite(equity) or equity <= 0 or equity < required:
            worst = min(self.items.values(), key=lambda item: item.account.value(item.price))
            raise ValueError(f'Nonpositive shared equity or maintenance margin breach at {time_ns}: equity={equity}, required={required}; {worst.name} has lost the most')
        return equity

    def record(self, time_ns: int, rows: Rows, equity: float) -> None:
        before = cast(float, self.path[-1]['equity']) if self.path else self.initial
        self.path.append({'time_ns': time_ns, 'equity': equity, 'gross_exposure': math.fsum(self.exposures().values()) / equity})
        for item, group in rows:
            item.account.record(time_ns, item.price, group[-1].event_id, any(event.kind == 'signal' for event in group))
            item.account.states[-1]['absolute_exposure'] = abs(item.exposure) / equity
            value = item.account.value(item.price)
            item.returns.append((value - item.recorded) / (item.shared if item.returns else before))
            item.recorded, item.shared = value, equity

    def ledger(self, item: Instrument) -> TradeLedger:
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
        if refused:
            raise ValueError(f'{name}: a shared account does not run {", ".join(refused)}')
        quote = trade.product.quote_currency
        if quote == policy.currency:
            continue
        if quote not in policy.conversions:
            raise ValueError(f'{name} is quoted in {quote}, which has no conversion price')
        if trade.product.kind == 'cash_spot' and (inputs.signals.height or inputs.orders is not None):
            raise ValueError(f'{name}: spot must be quoted in the account currency')
    for name, leg in policy.against.items():
        inputs, trade = instruments[leg]
        if trade.product.kind != 'linear_perpetual' or inputs.signals.height or inputs.orders is not None or leg in policy.against:
            raise ValueError(f'{leg} carries the leg of {name}, so it must be a linear perpetual without targets, orders or a leg of its own')
        if inputs.partition_end_ns < instruments[name][0].partition_end_ns:
            raise ValueError(f'{leg} carries the leg of {name}, so it must not end before it')


def account_execution(instruments: Mapping[str, tuple[TradeInputs, TradePolicy]], policy: AccountPolicy) -> AccountLedger:
    _validate(instruments, policy)
    items = {name: open_instrument(name, *pair) for name, pair in instruments.items()}
    initial = next(iter(items.values())).inputs.initial_equity
    legs = {leg: [items[name] for name, contract in policy.against.items() if contract == leg] for leg in policy.against.values()}
    orders = [(item, item.account.orders) for item in items.values() if item.account.orders is not None]
    book = _Book(policy, initial, max(item.inputs.partition_end_ns for item in items.values()), items, legs, orders)
    for time_ns, rows in moments(list(items.values())):
        book.step(time_ns, rows)
    book.finish()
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
