from dataclasses import replace

import numpy as np
import polars as pl
import pytest

from limen.backtest import AccountPolicy, ProductSpec, TradeInputs, TradePolicy, account_execution, trade_execution
from limen.backtest.trade_contract import contract_digest, export_trade_contract, source_binding
from limen.targets.trade_outcome import TradeOutcomeTarget, TradeTargetContext
from tests.test_account_execution import BARS, HOUR, START
from tests.test_limit_orders import NO_TARGETS, order, table

# The recorded hours of the shared account's tests. When their prices become known, and the decisions, are test configuration.
ENGINES = {
    'trade_execution': trade_execution,
    'account_execution': lambda inputs, policy: account_execution({'only': (inputs, policy)}, AccountPolicy('USDT')).ledgers['only'],
}
both = pytest.mark.parametrize('engine', ENGINES.values(), ids=ENGINES)


def time(hour):
    return START + round(hour * HOUR)


def known(inputs, opens, closes):
    """The same bars, with their opens and closes known this many hours late."""
    bars = inputs.observations.with_columns(
        (pl.col('start_ns') + round(opens * HOUR)).alias('open_available_at_ns'), (pl.col('end_ns') + round(closes * HOUR)).alias('available_at_ns'))
    bars = bars.with_columns(pl.max_horizontal('open_available_at_ns', 'available_at_ns').alias('available_at_ns'))
    return replace(inputs, observations=bars, sources=(source_binding(bars, 'late', inputs.partition_start_ns, inputs.partition_end_ns, HOUR, 'recorded hours'),))


def case(targets, *, name='A', points=False, opens=0.0, closes=0.0, hours=24, **options):
    """One contract with targets by hour, over recorded bars or over their opens as single prices."""
    bars = BARS[name][:hours]
    start = pl.Series('start_ns', [time(hour) for hour in range(hours)])
    prices = [bars['open'].alias(column) for column in ('open', 'high', 'low', 'close')] if points else [bars[column] for column in ('open', 'high', 'low', 'close')]
    observations = pl.DataFrame([start.cast(pl.String).alias('row_id'), start, (start if points else start + HOUR).alias('end_ns'), start.alias('open_available_at_ns'), start.alias('available_at_ns'), *prices])
    signals = pl.DataFrame([(f'at {hour}', time(hour), target) for hour, target in targets.items()], schema=NO_TARGETS.schema, orient='row')
    end = int(observations['end_ns'][-1])
    inputs = known(TradeInputs(1000.0, START, end, signals, observations, None, ()), opens, closes)
    product = ProductSpec('linear_perpetual', name, name, 'USDT', 1e-9, 0, options.pop('margin', 1.0))
    return inputs, TradePolicy(product, fee_bps=0, slip_bps=0, **options)


def fills(ledger):
    return [((row['time_ns'] - START) / HOUR, row['reference_price']) for row in ledger.fills.iter_rows(named=True)]


def opening(hour, name='A'):
    return BARS[name]['open'][hour]


@both
@pytest.mark.parametrize(('late', 'decided', 'lag', 'price', 'booked'), [
    (0, 3, 0, 3, 3), (0, 3.5, 0, 4, 4),
    (1, 3, 0, 3, 4), (1, 3.5, 0, 4, 5),
    (2, 3, 0, 3, 5), (2, 3.5, 0, 4, 6),
    (2, 3, 1.5, 5, 7),
])
def test_a_target_trades_at_the_first_price_recorded_after_it(engine, late, decided, lag, price, booked):
    ledger = engine(*case({decided: 0.5}, points=True, opens=late, closes=late, execution_lag_seconds=lag * 3600.0))
    assert fills(ledger) == [(booked, opening(price))]
    assert ledger.fills['evidence_row_id'].to_list() == [str(time(price))]


@both
def test_a_target_without_a_price_recorded_after_it_stays_pending(engine):
    ledger = engine(*case({22.5: 0.5}, points=True, opens=2, closes=2))
    assert ledger.fills.height == 0 and ledger.intents['status'].to_list() == ['pending']


@both
@pytest.mark.parametrize(('late', 'price', 'hour', 'booked'), [(0, 'open', 5, 5), (0.5, 'close', 5, 6.5), (1, 'close', 5, 7), (2, 'close', 6, 9)])
def test_a_scheduled_close_trades_at_the_first_price_recorded_after_it(engine, late, price, hour, booked):
    # The bid fills in the bar from hour 1 to 2, which is booked when that bar is known, and is closed three hours later.
    orders = table({**order(BARS['A']['low'][1] * 1.0001, quantity=0.01, closes=[3], name='bid'), 'active_at_ns': time(1), 'expires_at_ns': time(2)})
    inputs, policy = case({}, opens=late, closes=late, maker_fee_bps=0.0)
    ledger = engine(replace(inputs, orders=orders), policy)
    assert ledger.intents['requested_at_ns'].to_list() == [time(1), time(2 + late + 3)]
    assert fills(ledger)[1:] == [(booked, BARS['A'][price][hour])]


@both
def test_a_target_that_arrives_with_an_earlier_price_does_not_replace_the_one_it_fills(engine):
    # Every price is known half an hour late, at the moment of the next target.
    targets = {hour + 0.5: 0.5 if hour % 2 else 0.25 for hour in range(1, 9)}
    ledger = engine(*case(targets, points=True, opens=0.5, closes=0.5))
    assert fills(ledger) == [(hour + 1.5, opening(hour + 1)) for hour in range(1, 9)]
    assert ledger.intents['requested_at_ns'].to_list() == [time(hour) for hour in targets]
    assert set(ledger.intents['status']) == {'filled'}


@both
def test_the_late_close_of_an_older_bar_does_not_replace_a_newer_open(engine):
    ledger = engine(*case({2: 0.5, 4.25: 0.25}, closes=0.5))
    # The bar that ends at hour 4 is known at 4.5: the price stays the open of hour 4, and the target waits for that of hour 5.
    assert fills(ledger) == [(2, opening(2)), (5, opening(5))]
    quantity = ledger.fills['quantity_delta'][0]
    equity = dict(zip(ledger.states['time_ns'], ledger.states['equity'], strict=True))
    for hour in (3, 3.5, 4, 4.25, 4.5):
        assert equity[time(hour)] == pytest.approx(1000 + quantity * (opening(int(hour)) - opening(2)), abs=1e-9)


@both
def test_every_decision_trades_at_the_first_known_price_recorded_after_it(engine):
    rng, traded = np.random.default_rng(11), 0
    for _ in range(40):
        opens, closes = (0.0, float(rng.uniform(0, 3))) if rng.random() < 0.5 else (float(rng.uniform(0.1, 3)),) * 2
        hours = np.sort(rng.choice(np.arange(0, 23, 0.25), 5, replace=False))
        inputs, policy = case({float(hour): float(rng.uniform(-1, 1)) for hour in hours}, opens=opens, closes=closes, points=opens > 0 and bool(rng.random() < 0.5), execution_lag_seconds=float(rng.integers(0, 3)) * 1800)
        prices = [(row['end_ns'], row['available_at_ns'], row['close']) for row in inputs.observations.iter_rows(named=True)]
        if opens == 0:
            prices.extend((row['start_ns'], row['start_ns'], row['open']) for row in inputs.observations.iter_rows(named=True))
        ledger = engine(inputs, policy)
        requested = dict(zip(ledger.intents['intent_id'], ledger.intents['requested_at_ns'], strict=True))
        previous = None
        for fill in ledger.fills.iter_rows(named=True):
            if requested[fill['intent_id']] == previous:
                continue  # The second half of a reversal trades with the first.
            previous = fill['time_ns']
            due = requested[fill['intent_id']] + round(policy.execution_lag_seconds * 1e9)
            first = min(at for recorded, at, _ in prices if recorded >= due)
            newest = max(recorded for recorded, at, _ in prices if at <= first)
            assert fill['time_ns'] == first
            assert fill['reference_price'] in [price for recorded, at, price in prices if recorded == newest and at <= first]
            traded += 1
        for intent in ledger.intents.filter(pl.col('status') == 'pending').iter_rows(named=True):
            due = intent['requested_at_ns'] + round(policy.execution_lag_seconds * 1e9)
            assert not any(recorded >= due and at <= inputs.partition_end_ns for recorded, at, _ in prices)
        for intent, successor in zip(ledger.intents.iter_rows(named=True), ledger.intents[1:].iter_rows(named=True), strict=False):
            due = intent['requested_at_ns'] + round(policy.execution_lag_seconds * 1e9)
            if intent['status'] == 'replaced':
                assert not any(recorded >= due and (at < successor['requested_at_ns'] or recorded < at == successor['requested_at_ns']) for recorded, at, _ in prices)
    assert traded > 100


def test_a_time_stop_trades_at_the_first_price_recorded_after_it():
    ledger = trade_execution(*case({3: 0.5}, points=True, opens=2, closes=2, max_holding_seconds=7200.0, timer_interval_seconds=1800.0))
    # Filled at hour 5, stopped at hour 7, whose price is known at hour 9.
    assert fills(ledger) == [(5, opening(3)), (9, opening(7))]


def test_a_barrier_still_fills_at_its_own_level_when_its_bar_is_known():
    # The low of the bar from hour 3 to 4 passes the stop, and that bar is known half an hour after the open of hour 4.
    stop = opening(2) * (1 - 10 / 10000)
    assert BARS['A']['low'][2] > stop > BARS['A']['low'][3] and opening(4) > stop
    ledger = trade_execution(*case({2: 0.5}, closes=0.5, stop_loss_bps=10.0))
    assert ledger.episodes['exit_reason'].to_list() == ['stop_loss']
    assert fills(ledger) == [(2, opening(2)), (4.5, pytest.approx(stop))]


@pytest.mark.parametrize('late', [0, 1])
def test_a_leg_never_trades_at_an_older_price_than_its_position(late):
    pair = {'A': case({3: 0.5}, points=True, margin=0.2), 'B': case({}, name='B', points=True, opens=late, closes=late, margin=0.2)}
    policy = AccountPolicy('USDT', against={'A': 'B'})
    if late:
        with pytest.raises(ValueError, match=rf'A at {time(3)}: the price of B was recorded before that of A, so the leg cannot trade'):
            account_execution(pair, policy)
    else:
        assert fills(account_execution(pair, policy).ledgers['B']) == [(3, opening(3, 'B'))]


def test_a_late_close_does_not_replace_a_newer_conversion_price():
    inputs, policy = case({2: 0.5}, name='BTC', closes=0.5, margin=0.2)
    result = account_execution({'BTC': (inputs, replace(policy, product=replace(policy.product, base_currency='BTC')))}, AccountPolicy('BTC', conversions={'USDT': 'BTC'}))
    ledger = result.ledgers['BTC']
    quantity, states = ledger.fills['quantity_delta'][0], dict(zip(ledger.states['time_ns'], ledger.states['equity'], strict=True))
    entry, now = opening(2, 'BTC'), opening(4, 'BTC')
    assert states[time(4)] == states[time(4.5)] == pytest.approx(1000 + quantity * (now - entry) / now, abs=1e-9)


def test_orders_and_their_legs_run_on_when_closes_are_late():
    orders = table({**order(BARS['A']['low'][1] * 1.0001, quantity=0.01, closes=[1], name='bid'), 'active_at_ns': time(1), 'expires_at_ns': time(2)})
    inputs, policy = case({}, closes=0.5, margin=0.2, maker_fee_bps=0.0)
    result = account_execution({'A': (replace(inputs, orders=orders), policy), 'B': case({}, name='B', closes=0.5, margin=0.2)}, AccountPolicy('USDT', against={'A': 'B'}))
    # Booked at 2.5 and hedged at the open of hour 2, the newest price of the contract. The close is due at 3.5 and trades at hour 4.
    assert fills(result.ledgers['A']) == [(2.5, BARS['A']['low'][1] * 1.0001), (4, opening(4))]
    assert fills(result.ledgers['B']) == [(2.5, opening(2, 'B')), (4, opening(4, 'B'))]


@pytest.mark.parametrize('late', [0, 2])
def test_trade_outcomes_wait_for_the_same_prices(late):
    inputs, policy = case(dict.fromkeys(range(12), 0.0), points=True, opens=late, closes=late, max_holding_seconds=7200.0)
    signals = inputs.signals.with_columns(pl.from_epoch('available_at_ns', time_unit='ns').alias('datetime'))
    inputs = replace(inputs, signals=signals)
    policy = replace(policy, prediction_mode='target_exposure', timer_interval_seconds=1800.0)
    context = TradeTargetContext(policy, inputs, inputs.partition_start_ns, inputs.partition_end_ns, contract_digest(export_trade_contract(policy, inputs)))
    target = TradeOutcomeTarget(signals.select('datetime'), 'outcome', trade_context=context, output='net_return')
    _ = target.transform(signals.select('datetime'), trade_context=context)
    rows = target.outcomes.rows
    assert rows['long_available'].all()
    assert rows['long_entry_ns'].to_list() == [time(hour + late) for hour in range(12)]
    assert rows['long_exit_ns'].to_list() == [time(hour + 2 * late + 2) for hour in range(12)]
    np.testing.assert_allclose(rows['long_return'], [opening(hour + late + 2) / opening(hour) - 1 for hour in range(12)], rtol=0, atol=1e-9)
