import math
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from limen.backtest import AccountPolicy, ProductSpec, TradeInputs, TradePolicy, account_execution, trade_execution
from limen.backtest.trade_contract import NANOSECONDS, FundingPolicy, source_binding
from limen.experiment._prepare_trade_context import normalize_observations
from tests.test_event_execution_reuse import assert_ledgers, recorded_funded_inputs
from tests.test_target_exposure import _case

# Recorded BTCUSDT hours and settlements that the repository already holds. BTC trades the first week of 2024. Every
# other contract takes the prices of a later week of that year on the clock of the first. C and D stop trading early. E and F
# are spot, their prices read as millionths of a BTC. This pairing, the ends and the target weights are test configuration.
FIXTURES = Path(__file__).parent / 'fixtures'
YEAR = pl.read_parquet(FIXTURES / 'spot_1h_20240101_20241231.parquet', columns=['datetime', 'open', 'high', 'low', 'close'])
SETTLED = pl.read_parquet(FIXTURES / 'recorded-funding.parquet')['rate_decimal'].to_list()
HOUR, HOURS = 3600 * NANOSECONDS, 168
START = int(YEAR['datetime'].dt.epoch('ns')[0])
COINS, SPOT = ('A', 'B', 'C', 'D'), ('E', 'F')
# First day of its prices, hours until it stops, first of its settlements.
CONTRACTS = {'BTC': (0, 168, 0), 'A': (56, 168, 2), 'B': (211, 168, 4), 'C': (309, 100, 6), 'D': (72, 60, 8), 'E': (182, 168, 0), 'F': (254, 168, 0)}
BARS = {name: YEAR.slice(day * 24, hours).select(YEAR['datetime'][:hours], pl.col('open', 'high', 'low', 'close') / (1e6 if name in SPOT else 1.0)) for name, (day, hours, _) in CONTRACTS.items()}
RATES = {name: SETTLED[first:] + SETTLED[:first] for name, (_, _, first) in CONTRACTS.items()}
FUNDING = FundingPolicy('limen.backtest.funding_adapter.funding_adapter', 'limen-funding-v1', {}, None, None, 'discrete', 28800.0, 'execution_proxy', 'USDT', 'sampled')


def instrument(name, targets=None, *, bars=None, rates=None, observed=None, balance=1.0, step=1e-12, min_notional=0.0, margin=0.2, maintenance=0.0, **options):
    """One contract with target weights by hour; a perpetual settles every eighth hour at its opening price."""
    bars = BARS[name] if bars is None else bars
    observations = normalize_observations(bars, interval_seconds=3600)
    observations = observations if observed is None else observations.filter(observed)
    start, end = int(observations['start_ns'][0]), int(observations['available_at_ns'][-1])
    orders = [(START + hour * HOUR, weight) for hour, weight in sorted((targets or {}).items()) if start <= START + hour * HOUR <= end]
    signals = pl.DataFrame([(f'signal:{time}', time, weight) for time, weight in orders], schema={'row_id': pl.String, 'available_at_ns': pl.Int64, 'target': pl.Float64}, orient='row')
    sources, events, funding = (source_binding(observations, name, start, end, HOUR, 'recorded hours'),), None, None
    if name not in SPOT:
        settled = bars.gather_every(8).with_columns(pl.col('datetime').dt.epoch('ns').alias('time_ns'))
        events = settled.with_columns(pl.Series('rate', (rates or RATES[name])[:settled.height])).filter(pl.col('time_ns') >= start).select(
            pl.format('settlement:{}', 'time_ns').alias('event_id'), pl.lit('payment').alias('kind'), 'time_ns', start_ns='time_ns', end_ns='time_ns', rate_decimal='rate', rate_basis_seconds=pl.lit(28800.0), valuation_price='open')
        sources, funding = (*sources, source_binding(events, f'{name} funding', start, end, 1, 'recorded settlements')), FUNDING
    product = ProductSpec('cash_spot', name, name, 'BTC', step, min_notional) if name in SPOT else ProductSpec('linear_perpetual', name, name, 'USDT', step, min_notional, margin, maintenance)
    return TradeInputs(balance, start, end, signals, observations, events, sources), TradePolicy(product, funding=funding, **options)


def account(weights, *, against=None, options=None, max_gross=1.0, **common):
    """Coins held against the BTC perpetual unless `against` names fewer of them."""
    held = [name for name in weights if name in COINS] if against is None else against
    instruments = {name: instrument(name, targets, **{**common, **(options or {}).get(name, {})}) for name, targets in weights.items()}
    instruments.setdefault('BTC', instrument('BTC', **{**common, **(options or {}).get('BTC', {})}))
    return instruments, AccountPolicy('BTC', max_gross, dict.fromkeys(held, 'BTC'), {'USDT': 'BTC'})


def random_weights(seed, names, *, gross=1.0, every=12):
    """Weights with longs, shorts, sign flips and flat times, up to a gross exposure."""
    rng = np.random.default_rng(seed)
    weights = {name: {} for name in names}
    for hour in range(0, HOURS, every):
        raw = rng.normal(size=len(names)) * (rng.random(len(names)) > 0.25)
        raw = np.where([name in SPOT for name in names], abs(raw), raw)
        raw *= gross * rng.uniform(0.3, 1.0) / max(abs(raw).sum(), 1e-9)
        for name, weight in zip(names, raw.tolist(), strict=True):
            weights[name][hour] = weight
    return weights


def price(name, hour):
    """The price known at the start of an hour: its open, or the last close once the hours run out."""
    bars = BARS[name]
    return bars['open'][hour] if hour < bars.height else bars['close'][-1]


def ratio_equity(weights, cost):
    """The book worked out without ledgers: a coin and its leg together earn the move of the coin/BTC ratio. One value an hour."""
    equity, mark, leg, held, path = 1.0, 1.0, 0.0, {}, []
    for hour in range(HOURS + 1):
        ratios = {name: price(name, hour) / price('BTC', hour) for name in COINS}
        equity += sum(stake * (ratios[name] - now) / entry for name, (stake, entry, now) in held.items())
        held = {name: (stake, entry, ratios[name]) for name, (stake, entry, _) in held.items()}
        if hour % 8 == 0 and hour < HOURS:
            equity += sum(stake * (RATES['BTC'][hour // 8] - now / entry * RATES[name][hour // 8]) for name, (stake, entry, now) in held.items())
        for name in [name for name in held if hour == BARS[name].height < HOURS]:
            stake, entry, now = held.pop(name)
            equity -= cost * abs(stake * now / entry)
        due = {name: targets[hour] for name, targets in weights.items() if hour in targets and hour < BARS[name].height}
        if due:
            equity -= cost * abs(equity - mark)
            mark = before = equity
            values = {name: stake * now / entry for name, (stake, entry, now) in held.items()}
            for _ in range(60):
                equity = before - cost * (sum(abs(weight * equity - values.get(name, 0.0)) for name, weight in due.items()) + abs(sum(due.values()) * equity + leg))
            held = {name: (weight * equity, ratios[name], ratios[name]) for name, weight in due.items()}
        else:
            equity -= cost * abs(sum(stake for stake, _, _ in held.values()) + leg)
        leg = -sum(stake for stake, _, _ in held.values())
        path.append(equity)
    return path


def account_profit(result, balance=1.0):
    """Every instrument's own profit added up at each row of the account's path."""
    path = result.equity.select('time_ns')
    own = [path.join_asof(ledger.states.select('time_ns', profit=pl.col('equity') - balance), on='time_ns')['profit'].fill_null(0.0) for ledger in result.ledgers.values()]
    return np.sum([profit.to_numpy() for profit in own], axis=0)


@pytest.mark.parametrize(('spot', 'options', 'product'), [
    (False, {}, {'initial_margin_fraction': 0.5}),
    (False, {'execution_lag_seconds': 1800.0, 'signal_change_bps': 500.0, 'flat_threshold': 0.1}, {'quantity_step': 1e-3, 'min_notional': 50.0, 'initial_margin_fraction': 0.5}),
    (True, {'notional_rate': 0.9, 'fee_bps': 10.0}, {'quantity_step': 1e-3}),
])
def test_one_instrument_equals_trade_execution(spot, options, product):
    draws = np.random.default_rng(5).uniform(0.0 if spot else -1.0, 1.0, 240).tolist()
    # A target every third bar leaves room for a delayed order to fill before the next one.
    inputs, policy = _case([draw if index % 3 == 0 else None for index, draw in enumerate(draws)], spot=spot, **options)
    policy = replace(policy, product=replace(policy.product, **product))
    result, expected = account_execution({'only': (inputs, policy)}, AccountPolicy('USDT')), trade_execution(inputs, policy)
    assert expected.fills.height > 50
    assert_ledgers(result.ledgers['only'], expected)
    np.testing.assert_allclose(result.equity['equity'], expected.states['equity'], rtol=0, atol=1e-10)
    np.testing.assert_allclose(result.equity['net_return'], expected.states['net_return'], rtol=0, atol=1e-10)
    assert result.metrics['max_drawdown'] == pytest.approx(expected.metrics['max_drawdown'], rel=0, abs=1e-10)


def test_one_funded_instrument_equals_trade_execution():
    inputs, policy = recorded_funded_inputs()
    policy = replace(policy, timer_interval_seconds=None)
    result, expected = account_execution({'only': (inputs, policy)}, AccountPolicy('USDT')), trade_execution(inputs, policy)
    assert expected.funding.height > 10
    assert_ledgers(result.ledgers['only'], expected)


@pytest.mark.parametrize('seed', range(4))
def test_book_against_btc_matches_the_coin_ratios(seed):
    weights = random_weights(seed, COINS)
    result = account_execution(*account(weights, fee_bps=15.0, slip_bps=0.0))
    equity, expected = result.equity['equity'].to_numpy(), np.array(ratio_equity(weights, 0.0015))
    # C stops between two rebalances. The netted leg then keeps some profit open that the ratio settles
    # at once, so from there on the two agree within the tolerance of the design, 0.001 BTC.
    stop = BARS['C'].height + 1
    np.testing.assert_allclose(equity[:stop], expected[:stop], rtol=0, atol=1e-9)
    np.testing.assert_allclose(equity, expected, rtol=0, atol=1e-3)
    np.testing.assert_allclose(account_profit(result), equity - 1.0, rtol=0, atol=1e-10)


@pytest.mark.parametrize('seed', [0, 3, 4, 7])
def test_profits_of_mixed_books_sum_to_shared_equity(seed):
    weights = random_weights(seed, (*COINS, *SPOT, 'dollars'), gross=0.8, every=5)
    own = weights.pop('dollars')
    instruments, policy = account(weights, against=('B', 'C'), max_gross=1.5, fee_bps=10.0, options={
        'A': {'execution_lag_seconds': 3600.0}, 'B': {'step': 1e-3, 'min_notional': 5.0}, 'E': {'step': 1e-4, 'min_notional': 1e-4}, 'BTC': {'step': 1e-3, 'min_notional': 100.0},
    })
    # The contract that carries the legs also holds a position of its own, under a second name.
    instruments['dollars'] = instrument('BTC', own, fee_bps=10.0)
    result = account_execution(instruments, policy)
    assert [set(result.ledgers[name].episodes['side']) for name in (*COINS, 'dollars')] == [{-1, 1}] * 5
    assert [result.ledgers[name].episodes['exit_reason'][-1] for name in ('C', 'D')] == ['delisted', 'delisted']
    np.testing.assert_allclose(account_profit(result), result.equity['equity'] - 1.0, rtol=0, atol=1e-10)
    for name in ('net_pnl', 'gross_pnl', 'fees', 'slippage', 'funding_pnl'):
        assert sum(ledger.metrics[name] for ledger in result.ledgers.values()) == pytest.approx(result.metrics[name], rel=0, abs=1e-10)


def test_returns_of_the_instruments_add_up_to_the_return_of_the_account():
    # B starts on the third day and trades at its first price, when the balance is no longer the opening one.
    late = {'B': {'observed': pl.col('start_ns') >= START + 48 * HOUR}}
    result = account_execution(*account(random_weights(3, COINS), options=late))
    assert result.ledgers['B'].fills['time_ns'][0] == START + 48 * HOUR
    path = result.equity.select('time_ns')
    returns = [path.join(ledger.states.select('time_ns', 'net_return'), on='time_ns', how='left')['net_return'].fill_null(0.0).to_numpy() for ledger in result.ledgers.values()]
    np.testing.assert_allclose(np.sum(returns, axis=0), result.equity['net_return'], rtol=0, atol=1e-12)


def test_a_contract_holds_its_own_position_under_a_second_name():
    # Without costs, the half of the balance that is short BTC is a fixed sum of dollars: in BTC it is worth entry / now of its size.
    free = {'rates': [0.0] * len(SETTLED), 'fee_bps': 0.0, 'slip_bps': 0.0}
    instruments, policy = account({'A': {0: 0.4}}, **free)
    instruments['dollars'] = instrument('BTC', {0: -0.5}, **free)
    result = account_execution(instruments, policy)
    btc, coin = (np.array([price(name, hour) / price(name, 0) for hour in range(HOURS + 1)]) for name in ('BTC', 'A'))
    assert [result.ledgers[name].fills['quantity_delta'].to_list() for name in ('BTC', 'dollars')] == [[pytest.approx(-0.4)], [pytest.approx(-0.5)]]
    np.testing.assert_allclose(result.ledgers['dollars'].states['equity'], 0.5 + 0.5 / btc, rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.equity['equity'], 0.1 + 0.5 / btc + 0.4 * coin / btc, rtol=0, atol=1e-12)


def test_data_after_a_moment_changes_nothing_before_it():
    cut = 96
    moment = START + cut * HOUR
    weights = random_weights(1, (*COINS, 'E'))

    def changed(name):
        # From the cut on: that hour closes at its recorded low, later hours come in reverse, and later settlements and targets differ.
        bars, tail = BARS[name], BARS[name][cut + 1:]
        parts = [bars[:cut], bars[cut:cut + 1].with_columns(close='low'), tail.with_columns(tail.reverse().select('open', 'high', 'low', 'close'))]
        rates = [rate if index * 8 <= cut else -rate for index, rate in enumerate(RATES[name])]
        targets = {hour: weight if hour <= cut else -weight if name in COINS else weight / 2 for hour, weight in weights.get(name, {}).items()}
        return instrument(name, targets, bars=pl.concat(parts), rates=rates)

    instruments, policy = account(weights)
    original = account_execution(instruments, policy)
    other = account_execution({name: changed(name) for name in instruments}, policy)
    assert original.metrics['ending_equity'] != other.metrics['ending_equity']
    pairs = [(original.equity, other.equity), (original.conversions, other.conversions)]
    for name in instruments:
        for frame in ('states', 'intents', 'fills', 'funding'):
            pairs.append((getattr(original.ledgers[name], frame), getattr(other.ledgers[name], frame)))
    for before, after in pairs:
        time = next(column for column in ('time_ns', 'requested_at_ns', 'end_ns') if column in before.columns)
        known = [frame.filter(pl.col(time) <= moment).drop('intent_id', 'episode_id', 'fill_id', 'pending_intent_id', strict=False) for frame in (before, after)]
        assert_frame_equal(*known, check_exact=True)
    assert original.ledgers['A'].fills.filter(pl.col('time_ns') == moment).height


def test_orders_are_sized_from_the_equity_left_after_the_whole_set():
    result = account_execution(*account({'E': {0: 0.5}, 'F': {0: 0.5}}, fee_bps=10.0))
    first = [ledger.fills.row(0, named=True) for ledger in result.ledgers.values() if ledger.fills.height]
    after = 1.0 - sum(row['fee'] + row['slippage'] for row in first)
    assert [row['quantity_delta'] * row['reference_price'] for row in first] == pytest.approx([after / 2, after / 2], rel=1e-9)
    assert result.equity['equity'][0] == pytest.approx(after, rel=0, abs=1e-12)


@pytest.mark.parametrize('seed', [0, 2])
def test_a_book_is_sized_when_its_legs_cancel(seed):
    # Half of the balance long and half short leaves the leg contract, in steps of 0.001 BTC, next to nothing to trade.
    rng, weights, last = np.random.default_rng(seed), {name: {} for name in COINS}, 56
    for hour in range(0, last + 1, 4):
        long, short = rng.integers(1, 50, 2).tolist()
        for name, percent in zip(rng.permutation(COINS).tolist(), (long, 50 - long, -short, short - 50), strict=True):
            weights[name][hour] = percent / 100
    result = account_execution(*account(weights, options={'BTC': {'step': 1e-3}}, fee_bps=5.0, slip_bps=5.0))
    now = pl.col('time_ns') == START + last * HOUR
    values = [result.ledgers[name].states.filter(now)['quantity'].item() * price(name, last) / price('BTC', last) for name in COINS]
    assert values == pytest.approx([weights[name][last] * result.equity.filter(now)['equity'].item() for name in COINS], rel=0, abs=1e-5)


def test_legs_trade_once_at_the_net_of_all_positions():
    result = account_execution(*account({'A': {0: 0.5, 24: 0.3}, 'B': {0: -0.3, 24: -0.1}, 'E': {0: 0.2}}))
    legs = result.ledgers['BTC']
    assert legs.fills['time_ns'].to_list() == [START, START + 24 * HOUR]
    assert legs.intents['reason'].to_list() == ['leg', 'leg']
    for hour in (0, 24):
        held = {name: ledger.states.filter(pl.col('time_ns') == START + hour * HOUR)['quantity'].item() for name, ledger in result.ledgers.items()}
        coins = sum(held[name] * price(name, hour) for name in ('A', 'B')) / price('BTC', hour)
        assert held['BTC'] == pytest.approx(-coins, rel=0, abs=1e-9)
    assert legs.metrics['funding_pnl'] > 0 > result.ledgers['A'].metrics['funding_pnl']


def test_open_profit_is_converted_when_a_position_trades():
    result = account_execution(*account({'A': {0: 0.5, 24: 0.4}}, against=(), fee_bps=15.0, slip_bps=0.0))
    ledger, converted, moment = result.ledgers['A'], result.conversions.row(0, named=True), START + 24 * HOUR
    funding = ledger.funding.filter(pl.col('end_ns') <= moment)['recognized_delta'].sum()
    profit = ledger.fills['quantity_delta'][0] * (price('A', 24) - price('A', 0)) / price('BTC', 24) - ledger.fills['fee'][0] + funding
    assert (converted['time_ns'], converted['currency'], converted['price']) == (moment, 'USDT', price('BTC', 24))
    assert converted['amount'] == pytest.approx(profit, rel=0, abs=1e-12)
    assert converted['fee'] == pytest.approx(abs(profit) * 0.0015, rel=0, abs=1e-15)
    assert result.conversions.height == 1
    assert ledger.states.filter(pl.col('time_ns') == moment)['basis'].item() == price('A', 24)
    assert result.ledgers['BTC'].metrics['net_pnl'] == pytest.approx(-converted['fee'], rel=0, abs=1e-15)
    assert result.ledgers['BTC'].metrics['fees'] == pytest.approx(converted['fee'], rel=0, abs=1e-15)


@pytest.mark.parametrize('name', ['C', 'D'])
def test_a_contract_closes_at_its_last_price_and_takes_its_leg_with_it(name):
    last = BARS[name].height
    # The second target arrives when the contract has already stopped.
    result = account_execution(*account({name: {0: 0.4, last: -0.4}, 'A': {0: 0.3}}))
    ledger, legs = result.ledgers[name], result.ledgers['BTC']
    closing = ledger.fills.row(-1, named=True)
    assert (closing['time_ns'], closing['reference_price']) == (START + last * HOUR, BARS[name]['close'][-1])
    assert (ledger.episodes['exit_reason'].to_list(), ledger.states['quantity'][-1]) == (['delisted'], 0.0)
    assert legs.fills['time_ns'].to_list() == [START, START + last * HOUR]
    assert legs.states['quantity'][-1] == pytest.approx(-0.3 * result.equity['equity'][0], rel=1e-9)


def test_a_contract_that_has_stopped_takes_no_new_position():
    ledger = account_execution(*account({'D': {BARS['D'].height: 0.4}, 'A': {0: 0.3}})).ledgers['D']
    assert (ledger.fills.height, ledger.intents['status'].to_list()) == (0, ['pending'])


def test_a_leg_closes_when_the_other_side_is_too_small_to_trade():
    result = account_execution(*account({'A': {0: 0.5, 24: -0.0001}}, options={'A': {'min_notional': 100.0}}))
    assert result.ledgers['A'].intents['status'].to_list() == ['filled', 'filled', 'no_fill']
    assert [result.ledgers[name].states['quantity'][-1] for name in ('A', 'BTC')] == [0.0, 0.0]


def test_an_order_resets_the_leg_of_a_position_too_close_to_its_target_to_trade():
    # By hour 24 the position is worth a little more BTC than its leg, and less than its minimum size away from the new target.
    result = account_execution(*account({'A': {0: 0.5, 24: 0.503}}, options={'A': {'min_notional': 1000.0}}))
    position, legs = result.ledgers['A'], result.ledgers['BTC']
    assert position.intents['status'].to_list() == ['filled', 'no_fill']
    assert legs.fills['time_ns'].to_list() == [START, START + 24 * HOUR]
    assert legs.states['quantity'][-1] == pytest.approx(-position.states['quantity'][-1] * price('A', 24) / price('BTC', 24), rel=0, abs=1e-11)


def test_a_leg_too_small_to_trade_waits_for_the_next_order_of_its_positions():
    # At hour 20 the leg is worth more than its minimum size, but only E trades then and BTC has no price.
    weights = {'A': {0: 0.3, 40: 0.35}, 'E': {20: 0.1}}
    gap = ~pl.col('start_ns').is_between(START + 19 * HOUR, START + 20 * HOUR)
    legs = account_execution(*account(weights, options={'BTC': {'min_notional': 0.303 * price('BTC', 0), 'observed': gap}})).ledgers['BTC']
    assert legs.intents.select('requested_at_ns', 'status').rows() == [(START, 'no_fill'), (START + 40 * HOUR, 'filled')]
    assert legs.fills['reference_price'].to_list() == [price('BTC', 40)]


def test_an_order_too_small_to_trade_does_not_breach_the_limit():
    weights = {'A': {12: -0.5, 13: -0.4999, 14: -0.4998}, 'B': {12: 0.5, 13: 0.5001}}
    result = account_execution(*account(weights, against=(), options={'A': {'min_notional': 1000.0}}))
    gross = result.equity.filter(pl.col('time_ns') == START + 13 * HOUR)['gross_exposure'].item()
    assert [result.ledgers[name].intents['status'][-1] for name in weights] == ['no_fill', 'filled']
    assert 1.0 < gross < 1.0 + 1000.0 / price('BTC', 13)
    # Its profit is converted all the same.
    assert result.conversions['time_ns'].to_list() == [START + hour * HOUR for hour in (13, 14)]
    # The margin excuses nothing, so at a fraction of 1.0 the same book has to keep some cash.
    with pytest.raises(ValueError, match=f'The positions at {START + 13 * HOUR} require 1.0.* BTC and the account has'):
        account_execution(*account(weights, against=(), margin=1.0, options={'A': {'min_notional': 1000.0}}))


@pytest.mark.parametrize(('weights', 'margin', 'message'), [
    ({'A': {0: 0.7}, 'B': {0: -0.4}}, 0.2, f'Gross exposure 1.09.* at {START} is above the limit 1.0; the largest position is A'),
    ({'A': {0: 0.7}}, 1.0, f'The positions at {START} require 1.39.* BTC and the account has 0.99.*initial_margin_fraction'),
    ({'E': {0: 0.9}, 'A': {0: -0.1}}, 0.6, f'The positions at {START} require 1.0.* BTC and the account has 0.99.*E requires the most'),
])
def test_limits_stop_the_run(weights, margin, message):
    with pytest.raises(ValueError, match=message):
        account_execution(*account(weights, margin=margin))


def test_an_order_too_small_to_trade_excuses_no_other_position():
    # A stays flat, so it leaves nothing above its target. B and E alone are 1% above the limit.
    weights = {'A': {0: 0.02}, 'B': {0: 0.6}, 'E': {0: 0.41}}
    with pytest.raises(ValueError, match=f'Gross exposure 1.00.* at {START} is above the limit 1.0; the largest position is B'):
        account_execution(*account(weights, against=(), options={'A': {'min_notional': 1000.0}}))


def test_a_delisting_stops_the_run_only_if_the_legs_it_leaves_need_more_margin():
    moment = START + BARS['D'].height * HOUR
    # Price moves have carried this book above its limit. The close of D cannot make that worse, and the order for E is too small to trade.
    weights = {'A': {0: -0.5}, 'B': {0: 0.45}, 'D': {0: 0.05}, 'E': {BARS['D'].height: 0.001}}
    drifted = account_execution(*account(weights, options={'E': {'min_notional': 1.0}}))
    assert drifted.ledgers['E'].intents['status'].to_list() == ['no_fill']
    assert drifted.equity.filter(pl.col('time_ns') == moment)['gross_exposure'].item() > 1.05
    # The end of C makes the leg smaller. What stays of it needs more than the equity on its own, but less margin than before.
    lowered = account_execution(*account({'A': {0: -0.9}, 'C': {0: -0.05}}, margin=0.01, options={'BTC': {'margin': 1.0}}))
    ended = pl.col('time_ns') == START + BARS['C'].height * HOUR
    assert lowered.equity.filter(ended)['equity'].item() < lowered.ledgers['BTC'].states.filter(ended)['quantity'].item() < 0.9
    # The legs of these two cancel until D stops. The leg of A then stands alone and needs margin of its own.
    with pytest.raises(ValueError, match=f'The positions at {moment} require 1.* BTC and the account has 0.8.*; BTC requires the most'):
        account_execution(*account({'A': {0: -0.9}, 'D': {0: 0.9}}, max_gross=2.0, options={'BTC': {'margin': 0.9}}))


def test_a_leg_that_had_waited_stops_the_run_if_it_needs_more_margin_than_there_is():
    # At hour 0 the leg is too small to trade. At hour 25 only the second order is. D is dearer in USDT by then, so its leg trades, but worth less BTC than the leg that waited.
    options = {'D': {'min_notional': 1000.0}, 'BTC': {'min_notional': 0.61 * price('BTC', 0)}}
    with pytest.raises(ValueError, match=f'The positions at {START + 25 * HOUR} require 1.14.* BTC and the account has 1.00.*'):
        account_execution(*account({'D': {0: 0.6, 25: 0.58}}, margin=1.0, options=options))


def test_orders_do_not_hide_a_breach_of_the_maintenance_margin():
    def run(closing):
        return account_execution(*account({'A': {0: -1.0, **closing}, 'B': {0: 1.0, **closing}}, max_gross=2.0, margin=0.4, maintenance=0.35))

    with pytest.raises(ValueError, match='maintenance margin breach at') as breach:
        run({})
    hour = (int(re.findall(r'at (\d+)', str(breach.value))[0]) - START) // HOUR
    with pytest.raises(ValueError, match=re.escape(str(breach.value))):
        run({hour: 0.0})


def test_costs_too_high_to_size_stop_the_run():
    with pytest.raises(ValueError, match=f'Costs at {START} are too high to size A'):
        account_execution(*account({'A': {0: 0.5}}, fee_bps=30_000.0))


def test_losses_beyond_the_shared_balance_stop_the_run():
    # Six shorts of the whole balance each, in a contract that gains 22% in the week.
    shorts = {f'A{index}': instrument('A', {0: -1.0}, margin=0.1) for index in range(6)}
    with pytest.raises(ValueError, match=r'Nonpositive shared equity or maintenance margin breach at \d+: .*A0 has lost the most'):
        account_execution({**shorts, 'BTC': instrument('BTC')}, AccountPolicy('BTC', 6.0, conversions={'USDT': 'BTC'}))


def test_prices_that_are_missing_when_needed_stop_the_run():
    order = {'A': {5: 0.5}}
    late, gap = pl.col('start_ns') >= START + 10 * HOUR, ~pl.col('start_ns').is_between(START + 4 * HOUR, START + 5 * HOUR)
    with pytest.raises(ValueError, match=f'A at {START + 5 * HOUR}: no conversion price has been recorded for USDT yet'):
        account_execution(*account(order, against=(), options={'BTC': {'observed': late}}))
    with pytest.raises(ValueError, match=f'A at {START + 5 * HOUR}: BTC has no price at this moment'):
        account_execution(*account(order, options={'BTC': {'observed': gap}}))


@pytest.mark.parametrize(('change', 'message'), [
    (lambda items, policy: ({**items, 'B': instrument('B', balance=2.0)}, policy), 'same balance'),
    (lambda items, policy: (items, replace(policy, against={'A': 'X'})), r"not supplied: \['X'\]"),
    (lambda items, policy: (items, replace(policy, against={'BTC': 'A'})), 'A carries the leg of BTC'),
    (lambda items, policy: (items, replace(policy, conversions={})), 'A is quoted in USDT, which has no conversion price'),
    (lambda items, policy: (items, replace(policy, conversions={'USDT': 'A'})), 'A does not give the price of BTC in USDT'),
    (lambda items, policy: (items, replace(policy, currency='ETH')), 'BTC does not give the price of ETH in USDT'),
    (lambda items, policy: ({**items, 'D': instrument('D')}, replace(policy, against={'A': 'D'})), 'D carries the leg of A, so it must not end before it'),
    (lambda items, policy: ({**items, 'BTC': instrument('BTC', observed=pl.col('start_ns') < START + 90 * HOUR)}, policy), 'BTC ends before the account, which needs its price'),
    (lambda items, policy: ({**items, 'A': (items['A'][0], replace(items['A'][1], stop_loss_bps=100.0, timer_interval_seconds=60.0))}, policy), 'A: a shared account does not run stop_loss_bps, timer_interval_seconds'),
    (lambda items, policy: ({**items, 'A': (replace(items['A'][0], funding_events=None), replace(items['A'][1], funding=None, product=replace(items['A'][1].product, kind='cash_spot')))}, replace(policy, against={})), 'A: spot must be quoted in the account currency'),
    (lambda items, policy: ({**items, 'A': (replace(items['A'][0], funding_events=None), items['A'][1])}, policy), 'A at .*Funding policy and normalized events'),
])
def test_accounts_that_cannot_run_are_refused(change, message):
    instruments, policy = change(*account({'A': {0: 0.5}}))
    with pytest.raises(ValueError, match=message):
        account_execution(instruments, policy)


@pytest.mark.parametrize('values', [{'currency': ''}, {'currency': 'BTC', 'max_gross': 0.0}, {'currency': 'BTC', 'max_gross': math.nan}])
def test_account_policy_requires_a_currency_and_a_limit(values):
    with pytest.raises(ValueError, match=r'currency|max_gross'):
        AccountPolicy(**values)


def test_digest_covers_the_policy_and_every_instrument():
    instruments, policy = account({'A': {0: 0.5}})
    digests = {account_execution(items, rules).contract_digest for items, rules in (
        (instruments, policy), (instruments, replace(policy, max_gross=0.9)), ({**instruments, 'B': instrument('B')}, policy),
    )}
    assert len(digests) == 3
