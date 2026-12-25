from dataclasses import replace

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from limen.backtest import AccountPolicy, account_execution, trade_execution
from limen.backtest.trade_contract import source_binding
from tests.test_account_execution import BARS, HOUR, RATES, SPOT, START, account_profit, instrument, price, random_weights
from tests.test_event_execution_reuse import assert_ledgers
from tests.test_limit_orders import order, recorded, table

# Contracts and prices are the recorded ones of the shared account's tests: A to D and BTC trade in USDT, E and F are spot in BTC.
# Orders, weights and margins are test configuration.
MAKER, TAKER, SLIP = 0.0002, 0.0005, 0.0005
BALANCE = 100000.0


def time(hour):
    return START + round(hour * HOUR)


def reached(name, hour, part, *, side='buy', bars=None):
    """A limit this part of the way from the open of a recorded hour to its low, or to its high for an offer."""
    bar = (BARS[name] if bars is None else bars).row(hour, named=True)
    return bar['open'] + part * (bar['low' if side == 'buy' else 'high'] - bar['open'])


def rest(limit, hour, *, hours=1, name='bid', side='buy', closes=None, **size):
    return {**order(limit, side=side, quantity=size.get('quantity'), share=size.get('share'), closes=closes, name=name), 'active_at_ns': time(hour), 'expires_at_ns': time(hour + hours)}


def book(resting, weights=None, *, currency='USDT', against=(), max_gross=10.0, options=None, hours=12, **common):
    """An account over the first hours, whose instruments have a list of orders or weights by hour. In BTC it converts USDT, and legs are in BTC."""
    names = [*resting, *(weights or {})]
    if (against or currency == 'BTC') and 'BTC' not in names:
        names.append('BTC')
    common = {'balance': BALANCE if currency == 'USDT' else 1.0, 'fee_bps': 5.0, 'slip_bps': 5.0, 'margin': 0.1, **common}
    instruments = {}
    for name in names:
        inputs, policy = instrument(name, (weights or {}).get(name), **{**common, 'bars': BARS[name][:hours], **(options or {}).get(name, {})})
        if name in resting:
            inputs, policy = replace(inputs, orders=table(*resting[name])), replace(policy, maker_fee_bps=2.0)
        instruments[name] = inputs, policy
    return instruments, AccountPolicy(currency, max_gross, dict.fromkeys(against, 'BTC'), {'USDT': 'BTC'} if currency == 'BTC' else {})


def states(ledger):
    """What became of every order."""
    rows = ledger.intents.filter(pl.col('reason') == 'order')
    return dict(zip(rows['order_id'], rows['status'], strict=True))


def before(ledger, hour):
    """The state an instrument carries into the hour that ends at this one."""
    return ledger.states.filter(pl.col('time_ns') < time(hour)).row(-1, named=True)


def random_orders(seed, name, count, *, share=0.4, until=None):
    """Orders around the recorded opening prices: bids and offers for C, for the others bids that are closed on a schedule. With `until`, no order lives across that hour."""
    rng, bars, orders = np.random.default_rng((seed, ord(name))), BARS[name], []
    for index in range(count):
        hour, side = int(rng.integers(0, bars.height - 1)), 'buy' if name != 'C' or rng.random() < 0.5 else 'sell'
        last = bars.height if until is None or hour >= until else until
        limit = bars['open'][hour] * (1 + (-1 if side == 'buy' else 1) * float(rng.uniform(-0.002, 0.02)))
        closes = None if name == 'C' else [int(wait) for wait in rng.integers(0, 12, rng.integers(1, 4))]
        orders.append(rest(limit, hour, hours=int(min(rng.integers(1, 24), last - hour)), name=f'{name} {index}', side=side, closes=closes, share=float(rng.uniform(0.05, share))))
    return orders


def random_book(seed, *, until=None, **common):
    """Orders for A, C and D, which stop at different times, and for spot E; weights for B. In BTC, with legs for all but B and E."""
    resting = {name: random_orders(seed, name, 30, share=0.15 if name in SPOT else 0.4, until=until) for name in ('A', 'C', 'D', 'E')}
    return book(resting, random_weights(seed, ('B',), gross=0.5), currency='BTC', against=('A', 'C', 'D'), max_gross=1.5, margin=0.25, hours=168, **common)


@pytest.mark.parametrize(('spot', 'late'), [(False, False), (True, False), (False, True)])
def test_one_instrument_equals_trade_execution(spot, late):
    rng, orders = np.random.default_rng(3), []
    for index in range(40):
        hour, side = int(rng.integers(0, 20)), 'buy' if spot or rng.random() < 0.6 else 'sell'
        closes = [int(wait) for wait in rng.integers(0, 8, 2)]
        orders.append(order(float(rng.uniform(49000, 56000)), side=side, quantity=None, share=0.03, active=hour, expires=hour + int(rng.integers(1, 5)), closes=closes, name=f'order {index}'))
    inputs, policy = recorded(table(*orders), spot=spot, max_volume_share=1e-5)
    if late:
        # Every second bar arrives together with the one after it.
        bars = inputs.observations.with_columns(pl.when(pl.int_range(pl.len()) % 2 == 0).then(pl.col('end_ns') + HOUR).otherwise('end_ns').alias('available_at_ns'))
        inputs = replace(inputs, observations=bars, sources=(source_binding(bars, 'late', inputs.partition_start_ns, inputs.partition_end_ns, HOUR, 'recorded hours'),))
    result, expected = account_execution({'only': (inputs, policy)}, AccountPolicy('USDT')), trade_execution(inputs, policy)
    assert expected.fills.height > 20 and 'partly_filled' in states(expected).values()
    assert_ledgers(result.ledgers['only'], expected)
    np.testing.assert_allclose(result.equity['equity'], expected.states['equity'], rtol=0, atol=1e-10)


def test_bids_under_two_coins_fill_until_the_balance_is_used_up():
    bids = {name: [rest(reached(name, 1, part), 1, name=near, share=0.4) for near, part in (('near', 0.2), ('far', 0.8))] for name in ('A', 'B')}
    small = account_execution(*book(bids, margin=1.0, max_gross=1.0))
    assert [states(ledger) for ledger in small.ledgers.values()] == [{'near': 'filled', 'far': 'refused'}] * 2
    assert all(ledger.intents['filled_quantity'].to_list() == [ledger.intents['quantity'][0], 0.0] for ledger in small.ledgers.values())
    large = account_execution(*book(bids, margin=0.2, max_gross=2.0))
    assert [states(ledger) for ledger in large.ledgers.values()] == [{'near': 'filled', 'far': 'filled'}] * 2
    assert large.equity['gross_exposure'].max() == pytest.approx(1.6, abs=0.05)


@pytest.mark.parametrize(('kind', 'margin', 'max_gross', 'exposure'), [('margin', 1.0, 10.0, 1.0), ('gross', 0.1, 0.9, 1.0), ('own', 0.1, 10.0, 0.3), ('legs', 0.4, 10.0, 1.0)])
def test_an_order_fills_up_to_exactly_what_the_account_can_carry(kind, margin, max_gross, exposure):
    # A is held since hour 0. The bid for B is reached in the hour that ends at 6, when no funding is due. The next hour opens below it:
    # what fitted at the fill then needs more margin than there is, and the run goes on.
    limit, against = reached('B', 5, 0.5), ('A', 'B') if kind == 'legs' else ()

    def run(quantity):
        options = {'B': {'max_exposure': exposure}}
        return account_execution(*book({'B': [rest(limit, 5, quantity=quantity)]}, {'A': {0: 0.5}}, against=against, max_gross=max_gross, margin=margin, options=options))

    idle = run(1e-9)
    held = {name: before(ledger, 6) for name, ledger in idle.ledgers.items()}
    closes = {name: BARS[name]['close'][5] for name in held}
    value = {name: abs(state['quantity']) * closes[name] for name, state in held.items()}
    equity = BALANCE + sum(state['cash'] + state['accrued_funding'] - BALANCE + state['quantity'] * (closes[name] - state['basis']) for name, state in held.items())
    # The bid and its leg are worth the same. Its fee, and the fee and slippage of the leg, come off the equity.
    leg = (1 - SLIP) * TAKER + SLIP
    largest = {
        'margin': (equity - margin * value['A']) / (margin + MAKER),
        'gross': (max_gross * equity - value['A']) / (1 + max_gross * MAKER),
        'own': exposure * equity / (1 + exposure * MAKER),
        'legs': (equity - margin * (value['A'] + value.get('BTC', 0.0))) / (2 * margin + MAKER + leg),
    }[kind] / limit
    fits, tight = run(largest * (1 - 1e-8)), run(largest * (1 + 1e-8))
    assert (states(fits.ledgers['B']), states(tight.ledgers['B'])) == ({'bid': 'filled'}, {'bid': 'refused'})
    assert tight.ledgers['B'].fills.is_empty()
    assert tight.metrics['ending_equity'] == pytest.approx(idle.metrics['ending_equity'], rel=1e-7)


def test_a_second_fill_counts_what_the_first_one_did():
    # Both bids are reached in the hour that ends at 2, the one for A first. Its leg trades only at the end of that hour, but the check for B counts it.
    first, second, close, leg = reached('A', 1, 0.2), reached('B', 1, 0.5), BARS['A']['close'][1], (1 - SLIP) * TAKER + SLIP
    size = 0.5 * BALANCE / (first * (1 + 0.5 * MAKER))
    equity, value = BALANCE + size * (close - first - first * MAKER), size * close
    largest = (equity - value * (2 * 0.4 + leg)) / (2 * 0.4 + MAKER + leg) / second

    def run(quantity):
        resting = {'B': [rest(second, 1, quantity=quantity)], 'A': [rest(first, 1, share=0.5)]}
        return states(account_execution(*book(resting, against=('A', 'B'), margin=0.4)).ledgers['B'])

    assert (run(largest * (1 - 1e-8)), run(largest * (1 + 1e-8))) == ({'bid': 'filled'}, {'bid': 'refused'})


def test_a_bid_that_adds_to_a_position_values_all_of_it_at_its_limit():
    first, second = reached('A', 1, 0.5), reached('A', 4, 0.5)
    held = 0.5 * BALANCE / (first * (1 + 0.5 * MAKER))
    largest = (BALANCE + held * (second - first - first * MAKER) - held * second) / (1 + MAKER) / second

    def run(quantity):
        return states(account_execution(*book({'A': [rest(first, 1, name='first', share=0.5), rest(second, 4, quantity=quantity)]}, margin=1.0)).ledgers['A'])['bid']

    assert (run(largest * (1 - 1e-8)), run(largest * (1 + 1e-8))) == ('filled', 'refused')


def test_the_nearest_order_goes_first_and_then_the_instrument_supplied_first():
    def winner(names, parts):
        result = account_execution(*book({name: [rest(reached(name, 1, part), 1, share=0.7)] for name, part in zip(names, parts, strict=True)}, margin=1.0))
        assert sorted(state['bid'] for state in map(states, result.ledgers.values())) == ['filled', 'refused', 'refused']
        return next(name for name, ledger in result.ledgers.items() if states(ledger)['bid'] == 'filled')

    drops = {name: 1 - BARS[name]['low'][1] / BARS[name]['open'][1] for name in ('A', 'B', 'C')}
    names = sorted(drops, key=drops.__getitem__)
    # The deeper a coin fell, the farther away half of its fall is, whatever the order of the names.
    assert winner(names, [0.5] * 3) == winner(names[::-1], [0.5] * 3) == names[0]
    # Now every limit lies the same share of the price below its open.
    equal = [0.5 * drops[names[0]] / drops[name] for name in names]
    assert (winner(names, equal), winner(names[::-1], equal[::-1])) == (names[0], names[-1])


def test_a_refused_order_takes_no_volume_and_a_smaller_one_still_fills():
    # The hour from 01:00 trades through all three, and 1.9 BTC of its volume may be taken. That much of the first costs more than the balance.
    orders = table(order(55500.0, quantity=5.0, name='large'), order(55000.0, quantity=0.9, name='small'), order(54000.0, quantity=0.9, name='next'))
    result = account_execution({'BTC': recorded(orders, max_volume_share=1.9001 / 18291.93944)}, AccountPolicy('USDT'))
    assert states(result.ledgers['BTC']) == {'large': 'refused', 'small': 'filled', 'next': 'filled'}


def test_an_order_refused_after_a_part_of_it_filled_keeps_that_part():
    # The volume allows 0.5 BTC from 01:00 to 02:00, and less from each of the next hours, which also trade through the bid.
    cap = {'max_volume_share': 0.5001 / 18291.93944}
    large = recorded(table(order(54000.0, quantity=1.5, expires=6, name='large')), **cap)
    alone = account_execution({'perpetual': large}, AccountPolicy('USDT')).ledgers['perpetual']
    assert (states(alone), alone.fills.height) == ({'large': 'partly_filled'}, 5)
    # From 02:00 to 03:00 a nearer bid takes the rest of the balance. It is sold again at 03:00, but the refused order rests no more.
    other = recorded(table(order(54100.0, share=0.72, active=2, expires=3, closes=[0], name='near')), spot=True)
    ledgers = account_execution({'perpetual': large, 'spot': other}, AccountPolicy('USDT')).ledgers
    assert (states(ledgers['spot']), states(ledgers['perpetual'])) == ({'near': 'filled'}, {'large': 'partly_filled'})
    assert ledgers['perpetual'].fills['quantity_delta'].to_list() == ledgers['perpetual'].intents['filled_quantity'].to_list() == [0.5]


def test_an_order_that_makes_a_position_smaller_fills_when_the_account_is_over_its_limits():
    # A rises after it is sold short for the whole balance, so it needs more margin than there is.
    entry = reached('A', 1, 0.5, side='sell')
    hour = next(hour for hour in range(2, 168) if BARS['A']['low'][hour] > 1.01 * entry)
    resting = {'A': [rest(entry, 1, side='sell', name='short', share=0.99), rest(reached('A', hour, 0.5), hour, name='half', quantity=0.5)], 'B': [rest(reached('B', hour, 0.2), hour, quantity=1e-6)]}
    ledgers = account_execution(*book(resting, margin=1.0, hours=hour + 1)).ledgers
    assert (states(ledgers['A']), states(ledgers['B'])) == ({'short': 'filled', 'half': 'filled'}, {'bid': 'refused'})


def test_spot_can_be_sold_when_losses_have_used_up_the_cash():
    # BTC pays for the spot, and by hour 72 the short in A has lost more than the rest of the balance.
    resting = {'E': [rest(reached('E', 1, 0.5), 1, share=0.9), rest(reached('E', 72, 0.5, side='sell'), 72, name='sale', side='sell', quantity=0.5)]}
    result = account_execution(*book(resting, {'A': {0: -0.9}}, currency='BTC', hours=74))
    held, spot = result.ledgers['E'].states['quantity'].to_list(), result.ledgers['E']
    assert (states(spot), held[-1]) == ({'bid': 'filled', 'sale': 'filled'}, pytest.approx(max(held) - 0.5))
    assert result.equity['equity'][-1] < held[-1] * BARS['E']['close'][73]


@pytest.mark.parametrize('scheduled', [False, True])
def test_closing_a_position_stops_the_run_only_if_the_leg_it_leaves_needs_more_margin(scheduled):
    # A is long and B short, and most of their legs cancels. Once B is bought back, in the hour that ends at 6, the leg of A stands alone.
    short = rest(reached('B', 1, 0.5, side='sell'), 1, side='sell', name='short', share=0.6, closes=[4] if scheduled else None)
    cover = rest(reached('B', 5, 0.5), 5, name='cover', quantity=0.55 * BALANCE / reached('B', 1, 0.5, side='sell'))

    def run(leg):
        return account_execution(*book({'B': [short] if scheduled else [short, cover]}, {'A': {0: 0.6, 3: 0.9}}, against=('A', 'B'), margin=0.4, options={'BTC': {'margin': leg}}))

    ledgers = run(0.1).ledgers
    assert ledgers['B'].fills.height == 2
    assert ledgers['BTC'].states['quantity'][-1] < -0.8 * BALANCE / price('BTC', 3)
    with pytest.raises(ValueError, match=f'The positions at {time(6)} require 1.* USDT and the account has .*; BTC requires the most'):
        run(0.9)


def test_a_scheduled_close_that_opens_the_other_side_stops_the_run_at_a_limit():
    # The offer sells what the bid bought. Its scheduled close at hour 6 then opens a short, next to a position in B.
    lots = [rest(reached('A', 1, 0.5), 1, share=0.8, closes=[4]), rest(reached('A', 2, 0.5, side='sell'), 2, name='offer', side='sell', share=0.8)]
    ledger = account_execution(*book({'A': lots}, max_gross=1.0)).ledgers['A']
    assert ledger.states['quantity'][-1] == pytest.approx(-ledger.fills['quantity_delta'][0], rel=1e-2)
    with pytest.raises(ValueError, match=f'Gross exposure 1.6.* at {time(6)} is above the limit 1.0'):
        account_execution(*book({'A': lots, 'B': [rest(reached('B', 3, 0.5), 3, share=0.8)]}, max_gross=1.0))


def test_fills_and_closes_trade_the_leg_and_convert_profit_at_the_end_of_the_bar():
    limit = reached('A', 1, 0.5)
    result = account_execution(*book({'A': [rest(limit, 1, share=0.5, closes=[3, 6])]}, currency='BTC', against=('A',), step=1e-12))
    position, legs = result.ledgers['A'], result.ledgers['BTC']
    size = position.fills['quantity_delta'][0]
    assert size == pytest.approx(0.5 * price('BTC', 1) / (limit * (1 + 0.5 * MAKER)), abs=1e-11)
    assert position.fills['time_ns'].to_list() == legs.fills['time_ns'].to_list() == result.conversions['time_ns'].to_list() == [time(2), time(5), time(8)]
    # The leg is worth as much as the position at the opening prices of those hours, not at the limit.
    expected = [-part * size * price('A', hour) / price('BTC', hour) for part, hour in ((1.0, 2), (0.5, 5), (0.0, 8))]
    np.testing.assert_allclose(legs.fills['quantity_delta'].cum_sum(), expected, rtol=0, atol=1e-11)
    # The fee of the fill is converted at the last price of its bar, and the profit until the end of the bar at the next open.
    profit = -size * limit * MAKER / BARS['BTC']['close'][1] + size * (price('A', 2) - limit) / price('BTC', 2)
    assert result.conversions['amount'][0] == pytest.approx(profit, rel=0, abs=1e-12)


def test_funding_due_when_a_fill_is_booked_is_paid_on_the_position_before_it():
    result = account_execution(*book({'A': [rest(reached('A', 7, 0.5), 7, quantity=0.5)]}, currency='BTC', hours=20))
    paid = result.ledgers['A'].funding.filter(pl.col('cash_delta') != 0)
    assert paid['end_ns'][0] == time(16)
    assert paid['cash_delta'][0] == pytest.approx(-0.5 * price('A', 16) * RATES['A'][2] / BARS['BTC']['close'][15], rel=0, abs=1e-15)


def test_orders_and_targets_share_one_equity():
    # The bid for A fills in the hour that ends at 2, when B trades. The bid that is placed then counts both.
    resting = {'A': [rest(reached('A', 1, 0.5), 1, share=0.5), rest(1.0, 2, name='late', share=0.25)]}
    result = account_execution(*book(resting, {'B': {2: 0.5}}, step=1e-12))
    equity = result.equity.filter(pl.col('time_ns') == time(2))['equity'].item()
    assert states(result.ledgers['A']) == {'bid': 'filled', 'late': 'expired'}
    assert result.ledgers['B'].states.filter(pl.col('time_ns') == time(2))['quantity'].item() * price('B', 2) == pytest.approx(0.5 * equity, rel=1e-12)
    assert result.ledgers['A'].intents['quantity'][1] == pytest.approx(0.25 * equity / (1 + 0.25 * MAKER), rel=1e-12)


def test_orders_of_a_contract_that_stops_trading():
    last = BARS['D'].height
    resting = {'D': [rest(reached('D', last - 1, 0.5), last - 1, share=0.4, closes=[0, 5]), rest(1.0, last - 3, name='far', hours=9, share=0.4)], 'A': [rest(reached('A', last + 1, 0.5), last + 1, share=0.3)]}
    result = account_execution(*book(resting, against=('A', 'D'), hours=70))
    ledger = result.ledgers['D']
    assert (states(ledger), ledger.intents['reason'].to_list()) == ({'bid': 'filled', 'far': 'pending'}, ['order', 'order', 'delisted'])
    assert (ledger.fills['time_ns'].to_list(), ledger.fills['reference_price'][1]) == ([time(last)] * 2, BARS['D']['close'][-1])
    assert (ledger.episodes['exit_reason'].to_list(), ledger.states['quantity'][-1]) == (['delisted'], 0.0)
    # Its leg opened and closed at the same moment, so none of it traded. The other bid still fills.
    assert result.ledgers['BTC'].fills['time_ns'].to_list() == [time(last + 2)]


@pytest.mark.parametrize('seed', [1, 2, 8])
def test_profits_of_random_books_sum_to_shared_equity(seed):
    result = account_execution(*random_book(seed))
    ledgers = result.ledgers.values()
    np.testing.assert_allclose(account_profit(result), result.equity['equity'].to_numpy() - 1.0, rtol=0, atol=1e-10)
    assert sum(ledger.metrics['net_pnl'] for ledger in ledgers) == pytest.approx(result.metrics['net_pnl'], rel=0, abs=1e-10)
    # The books hold what the sum has to survive: refusals, fills on both sides, sign changes, funding, and positions that are delisted.
    assert {'filled', 'refused'} <= {state for ledger in ledgers if 'order_id' in ledger.intents.columns for state in states(ledger).values()}
    assert all(any(check(ledger) for ledger in ledgers) for check in (
        lambda ledger: ledger.episodes['side'].n_unique() == 2, lambda ledger: ledger.funding.height > 0,
        lambda ledger: 'delisted' in ledger.episodes['exit_reason'].to_list()))


def test_data_after_a_moment_changes_nothing_before_it():
    cut = 56
    moment = time(cut)

    def changed(name):
        # From the cut on: that hour closes at its recorded low, later hours come in reverse, and later settlements change their sign.
        bars, tail = BARS[name], BARS[name][cut + 1:]
        parts = [bars[:cut], bars[cut:cut + 1].with_columns(close='low'), tail.with_columns(tail.reverse().select('open', 'high', 'low', 'close'))]
        return {'bars': pl.concat(parts), 'rates': [rate if index * 8 <= cut else -rate for index, rate in enumerate(RATES.get(name, []))]}

    instruments, policy = random_book(1, until=cut)
    others, _ = random_book(1, until=cut, options={name: changed(name) for name in instruments})
    for name, (inputs, trade) in others.items():
        if inputs.orders is not None:
            later = pl.col('active_at_ns') >= moment
            others[name] = replace(inputs, orders=inputs.orders.with_columns(pl.when(later).then(pl.col('limit_price') * 0.99).otherwise('limit_price').alias('limit_price'))), trade
    original, other = account_execution(instruments, policy), account_execution(others, policy)
    assert original.metrics['ending_equity'] != other.metrics['ending_equity']
    pairs = [(original.equity, other.equity), (original.conversions, other.conversions)]
    for name in instruments:
        pairs.extend((getattr(original.ledgers[name], frame), getattr(other.ledgers[name], frame)) for frame in ('states', 'fills', 'funding', 'intents'))
    for first, second in pairs:
        column = next(column for column in ('time_ns', 'requested_at_ns', 'end_ns') if column in first.columns)
        # An order that becomes active at the cut can fill only later. All others live and end on one side of it.
        known = pl.col(column) <= moment if column != 'requested_at_ns' else pl.col(column) < moment
        assert_frame_equal(*(frame.filter(known).drop('intent_id', 'episode_id', 'fill_id', 'pending_intent_id', strict=False) for frame in (first, second)), check_exact=True)
    early = pl.concat([ledger.intents for ledger in original.ledgers.values() if 'order_id' in ledger.intents.columns]).filter((pl.col('requested_at_ns') < moment) & (pl.col('reason') == 'order'))
    assert {'filled', 'refused', 'expired'} <= set(early['status'])


@pytest.mark.parametrize(('change', 'message'), [
    (lambda instruments: {'A': {'expires_at_ns': time(1.5)}}, r'A at 1704074400000000000: Order bid at 1704074400000000000: the bar from .* lies only partly inside its life'),
    (lambda instruments: {'E': {'side': 'sell'}}, r'E at 1704074400000000000: Order bid at 1704074400000000000: Cash spot cannot sell more than it holds'),
])
def test_orders_that_cannot_be_decided_stop_the_run(change, message):
    instruments, policy = book({'A': [rest(reached('A', 1, 0.5), 1, share=0.2)], 'E': [rest(reached('E', 1, 0.5), 1, share=0.2)]}, currency='BTC')
    for name, values in change(instruments).items():
        inputs, trade = instruments[name]
        instruments[name] = replace(inputs, orders=inputs.orders.with_columns(pl.lit(value).alias(column) for column, value in values.items())), trade
    with pytest.raises(ValueError, match=message):
        account_execution(instruments, policy)


@pytest.mark.parametrize(('against', 'missing', 'message'), [
    (('A',), ~pl.int_range(pl.len()).is_in([2, 3]), r'A at 1704078000000000000: BTC has no price at this moment, so the leg cannot trade'),
    (('A',), pl.int_range(pl.len()) > 1, r'A at 1704074400000000000: BTC has no price yet, so the leg cannot trade'),
    ((), pl.int_range(pl.len()) > 1, r'A at 1704074400000000000: no conversion price has been recorded for USDT yet'),
])
def test_prices_that_are_missing_when_an_order_needs_them_stop_the_run(against, missing, message):
    bids = {'A': [rest(reached('A', 2, 0.5), 1, hours=3, share=0.2)]}
    with pytest.raises(ValueError, match=message):
        account_execution(*book(bids, currency='BTC', against=against, options={'BTC': {'observed': missing}}))


def test_orders_that_an_account_does_not_take_are_refused():
    resting = {'A': [rest(reached('A', 1, 0.5), 1, share=0.2)]}
    instruments, policy = book(resting, {'B': {0: 0.2}})
    both = {**instruments, 'A': (replace(instruments['A'][0], signals=instruments['B'][0].signals), instruments['A'][1])}
    with pytest.raises(ValueError, match=r'A at .*: A run with orders does not take targets'):
        account_execution(both, policy)
    # The orders of spot that trades in another currency would leave its cash there.
    instruments, policy = book({**resting, 'E': resting['A']}, currency='BTC')
    inputs, trade = instruments['E']
    instruments['E'] = inputs, replace(trade, product=replace(trade.product, quote_currency='USDT'))
    with pytest.raises(ValueError, match='E: spot must be quoted in the account currency'):
        account_execution(instruments, policy)


def test_the_digest_covers_the_orders_of_every_instrument():
    resting = {'A': [rest(1.0, 1, share=0.2)], 'B': [rest(1.0, 1, share=0.2)]}
    digests = {account_execution(*book(orders)).contract_digest for orders in (resting, {**resting, 'B': [rest(2.0, 1, share=0.2)]}, resting)}
    assert len(digests) == 2
