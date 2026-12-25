from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from limen.backtest import AccountPolicy, ProductSpec, TradeInputs, TradePolicy, account_execution, trade_execution
from limen.backtest import _cost_identity
from limen.backtest._cost_comparison import freeze
from limen.backtest.trade_contract import NANOSECONDS, FundingPolicy, contract_digest, export_trade_contract, source_binding
from limen.experiment._prepare_trade_context import normalize_observations
from tests.test_target_exposure import _case

HOUR = 3600 * NANOSECONDS
FIXTURE = Path(__file__).parent / 'fixtures/spot_1h_20240101_20241231.parquet'
YEAR = pl.read_parquet(FIXTURE, columns=['datetime', 'open', 'high', 'low', 'close', 'volume'])
MIDNIGHT = int(datetime(2024, 8, 5, tzinfo=timezone.utc).timestamp()) * NANOSECONDS
# The recorded BTCUSDT hours of 5 August 2024 that the expected fills below are worked out from:
# open, high, low, close and volume. Only the orders are test configuration.
RECORDED = {
    1: (56174.01, 56294.0, 52300.17, 54432.65, 18291.93944),
    2: (54432.65, 54720.0, 53600.0, 54697.98, 7647.8959),
    3: (54697.98, 54713.99, 53797.14, 53890.87, 3830.3656),
    4: (53890.87, 54576.71, 53394.01, 53528.01, 4506.48269),
    5: (53526.01, 53856.05, 52300.0, 52718.0, 9486.11842),
    6: (52717.99, 52994.28, 49000.0, 51588.0, 20888.72287),
    7: (51588.0, 53088.22, 51356.02, 52674.19, 8503.60672),
    8: (52674.2, 53218.37, 52288.0, 52752.0, 5272.69477),
    13: (49804.01, 52534.09, 49599.9, 51951.0, 11920.84778),
    14: (51951.01, 54516.01, 51951.01, 54061.68, 11347.47221),
}
NO_TARGETS = pl.DataFrame(schema={'row_id': pl.String, 'available_at_ns': pl.Int64, 'target': pl.Float64})
MAKER, TAKER, SLIP = 0.0002, 0.0005, 0.0005


def at(hour, minute=0):
    return MIDNIGHT + hour * HOUR + minute * 60 * NANOSECONDS


def order(limit, *, side='buy', quantity=0.1, share=None, active=1, expires=2, through=0.0, closes=None, name=None):
    active, expires = (at(moment) if isinstance(moment, int) else at(*moment) for moment in (active, expires))
    return {'order_id': name or f'{side} {limit}', 'side': side, 'quantity': quantity if share is None else None, 'equity_share': share,
            'limit_price': limit, 'active_at_ns': active, 'expires_at_ns': expires, 'trade_through_bps': through,
            'close_after_ns': None if closes is None else [round(wait * HOUR) for wait in closes]}


def table(*orders):
    return pl.DataFrame(orders, schema={
        'order_id': pl.String, 'side': pl.String, 'quantity': pl.Float64, 'equity_share': pl.Float64, 'limit_price': pl.Float64,
        'active_at_ns': pl.Int64, 'expires_at_ns': pl.Int64, 'trade_through_bps': pl.Float64, 'close_after_ns': pl.List(pl.Int64)})


def recorded(orders, *, start=0, hours=24, market=None, spot=False, step=0.001, min_notional=0.0, **options):
    market = YEAR.filter(pl.col('datetime').dt.epoch('ns').is_between(at(start), at(start + hours - 1))) if market is None else market
    bars = normalize_observations(market, interval_seconds=3600).with_columns(market['volume'])
    first, last = int(bars['start_ns'][0]), int(bars['end_ns'][-1])
    inputs = TradeInputs(100000.0, first, last, NO_TARGETS, bars, None, (source_binding(bars, FIXTURE.name, first, last, HOUR, 'recorded hours'),), orders)
    product = ProductSpec('cash_spot' if spot else 'linear_perpetual', 'BTCUSDT', 'BTC', 'USDT', step, min_notional)
    return inputs, TradePolicy(product, **{'fee_bps': 5.0, 'slip_bps': 5.0, 'maker_fee_bps': 2.0, **options})


def run(*orders, **options):
    return trade_execution(*recorded(table(*orders), **options))


def fills(ledger):
    """Every fill as its order, hour, quantity and price."""
    rows = ledger.fills.join(ledger.intents.select('intent_id', 'order_id'), on='intent_id', maintain_order='left')
    return [(row['order_id'], (row['time_ns'] - MIDNIGHT) / HOUR, round(row['quantity_delta'], 9), row['fill_price']) for row in rows.iter_rows(named=True)]


def test_recorded_hours_are_the_ones_worked_out_by_hand():
    day = YEAR.filter(pl.col('datetime').dt.epoch('ns').is_between(at(0), at(23)))
    assert {hour: day.drop('datetime').row(hour) for hour in RECORDED} == RECORDED


@pytest.mark.parametrize(('side', 'limit', 'through', 'filled'), [
    ('buy', 52300.16, 0.0, False),      # missed: the low of 52300.17 stops one cent short
    ('buy', 52300.17, 0.0, False),      # touched
    ('buy', 52300.18, 0.0, True),       # traded through
    ('buy', 52352.52, 10.0, False),     # needs less than 52300.16748
    ('buy', 54479.34375, 400.0, False),  # needs less than exactly 52300.17
    ('buy', 52352.53, 10.0, True),      # needs less than 52300.17747
    ('sell', 56294.01, 0.0, False),     # missed: the high of 56294.00 stops one cent short
    ('sell', 56294.0, 0.0, False),      # touched
    ('sell', 56293.99, 0.0, True),      # traded through
    ('sell', 56237.77, 10.0, False),    # needs more than 56294.00777
    ('sell', 54974.609375, 240.0, False),  # needs more than exactly 56294.00
    ('sell', 56237.76, 10.0, True),     # needs more than 56293.99776
])
def test_an_order_fills_only_when_the_market_goes_beyond_its_distance(side, limit, through, filled):
    ledger = run(order(limit, side=side, through=through))
    intent, sign = ledger.intents.row(0, named=True), 1 if side == 'buy' else -1
    assert ledger.intents.height == 1
    assert (intent['order_type'], intent['limit_price'], intent['quantity'], intent['requested_at_ns']) == ('limit', limit, sign * 0.1, at(1))
    if filled:
        fill = ledger.fills.row(0, named=True)
        assert (intent['status'], intent['filled_quantity'], fills(ledger)) == ('filled', sign * 0.1, [(f'{side} {limit}', 2.0, sign * 0.1, limit)])
        assert (fill['order_type'], fill['limit_price'], fill['slippage']) == ('limit', limit, 0.0)
        assert fill['fee'] == pytest.approx(0.1 * limit * MAKER)
        assert ledger.metrics['ending_equity'] == pytest.approx(100000 + sign * 0.1 * (YEAR['close'][5231] - limit) - 0.1 * limit * MAKER)
    else:
        assert (intent['status'], intent['filled_quantity'], intent['episode_id'], ledger.fills.height) == ('expired', 0.0, None, 0)
        assert ledger.states['equity'].unique().to_list() == [100000.0]


@pytest.mark.parametrize(('orders', 'expected'), [
    # Hour 4 comes within 30 bps of the bid, hour 5 opens a cent below it and trades down to 52300.00.
    (order(53527.0, through=30.0, active=4, expires=6), (6.0, 0.1, 53527.0)),
    (order(57000.0), (2.0, 0.1, 57000.0)),
    (order(53000.0, side='sell'), (2.0, -0.1, 53000.0)),
])
def test_a_bar_that_opens_beyond_the_limit_fills_at_the_limit(orders, expected):
    assert [fill[1:] for fill in fills(run(orders))] == [expected]


def test_a_bar_that_began_before_the_order_never_fills_it():
    # Hour 1 trades down to 52300.17, but half of it had passed when the first two bids became active.
    with pytest.raises(ValueError, match=rf'Order late at {at(2)}: the bar from {at(1)} to {at(2)} traded through it .* finer execution evidence'):
        run(order(54000.0, active=(1, 30), expires=9, name='late'))
    ledger = run(order(52000.0, active=(1, 30), expires=9, name='late'), order(48000.0, active=(1, 30), expires=(6, 30), name='low'))
    assert fills(ledger) == [('late', 7.0, 0.1, 52000.0)]
    assert ledger.intents['status'].to_list() == ['filled', 'expired']


def test_a_bar_that_ends_after_the_order_never_fills_it():
    with pytest.raises(ValueError, match=r'Order short .* finer execution evidence'):
        run(order(52000.0, active=5, expires=(6, 30), name='short'))
    with pytest.raises(ValueError, match=r'Order inside .* finer execution evidence'):
        run(order(52000.0, active=(6, 10), expires=(6, 50), name='inside'))


def test_an_order_rests_until_it_expires():
    # 52000.00 trades only in hour 6, so a bid that ends before it expires and a longer one fills.
    ledger = run(order(52000.0, expires=6, name='ends before'), order(52000.0, expires=7, name='covers it'),
                 order(40000.0, expires=30, name='outlives the run'), order(40000.0, active=24, expires=25, name='comes at the end'))
    assert fills(ledger) == [('covers it', 7.0, 0.1, 52000.0)]
    assert ledger.intents['status'].to_list() == ['expired', 'filled', 'pending', 'pending']


def test_a_price_recorded_at_one_moment_belongs_to_the_order_that_lived_until_then():
    # The opens alone: 54432.65 at 02:00, 54697.98 at 03:00, 53890.87 at 04:00, 53526.01 at 05:00 and 52717.99 at 06:00.
    inputs, policy = recorded(table(order(55000.0), order(54500.0, active=2, expires=3), order(53000.0, active=5, expires=6), order(53600.0, active=3, expires=5)))
    points = inputs.observations.with_columns(pl.col('start_ns').alias(name) for name in ('end_ns', 'available_at_ns')).with_columns(pl.col('open').alias(name) for name in ('high', 'low', 'close'))
    inputs = replace(inputs, partition_end_ns=at(23), observations=points, sources=(source_binding(points, 'recorded opens', at(0), at(23), HOUR, 'recorded opens'),))
    ledger = trade_execution(inputs, policy)
    # The second bid becomes active at 02:00 with the market already below it, and that price does not fill it.
    assert ledger.intents['status'].to_list() == ['filled', 'expired', 'filled', 'filled']
    assert fills(ledger) == [('buy 55000.0', 2.0, 0.1, 55000.0), ('buy 53600.0', 5.0, 0.1, 53600.0), ('buy 53000.0', 6.0, 0.1, 53000.0)]


def test_a_bar_that_opens_beyond_several_limits_fills_the_best_price_first():
    # Hour 2 opens at 54432.65, and a hundred-thousandth of its volume is 0.076.
    ledger = run(order(54500.0, quantity=0.05, active=2, expires=3, name='lower'), order(55000.0, quantity=0.05, active=2, expires=3, name='higher'), max_volume_share=1e-5)
    assert fills(ledger) == [('higher', 3.0, 0.05, 55000.0), ('lower', 3.0, 0.026, 54500.0)]


def test_an_order_that_fills_in_pieces_is_closed_in_equal_parts():
    # A share of 2e-7 of the volume is 3 steps in hour 1, 1 in hour 2, none in hours 3 and 4, 1 in hour 5 and 4 in hour 6.
    ledger = run(order(54000.0, quantity=0.006, expires=7, closes=(2, 4, 6)), max_volume_share=2e-7)
    traded = [fill[1:3] for fill in fills(ledger)]
    assert [row for row in traded if row[1] > 0] == [(2.0, 0.003), (3.0, 0.001), (6.0, 0.001), (7.0, 0.001)]
    # Dealt out from the last wait to the first: 6, 4 and 2 hours for the first three steps, then 6, 4 and 2 again.
    assert [row for row in traded if row[1] < 0] == [(hour, -0.001) for hour in (4.0, 6.0, 8.0, 9.0, 9.0, 10.0)]


def test_a_close_that_no_price_comes_after_is_noted():
    # Hour 4 is missing and the run ends within it. A third is due at 03:00, one at 04:30 and one after the run.
    inputs, policy = recorded(table(order(55000.0, quantity=0.3, closes=(1, 2.5, 4))), hours=6)
    bars = inputs.observations.filter(pl.col('start_ns') != at(4))
    ledger = trade_execution(replace(inputs, partition_end_ns=at(4, 45), observations=bars, sources=(source_binding(bars, 'hour 4 left out', at(0), at(6), HOUR, 'recorded hours'),)), policy)
    assert [(row['reason'], (row['requested_at_ns'] - MIDNIGHT) / HOUR, row['quantity'], row['filled_quantity'], row['status']) for row in ledger.intents.iter_rows(named=True)] == [
        ('order', 1.0, 0.3, 0.3, 'filled'), ('scheduled_close', 3.0, -0.1, -0.1, 'filled'), ('scheduled_close', 4.5, -0.1, 0.0, 'pending')]
    assert ledger.states['quantity'][-1] == pytest.approx(0.2)


def test_sizes_in_very_fine_steps_are_not_rounded_up():
    # The step is 2**-55, so a quarter bitcoin is 2**53 steps, where a float cannot count single steps any more.
    bids = [order(55000.0, quantity=0.25, name='first'), order(54000.0, quantity=0.5, name='second')]
    ledger = run(*bids, order(54600.0, side='sell', quantity=0.75, active=2, expires=3, name='offer'), step=2.0 ** -55, spot=True)
    assert ledger.intents['filled_quantity'].to_list() == [0.25, 0.5, -0.75]
    assert (ledger.states['quantity'][-1], ledger.metrics['open_trades']) == (0.0, 0.0)


def test_volume_cap_is_shared_and_the_rest_keeps_resting():
    # A hundred-thousandth of the volume of hours 1 to 4 is 0.182, 0.076, 0.038 and 0.045 in whole steps.
    far, near = order(54000.0, quantity=0.2, expires=6, name='far'), order(55000.0, name='near')
    ledger = run(far, near, order(53900.0, quantity=0.1, name='last'), max_volume_share=1e-5)
    assert fills(ledger) == [('near', 2.0, 0.1, 55000.0), ('far', 2.0, 0.082, 54000.0), ('far', 3.0, 0.076, 54000.0),
                             ('far', 4.0, 0.038, 54000.0), ('far', 5.0, 0.004, 54000.0)]
    assert ledger.intents.select('order_id', 'status', 'filled_quantity').rows() == [('far', 'filled', 0.2), ('near', 'filled', 0.1), ('last', 'expired', 0.0)]
    partly = run({**far, 'expires_at_ns': at(3), 'close_after_ns': [2 * HOUR, 4 * HOUR]}, near, max_volume_share=1e-5)
    # Each partial fill keeps its own time: 0.082 from hour 2 and 0.076 from hour 3.
    assert partly.intents.filter(order_type='limit').select('order_id', 'status', 'filled_quantity').rows() == [('far', 'partly_filled', 0.158), ('near', 'filled', 0.1)]
    assert [fill[:3] for fill in fills(partly) if fill[2] < 0] == [('far', 4.0, -0.041), ('far', 5.0, -0.038), ('far', 6.0, -0.041), ('far', 7.0, -0.038)]


def test_six_bids_of_which_three_fill():
    limits = (55000.0, 54000.0, 53000.0, 52000.0, 51000.0, 50000.0)
    ledger = run(*(order(limit, share=0.1, through=10.0, closes=(2, 6, 12)) for limit in limits))
    bids, closes = ledger.intents.filter(reason='order'), ledger.intents.filter(reason='scheduled_close')
    # A tenth of 100000 after the order's own fee, in steps of 0.001: 10000 / (55000 * 1.00002) = 0.18181.
    assert bids['quantity'].to_list() == pytest.approx([0.181, 0.185, 0.188, 0.192, 0.196, 0.199])
    assert bids['status'].to_list() == ['filled'] * 3 + ['expired'] * 3
    assert fills(ledger)[:3] == [('buy 55000.0', 2.0, 0.181, 55000.0), ('buy 54000.0', 2.0, 0.185, 54000.0), ('buy 53000.0', 2.0, 0.188, 53000.0)]
    # Each lot is sold in thirds at the opens of hours 4, 8 and 14, less slippage.
    parts = {4.0: (0.060, 0.061, 0.062), 8.0: (0.060, 0.062, 0.063), 14.0: (0.061, 0.062, 0.063)}
    prices = {4.0: 53890.87, 8.0: 52674.2, 14.0: 51951.01}
    sold = [(name, hour, -part, prices[hour] * (1 - SLIP)) for hour, row in parts.items() for name, part in zip(bids['order_id'], row, strict=False)]
    assert [fill[:3] for fill in fills(ledger)[3:]] == [row[:3] for row in sold]
    assert [fill[3] for fill in fills(ledger)[3:]] == pytest.approx([row[3] for row in sold])
    assert closes['order_id'].to_list() == bids['order_id'].to_list()[:3] * 3
    assert closes.select('order_type', 'limit_price', 'target', 'status').unique().rows() == [('market', None, None, 'filled')]
    paid, received = 0.181 * 55000 + 0.185 * 54000 + 0.188 * 53000, sum(-row[2] * row[3] for row in sold)
    assert ledger.metrics['ending_equity'] == pytest.approx(100000 - paid * (1 + MAKER) + received * (1 - TAKER))
    assert ledger.metrics['fees'] == pytest.approx(paid * MAKER + received * TAKER)
    assert (ledger.metrics['completed_trades'], ledger.states['quantity'][-1], ledger.episodes['exit_reason'][0]) == (1.0, 0.0, 'scheduled_close')
    # The profit of each order can be added up by its order_id.
    own = ledger.fills.join(ledger.intents.select('intent_id', 'order_id'), on='intent_id').group_by('order_id').agg((-pl.col('quantity_delta') * pl.col('fill_price') - pl.col('fee')).sum().alias('profit'))
    assert own['profit'].sum() == pytest.approx(ledger.metrics['net_pnl'])


@pytest.mark.parametrize(('quantity', 'closes', 'expected'), [
    (0.1, (0,), [(2.0, -0.1, 54432.65)]),                                        # at the end of the bar that filled it
    (0.1, (1.5,), [(4.0, -0.1, 53890.87)]),                                      # due at 03:30, first price at 04:00
    (0.1, (2, 2, 6), [(4.0, -0.033, 53890.87), (4.0, -0.033, 53890.87), (8.0, -0.034, 52674.2)]),
    (0.002, (2, 4, 6), [(6.0, -0.001, 52717.99), (8.0, -0.001, 52674.2)]),       # two steps cannot make three parts
    (0.1, (2, 30), [(4.0, -0.05, 53890.87)]),                                    # the run ends before the second
    (0.1, (), []),
    (0.1, None, []),
])
def test_a_lot_is_closed_on_its_schedule(quantity, closes, expected):
    ledger = run(order(55000.0, quantity=quantity, closes=closes))
    assert [fill[1:3] for fill in fills(ledger)[1:]] == [row[:2] for row in expected]
    assert [fill[3] for fill in fills(ledger)[1:]] == pytest.approx([price * (1 - SLIP) for _, _, price in expected])
    held = quantity + sum(row[1] for row in expected)
    assert ledger.states['quantity'][-1] == pytest.approx(held)
    assert ledger.metrics['open_trades'] == (held > 1e-9)
    if closes == (1.5,):
        assert ledger.intents['requested_at_ns'][1] == at(3, 30)


def test_offers_sell_short_and_split_when_they_change_the_side():
    # The bid fills in hour 1. The offer fills in hour 2, whose high is 54720.00: it closes 0.1 and opens a short of 0.2.
    ledger = run(order(55000.0, name='bid'), order(54600.0, side='sell', quantity=0.3, active=2, expires=3, closes=(1,), name='offer'))
    assert [fill[:3] for fill in fills(ledger)] == [('bid', 2.0, 0.1), ('offer', 3.0, -0.1), ('offer', 3.0, -0.2), ('offer', 4.0, 0.2), ('offer', 4.0, 0.1)]
    assert ledger.episodes['side'].to_list() == [1, -1, 1]
    assert ledger.episodes['exit_reason'].to_list() == ['order', 'scheduled_close', None]
    assert ledger.intents.select('order_id', 'quantity', 'filled_quantity', 'status').rows() == [
        ('bid', 0.1, 0.1, 'filled'), ('offer', -0.3, -0.3, 'filled'), ('offer', 0.3, 0.3, 'filled')]
    expected = 100000 - 0.1 * 55000 * (1 + MAKER) + 0.3 * 54600 * (1 - MAKER) - 0.3 * 53890.87 * (1 + SLIP) * (1 + TAKER)
    assert ledger.metrics['ending_equity'] == pytest.approx(expected + 0.1 * YEAR['close'][5231])


def test_an_offer_does_not_cancel_the_schedule_of_a_bid():
    ledger = run(order(55000.0, closes=(4,), name='bid'), order(54600.0, side='sell', active=2, expires=3, name='offer'))
    assert [fill[:3] for fill in fills(ledger)] == [('bid', 2.0, 0.1), ('offer', 3.0, -0.1), ('bid', 6.0, -0.1)]
    assert ledger.states['quantity'][-1] == -0.1


def test_spot_orders_trade_only_what_the_cash_and_the_holding_allow():
    ledger = run(order(55000.0, share=1.0, closes=(2,)), spot=True)
    assert ledger.intents['quantity'][0] == pytest.approx(1.817)      # 100000 / (55000 * 1.0002) = 1.81781
    assert ledger.states['cash'][2] == pytest.approx(100000 - 1.817 * 55000 * (1 + MAKER))
    assert ledger.metrics['ending_equity'] == pytest.approx(ledger.states['cash'][2] + 1.817 * 53890.87 * (1 - SLIP) * (1 - TAKER))
    with pytest.raises(ValueError, match=rf'Order offer at {at(3)}: Cash spot cannot sell more than it holds'):
        run(order(55000.0), order(54600.0, side='sell', quantity=0.101, active=2, expires=3, name='offer'), spot=True)


def test_a_size_from_equity_is_fixed_when_the_order_is_placed():
    # The first bid loses money until 07:00, when the second becomes active; it then rests through further losses.
    ledger = run(order(55000.0, share=0.8, expires=2, name='first'), order(49700.0, share=0.1, active=7, expires=14, name='second'), step=1e-9)
    equity = dict(zip(ledger.states['time_ns'], ledger.states['equity'], strict=True))
    assert equity[at(2)] != equity[at(7)] != equity[at(13)]
    sizes = [100000 * 0.8 / (55000 * (1 + 0.8 * MAKER)), equity[at(7)] * 0.1 / (49700 * (1 + 0.1 * MAKER))]
    assert ledger.intents['quantity'].to_list() == pytest.approx(sizes, abs=1e-9)
    assert fills(ledger)[1][1] == 13.0


def test_an_order_below_the_minimum_size_is_not_placed_but_its_parts_are_free():
    ledger = run(order(55000.0, quantity=0.0009, name='no step'), order(55000.0, quantity=0.001, name='too small'),
                 order(55000.0, quantity=0.003, closes=(2, 4, 6), name='placed'), min_notional=100.0)
    assert ledger.intents['status'].to_list() == ['no_fill', 'no_fill', 'filled', 'filled', 'filled', 'filled']
    assert [fill[:3] for fill in fills(ledger)] == [('placed', 2.0, 0.003), ('placed', 4.0, -0.001), ('placed', 6.0, -0.001), ('placed', 8.0, -0.001)]


def test_a_fill_stays_within_max_exposure_and_a_close_is_always_allowed():
    pair = [order(55000.0, share=0.4, name='first'), order(53000.0, share=0.4, name='second')]
    assert run(*pair, max_exposure=0.8).fills.height == 2
    with pytest.raises(ValueError, match=rf'Order second at {at(2)}: The fill takes the position to 0\.7\d+ of equity, above max_exposure 0\.7'):
        run(*pair, max_exposure=0.7)
    # A short from 50000.00 in hour 13 stands at 51951.01 in hour 14: worth more than the equity, also after a twentieth is closed.
    ledger = run(order(50000.0, side='sell', share=1.0, active=13, expires=14, closes=(0, *[4] * 19)))
    assert ledger.states['absolute_exposure'][14] > 1
    assert ledger.states['quantity'][-1] == 0


def test_funding_due_when_a_fill_is_booked_uses_the_position_before_it():
    inputs, policy = recorded(table(order(55000.0), order(52000.0, active=6, expires=8)), hours=16)
    times = [at(2), at(8), at(16)]
    events = pl.DataFrame({'event_id': ['a', 'b', 'c'], 'time_ns': times, 'kind': 'payment', 'start_ns': times, 'end_ns': times,
                           'rate_decimal': 0.0001, 'rate_basis_seconds': 28800.0, 'valuation_price': None}, schema_overrides={'valuation_price': pl.Float64})
    funding = FundingPolicy('limen.backtest.funding_adapter.funding_adapter', 'limen-funding-v1', {}, None, None, 'discrete', 28800.0, 'execution_proxy', 'USDT', 'sampled')
    inputs = replace(inputs, funding_events=events, sources=(*inputs.sources, source_binding(events, 'scenario', times[0], times[-1], 1, 'scenario rate')))
    ledger = trade_execution(inputs, replace(policy, funding=funding))
    assert [fill[1] for fill in fills(ledger)] == [2.0, 7.0]
    assert ledger.funding['quantity'].to_list() == [0.0, 0.2, 0.2]


@pytest.mark.parametrize('spot', [False, True])
def test_a_month_of_ladders_equals_a_separate_calculation(spot):
    # Six bids on every hour of August 2024, worked out without an event loop from the same recorded hours.
    august = YEAR.filter(pl.col('datetime').dt.month() == 8)
    hours = august.with_row_index('hour').join(pl.DataFrame({'depth': [0.004, 0.008, 0.012, 0.016, 0.024, 0.04]}), how='cross').with_columns(
        limit=pl.col('open') * (1 - pl.col('depth')), start=pl.col('datetime').dt.epoch('ns'), order_id=pl.format('{}/{}', 'hour', 'depth'))
    orders = hours.select('order_id', pl.lit('buy').alias('side'), pl.lit(0.003).alias('quantity'), pl.col('limit').alias('limit_price'), pl.col('start').alias('active_at_ns'),
                          (pl.col('start') + HOUR).alias('expires_at_ns'), pl.lit(10.0).alias('trade_through_bps'), pl.lit([2 * HOUR, 6 * HOUR, 12 * HOUR], dtype=pl.List(pl.Int64)).alias('close_after_ns'))
    ledger = trade_execution(*recorded(orders, market=august, spot=spot))
    filled = hours.filter(pl.col('low') < pl.col('limit') * 0.999)
    assert 200 < filled.height < hours.height / 6
    assert set(ledger.intents.filter(order_type='limit', status='filled')['order_id']) == set(filled['order_id'])
    assert ledger.intents.filter(order_type='limit')['status'].value_counts().sort('status').rows() == [('expired', hours.height - filled.height), ('filled', filled.height)]
    opens, last = august['open'].to_numpy(), august['close'][-1]
    due = filled['hour'].to_numpy()[:, None] + 1 + np.array([2, 6, 12])
    closed = due < august.height
    sales = np.where(closed, opens[np.minimum(due, august.height - 1)] * (1 - SLIP) * (1 - TAKER), last)
    profit = 0.001 * (sales.sum() - 3 * (1 + MAKER) * filled['limit'].sum())
    at_end = due == august.height
    profit += 0.001 * (at_end.sum() * last * ((1 - SLIP) * (1 - TAKER) - 1))
    assert ledger.metrics['net_pnl'] == pytest.approx(profit, abs=1e-6)
    assert ledger.states['quantity'][-1] == pytest.approx(0.001 * (due > august.height).sum())


def test_data_after_a_moment_changes_nothing_before_it():
    orders = [order(price - depth, share=0.05, active=hour, expires=hour + 3, through=5.0, closes=(1, 3), name=f'{hour}/{depth}')
              for hour, price in enumerate(YEAR['open'][5208:5230]) for depth in (300.0, 900.0, 1500.0)]
    inputs, policy = recorded(table(*orders), max_volume_share=1e-4)
    moment = at(9)
    late = pl.col('start_ns') >= moment
    bars = inputs.observations
    # From 09:00 on the recorded hours come in reverse, and later orders wait elsewhere for other sizes.
    changed = pl.concat([bars.filter(~late), bars.filter(late).with_columns(bars.filter(late).reverse().select('open', 'high', 'low', 'close', 'volume'))])
    later = pl.when(pl.col('active_at_ns') >= moment)
    moved = inputs.orders.with_columns(later.then(pl.col('limit_price') - 100).otherwise('limit_price').alias('limit_price'), later.then(0.02).otherwise('equity_share').alias('equity_share'))
    other = replace(inputs, observations=changed, orders=moved, sources=(source_binding(changed, 'reversed', bars['start_ns'][0], bars['end_ns'][-1], HOUR, 'recorded hours'),))
    first, second = trade_execution(inputs, policy), trade_execution(other, policy)
    assert first.metrics['ending_equity'] != second.metrics['ending_equity']
    for name, time in (('states', 'time_ns'), ('fills', 'time_ns')):
        left, right = (getattr(ledger, name).filter(pl.col(time) < moment).select(pl.exclude('^.*_id$'), *(['evidence_row_id'] if name == 'fills' else [])) for ledger in (first, second))
        assert left.height > 5
        assert_frame_equal(left, right, check_exact=True)
    placed = [ledger.intents.filter(pl.col('requested_at_ns') < moment).select('order_id', 'order_type', 'limit_price', 'quantity', 'requested_at_ns').head(24) for ledger in (first, second)]
    assert_frame_equal(*placed, check_exact=True)


def test_runs_without_orders_keep_their_recorded_digests():
    # Both digests were recorded before orders existed. The checksum of the prices is left out: it depends on the Python version.
    inputs, policy = _case([0.5, 0.5, 0.75, 0.0], fee_bps=10.0, slip_bps=5.0)
    ledger = trade_execution(inputs, policy)
    assert 'order_id' not in ledger.intents.columns and 'order_type' not in ledger.fills.columns
    inputs = replace(inputs, sources=(replace(inputs.sources[0], identity='recorded open points', checksum='0' * 64),))
    assert contract_digest(export_trade_contract(policy, inputs)) == '19cd011f01bb85f14ce18dd4bdca18f7965622e1067502d6575878c98031f06c'
    assert _cost_identity.digest({'inputs': inputs, 'policy': policy}) == '76aa653c4491a5392742bcf98bb28048a3d322e88509571a1f40831c35f9e789'


def test_the_digest_covers_the_orders():
    inputs, policy = recorded(table(order(55000.0), order(40000.0)))
    digests = {trade_execution(replace(inputs, orders=orders), policy).contract_digest for orders in (
        inputs.orders, inputs.orders[[1, 0]], inputs.orders.head(1), inputs.orders.clear(), inputs.orders.with_columns(pl.col('limit_price') + 0.01),
        inputs.orders.with_columns(close_after_ns=pl.lit([HOUR], dtype=pl.List(pl.Int64))))}
    assert len(digests) == 6
    assert trade_execution(inputs, replace(policy, maker_fee_bps=3.0)).contract_digest not in digests
    assert trade_execution(inputs, policy).contract_digest in digests


def test_optional_columns_can_be_left_out():
    orders = table(order(55000.0, share=0.1))
    short = orders.drop('quantity', 'close_after_ns')
    full, brief = (trade_execution(*recorded(frame)) for frame in (orders, short))
    assert_frame_equal(full.fills.drop('fill_id', 'intent_id', 'episode_id'), brief.fills.drop('fill_id', 'intent_id', 'episode_id'), check_exact=True)
    empty = run()
    assert (empty.intents.height, empty.fills.height, empty.metrics['net_pnl']) == (0, 0, 0.0)


@pytest.mark.parametrize(('changes', 'message'), [
    ({'order_id': None}, 'Order None needs an order_id of its own'),
    ({'order_id': 'other'}, 'Order other needs an order_id of its own'),
    ({'side': 'long'}, 'Order bid must have the side buy or sell'),
    ({'quantity': None}, 'Order bid needs either a quantity or an equity_share'),
    ({'equity_share': 0.1}, 'Order bid needs either a quantity or an equity_share'),
    ({'quantity': 0.0}, 'Order bid needs a positive, finite size'),
    ({'quantity': float('nan')}, 'Order bid needs a positive, finite size'),
    ({'limit_price': None}, 'Order bid needs a positive, finite limit_price'),
    ({'limit_price': float('inf')}, 'Order bid needs a positive, finite limit_price'),
    ({'active_at_ns': at(-1)}, 'Order bid must become active inside the run'),
    ({'active_at_ns': at(24, 1), 'expires_at_ns': at(26)}, 'Order bid must become active inside the run'),
    ({'expires_at_ns': at(1)}, 'Order bid must expire after it becomes active'),
    ({'trade_through_bps': None}, 'Order bid needs a trade_through_bps from 0 to below 10000'),
    ({'trade_through_bps': 10000.0}, 'Order bid needs a trade_through_bps from 0 to below 10000'),
    ({'close_after_ns': [HOUR, -1]}, 'Order bid needs waiting times of 0 or more in close_after_ns'),
    ({'close_after_ns': [None]}, 'Order bid needs waiting times of 0 or more in close_after_ns'),
])
def test_contradictory_orders_are_named(changes, message):
    with pytest.raises(ValueError, match=message):
        run(order(50000.0, name='other'), {**order(55000.0, name='bid'), **changes})


@pytest.mark.parametrize(('options', 'message'), [
    ({'maker_fee_bps': None}, 'Orders require maker_fee_bps'),
    ({'notional_rate': 0.5}, 'A run with orders does not take notional_rate'),
    ({'execution_lag_seconds': 1.0}, 'A run with orders does not take execution_lag_seconds'),
    ({'stop_loss_bps': 100.0, 'max_holding_seconds': 60.0}, 'A run with orders does not take stop_loss_bps, max_holding_seconds'),
    ({'prediction_mode': 'binary'}, 'A run with orders does not take prediction_mode'),
    ({'barrier_spec': {}, 'timer_phase_utc_seconds': 60.0}, 'A run with orders does not take timer_phase_utc_seconds, barrier_spec'),
])
def test_settings_that_do_nothing_for_orders_are_refused(options, message):
    with pytest.raises(ValueError, match=message):
        run(order(55000.0), **options)


def test_settings_of_orders_are_refused_without_orders():
    # A volume cap that is accepted and then ignored would make a result look safer than it is.
    inputs, policy = recorded(table(order(55000.0)), max_volume_share=0.5)
    without = replace(inputs, orders=None)
    with pytest.raises(ValueError, match='A run without orders does not take maker_fee_bps, max_volume_share'):
        trade_execution(without, policy)
    with pytest.raises(ValueError, match='A run without orders does not take max_volume_share'):
        account_execution({'BTCUSDT': (without, replace(policy, maker_fee_bps=None))}, AccountPolicy('USDT'))


def test_orders_are_refused_where_they_are_not_supported():
    inputs, policy = recorded(table(order(55000.0)))
    targets = pl.DataFrame({'row_id': ['a'], 'available_at_ns': [at(1)], 'target': [0.5]})
    with pytest.raises(ValueError, match='A run with orders does not take targets'):
        trade_execution(replace(inputs, signals=targets), policy)
    with pytest.raises(ValueError, match='wrongly typed columns'):
        trade_execution(replace(inputs, orders=inputs.orders.with_columns(pl.col('limit_price').cast(pl.Int64))), policy)
    with pytest.raises(ValueError, match=r"unknown or wrongly typed columns \['note', 'side'\]"):
        trade_execution(replace(inputs, orders=inputs.orders.rename({'side': 'note'})), policy)
    leg = {'BTCUSDT': (inputs, policy), 'coin': (replace(inputs, orders=None), replace(policy, maker_fee_bps=None))}
    with pytest.raises(ValueError, match='BTCUSDT carries the leg of coin, so it must be a linear perpetual without targets, orders or a leg of its own'):
        account_execution(leg, AccountPolicy('USDT', against={'coin': 'BTCUSDT'}))
    with pytest.raises(ValueError, match='A cost comparison does not take limit orders'):
        freeze(inputs, policy, 'test:orders', {}, pl.DataFrame())


@pytest.mark.parametrize('volume', [None, -1.0, float('nan')])
def test_the_volume_cap_needs_a_recorded_volume(volume):
    inputs, policy = recorded(table(order(55000.0)), max_volume_share=0.5)
    bars = inputs.observations.drop('volume') if volume is None else inputs.observations.with_columns(volume=pl.when(pl.col('start_ns') == at(3)).then(volume).otherwise('volume'))
    inputs = replace(inputs, observations=bars, sources=(source_binding(bars, 'changed', at(0), at(24), HOUR, 'recorded hours'),))
    with pytest.raises(ValueError, match='max_volume_share requires a finite, nonnegative volume'):
        trade_execution(inputs, policy)
    for wrong in (0.0, 1.1):
        with pytest.raises(ValueError, match=r'max_volume_share must be in \(0, 1\]'):
            replace(policy, max_volume_share=wrong)
    with pytest.raises(ValueError, match='maker_fee_bps must be nonnegative'):
        replace(policy, maker_fee_bps=-1.0)
