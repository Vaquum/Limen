"""Six bids that rest below the market for one recorded hour."""
from datetime import date

import polars as pl

from limen.backtest import ProductSpec, TradeInputs, TradePolicy, trade_execution
from limen.backtest.trade_contract import source_binding


# region resting_bids
def resting_bids(bars, output):
    hour, time = 3600 * 1_000_000_000, pl.col('datetime').dt.epoch('ns')
    observations = bars.filter(pl.col('datetime').dt.date() == date(2024, 8, 5)).select(
        time.cast(pl.String).alias('row_id'), time.alias('start_ns'), (time + hour).alias('end_ns'),
        time.alias('open_available_at_ns'), (time + hour).alias('available_at_ns'), 'open', 'high', 'low', 'close')
    start, end = observations['start_ns'][0], observations['end_ns'][-1]
    # Prices, sizes and times are declared for this example. The bids rest from 01:00 to 02:00 UTC.
    orders = pl.DataFrame({'limit_price': [55000.0, 54000.0, 53000.0, 52000.0, 51000.0, 50000.0]}).select(
        pl.format('bid {}', pl.col('limit_price').cast(pl.Int64)).alias('order_id'), pl.lit('buy').alias('side'),
        pl.lit(0.1).alias('equity_share'), 'limit_price', pl.lit(10.0).alias('trade_through_bps'),
        pl.lit(start + hour, pl.Int64).alias('active_at_ns'), pl.lit(start + 2 * hour, pl.Int64).alias('expires_at_ns'),
        pl.lit([2 * hour, 6 * hour, 12 * hour], pl.List(pl.Int64)).alias('close_after_ns'))
    no_targets = pl.DataFrame(schema={'row_id': pl.String, 'available_at_ns': pl.Int64, 'target': pl.Float64})
    source = source_binding(observations, 'spot_1h_20240101_20241231.parquet', start, end, hour, 'recorded hourly prices')
    policy = TradePolicy(ProductSpec('linear_perpetual', 'BTCUSDT', 'BTC', 'USDT', 0.001, 5), fee_bps=5, slip_bps=5, maker_fee_bps=2)
    ledger = trade_execution(TradeInputs(100000, start, end, no_targets, observations, None, (source,), orders), policy)
    ledger.intents.write_parquet(output / 'order-intents.parquet')
    ledger.fills.write_parquet(output / 'order-fills.parquet')
    # Every fill belongs to an order through its intent, so the cash of its fills is the profit of a closed lot.
    cash = -pl.col('quantity_delta') * pl.col('fill_price') - pl.col('fee')
    profits = ledger.fills.join(ledger.intents.select('intent_id', 'order_id'), on='intent_id').group_by('order_id').agg(cash.sum().alias('profit'))
    bids = ledger.intents.filter(pl.col('reason') == 'order').join(profits, on='order_id', how='left').sort('limit_price', descending=True)
    return {'contract_digest': ledger.contract_digest, 'metrics': dict(ledger.metrics),
            'bids': bids.select('order_id', 'quantity', 'filled_quantity', 'status', pl.col('profit').fill_null(0)).to_dicts()}
# endregion resting_bids
