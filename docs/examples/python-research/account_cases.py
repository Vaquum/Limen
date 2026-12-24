"""BTC held against its own perpetual in one account."""
from dataclasses import replace

import polars as pl

from limen.backtest import AccountPolicy, ProductSpec, TradePolicy, account_execution


# region shared_account
def shared_account(spot, perpetual, funding, output):
    start, day = spot.partition_start_ns, 86_400 * 1_000_000_000
    # Share of the balance held in BTC from each of these days on, declared for this example.
    weights = {0: 0.6, 4: 0.3}
    targets = pl.DataFrame({'row_id': [f'day {index}' for index in weights], 'available_at_ns': [start + index * day for index in weights], 'target': list(weights.values())})
    spot_product = ProductSpec('cash_spot', 'BTCUSDT', 'BTC', 'USDT', 0.00001, 5)
    perpetual_product = ProductSpec('linear_perpetual', 'BTCUSDT', 'BTC', 'USDT', 0.001, 5, initial_margin_fraction=0.2)
    instruments = {
        'spot': (replace(spot, signals=targets), TradePolicy(spot_product, fee_bps=7, slip_bps=3)),
        'perpetual': (replace(perpetual, signals=targets.clear()), TradePolicy(perpetual_product, fee_bps=7, slip_bps=3, funding=funding)),
    }
    account = account_execution(instruments, AccountPolicy('USDT', against={'spot': 'perpetual'}))
    account.equity.write_parquet(output / 'account-equity.parquet')
    metrics = {name: ledger.metrics for name, ledger in account.ledgers.items()} | {'account': account.metrics}
    return {'contract_digest': account.contract_digest, 'profits': [{'name': name, **values} for name, values in metrics.items()],
            'fills': {name: ledger.fills.to_dicts() for name, ledger in account.ledgers.items()}}
# endregion shared_account
