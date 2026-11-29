from collections.abc import Sequence
from typing import cast

import numpy as np
import numpy.typing as npt
import polars as pl

PRICE_COLUMNS = ('open', 'high', 'low', 'close', 'volume')
# The counters Filang's dimensions are read from, under Limen's kline names. USDT traded is liquidity_sum,
# taker-buy USDT is the part of it the buyer-maker side did not trade, and trades is no_of_trades.
COUNTER_COLUMNS = ('liquidity_sum', 'maker_liquidity', 'no_of_trades')


def recording_csv(frame: pl.DataFrame, opens: npt.NDArray[np.int64]) -> str:
    prices = [frame[name].to_numpy().astype(np.float64) for name in PRICE_COLUMNS]
    if not all(name in frame.columns for name in COUNTER_COLUMNS):
        return '\n'.join(['open_ms,open,high,low,close,volume', *(_bar(opens, prices, i) for i in range(frame.height))]) + '\n'
    traded = frame['liquidity_sum'].to_numpy().astype(np.float64)
    taker_buy = traded - frame['maker_liquidity'].to_numpy().astype(np.float64)
    trades = frame['no_of_trades'].to_numpy().astype(np.int64)
    if not (bool(np.isfinite(traded).all()) and bool((taker_buy >= 0).all()) and bool((trades >= 0).all())):
        raise ValueError('filang_pattern data has liquidity_sum, maker_liquidity or no_of_trades values that cannot be right')
    # Amounts are written with repr so the engine reads back the same float.
    lines = ['open_ms,open,high,low,close,base_volume,volume,taker_buy_volume,trade_count']
    lines += [','.join((_bar(opens, prices, i), repr(float(traded[i])), repr(float(taker_buy[i])), str(int(trades[i]))))
              for i in range(frame.height)]
    return '\n'.join(lines) + '\n'


def _bar(opens: npt.NDArray[np.int64], prices: list[npt.NDArray[np.float64]], row: int) -> str:
    values = [f'{column[row]:.2f}' for column in prices[:4]]
    if any(float(value) != column[row] for value, column in zip(values, prices[:4], strict=True)):
        raise ValueError('filang_pattern OHLC prices must be exactly representable with two decimal places')
    return ','.join((str(int(opens[row])), *values, f'{prices[4][row]:.5f}'))


def question_text(definition: object) -> None:
    if not isinstance(definition, str) or not definition.strip():
        raise ValueError('definition must be a non-empty Filang question')


def definition_texts(definitions: object) -> tuple[str, ...]:
    texts = cast(Sequence[object], definitions) if isinstance(definitions, (list, tuple)) else None
    if texts is None or not all(isinstance(text, str) and text.strip() for text in texts):
        raise ValueError('definitions must be a list of Filang definition texts')
    return tuple(cast(Sequence[str], texts))
