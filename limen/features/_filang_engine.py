import hashlib
import re
from collections.abc import Callable
from typing import Protocol, TypedDict, cast

import numpy as np
import numpy.typing as npt
import polars as pl

from limen._optional import require_optional
from limen.features._market_calendar import load_sessions

Answers = npt.NDArray[np.int8]

PRICE_COLUMNS = ('open', 'high', 'low', 'close', 'volume')
# The counters Filang's dimensions are read from, under Limen's kline names. USDT traded is liquidity_sum,
# taker-buy USDT is the part of it the buyer-maker side did not trade, and trades is no_of_trades.
COUNTER_COLUMNS = ('liquidity_sum', 'maker_liquidity', 'no_of_trades')
_KEEP = 6
_KEEP_ANSWERS = 32


class _Result(TypedDict):
    anchors: list[int]
    unknown: dict[str, list[int]]


class _Row(TypedDict):
    t: int
    where: list[bool | None]


class _Rows(TypedDict):
    rows: list[_Row]
    next: int | None


class _Engine(Protocol):
    def load_csv(self, csv: str, interval_ms: int) -> None: ...
    def check(self, query: str) -> dict[str, int]: ...
    def describe_study(self, query: str) -> dict[str, dict[str, object]]: ...
    def study(self, query: str, *, candidate: int) -> dict[str, list[_Result]]: ...
    def study_rows(self, query: str, *, candidate: int, start: int, limit: int) -> _Rows: ...
    def close(self) -> None: ...


class _Recording:

    '''One frame loaded into the Filang engine, with the answers already asked of it.'''

    def __init__(self, frame: pl.DataFrame, interval_seconds: int) -> None:
        super().__init__()
        backend = require_optional('filang_engine', 'filang', 'filang')
        self._error = cast(type[Exception], backend.FilangError)
        self.bar = f'{interval_seconds // 3600}h' if interval_seconds % 3600 == 0 else f'{interval_seconds // 60}m'
        opens = frame['datetime'].dt.epoch('ms').to_numpy().astype(np.int64)
        self._row: dict[int, int] = {int(opens[row]) + interval_seconds * 1000: row for row in range(opens.shape[0])}
        self._answers: dict[str, Answers] = {}
        csv = _csv(frame, opens)
        self.engine = cast(Callable[[], _Engine], backend.Engine)()
        self.engine.load_csv(csv, interval_seconds * 1000)

    def _rows(self, closes: list[int]) -> list[int]:
        try:
            return [self._row[close] for close in closes]
        except KeyError as error:
            raise RuntimeError('filang_pattern received an answer for a close that is not in the data') from error

    def answer(self, question: str, candidate: int) -> Answers:
        key = f'{candidate}\n{question}'
        if key not in self._answers:
            try:
                load_sessions(self.engine, question)
                plan = self.engine.describe_study(question)['ast']
                if plan['group'] is not None or plan['measures']:
                    raise ValueError('filang_pattern takes no `group by` or `measure`: it answers where a question holds')
                candidates = self.engine.check(question)['candidates']
                if candidate >= candidates:
                    raise ValueError(f'candidate {candidate} is not one of the {candidates} candidates of the question')
                result = self.engine.study(question, candidate=candidate)['results'][0]
                undecided = self._undecided(question, candidate, result['unknown'])
            except self._error as error:
                raise ValueError(f'filang_pattern question is not one Filang can answer here: {error}') from error
            answer = np.zeros(len(self._row), dtype=np.int8)
            answer[self._rows(undecided)] = -1
            answer[self._rows(result['anchors'])] = 1
            while len(self._answers) >= _KEEP_ANSWERS:
                _ = self._answers.pop(next(iter(self._answers)))
            self._answers[key] = answer
        return self._answers[key]

    def _undecided(self, question: str, candidate: int, unknown: dict[str, list[int]]) -> list[int]:
        # Strong Kleene: a close is undecided where the event or the conditions are unknown and neither is false.
        # Filang names the closes with an unknown event inside a true context, and lists every close where the
        # event holds with each condition's answer, null where it is unknown.
        closes = set(unknown['detectorWithinContext']) | (set(unknown['event']) & set(unknown['eligibility']))
        start = 0 if unknown['eligibility'] else None
        while start is not None:
            page = self.engine.study_rows(question, candidate=candidate, start=start, limit=4096)
            closes.update(row['t'] for row in page['rows'] if False not in row['where'] and None in row['where'])
            start = page['next']
        return sorted(closes)


_RECORDINGS: dict[str, _Recording] = {}


def _csv(frame: pl.DataFrame, opens: npt.NDArray[np.int64]) -> str:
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


def _recording(frame: pl.DataFrame, interval_seconds: int) -> _Recording:
    columns = ('datetime', *PRICE_COLUMNS, *(name for name in COUNTER_COLUMNS if name in frame.columns))
    digest = hashlib.blake2b(b''.join(frame[name].to_numpy().tobytes() for name in columns), digest_size=16)
    key = f'{digest.hexdigest()}:{interval_seconds}'
    if key not in _RECORDINGS:
        while len(_RECORDINGS) >= _KEEP:
            _RECORDINGS.pop(next(iter(_RECORDINGS))).engine.close()
        _RECORDINGS[key] = _Recording(frame, interval_seconds)
    return _RECORDINGS[key]


def pattern_answers(frame: pl.DataFrame, definition: str, interval_seconds: int, candidate: int = 0) -> Answers:

    '''
    Compute one Filang question's answer at every row: 1 true, 0 false, -1 unknown.

    Args:
        frame (pl.DataFrame): Klines dataset with 'datetime' and the price columns, and the counter columns when present
        definition (str): Filang question as Query writes it, or only what follows its `find`
        interval_seconds (int): Bar length of the dataset in seconds
        candidate (int): Index of the candidate to answer when the question has choices

    Returns:
        npt.NDArray[np.int8]: One answer per row of the frame
    '''

    recording = _recording(frame, interval_seconds)
    text = definition.strip()
    return recording.answer(text if re.match(r'on\s', text) else f'on BTCUSDT {recording.bar}\nfind {text}', candidate)
