import hashlib
import json
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest
from filang_engine import Engine
from polars.testing import assert_frame_equal

from limen import features
from limen.features import _filang_engine, _market_calendar
from limen.experiment.manifest_core import _resolve_params
from limen.features.filang_pattern import filang_pattern

FIXTURE = Path(__file__).parent / 'fixtures/spot_15m_20250101_20250531.parquet'
SHAPE = 'g1:o:0,1,3,4,u;2,3,5,6,u'
COUNTERS = ['liquidity_sum', 'maker_liquidity', 'no_of_trades']


@pytest.fixture(scope='module')
def bars() -> pl.DataFrame:
    return pl.read_parquet(FIXTURE)


def _events(frame: pl.DataFrame, definition: str, **arguments: object) -> np.ndarray:
    return filang_pattern(frame, definition, **arguments)['filang_event'].to_numpy()


# Filang publishes these counts for this recording in its own verification: the bars of Filang's pinned study
# recording are this fixture's bars. They are the engine's answers, not numbers produced by this feature.
@pytest.mark.parametrize('definition,count', [
    (f'chained_g1("{SHAPE}")', 1463),
    (f'exact_g1("{SHAPE}")', 772),
    ('exact_g1("g1:o:0,1,2,2,u")', 324),
    ('wick_rejection(body_max: 35%, wick_min: 45%)', 2077),
])
def test_counts_match_the_answers_filang_publishes_for_these_bars(bars, definition, count):
    result = filang_pattern(bars, definition)
    assert result.columns == [*bars.columns, 'filang_event', 'filang_unknown', 'filang_position']
    assert result.height == bars.height
    assert int(result['filang_event'].sum()) == count
    assert result.select(pl.col('^filang_.*$').null_count().sum()).row(0) == (0, 0, 0)


# Questions in the words Query writes them. Query asks the engine the whole question at once.
QUERY = [
    ('exact_g1("g1:o:0,1,2,3,u")', ['candle_share(lower_wick, min: 50%)']),
    ('breach_reclaim(prior_low(over: 4h))', ['candle_share(lower_wick, min: 50%)', 'range_multiple(over: 4h, min: 1.5)']),
    ('channel_breakout(over: 12h)', ['candle_relation(delta(), is: above, right: 0)']),
    (f'chained_g1("{SHAPE}|volume:0,1")', []),
    ('exact_g1("g1:o:0,1,3,4,u;2,3,5,6,u|delta:0,2/1")', []),
    ('wick_rejection(body_max: 35%, wick_min: 45%)', ['near_level(prior_high(over: 24h), point: price(close), within: 1%)']),
    ('hammer', ['candle_relation(volume(), is: above, right: volume(bars_ago: 1))', 'dimension_multiple(trades, over: 4h, min: 2)']),
    ('candle_relation(price(close), is: above, right: price(high, bars_ago: 1))', ['held(quiet_range(width_max: 2.5%), for: 48h)']),
    ('engulfing', ['range_multiple(over: 12h, min: 1.5)', 'candle_share(lower_wick, min: 20%)']),
]
# A relation that holds at every recorded close, so a condition can be asked on its own.
EVERY_CLOSE = 'candle_relation(price(high), is: at_or_above, right: price(low))'
CHOICES = 'on BTCUSDT 15m\nlet over = {4h | 12h}\nfind engulfing\nwhere range_multiple(over: over, min: {1.5 | 2})'


@pytest.fixture(scope='module')
def query(bars):
    # The bars go to the engine as Filang's own check of Limen's input writes them, not through this feature.
    step = 900_000
    frame = bars.select(pl.col('datetime').dt.epoch('ms'), 'open', 'high', 'low', 'close', 'volume', 'liquidity_sum',
                        (pl.col('liquidity_sum') - pl.col('maker_liquidity')).alias('taker_buy'), 'no_of_trades')
    lines = ['open_ms,open,high,low,close,base_volume,volume,taker_buy_volume,trade_count']
    lines += [','.join((str(t), *(f'{price:.2f}' for price in (o, h, low, c)), repr(btc), repr(usdt), repr(buy), str(n)))
              for t, o, h, low, c, btc, usdt, buy, n in frame.iter_rows()]
    row = {t + step: i for i, t in enumerate(frame['datetime'].to_list())}
    with Engine() as engine:
        engine.load_csv('\n'.join(lines) + '\n', step)
        # The engine's own five-month NYSE table, which starts at midnight of 1 January 2025 in New York.
        engine.set_calendar('')

        def answer(question: str) -> np.ndarray:
            # 1 where the question holds, -1 at the closes the engine names as undecided, 0 elsewhere.
            result, = engine.study(question)['results']
            out = np.zeros(len(row), dtype=np.int8)
            for closes in result['unknown'].values():
                out[[row[c] for c in closes]] = -1
            out[[row[c] for c in result['anchors']]] = 1
            return out
        yield answer


@pytest.mark.parametrize('find,wheres', QUERY)
def test_answers_are_the_question_asked_whole_and_its_parts_joined(bars, query, find, wheres):
    question = 'on BTCUSDT 15m\nfind ' + find + ''.join('\nwhere ' + w for w in wheres)
    result = filang_pattern(bars, question)
    events = result['filang_event'].to_numpy()
    np.testing.assert_array_equal(events, (query(question) == 1).astype(np.int8))
    assert events.any()
    # Asking the event and each condition on their own and joining them with strong Kleene logic gives the same
    # answer at every close: false if any part is false, otherwise unknown if any part is unknown.
    joined = query(f'on BTCUSDT 15m\nfind {find}')
    for where in wheres:
        part = query(f'on BTCUSDT 15m\nfind {EVERY_CLOSE}\nwhere {where}')
        both = np.ones_like(joined)
        both[(joined == -1) | (part == -1)] = -1
        both[(joined == 0) | (part == 0)] = 0
        joined = both
    np.testing.assert_array_equal(events, (joined == 1).astype(np.int8))
    np.testing.assert_array_equal(result['filang_unknown'].to_numpy(), (joined == -1).astype(np.int8))
    assert_frame_equal(filang_pattern(bars, ' where '.join([find, *wheres])), result)


def test_each_candidate_answers_its_choices_written_out(bars):
    written = [('4h', '1.5'), ('4h', '2'), ('12h', '1.5'), ('12h', '2')]
    counts = set()
    for candidate, (over, least) in enumerate(written):
        chosen = filang_pattern(bars, CHOICES, candidate=candidate)
        assert_frame_equal(chosen, filang_pattern(bars, f'engulfing where range_multiple(over: {over}, min: {least})'))
        counts.add(int(chosen['filang_event'].sum()))
    assert len(counts) == len(written)
    with pytest.raises(ValueError, match='candidate 4 is not one of the 4 candidates'):
        filang_pattern(bars, CHOICES, candidate=4)


def test_a_manifest_passes_filang_choices_through_and_fills_its_own_parameters():
    template = {'definition': CHOICES.replace('min: {1.5 | 2}', 'min: {least}'), 'candidate': 'pick'}
    resolved = _resolve_params(template, {'least': 1.5, 'pick': 1})
    assert resolved == {'definition': CHOICES.replace('min: {1.5 | 2}', 'min: 1.5'), 'candidate': 1}
    assert _resolve_params({'definition': 'find {{4h | 12h}} at {{least}}'}, {}) == {'definition': 'find {4h | 12h} at {least}'}


SESSIONS = [
    'on BTCUSDT 15m\nfind hammer\nwhere weekday(nyse_regular) = fri',
    'on BTCUSDT 15m\nfind hammer\nwhere session_tail(nyse_regular, last: 1h)',
    'on BTCUSDT 15m\nfind candle_relation(price(close), is: above, right: price(open))\nwhere weekday(nyse_regular) = mon',
]


@pytest.mark.parametrize('question', SESSIONS)
def test_session_questions_read_the_published_calendar(bars, query, question):
    result = filang_pattern(bars, question)
    events = result['filang_event'].to_numpy()
    own = query(question)
    np.testing.assert_array_equal(events, (own == 1).astype(np.int8))
    assert events.any()
    # The published calendar covers every close of these bars. The engine's own table leaves undecided only the
    # closes before New York's 1 January, which the published one settles.
    assert int(result['filang_unknown'].sum()) == 0
    closes = bars['datetime'].dt.epoch('ms').to_numpy()[own == -1] + 900_000
    assert closes.size and (closes <= 1_735_707_600_000).all()


def _published(monkeypatch, sessions: dict, manifest_sha: str | None = None) -> None:
    raw = json.dumps(sessions).encode()
    files = {'nyse_sessions.json': raw, 'manifest.json': json.dumps(
        {'files': {'nyse_sessions.json': {'sha256': manifest_sha or hashlib.sha256(raw).hexdigest()}}}).encode()}
    monkeypatch.setattr(_market_calendar, '_read', files.__getitem__)
    _market_calendar.nyse_table.cache_clear()


def _sessions(weekday: str = 'mon') -> dict:
    meta = {'exchange': 'XNYS', 'timezone': 'America/New_York', 'coverage': {'start': '2025-03-07', 'end': '2025-03-11'}}
    return {'projection_version': 'market_sessions/1', 'meta': meta, 'records': [
        {'date': '2025-03-07', 'weekday': 'fri', 'close_at': '2025-03-07T21:00:00Z'},
        {'date': '2025-03-10', 'weekday': weekday, 'close_at': '2025-03-10T20:00:00Z'}]}


def test_the_session_table_is_the_published_sessions_on_new_york_days(monkeypatch):
    # New York moved to summer time on 9 March 2025, so its days start at 05:00 UTC before and 04:00 UTC after.
    _published(monkeypatch, _sessions())
    try:
        assert _market_calendar.nyse_table() == (
            '1741323600000\t1741665600000\n'
            '1741323600000\t1741381200000\tfri\n'
            '1741579200000\t1741636800000\tmon\n')
    finally:
        _market_calendar.nyse_table.cache_clear()


@pytest.mark.parametrize('weekday,manifest_sha,message', [
    ('mon', '0' * 64, 'differs from its manifest'),
    ('tue', None, 'does not close on its New York day'),
])
def test_a_session_table_that_disagrees_with_its_files_is_refused(monkeypatch, weekday, manifest_sha, message):
    _published(monkeypatch, _sessions(weekday), manifest_sha)
    try:
        with pytest.raises(ValueError, match=message):
            _market_calendar.nyse_table()
    finally:
        _market_calendar.nyse_table.cache_clear()


def test_the_table_is_loaded_once_per_engine_and_only_for_session_questions(monkeypatch):
    tables: list[str | None] = []

    class Recording:
        def set_calendar(self, tsv: str = '', *, table: str | None = None) -> None:
            assert tsv == 'sessions'
            tables.append(table)
    monkeypatch.setattr(_market_calendar, 'nyse_table', lambda: 'sessions')
    first = Recording()
    _market_calendar.load_sessions(first, 'on BTCUSDT 15m\nfind hammer')
    assert tables == []
    for question in SESSIONS:
        _market_calendar.load_sessions(first, question)
    assert tables == [_market_calendar.TABLE]
    _market_calendar.load_sessions(Recording(), SESSIONS[0])
    assert tables == [_market_calendar.TABLE] * 2


DEFINITION = (Path(__file__).parent / 'fixtures/filang/long_wick_reclaim.v1.json').read_text()
WRITTEN_OUT = 'breach_reclaim(prior_low(over: 4h)) where candle_share(lower_wick, min: {wick}) where range_multiple(over: 4h, min: 1.5)'


# Filang's example definition, `long_wick_reclaim`, gives 126 cases on these bars with its defaults (Filang's study
# README). Installed in Limen it answers as the question its body writes out.
@pytest.mark.parametrize('call,wick,count', [('long_wick_reclaim()', '50%', 126), ('long_wick_reclaim(wick: 40%)', '40%', None)])
def test_an_installed_definition_answers_as_its_body_written_out(bars, call, wick, count):
    installed = filang_pattern(bars, call, definitions=[DEFINITION])
    written = filang_pattern(bars, WRITTEN_OUT.format(wick=wick))
    assert_frame_equal(installed, written)
    assert int(installed['filang_event'].sum()) == (count if count is not None else int(written['filang_event'].sum())) > 0


def test_definitions_are_needed_checked_and_kept_apart(bars):
    with pytest.raises(ValueError, match='not one Filang can answer here'):
        filang_pattern(bars, 'long_wick_reclaim()')
    artifact = json.loads(DEFINITION)
    artifact['conformance'][0]['expect'] = 'false' if artifact['conformance'][0]['expect'] == 'true' else 'true'
    broken = json.dumps(artifact)
    with pytest.raises(ValueError, match='not one Filang installs'):
        filang_pattern(bars, 'long_wick_reclaim()', definitions=[broken])
    with pytest.raises(ValueError, match='definitions must be a list of Filang definition texts'):
        filang_pattern(bars, 'hammer()', definitions=DEFINITION)
    # The same bars with and without a definition are separate engines: asking without it after asking with it is
    # still refused, and the answers with it are unchanged.
    first = filang_pattern(bars, 'long_wick_reclaim()', definitions=[DEFINITION])
    with pytest.raises(ValueError, match='not one Filang can answer here'):
        filang_pattern(bars, 'long_wick_reclaim()')
    assert_frame_equal(filang_pattern(bars, 'long_wick_reclaim()', definitions=[DEFINITION]), first)


def test_readings_of_the_counters_equal_plain_arithmetic_on_the_columns(bars):
    traded = bars['liquidity_sum'].to_numpy()
    taker_buy = traded - bars['maker_liquidity'].to_numpy()
    trades = bars['no_of_trades'].to_numpy().astype(float)
    delta = 2 * taker_buy - traded
    rising = np.r_[False, traded[1:] > traded[:-1]]
    np.testing.assert_array_equal(_events(bars, 'candle_relation(delta(), is: above, right: 0)') == 1, delta > 0)
    np.testing.assert_array_equal(
        _events(bars, 'candle_relation(volume(), is: above, right: volume(bars_ago: 1))') == 1, rising)
    size = traded / trades
    np.testing.assert_array_equal(
        _events(bars, 'candle_relation(size(), is: above, right: size(bars_ago: 1))') == 1, np.r_[False, size[1:] > size[:-1]])
    refined = sum(int(_events(bars, f'chained_g1("{SHAPE}|volume:{part}")').sum()) for part in ('0,1', '1,0', '0,0'))
    assert refined == 1463


def test_a_condition_narrows_the_event_and_unknown_is_kept_apart_from_false(bars):
    event = filang_pattern(bars, 'channel_breakout(over: 1d)')
    narrowed = filang_pattern(bars, 'channel_breakout(over: 1d) where candle_relation(delta(), is: above, right: 0)')
    buying = _events(bars, 'candle_relation(delta(), is: above, right: 0)') == 1
    breakout = event['filang_event'].to_numpy() == 1
    np.testing.assert_array_equal(narrowed['filang_event'].to_numpy() == 1, breakout & buying)
    # A one-day lookback is incomplete on the first day of the recording. Filang answers unknown there only where
    # the bars it has cannot settle the question, never a match, and it is never unknown once the day is complete.
    assert event['filang_unknown'].head(96).sum() > 0
    assert event['filang_event'].head(96).sum() == 0
    assert event['filang_unknown'].tail(bars.height - 96).sum() == 0
    assert int((event['filang_event'] * event['filang_unknown']).sum()) == 0
    # Where the event is false the narrowed pattern is false, even at closes the condition could not decide.
    assert int(narrowed['filang_unknown'].sum()) <= int(event['filang_unknown'].sum())


def test_position_holds_from_each_match_and_a_later_match_extends_it(bars):
    result = filang_pattern(bars, 'hammer()', hold_bars=4)
    event = result['filang_event'].to_numpy()
    expected = np.zeros(bars.height, dtype=np.int8)
    for start in np.flatnonzero(event == 1):
        expected[start:start + 4] = 1
    np.testing.assert_array_equal(result['filang_position'].to_numpy(), expected)
    assert int(expected.sum()) > int(event.sum()) > 0
    np.testing.assert_array_equal(filang_pattern(bars, 'hammer()')['filang_position'].to_numpy(), event)


def test_lazy_frames_and_several_patterns_side_by_side(bars):
    eager = filang_pattern(filang_pattern(bars, 'hammer()', prefix='entry'), 'bearish_engulfing()', prefix='exit')
    lazy = filang_pattern(filang_pattern(bars.lazy(), 'hammer()', prefix='entry'), 'bearish_engulfing()', prefix='exit')
    assert isinstance(lazy, pl.LazyFrame)
    assert_frame_equal(lazy.collect(), eager)
    assert eager.columns[-6:] == ['entry_event', 'entry_unknown', 'entry_position', 'exit_event', 'exit_unknown', 'exit_position']
    assert features.filang_pattern is filang_pattern
    empty = filang_pattern(bars.head(0), 'hammer()')
    assert empty.height == 0 and empty.columns[-3:] == ['filang_event', 'filang_unknown', 'filang_position']


def test_other_bar_sizes_and_frames_without_counters(bars):
    hourly = bars.group_by_dynamic('datetime', every='1h').agg(
        pl.col('open').first(), pl.col('high').max(), pl.col('low').min(), pl.col('close').last(), pl.col('volume').sum())
    result = filang_pattern(hourly, 'hammer()', interval_seconds=3600)
    assert result.height == hourly.height and 0 < int(result['filang_event'].sum()) < hourly.height
    prices = bars.drop(COUNTERS)
    np.testing.assert_array_equal(_events(prices, 'hammer()'), _events(bars, 'hammer()'))
    with pytest.raises(ValueError, match='no counters'):
        filang_pattern(prices, 'candle_relation(delta(), is: above, right: 0)')


@pytest.mark.parametrize('column', ['open', 'high', 'low', 'close'])
def test_prices_that_would_be_rounded_are_rejected(bars, column):
    prices = bars.head(2).with_columns((pl.col(column) + 0.001).alias(column))
    with pytest.raises(ValueError, match='OHLC prices must be exactly representable with two decimal places'):
        filang_pattern(prices, 'hammer()')


def test_answer_cache_is_fifo_bounded_and_evicted_answers_are_recomputed(bars):
    recording = _filang_engine._Recording(bars.head(4), 900)
    question = 'on BTCUSDT 15m\nfind candle_relation(volume(), is: above, right: volume(bars_ago: {1 | 2}))'
    keep = _filang_engine._KEEP_ANSWERS
    try:
        first = recording.answer(question, 0)
        assert recording.answer(question, 0) is first
        _ = recording.answer(question, 1)
        assert len(recording._answers) == 2
        for lag in range(3, keep + 2):
            _ = recording.answer(f'on BTCUSDT 15m\nfind candle_relation(volume(), is: above, right: volume(bars_ago: {lag}))', 0)
            assert len(recording._answers) <= keep
        assert len(recording._answers) == keep
        assert f'0\n{question}' not in recording._answers
        assert f'1\n{question}' in recording._answers
        recomputed = recording.answer(question, 0)
        assert recomputed is not first
        np.testing.assert_array_equal(recomputed, first)
        assert len(recording._answers) == keep
        assert f'1\n{question}' not in recording._answers
    finally:
        recording.engine.close()


@pytest.mark.parametrize('definition,message', [
    ('not_a_filang_event()', 'not_a_filang_event'),
    ('hammer(', 'not one Filang can answer here'),
    ('on BTCUSDT 1h\nfind hammer', 'differs from the loaded recording'),
    ('on BTCUSDT 15m\nfind hammer\ngroup by completed_trend(frame: 4h)', 'no `group by` or `measure`'),
    ('on BTCUSDT 15m\nfind hammer\nmeasure close_return(after: [1h, 4h])', 'no `group by` or `measure`'),
])
def test_questions_filang_cannot_answer_are_refused_with_its_reason(bars, definition, message):
    with pytest.raises(ValueError, match=message):
        filang_pattern(bars, definition)


def test_invalid_data_and_arguments_fail_before_the_engine_is_asked(bars, monkeypatch):
    def unavailable(*_: object) -> object:
        raise AssertionError('the engine was asked')
    monkeypatch.setattr(import_module('limen.features.filang_pattern'), 'pattern_answers', unavailable)
    with pytest.raises(ValueError, match="missing columns: \\['close'\\]"):
        filang_pattern(bars.drop('close'), 'hammer()')
    with pytest.raises(ValueError, match='already exist'):
        filang_pattern(bars.with_columns(pl.lit(0).alias('filang_event')), 'hammer()')
    with pytest.raises(ValueError, match='interval_seconds must be a whole number of minutes'):
        filang_pattern(bars, 'hammer()', interval_seconds=90)
    with pytest.raises(ValueError, match='definition'):
        filang_pattern(bars, '   ')
    with pytest.raises(ValueError, match='candidate'):
        filang_pattern(bars, 'hammer()', candidate=-1)


@pytest.mark.parametrize('column,value', [
    ('liquidity_sum', np.inf),
    ('maker_liquidity', np.inf),
    ('no_of_trades', -1),
])
def test_invalid_counters_fail_before_an_engine_is_created(bars, monkeypatch, column, value):
    backend = Mock(FilangError=ValueError)
    monkeypatch.setattr(_filang_engine, 'require_optional', lambda *_: backend)
    invalid = bars.head(1).with_columns(pl.lit(value).alias(column))
    with pytest.raises(ValueError, match='values that cannot be right'):
        _filang_engine._Recording(invalid, 900)
    backend.Engine.assert_not_called()


def test_a_missing_engine_says_how_to_install_it(bars, monkeypatch):
    def missing(module: str, package: str, extra: str) -> object:
        raise ImportError(f'{package} is required for this Limen surface. Install it with `pip install vaquum-limen[{extra}]`.')
    monkeypatch.setattr(_filang_engine, 'require_optional', missing)
    monkeypatch.setattr(_filang_engine, '_RECORDINGS', {})
    with pytest.raises(ImportError, match=r'filang is required.*vaquum-limen\[filang\]'):
        filang_pattern(bars, 'hammer()')
