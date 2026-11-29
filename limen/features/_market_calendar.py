import hashlib
import json
import re
from datetime import date, datetime, time
from functools import cache
from typing import Protocol, TypedDict, cast
from weakref import WeakSet
from zoneinfo import ZoneInfo

import requests

DATASET = 'vaquum/market_calendar'
# The published revision Limen reads. A newer calendar reaches Limen by a change to this line.
REVISION = 'cc90c8b89917dd195af22e9da72f4d2e72e43b05'
TABLE = f'vaquum.market_calendar.{REVISION[:16]}'
_ZONE = ZoneInfo('America/New_York')
_WEEKDAYS = ('mon', 'tue', 'wed', 'thu', 'fri', 'sat', 'sun')
_DAY_MS = 86_400_000
_LOADED: 'WeakSet[object]' = WeakSet()


class _Meta(TypedDict):
    exchange: str
    timezone: str
    coverage: dict[str, str]


class _Session(TypedDict):
    date: str
    weekday: str
    close_at: str


class _Sessions(TypedDict):
    projection_version: str
    meta: _Meta
    records: list[_Session]


class _Calendar(Protocol):
    def set_calendar(self, tsv: str = '', *, table: str | None = None) -> None: ...


def _read(name: str) -> bytes:
    response = requests.get(f'https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{name}', timeout=60)
    response.raise_for_status()
    return response.content


def _midnight(day: str) -> int:
    return int(datetime.combine(date.fromisoformat(day), time(), _ZONE).timestamp() * 1000)


@cache
def nyse_table() -> str:

    '''
    Build the engine's NYSE session table from the published market calendar at Limen's pinned revision.

    Returns:
        str: The covered New York days, then one line per session with its day, its close and its weekday
    '''

    manifest = cast(dict[str, dict[str, dict[str, str]]], json.loads(_read('manifest.json')))
    raw = _read('nyse_sessions.json')
    if hashlib.sha256(raw).hexdigest() != manifest['files']['nyse_sessions.json']['sha256']:
        raise ValueError(f'{DATASET} nyse_sessions.json at {REVISION} differs from its manifest')
    sessions = cast(_Sessions, json.loads(raw))
    meta = sessions['meta']
    if (sessions['projection_version'], meta['exchange'], meta['timezone']) != ('market_sessions/1', 'XNYS', 'America/New_York'):
        raise ValueError(f'{DATASET} nyse_sessions.json at {REVISION} is not market_sessions/1 for XNYS on New York time')
    lines = [f"{_midnight(meta['coverage']['start'])}\t{_midnight(meta['coverage']['end'])}"]
    for session in sessions['records']:
        day = _midnight(session['date'])
        close = int(datetime.fromisoformat(session['close_at'].replace('Z', '+00:00')).timestamp() * 1000)
        weekday = _WEEKDAYS[date.fromisoformat(session['date']).weekday()]
        if weekday != session['weekday'] or not day < close < day + _DAY_MS:
            raise ValueError(f"{DATASET} session {session['date']} at {REVISION} does not close on its New York day")
        lines.append(f'{day}\t{close}\t{weekday}')
    return '\n'.join(lines) + '\n'


def load_sessions(engine: object, question: str) -> None:

    '''
    Give an engine the NYSE session table once, before the first question that reads `nyse_regular`.

    Args:
        engine (object): Filang engine with the bars loaded
        question (str): Filang question about to be asked
    '''

    if re.search(r'\bnyse_regular\b', question) and engine not in _LOADED:
        cast(_Calendar, engine).set_calendar(nyse_table(), table=TABLE)
        _LOADED.add(engine)
