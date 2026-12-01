"""Run SQL against a Spider SQLite database and decide whether two queries agree.

Execution accuracy (EX): a predicted query counts as correct when it returns
the same result as the gold query on the same database. Rules, following the
Spider test-suite evaluation:

- Rows are compared as a multiset, unless the gold query has ORDER BY, in which
  case row order must match too.
- Column order does not matter: the prediction may return the same columns in
  a different order.
- Floats are compared after rounding, so 2.0 and 2.0000000001 agree.

Databases are opened read-only, and every query has a time limit, so a model
cannot modify data or hang the evaluation with a runaway join.
"""
from __future__ import annotations

import itertools
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

TIMEOUT_S = 10.0
MAX_ROWS = 100_000
MAX_PERMUTED_COLUMNS = 6  # 6! = 720 column orders, cheap enough


@dataclass(frozen=True)
class Result:
    ok: bool
    rows: tuple | None = None
    error: str | None = None


def db_path(database_dir: Path, db_id: str) -> Path:
    return Path(database_dir) / db_id / f"{db_id}.sqlite"


def run(database: Path, sql: str, timeout_s: float = TIMEOUT_S) -> Result:
    """Execute one query read-only with a time limit. Never raises."""
    if not sql or not sql.strip():
        return Result(False, error="empty query")
    try:
        conn = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        return Result(False, error=f"open failed: {exc}")
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    deadline = time.monotonic() + timeout_s
    conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
    try:
        cur = conn.execute(sql)
        rows = cur.fetchmany(MAX_ROWS + 1)
        if len(rows) > MAX_ROWS:
            return Result(False, error="too many rows")
        return Result(True, rows=tuple(tuple(r) for r in rows))
    except sqlite3.OperationalError as exc:
        msg = "timeout" if "interrupted" in str(exc) else str(exc)
        return Result(False, error=msg)
    except (sqlite3.Error, ValueError, OverflowError) as exc:
        return Result(False, error=f"{type(exc).__name__}: {exc}")
    finally:
        conn.close()


def _norm(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def _normalise(rows) -> list[tuple]:
    return [tuple(_norm(v) for v in row) for row in rows]


def _key(row: tuple) -> tuple:
    # Sortable/hashable even with mixed types and None.
    return tuple((type(v).__name__, v) for v in row)


def results_match(gold_rows, pred_rows, ordered: bool) -> bool:
    gold, pred = _normalise(gold_rows), _normalise(pred_rows)
    if len(gold) != len(pred):
        return False
    if not gold:
        return True
    width = len(gold[0])
    if any(len(r) != width for r in pred):
        return False

    def same(candidate: list[tuple]) -> bool:
        if ordered:
            return candidate == gold
        return Counter(map(_key, candidate)) == Counter(map(_key, gold))

    if same(pred):
        return True
    if width == 1 or width > MAX_PERMUTED_COLUMNS:
        return False
    for perm in itertools.permutations(range(width)):
        if same([tuple(row[i] for i in perm) for row in pred]):
            return True
    return False


_ORDER_BY = re.compile(r"\border\s+by\b", re.IGNORECASE)


def is_ordered(gold_sql: str) -> bool:
    return bool(_ORDER_BY.search(gold_sql))


def execution_match(database: Path, gold_sql: str, pred_sql: str) -> tuple[bool, str | None]:
    """(correct, error). error is set when the prediction failed to run."""
    pred = run(database, pred_sql)
    if not pred.ok:
        return False, pred.error
    gold = run(database, gold_sql)
    if not gold.ok:
        return False, f"gold failed: {gold.error}"
    return results_match(gold.rows, pred.rows, is_ordered(gold_sql)), None
