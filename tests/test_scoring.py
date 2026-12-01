"""Tests for the parts that decide every number in this repo: SQL extraction,
result comparison and the difficulty labels."""
import sqlite3

import pytest

from text2sql.data import SPIDER_DIR, load_split, schema_prompt
from text2sql.execution import execution_match, is_ordered, results_match, run
from text2sql.hardness import hardness
from text2sql.prompts import extract_sql

HAVE_SPIDER = SPIDER_DIR.exists()


@pytest.fixture()
def db(tmp_path):
    path = tmp_path / "t.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE singer (id INTEGER PRIMARY KEY, name TEXT, age INTEGER, country TEXT);
        INSERT INTO singer VALUES (1,'Ann',30,'France'),(2,'Bo',25,'Spain'),(3,'Cy',30,'France');
        """
    )
    conn.commit()
    conn.close()
    return path


# --- extract_sql ---------------------------------------------------------

@pytest.mark.parametrize(
    "reply, expected",
    [
        ("SELECT name FROM singer", "SELECT name FROM singer"),
        ("```sql\nSELECT name\nFROM singer;\n```", "SELECT name FROM singer"),
        ("Here is the query:\nSELECT count(*) FROM singer; This counts rows.", "SELECT count(*) FROM singer"),
        ("```\nWITH t AS (SELECT 1) SELECT * FROM t\n```", "WITH t AS (SELECT 1) SELECT * FROM t"),
        ("", ""),
    ],
)
def test_extract_sql(reply, expected):
    assert extract_sql(reply) == expected


# --- results_match -------------------------------------------------------

def test_unordered_rows_match_in_any_order():
    assert results_match([(1,), (2,)], [(2,), (1,)], ordered=False)


def test_ordered_rows_must_keep_order():
    assert not results_match([(1,), (2,)], [(2,), (1,)], ordered=True)


def test_duplicates_matter():
    assert not results_match([(1,), (1,)], [(1,)], ordered=False)


def test_column_order_does_not_matter():
    assert results_match([("Ann", 30)], [(30, "Ann")], ordered=False)


def test_float_rounding():
    assert results_match([(2.0,)], [(2.0000000001,)], ordered=False)


def test_different_values_do_not_match():
    assert not results_match([("Ann",)], [("Bo",)], ordered=False)


def test_empty_results_match():
    assert results_match([], [], ordered=False)


def test_order_by_detection():
    assert is_ordered("SELECT a FROM t ORDER  BY a")
    assert not is_ordered("SELECT a FROM t")


# --- run / execution_match ----------------------------------------------

def test_database_is_read_only(db):
    result = run(db, "DELETE FROM singer")
    assert not result.ok
    assert run(db, "SELECT count(*) FROM singer").rows == ((3,),)


def test_bad_sql_reports_error_instead_of_raising(db):
    ok, error = execution_match(db, "SELECT name FROM singer", "SELEC name FROM singer")
    assert not ok and "syntax" in error


def test_equivalent_queries_match(db):
    ok, error = execution_match(
        db,
        "SELECT name FROM singer WHERE country = 'France'",
        "SELECT s.name FROM singer AS s WHERE s.age = 30",
    )
    assert ok and error is None


def test_runaway_query_times_out(db, monkeypatch):
    import text2sql.execution as ex
    monkeypatch.setattr(ex, "TIMEOUT_S", 0.2)
    slow = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
        "SELECT count(*) FROM c"
    )
    result = ex.run(db, slow, timeout_s=0.2)
    assert not result.ok and result.error == "timeout"


# --- Spider data ---------------------------------------------------------

@pytest.mark.skipif(not HAVE_SPIDER, reason="Spider data not downloaded")
def test_dev_hardness_matches_published_counts():
    counts = {}
    for ex in load_split("dev"):
        level = hardness(ex.parsed)
        counts[level] = counts.get(level, 0) + 1
    # Spider paper / official leaderboard: dev = 248 easy, 446 medium, 174 hard, 166 extra.
    assert counts == {"easy": 248, "medium": 446, "hard": 174, "extra": 166}


@pytest.mark.skipif(not HAVE_SPIDER, reason="Spider data not downloaded")
def test_schema_prompt_has_tables_and_rows():
    ex = load_split("dev")[0]
    text = schema_prompt(str(SPIDER_DIR / "database" / ex.db_id / f"{ex.db_id}.sqlite"))
    assert "CREATE TABLE" in text and "-- Example rows from" in text


# --- compare -------------------------------------------------------------

def test_paired_bootstrap_identical_runs_give_zero():
    from text2sql.compare import paired_bootstrap
    runs = [True, False, True, True]
    assert paired_bootstrap(runs, runs) == (0.0, 0.0, 0.0)


def test_paired_bootstrap_clear_improvement_excludes_zero():
    from text2sql.compare import paired_bootstrap
    before = [False] * 50 + [True] * 50
    after = [True] * 100
    diff, lo, hi = paired_bootstrap(before, after)
    assert diff == 0.5 and lo > 0
