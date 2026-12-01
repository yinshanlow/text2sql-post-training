"""Load Spider splits and turn each database into a schema prompt.

The schema is read from the SQLite file itself (its real CREATE TABLE
statements), followed by three example rows per table. Showing rows is a
well-known boost for text-to-SQL because it reveals how values are written
(for example 'France' vs 'FR'). See Rajkumar et al. 2022,
"Evaluating the Text-to-SQL Capabilities of Large Language Models".
"""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPIDER_DIR = ROOT / "data" / "raw" / "spider_data"

SPLITS = {
    # split: (question files, database folder)
    "train": (["train_spider.json"], "database"),
    "dev": (["dev.json"], "database"),
    "test": (["test.json"], "test_database"),
}

SAMPLE_ROWS = 3
MAX_CELL_CHARS = 60


@dataclass(frozen=True)
class Example:
    idx: int
    split: str
    db_id: str
    question: str
    gold_sql: str
    parsed: dict | None  # Spider's parsed SQL, used for difficulty labels

    @property
    def uid(self) -> str:
        return f"{self.split}-{self.idx:05d}"


def database_dir(split: str, spider_dir: Path = SPIDER_DIR) -> Path:
    return spider_dir / SPLITS[split][1]


def load_split(split: str, spider_dir: Path = SPIDER_DIR) -> list[Example]:
    files, _ = SPLITS[split]
    rows = []
    for name in files:
        rows.extend(json.loads((spider_dir / name).read_text()))
    return [
        Example(i, split, r["db_id"], r["question"].strip(), r["query"].strip(), r.get("sql"))
        for i, r in enumerate(rows)
    ]


def _clean_ddl(ddl: str) -> str:
    ddl = re.sub(r"--[^\n]*", "", ddl)  # drop SQL comments inside DDL
    ddl = re.sub(r"[ \t]+", " ", ddl)
    lines = [line.rstrip() for line in ddl.splitlines() if line.strip()]
    return "\n".join(lines).strip().rstrip(";") + ";"


def _cell(value) -> str:
    text = repr(value) if isinstance(value, str) else str(value)
    return text if len(text) <= MAX_CELL_CHARS else text[: MAX_CELL_CHARS - 3] + "..."


@lru_cache(maxsize=None)
def schema_prompt(db_file: str, sample_rows: int = SAMPLE_ROWS) -> str:
    """CREATE TABLE statements plus a few example rows, as one text block."""
    conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True)
    conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
    try:
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL "
            "ORDER BY rowid"
        ).fetchall()
        blocks = []
        for name, ddl in tables:
            block = _clean_ddl(ddl)
            if sample_rows:
                cur = conn.execute(f'SELECT * FROM "{name}" LIMIT {int(sample_rows)}')
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
                if rows:
                    shown = "\n".join("-- " + " | ".join(_cell(v) for v in row) for row in rows)
                    block += f"\n-- Example rows from {name} ({', '.join(cols)}):\n{shown}"
            blocks.append(block)
        return "\n\n".join(blocks)
    finally:
        conn.close()
