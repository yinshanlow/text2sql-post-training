"""Chat prompt for text-to-SQL, and pulling the SQL back out of a reply.

The same prompt is used for the baseline, SFT and DPO, so any change in score
comes from training, not from prompt wording.
"""
from __future__ import annotations

import re

SYSTEM = (
    "You are an expert SQLite developer. Given a database schema and a question, "
    "write one SQLite query that answers the question. "
    "Reply with the SQL query only, with no explanation."
)


def user_message(schema: str, question: str) -> str:
    return f"Database schema:\n{schema}\n\nQuestion: {question}"


def messages(schema: str, question: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_message(schema, question)},
    ]


_FENCE = re.compile(r"```(?:sql|sqlite)?\s*\n?(.*?)```", re.IGNORECASE | re.DOTALL)
_START = re.compile(r"\b(SELECT|WITH)\b", re.IGNORECASE)


def extract_sql(reply: str) -> str:
    """Best effort: code fence if present, else from the first SELECT/WITH.

    Keeps only the first statement, since sqlite3 runs one statement at a time
    and a trailing explanation after ';' is not SQL.
    """
    text = reply.strip()
    fence = _FENCE.search(text)
    if fence:
        text = fence.group(1).strip()
    else:
        start = _START.search(text)
        if start:
            text = text[start.start():]
    text = text.split(";")[0].strip()
    return " ".join(text.split())
