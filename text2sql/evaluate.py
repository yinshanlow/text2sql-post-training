"""Score a predictions file by execution accuracy, overall and by difficulty.

    python -m text2sql.evaluate runs/baseline/dev.jsonl
    python -m text2sql.evaluate --gold dev      # scorer sanity check: gold vs gold

Writes <predictions>.scored.jsonl (one verdict per example) and
<predictions>.summary.json next to the input.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .data import database_dir, load_split
from .execution import db_path, execution_match
from .hardness import hardness

LEVELS = ("easy", "medium", "hard", "extra")


def _score_one(args):
    database, gold, pred = args
    return execution_match(Path(database), gold, pred)


def error_kind(error: str | None) -> str:
    if error is None:
        return "ran"
    e = error.lower()
    if e.startswith("gold failed"):
        return "gold_failed"
    if "no such column" in e:
        return "no_such_column"
    if "no such table" in e:
        return "no_such_table"
    if "syntax error" in e or "incomplete input" in e:
        return "syntax_error"
    if "ambiguous column" in e:
        return "ambiguous_column"
    if "timeout" in e:
        return "timeout"
    if "empty query" in e:
        return "empty_query"
    return "other_error"


def score(predictions: list[dict], split: str, workers: int = 8) -> tuple[list[dict], dict]:
    examples = {ex.uid: ex for ex in load_split(split)}
    dbdir = database_dir(split)
    jobs = []
    for p in predictions:
        ex = examples[p["uid"]]
        jobs.append((str(db_path(dbdir, ex.db_id)), ex.gold_sql, p["pred_sql"]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        verdicts = list(pool.map(_score_one, jobs, chunksize=16))

    scored, by_level, kinds = [], defaultdict(lambda: [0, 0]), Counter()
    for p, (correct, error) in zip(predictions, verdicts):
        ex = examples[p["uid"]]
        level = hardness(ex.parsed) if ex.parsed else "unknown"
        kind = error_kind(error)
        kinds[kind] += 1
        by_level[level][0] += correct
        by_level[level][1] += 1
        scored.append({**p, "correct": bool(correct), "error": error, "error_kind": kind, "hardness": level})

    n = len(scored)
    correct = sum(s["correct"] for s in scored)
    summary = {
        "split": split,
        "n": n,
        "execution_accuracy": round(correct / n, 4) if n else None,
        "correct": correct,
        "ran_but_wrong": sum(1 for s in scored if not s["correct"] and s["error"] is None),
        "failed_to_run": sum(1 for s in scored if s["error"] is not None),
        "by_hardness": {
            lvl: {"n": by_level[lvl][1], "accuracy": round(by_level[lvl][0] / by_level[lvl][1], 4)}
            for lvl in LEVELS if by_level[lvl][1]
        },
        "outcomes": dict(kinds.most_common()),
    }
    return scored, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("predictions", nargs="?", type=Path)
    ap.add_argument("--gold", metavar="SPLIT", help="score the gold queries against themselves")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.gold:
        preds = [{"uid": ex.uid, "pred_sql": ex.gold_sql} for ex in load_split(args.gold)]
        _, summary = score(preds, args.gold, args.workers)
        print(json.dumps(summary, indent=2))
        return

    preds = [json.loads(line) for line in args.predictions.read_text().splitlines() if line.strip()]
    split = preds[0]["uid"].split("-")[0]
    scored, summary = score(preds, split, args.workers)
    summary["predictions"] = str(args.predictions)
    stem = args.predictions.with_suffix("")
    Path(f"{stem}.scored.jsonl").write_text("".join(json.dumps(s) + "\n" for s in scored))
    Path(f"{stem}.summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
