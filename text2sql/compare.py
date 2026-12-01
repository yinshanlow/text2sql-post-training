"""Compare two scored runs on the same questions, with a paired bootstrap CI.

    python -m text2sql.compare runs/baseline-mlx/dev.scored.jsonl runs/sft/dev.scored.jsonl

Paired means each question is compared with itself across the two models, so
the interval reflects the difference between models, not how hard the
questions are. 10,000 resamples, fixed seed.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load(path: Path) -> dict[str, bool]:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return {r["uid"]: bool(r["correct"]) for r in rows}


def paired_bootstrap(a: list[bool], b: list[bool], resamples: int = 10_000, seed: int = 0):
    """Mean of (b - a) with a 95% percentile interval."""
    if len(a) != len(b) or not a:
        raise ValueError("runs must cover the same, non-empty set of questions")
    diffs = [int(y) - int(x) for x, y in zip(a, b)]
    n = len(diffs)
    rng = random.Random(seed)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo, hi = means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]
    return sum(diffs) / n, lo, hi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    args = ap.parse_args()
    before, after = load(args.before), load(args.after)
    if before.keys() != after.keys():
        raise SystemExit("the two runs cover different questions")
    uids = sorted(before)
    a, b = [before[u] for u in uids], [after[u] for u in uids]
    diff, lo, hi = paired_bootstrap(a, b)
    fixed = sum(1 for x, y in zip(a, b) if not x and y)
    broken = sum(1 for x, y in zip(a, b) if x and not y)
    print(json.dumps({
        "n": len(uids),
        "before": round(sum(a) / len(a), 4),
        "after": round(sum(b) / len(b), 4),
        "difference": round(diff, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "fixed": fixed,
        "broken": broken,
    }, indent=2))


if __name__ == "__main__":
    main()
