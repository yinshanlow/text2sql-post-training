"""Generate SQL for a Spider split on Apple silicon with MLX.

    python -m text2sql.generate_mlx --split dev --out runs/baseline-mlx/dev.jsonl
    python -m text2sql.generate_mlx --split dev --limit 20 --out runs/smoke/dev.jsonl

Greedy decoding, so a rerun gives the same predictions. Resumable: examples
already in the output file are skipped. Training-stage runs on a GPU use
generate_vllm.py with the same prompt, so scores stay comparable.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from tqdm import tqdm

from .data import database_dir, load_split, schema_prompt
from .execution import db_path
from .prompts import extract_sql, messages

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--adapter", default=None, help="optional LoRA adapter folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    args = ap.parse_args()

    from mlx_lm import batch_generate, load  # imported late so --help is instant

    model, tokenizer = load(args.model, adapter_path=args.adapter)
    examples = load_split(args.split)[: args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {json.loads(l)["uid"] for l in args.out.read_text().splitlines() if l.strip()}
    todo = [ex for ex in examples if ex.uid not in done]
    dbdir = database_dir(args.split)

    started = time.time()
    with args.out.open("a") as fh, tqdm(total=len(todo), desc=args.split) as bar:
        for i in range(0, len(todo), args.batch_size):
            batch = todo[i : i + args.batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    messages(schema_prompt(str(db_path(dbdir, ex.db_id))), ex.question),
                    add_generation_prompt=True,
                )
                for ex in batch
            ]
            out = batch_generate(model, tokenizer, prompts, max_tokens=args.max_tokens)
            for ex, raw in zip(batch, out.texts):
                fh.write(json.dumps({
                    "uid": ex.uid,
                    "db_id": ex.db_id,
                    "question": ex.question,
                    "gold_sql": ex.gold_sql,
                    "pred_sql": extract_sql(raw),
                    "raw": raw,
                    "model": args.model,
                    "adapter": args.adapter,
                }) + "\n")
            fh.flush()
            bar.update(len(batch))
    print(f"{len(todo)} generated in {time.time() - started:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
