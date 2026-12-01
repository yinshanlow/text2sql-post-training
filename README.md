# text2sql-post-training

Teaching a small open model to write SQL: **LoRA supervised fine-tuning, then
DPO on the model's own right and wrong queries**, measured by actually running
every query on a real database.

**Status:** session 1 of 4 done. The scoring harness, data pipeline and evaluation
plan are built and tested, and the base model's starting score is measured.
SFT and DPO come next.

## At a glance

| | |
|---|---|
| **Model** | [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) (Apache 2.0) |
| **Task** | Question + database schema in, one SQLite query out |
| **Data** | [Spider 1.0](https://yale-lily.github.io/spider): 7,000 training questions, 1,034 dev, 2,147 test, over 200 real SQLite databases |
| **Metric** | Execution accuracy: run the predicted and the gold query, compare results |
| **Training (next)** | LoRA SFT, then DPO on pairs the model generates itself, using Hugging Face TRL + PEFT on a free GPU |
| **Rules** | All choices made on dev; test opened once at the end ([PLAN.md](PLAN.md), committed before training) |

## Results so far

Base model, no training, Spider **dev** (1,034 questions):

| Model | Execution accuracy | Easy (248) | Medium (446) | Hard (174) | Extra hard (166) |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct, base | **56.9%** | 75.0% | 57.2% | 46.6% | 39.8% |
| + LoRA SFT | *next* | | | | |
| + DPO | *next* | | | | |

Difficulty levels use Spider's official labelling logic; the counts match the
published dev split exactly.

### Where the base model goes wrong

```mermaid
pie showData title Base model on 1,034 dev questions
    "Correct" : 588
    "Ran, but wrong result" : 258
    "Unknown column" : 167
    "Other errors" : 21
```

- **Most crashes are invented columns:** 167 of the 188 queries that failed to run
  reference a column that does not exist.
- **And most of those are alias mix-ups:** in 116 of them the model writes
  something like `T2.Name` when `Name` belongs to the table it called `T1`. That is
  a pattern error, which is exactly what fine-tuning on Spider's own style should fix.
- **Output format is not the problem:** no reply had code fences or extra text, so
  every point lost is a real SQL mistake, not a parsing issue.

## How it works

```mermaid
flowchart LR
    Q["Question"] --> P["Prompt: CREATE TABLE statements<br/>+ 3 example rows per table<br/>+ question"]
    DB[("Spider SQLite database")] --> P
    P --> M["Model: base, SFT or SFT + DPO"]
    M --> S["Extract SQL"]
    S --> R["Run read-only,<br/>10 s limit"]
    G["Gold SQL"] --> R2["Run gold"]
    R --> C{"Same result?"}
    R2 --> C
    C --> E["Execution accuracy,<br/>by difficulty and error type"]
```

**Scoring rules** (from the Spider test-suite evaluation):
- rows compared as a multiset, unless the gold query has ORDER BY
- column order ignored
- floats rounded to 6 places

Databases are opened read-only and each query has a time limit, so a model
cannot change data or hang the run.

**Trust checks on the scorer:**
- Every gold query scores 100% against itself on both dev and test.
- The difficulty counts reproduce the official split.
- 21 unit tests cover extraction, ordering, duplicates, column order, read-only
  access, timeouts and the bootstrap comparison.

**One caveat:** this is execution accuracy on the original databases, not the
stricter test-suite accuracy. A wrong query can occasionally match by
coincidence, so the absolute numbers run a little high. All models are scored
the same way, so the comparisons are fair.

## Plan for the next sessions

1. **SFT with LoRA** on the 7,000 training questions (TRL `SFTTrainer` + PEFT, free Kaggle GPU).
2. **On-policy DPO pairs:**
   - the SFT model writes several queries per training question
   - each query is run on its database
   - correct ones become *chosen*, wrong ones *rejected*
3. **DPO** (TRL `DPOTrainer`) starting from the SFT model, with beta chosen on dev.
4. **Final test run, once:** base vs SFT vs SFT + DPO, with paired bootstrap 95%
   confidence intervals, error analysis and a model card. The adapters go on Hugging Face.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-mlx.txt         # Apple silicon; GPU scripts come with SFT
./scripts/download_spider.sh                # official Spider zip, checksum-verified
pytest -q                                   # 21 tests
python -m text2sql.evaluate --gold dev      # scorer sanity check, expect 100%
python -m text2sql.generate_mlx --split dev --out runs/baseline-mlx/dev.jsonl
python -m text2sql.evaluate runs/baseline-mlx/dev.jsonl
```

The baseline ran on an Apple M3 Pro with MLX in about 15 minutes.

**Inference stack:** later stages run on a GPU with a different inference
library. Before the final comparison, the base model is re-scored on that same
stack, so all three numbers come from identical decoding.

## Repository layout

| Path | What it is |
|---|---|
| `text2sql/data.py` | Loads Spider splits; builds the schema prompt from each SQLite file |
| `text2sql/prompts.py` | The one prompt used for every model, and SQL extraction |
| `text2sql/execution.py` | Read-only, time-limited execution and result comparison |
| `text2sql/hardness.py` | Spider's official difficulty labels (ported, Apache 2.0) |
| `text2sql/evaluate.py` | Scores a predictions file overall, by difficulty and by error type |
| `text2sql/compare.py` | Paired bootstrap 95% CI between two runs |
| `text2sql/generate_mlx.py` | Local generation on Apple silicon |
| `runs/` | Predictions, per-question verdicts and summaries for each run |
| `PLAN.md` | The evaluation plan, fixed before training |

## Credits and licences

- **Spider dataset:** Yu et al. 2018, CC BY-SA 4.0. Downloaded by the script, not redistributed here.
- **Difficulty logic:** adapted from the [Spider evaluation script](https://github.com/taoyds/spider), Apache 2.0.
- **Qwen2.5-1.5B-Instruct:** Apache 2.0.
