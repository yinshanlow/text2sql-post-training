# Evaluation plan

Written and committed **before any training**, so the final numbers cannot be
tuned after seeing the test set.

## Question

Can a small open model (Qwen2.5-1.5B-Instruct) get meaningfully better at
text-to-SQL with LoRA supervised fine-tuning (SFT), and does a DPO pass on the
model's own right and wrong queries add anything on top?

## Data and what each split is for

| Split | Questions | Databases | Used for |
|---|---|---|---|
| `train_spider.json` | 7,000 | 140 | SFT training data, and the questions DPO pairs are sampled from |
| `dev.json` | 1,034 | 20 | **Every decision**: checkpoints, epochs, learning rate, DPO beta |
| `test.json` | 2,147 | 40 (separate) | **Final numbers only, run once** for base, SFT and SFT+DPO |

The test databases are never seen in training or model selection. Spider's
`train_others.json` (data from other sources) is not used.

## Metric

**Execution accuracy (EX)**: the predicted query is run on the real database and
counts as correct if it returns the same result as the gold query (row order
only matters when the gold query has ORDER BY; column order does not; floats
rounded to 6 places). Queries run read-only with a 10 second limit.

This is EX on Spider's original databases, not the stricter *test-suite*
accuracy, which also checks against extra generated databases. EX can count a
query as correct when it only matches by coincidence, so it runs a little
optimistic. Every model in this repo is scored the same way, so comparisons
between them are fair.

Results are also broken down by Spider's official difficulty levels (easy,
medium, hard, extra), using the official labelling logic, and by failure type
(syntax error, unknown column, ran but wrong, and so on).

## Fixed for every model

- Same prompt: system instruction, then the database's CREATE TABLE statements
  with three example rows per table, then the question.
- Greedy decoding, at most 256 new tokens.
- The SQL is taken from the reply by the same extraction function.

## Comparisons and how they will be reported

1. **Base** (no training), **SFT**, **SFT + DPO**, all on dev during development
   and on test once at the end.
2. Differences between models on test are reported with a **paired bootstrap
   95% confidence interval** over questions, so a small gain is not mistaken
   for a real one.
3. All three numbers are reported whatever they turn out to be. If DPO does not
   help, that is the finding, with an explanation of why.

## DPO pairs (decided now, not after seeing results)

- Sample several queries per training question from the SFT model at
  temperature above zero.
- **Chosen**: a sampled query whose result matches the gold result.
  **Rejected**: one that errors or returns a different result.
- Questions where every sample is right, or every sample is wrong, give no pair
  and are skipped.
- No test or dev questions are ever used to build pairs.
