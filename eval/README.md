# GAIA evaluation

`eval/run_gaia.py` runs Noema on the GAIA text/file/multimodal subset in `data/GAIA/all.json`
(165 tasks; see `data/README.md` for how to obtain it) and reports Pass@1, cost, folding statistics
and a paired fold / nofold comparison.

## Quick start

```bash
pip install -e ".[dev,eval]"     # eval extras let the agent open xlsx / pdf attachments

python -m pytest tests/eval/test_gaia_eval.py -q                       # unit tests, no model calls
python -m eval.run_gaia run --name pilot --types text --limit 50 --dry-run   # show the selection
python -m eval.run_gaia run --name smoke --types text --limit 2 --modes fold  # smoke test
python -m eval.run_gaia run --name pilot --types text --modes fold,nofold --workers 3 \
  --price-in 0.10 --price-out 0.50 --budget-usd 1.80
python -m eval.run_gaia report --name pilot --price-in 0.10 --price-out 0.50
python -m eval.run_gaia compare --runs pilot:fold pilot:nofold --price-in 0.10 --price-out 0.50
```

Re-running the same `run` command resumes; `--retry-errors` re-runs tasks that errored or timed out.
On Windows, `scripts/run_gaia_*.bat` wrap the commands used for the experiments below.

## Arms

| Mode | Meaning |
|---|---|
| `fold` | Noema as shipped: the model may call `compact_context` (gated by context utilization) and the runtime folds automatically at 70% of the window |
| `nofold` | Same harness without `compact_context`, automatic folding, or the prompt line that mentions folding. Lightweight tool-result compression is kept, so the comparison isolates structured session folding |

`--context-window N` simulates a smaller window: `fold` folds at 70% of N and any arm that exceeds N is
recorded as `context_overflow`. Always state the window when reporting results.

## Isolation and accounting

- One subprocess and one empty workspace per task, outside the repository (so the prompt does not pick
  up this repo's git status or project files). Attachments are copied in; the gold answer stays in the
  parent process.
- `acceptEdits` permission mode; risky shell commands are auto-denied; new files only inside the workspace.
- Online skill evolution off; skill retrieval off unless `--with-skills`.
- If the turn budget runs out or the model forgets the answer template, one tool-free turn asks for a
  final answer (`forced_final`).
- `--budget-usd` stops scheduling new tasks once the run has spent that much. Both arms of a task run
  back to back, so stopping early leaves complete pairs. Cache reads/writes are priced with
  `--cache-read-mult` / `--cache-write-mult` (Anthropic: 0.1x / 1.25x).

## Claude API

```env
ANTHROPIC_API_KEY=sk-ant-...
MODEL=claude-haiku-5-5
# ANTHROPIC_BASE_URL=https://your-relay.example.com   # relays use the Anthropic protocol
# NOEMA_PROMPT_CACHE=1                                 # enable caching through a relay
```

Prompt caching is on by default for the official API. Claude Haiku 5.5 costs $0.10 / $0.50 per MTok
for prompts up to 100K tokens and 5x more above that; `--context-window 96000` keeps every request in the
cheaper tier.

## Outputs

```
eval/runs/<name>/
  manifest.json            # task list, seed, model, config, git commit
  report.md / report.json
  <mode>/<task_id>/
    result.json            # prediction, correctness, tokens, turns, folds, cache usage, time
    trajectory.json        # full message history, folded memories, per-call input token series
    stdout.log
```

## Scoring

`eval/gaia_scorer.py` mirrors GAIA's official `question_scorer`: numbers are compared as floats after
stripping `$ % ,`; lists are split on `,` / `;` and compared element-wise; strings are compared after
lowercasing and removing whitespace and punctuation.

## Results so far (Claude Haiku 5.5, GAIA text, 15-turn cap)

| Experiment | Pairs | fold | nofold | McNemar p | Notes | Cost |
|---|---:|---:|---:|---:|---|---:|
| Pilot, 96K window | 103 | 49.5% | 46.6% | 0.664 | All 36 folds were model-initiated at ~25K tokens | $1.12 |
| Gated folding, 96K, the 36 pilot-folded tasks | 36 | 25.0% (gated) | 33.3% | 0.375 | Folds 36 -> 1, turns -22%, cost -25%; 6 timeouts this run (9/30 vs 8/30 vs 10/30 without them) | $0.33 |
| Context pressure, 28K window, 33 long tasks | 33 | 21.2% | 24.2% | 1.000 | Overflows 2 vs 14; fold rescued 4 overflowed tasks but lost 5 to the turn cap | $0.71 |

Prompt caching hit 87-89% of input tokens in the pilot and cut its cost from an estimated $3.43 to
$1.12 (-67.5%). Each result was measured once (Pass@1); differences of about ±3 tasks are within
run-to-run noise.
