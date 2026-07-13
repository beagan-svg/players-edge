# Spanish 21 Strategy Search

This project tests Spanish 21 count systems and betting ramps with a repeatable
finite-shoe simulator. It is built for one job: compare strategies under the
same rules, seeds, and bankroll settings so the result is easy to rerun and
explain.

The simulator deals from a five-deck Spanish shoe. The default play decisions
come from the built-in base strategy engine. A saved candidate can also include
index plays, but a candidate with an empty `index_by_key` uses the base playbook
only.

## Current Validated Count

The main count tested on this branch is:

```text
A = -2
2 = +1
3 = +1
4 = +1
5 = +1
6 = +1
7 = 0
8 = 0
9 = 0
J/Q/K = -1
```

True count is the running count divided by Spanish decks remaining. A Spanish
deck has 48 cards. The recent validations used nearest true-count rounding.

## Important Result

Flat betting with the base playbook did not beat the game. The positive results
came from raising the bet when the count was better.

Recent 12,000,000-round checks on this branch:

| Candidate | Ramp | Index plays | EV per 100 hands | 95% confidence interval for session profit |
| --- | --- | --- | ---: | --- |
| Flat playbook | `$5` every hand | No | `-2.2327` | `-$25,391` to `-$19,263` |
| Gentle ramp | `TC < 2: $5`, `TC >= 2: $7`, `TC >= 3: $8` | No | `-0.9447` | `-$14,712` to `-$4,182` |
| Small max ramp | `TC < 1: $5`, `TC >= 1: $8`, `TC >= 3: $10` | No | `-0.6748` | `-$11,520` to `-$1,976` |
| Moderate ramp | `TC < 1: $5`, `TC >= 1: $8`, `TC >= 3: $15` | No | `+0.7190` | `$933` to `$13,448` |
| Stronger ramp | `TC < 2: $5`, `TC >= 2: $10`, `TC >= 3: $20` | No | `+1.5827` | `$11,201` to `$20,453` |
| Max-at-2 ramp | `TC < 2: $5`, `TC >= 2: $20` | No | about `+2.70` | positive on fresh validation seeds |

These are simulation results, not a mathematical guarantee. They are useful
because every run records the seed, number of rounds, rules, count tags, ramp,
and session results.

## Rules Modeled

Defaults used by the recent validations:

- Five 48-card Spanish decks, no ten-value numeral cards.
- Dealer hits soft 17.
- Dealer peeks under ace and face upcards.
- Late surrender is allowed.
- Double after split is allowed.
- Redouble is allowed, up to three total doubles.
- Double-down rescue is allowed.
- Up to four split hands.
- 75% penetration.
- One hidden burn card.
- Three occupied seats when the counter plays.
- 6-7-8, 7-7-7, and 5/6/7-card 21 bonuses are enabled.
- The recent branch validations used `--no-bonus-after-split`.
- Table limits were `$5` minimum and `$20` maximum.

All rule switches are fields on `GameConfig` and are exposed through the CLI.
Set them to match the table before trusting a result.

## Setup

Use a project-local virtual environment:

```bash
make install
```

`make install` creates `.venv`. It uses `uv` when `uv` is installed, and falls
back to pip inside the same `.venv` when it is not.

Run checks:

```bash
make lint
make test
make typecheck
```

The fast deterministic test suite can also run directly:

```bash
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests
```

## Rerun The Main Ramp Checks

Flat `$5` control:

```bash
PYTHONPATH=src .venv/bin/python -m spanish_21.cli \
  --candidate-file results/flat-5-base-playbook.json \
  --rounds 1000000 --sessions 12 --workers 10 --seed 3450021 \
  --true-count-rounding nearest --no-bonus-after-split \
  --output-json results/flat-5-base-playbook-validation-rerun.json
```

Moderate positive ramp:

```bash
PYTHONPATH=src .venv/bin/python -m spanish_21.cli \
  --candidate-file results/balanced-walker-a-minus2-ramp-5-8-15-tc1-tc3.json \
  --rounds 1000000 --sessions 12 --workers 10 --seed 3750021 \
  --true-count-rounding nearest --no-bonus-after-split \
  --output-json results/balanced-walker-a-minus2-ramp-5-8-15-rerun.json
```

Stronger ramp:

```bash
PYTHONPATH=src .venv/bin/python -m spanish_21.cli \
  --candidate-file results/balanced-walker-a-minus2-ramp-5-10-20-tc2-tc3.json \
  --rounds 1000000 --sessions 12 --workers 10 --seed 3250021 \
  --true-count-rounding nearest --no-bonus-after-split \
  --output-json results/balanced-walker-a-minus2-ramp-5-10-20-rerun.json
```

Bad-count sanity check:

```bash
PYTHONPATH=src .venv/bin/python -m spanish_21.cli \
  --candidate-file results/bad-inverted-balanced-walker-a-minus2.json \
  --rounds 500000 --sessions 12 --workers 10 --seed 3150021 \
  --true-count-rounding nearest --no-bonus-after-split \
  --output-json results/bad-inverted-balanced-walker-a-minus2-rerun.json
```

The bad count is the inverse of the working count. It should lose badly. If it
does not, treat that as a simulator warning sign.

## Count And Index Files

A saved candidate JSON has two parts:

```json
{
  "candidate": {
    "name": "example",
    "bet_by_true_count": [[-99, 5], [3, 15]],
    "index_by_key": {},
    "insurance_true_count": null
  },
  "count_system": {
    "name": "balanced-walker-a-minus2",
    "tags": {"A": -2, "2": 1, "3": 1, "4": 1, "5": 1, "6": 1, "7": 0, "8": 0, "9": 0, "J": -1, "Q": -1, "K": -1},
    "tag_offset_mode": "centered",
    "initial_running_count": 0.0
  }
}
```

`index_by_key = {}` means no index plays. The count only changes the bet.

## Search Commands

Run the default search:

```bash
PYTHONPATH=src .venv/bin/python -m spanish_21.cli --staged \
  --rounds 10000 --final-rounds 100000 --sessions 12 --workers 8 --finalists 12
```

Run a tied-face exhaustive count search. J/Q/K share one tag:

```bash
PYTHONPATH=src .venv/bin/python -m spanish_21.cli \
  --exhaustive-count-sweep \
  --rounds 150000 --sessions 1 --workers 0 \
  --exhaustive-min-tag -3 --exhaustive-max-tag 3 \
  --strategy-ev-model infinite \
  --shard-index 0 --shard-count 1 --progress-interval 1000 \
  --task-batch-size 44 --process-chunksize 1 \
  --no-bonus-after-split \
  --exhaustive-checkpoint results/exhaustive-counts.jsonl \
  --output-json results/exhaustive-best.json
```

`--workers 0` uses every logical CPU reported by the machine.

Run staged exhaustive search when the full grid is too large to score every
count at the final sample size:

```bash
PYTHONPATH=src .venv/bin/python -m spanish_21.cli \
  --staged-exhaustive-count-sweep \
  --exhaustive-min-tag -2 --exhaustive-max-tag 2 \
  --stage-rounds 1000 10000 150000 \
  --stage-sessions 1 1 1 \
  --stage-keep-counts 10000 500 40 \
  --workers 0 --progress-interval 1000 \
  --task-batch-size 44 --process-chunksize 1 \
  --stage-checkpoint-dir results/staged-count-search \
  --output-json results/staged-count-search.json
```

The first stage scores the tied-face grid. Later stages re-score only the kept
counts with fresh seeds. Each stage writes its own JSONL checkpoint.

## Playing Model

`--strategy-ev-model infinite` is the fast default for play decisions. The shoe,
settlement, splits, doubles, redoubles, surrender, count, and betting still use
finite cards.

`--strategy-ev-model finite` passes visible shoe composition, cards remaining,
cards to the shuffle point, running count, true count, and penetration depth into
the play-decision model. It is much slower and is best for focused checks.

## Basic Strategy Tables

External playbooks can be loaded with `--basic-strategy-table`. The file format
is shown in `configs/basic_strategy_template.json`. The checked-in file is a
template; do not call it a book-derived table until the rules have been audited
against the source.

## Package Layout

| Module | Responsibility |
| --- | --- |
| `spanish_21.config` | Game rules, search settings, and count-system settings. |
| `spanish_21.simulator` | Shoe dealing, play, settlement, counting, and session simulation. |
| `spanish_21.candidates` | Count systems, bet ramps, and index-sheet builders. |
| `spanish_21.search` | Candidate scoring and staged search. |
| `spanish_21.index_solver` | Paired first-decision index discovery. |
| `spanish_21.cli` | CLI parsing, validation runs, and JSON output. |

## Result Files

Large search logs are ignored by git. The branch keeps only the compact result
files that support the current validation notes. New ad-hoc result JSON files are
ignored by default so the working tree stays readable.
