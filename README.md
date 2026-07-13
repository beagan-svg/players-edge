# Spanish 21 Strategy Search

Finite-shoe Spanish 21 simulator and staged search tools for count systems,
betting ramps, insurance indices, and playing deviations.

## Rules Modeled

- Five 48-card Spanish decks, one hidden burn card
- Dealer hits soft 17 and peeks under an ace or face card
- Double after split, rescue, and up to three total doubles
- Up to four split hands, including resplit aces
- 5/6/7-card bonuses plus mixed, suited, and spaded 6-7-8 and 7-7-7 bonuses
- Original-bets-only settlement when a no-peek dealer has blackjack
- Three occupied seats when the counter plays; two when the counter Wongs out
- $5 minimum, $20 maximum, 75% penetration

All material rule switches are fields on `GameConfig` and exposed through the
CLI. Set them to match the target table before interpreting search results.

## Usage

Run the default search:

```bash
PYTHONPATH=src python3 -m spanish_21.cli --staged \
  --rounds 10000 --final-rounds 100000 --sessions 12 --workers 8 --finalists 12
```

Validate a saved candidate on fresh seeds:

```bash
PYTHONPATH=src python3 -m spanish_21.cli \
  --candidate-file winner-search.json \
  --rounds 100000 --sessions 20 --seed 9000001 \
  --enforce-bankroll --output-json winner-validation.json
```

Run the exhaustive tied-face count search:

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

`--workers 0` uses every logical CPU reported by the machine. The exhaustive
grid ties J/Q/K to one shared face-card tag, so the default `-3..3` search has
282,475,249 count systems. The checkpoint file is append-only JSONL and can be
resumed with `--resume-exhaustive`.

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

The first stage scores the tied-face grid, then each later stage re-scores only
the retained count systems with fresh seeds. Each stage writes its own JSONL
checkpoint in `--stage-checkpoint-dir`, and the final JSON includes every stage
plus the retained tags.

`--strategy-ev-model infinite` keeps the historical fast playing model.
`--strategy-ev-model finite` passes visible shoe composition, cards remaining,
cards to the shuffle point, running count, true count, and penetration depth
into the playing EV model. The finite model is much slower and is better suited
to finalist validation or targeted studies than a full-grid brute-force run.

Benchmark search execution settings with:

```bash
PYTHONPATH=src .venv/bin/python scripts/benchmark_search.py \
  --rounds 50 --count-systems 5 \
  --workers 1 2 4 8 11 \
  --batch-sizes 0 4 11 22 44 88 \
  --chunksizes 1
```

For multiple terminals or machines, split the grid with shards:

```bash
--shard-index 0 --shard-count 4
--shard-index 1 --shard-count 4
--shard-index 2 --shard-count 4
--shard-index 3 --shard-count 4
```

External basic-strategy tables can be loaded with `--basic-strategy-table`.
The file format is shown in `configs/basic_strategy_template.json`. The checked
in file is a template; do not label it as a book-derived table until the rules
have been audited against the source.

Run paired finite-shoe initial-action discovery:

```bash
PYTHONPATH=src python3 -m spanish_21.index_solver \
  --candidate-file winner-search.json --candidate-rank 1 \
  --rounds 100000 --sessions 20 --workers 8 --seed 20260701 \
  --minimum-occurrences 500 --output-json index-discovery.json
```

## Development

The runtime uses only the Python standard library. Install developer tools with:

```bash
make install
```

Useful targets:

```bash
make lint
make typecheck
make test
make coverage
make check
```

Without installing the dev extra, the deterministic test suite can still run
directly:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```

## Package Layout

| Module | Responsibility |
| --- | --- |
| `spanish_21.config` | Validated game, search, and count-system configuration. |
| `spanish_21.simulator` | Finite-shoe game engine and deterministic session simulation. |
| `spanish_21.candidates` | Count, bet-ramp, index-sheet, and strategy candidate builders. |
| `spanish_21.search` | Candidate scoring and staged-search orchestration. |
| `spanish_21.index_solver` | Paired initial-action index discovery. |
| `spanish_21.cli` | Argument parsing, mode dispatch, and JSON export. |

## Notes

Every candidate in a scoring pass receives common session seeds, and finalist
passes use fresh seeds. Saved JSON results include the count-system tags needed
to revalidate a candidate later.
