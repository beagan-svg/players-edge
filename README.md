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

Run paired finite-shoe initial-action discovery:

```bash
PYTHONPATH=src python3 -m spanish_21.index_solver \
  --candidate-file winner-search.json --candidate-rank 1 \
  --rounds 100000 --sessions 20 --workers 8 --seed 20260701 \
  --minimum-occurrences 500 --output-json index-discovery.json
```

Derive a first finite-shoe count proxy from exact standing-hand EOR:

```bash
PYTHONPATH=src python3 -m spanish_21.cli \
  --derive-count --derived-count-level 3 --output-json derived-count.json
```

The derivation path is intentionally labeled as a standing-EV proxy. It is
finite-shoe and exact for the dealer/standing subproblem, but it is not yet a
full hit/double/split composition-dependent count optimizer.

Exhaustively optimize normalized level-one tag vectors against reachable
composition EV targets:

```bash
PYTHONPATH=src python3 -m spanish_21.cli \
  --optimize-tags --tag-target composition --tag-level 1 \
  --composition-ev-target bounded-no-split-redouble-player \
  --composition-samples 80 --finalists 20 --output-json tag-search.json
```

This is the first brute-force tag search layer. It searches all normalized
`-1, 0, +1` rank-tag combinations, orients sign so higher count means higher
player EOR, and reports fit metrics plus finalists. The default composition
target is a bounded finite-shoe player EV proxy with hit, stand, double,
redouble, rescue, and surrender. A dedicated sequential shared-shoe split solver
is available for direct split states; full-grid split-aware optimization is
exposed as `bounded-split-redouble-player`, but it is a long-running target and
not the default brute-force path yet. Use `--composition-ev-target standing-grid`
for the cheaper dealer/standing-only target, or `--tag-target eor` for the
narrower rank EOR fit. Wider tag levels should be added with staged pruning
rather than naive full enumeration.

Run exact checkpointed certification for a saved candidate over explicit
cards-dealt depth slices:

```bash
PYTHONPATH=src python3 -m spanish_21.cli \
  --certify-count --candidate-file results/final-validation-top-count-1m.json \
  --candidate-rank 1 --composition-ev-target standing-grid \
  --certify-depths 0,1,2 \
  --certify-checkpoint results/certification-standing-grid.jsonl \
  --output-json results/certification-standing-grid.json
```

Certification is exact only for the stated domain: rank-composition states at
the requested depths, weighted by hypergeometric probability, using the selected
EV target. It returns `certified=false` unless enumeration is complete and the
computed lower bound is positive. Use `--certify-max-states` to checkpoint long
bounded-player runs without mislabeling partial work as proof. Partial runs also
return conservative lower and upper bounds over unprocessed state probability;
override the default wide bound with `--certify-ev-bound` only when the selected
EV target has a separately justified tighter absolute bound.

For deeper runs, use `--certify-state-timeout` so a single expensive composition
cannot hold the whole job indefinitely. Timed-out states remain unprocessed and
are covered by the conservative lower and upper bounds.

Certify EV by true-count bucket before recommending a Wong-in ramp:

```bash
PYTHONPATH=src python3 -m spanish_21.cli \
  --certify-count-buckets --count-from-file results/best-validated-count.json \
  --composition-ev-target standing-grid --certify-depths 4 \
  --certify-checkpoint results/bucket-standing-depth4.jsonl \
  --output-json results/bucket-standing-depth4.json
```

This command groups exact reachable rank compositions by the selected count
system's true count. A bucket is usable only when the run is complete and that
bucket's lower bound is above zero. If no bucket is positive, the tool reports
`recommended_ramp=null` instead of claiming an edge.

Search tag systems against a completed bucket checkpoint without recomputing
composition EV:

```bash
PYTHONPATH=src python3 -m spanish_21.cli \
  --search-certified-buckets \
  --bucket-search-checkpoint results/bucket-standing-depth4.jsonl \
  --tag-level 1 --finalists 20 --output-json results/bucket-tag-search.json
```

This is the certification-backed brute-force layer. Completed checkpoints are
the evidence source; tag search only changes how those same exact states are
bucketed by true count.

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
| `spanish_21.compositions` | Reachable composition generation and EV target records. |
| `spanish_21.exact` | Exact finite-shoe dealer recursion and standing-hand EV components. |
| `spanish_21.player_ev` | Bounded no-split/redouble finite-shoe player EV target. |
| `spanish_21.derivation` | EV/EOR-derived count proxy generation. |
| `spanish_21.tag_optimizer` | Brute-force normalized tag search against EV-derived targets. |
| `spanish_21.candidates` | Count, bet-ramp, index-sheet, and strategy candidate builders. |
| `spanish_21.search` | Candidate scoring and staged-search orchestration. |
| `spanish_21.index_solver` | Paired initial-action index discovery. |
| `spanish_21.cli` | Argument parsing, mode dispatch, and JSON export. |

## Notes

Every candidate in a scoring pass receives common session seeds, and finalist
passes use fresh seeds. Saved JSON results include the count-system tags needed
to revalidate a candidate later.
