# Wong-Out Count Validation Summary

This is a simulation result, not a mathematical proof. It is the strongest validated candidate from the current sampled search.

## Final Candidate

- A = -2
- 2 = -2
- 3 = 0
- 4 = 1
- 5 = 1
- 6 = 1
- 7 = 1
- 8 = 0
- 9 = -1
- J = -2
- Q = -2
- K = -2

## Betting Rule

- Sit out when true count is below 1.
- Bet $20 when true count is 1 or higher.
- Hard 16 vs dealer 10/A uses the configured surrender-or-hit count exception.

## Validation Evidence

- Held-out sessions: 12
- Rounds per session: 300,000
- Total held-out rounds: 3,600,000
- Average profit per session: $10,202.50
- EV per round: $0.034008
- EV per 100 rounds: $3.40
- Approximate 95% CI per session: $6,869.96 to $13,535.04
- Positive-session rate: 91.67%

## Session Profits

$18,200.00, $13,050.00, $9,780.00, $4,380.00, $14,910.00, $12,910.00, $5,710.00, $13,670.00, $7,840.00, $6,090.00, $17,460.00, $-1,570.00

## Interpretation

The play-all searches did not validate positive. This candidate is different because it uses wong-out: it skips bad counts and only bets at TC >= 1. In the current held-out validation, the lower bound is positive, so this is the first candidate in this run with meaningful positive evidence.
