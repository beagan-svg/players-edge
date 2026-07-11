# Spanish 21 Count Strategy Evidence Report

## Bottom Line

This report recommends the count with the strongest support currently produced by the project. It is not labeled guaranteed unless the certification lower bound is positive.

```text
COUNT TAGS

A = -2
2 = 1
3 = 1
4 = 2
5 = 3
6 = 1
7 = 0
8 = 0
9 = 0
J = -2
Q = -2
K = -2
```

## Betting Ramp

```text
true count >= -99: bet 5
true count >= 1: bet 10
true count >= 2: bet 20
```

## Evidence

- Simulated rounds: `1000000`
- Simulated EV per hand: `0.024435`
- 95% lower profit bound per session: `10.82`
- Certification target checked: `bounded-no-split-redouble-player`
- Certification complete: `yes`
- Certification lower bound: `-0.086015`
- Certified positive: `no`

## Beginner Translation

The simulation says this count made money over the tested rounds. The certification check is stricter: it tries to prove the result on exact shoe-composition slices. Right now the certification lower bound is not positive, so the strategy is supported by simulation but not proven positive.

## Next Step

Keep promoting candidates through deeper certification slices and replace the bounded EV target with fuller exact split-aware player EV before calling any strategy proven.
