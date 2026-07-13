from __future__ import annotations

import argparse
import json
import signal
from dataclasses import asdict
from time import perf_counter

from spanish_21 import simulator
from spanish_21.config import GameConfig


class TimeoutExpired(Exception):
    pass


def _timeout_handler(_signum, _frame) -> None:
    raise TimeoutExpired


def cache_report() -> dict:
    return {
        "split_state_no_bonus": simulator.split_state_ev_finite_no_bonus.cache_info()._asdict(),
        "split_top_no_bonus": simulator.split_ev_finite_no_bonus.cache_info()._asdict(),
        "split_top": simulator.split_ev_finite.cache_info()._asdict(),
        "settle_split_exact": simulator._settle_compact_split_hands_finite.cache_info()._asdict(),
        "settle_split_infinite": simulator._settle_compact_split_hands_infinite.cache_info()._asdict(),
        "dealer_distribution": simulator.dealer_outcome_distribution_finite.cache_info()._asdict(),
        "dealer_tail_state": simulator._dealer_tail_distribution_finite_state.cache_info()._asdict(),
        "rank_probabilities": simulator._rank_probabilities.cache_info()._asdict(),
        "remove_rank": simulator._remove_rank.cache_info()._asdict(),
        "stand_finite": simulator._stand_ev_finite_core.cache_info()._asdict(),
    }


def clear_caches() -> None:
    simulator.split_state_ev_finite_no_bonus.cache_clear()
    simulator.split_ev_finite_no_bonus.cache_clear()
    simulator.split_ev_finite.cache_clear()
    simulator._settle_compact_split_hands_finite.cache_clear()
    simulator._settle_compact_split_hands_infinite.cache_clear()
    simulator.dealer_outcome_distribution_finite.cache_clear()
    simulator._dealer_tail_distribution_finite_state.cache_clear()
    simulator._rank_probabilities.cache_clear()
    simulator._remove_rank.cache_clear()
    simulator._stand_ev_finite_core.cache_clear()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair-rank", default="8")
    parser.add_argument("--dealer", default="6")
    parser.add_argument("--decks", type=int, default=5)
    parser.add_argument("--seconds", type=int, default=30)
    parser.add_argument("--max-split-hands", type=int, default=4)
    parser.add_argument("--max-double-count", type=int, default=3)
    parser.add_argument("--split-dealer-model", choices=["exact", "infinite"], default="exact")
    parser.add_argument("--finite-split-max-cards", type=int, default=96)
    parser.add_argument("--no-double-after-split", action="store_true")
    parser.add_argument("--no-redouble", action="store_true")
    parser.add_argument("--no-rescue", action="store_true")
    argument = parser.parse_args()

    config = GameConfig(
        deck_count=argument.decks,
        bonus_after_split=False,
        max_split_hands=argument.max_split_hands,
        max_double_count=argument.max_double_count,
        double_after_split=not argument.no_double_after_split,
        redouble_allowed=not argument.no_redouble,
        double_down_rescue=not argument.no_rescue,
        split_dealer_model=argument.split_dealer_model,
        finite_split_max_cards_remaining=argument.finite_split_max_cards,
    )
    rank_counts = tuple([argument.decks * 4] * len(simulator.RANK_LIST))
    clear_caches()
    signal.signal(signal.SIGALRM, _timeout_handler)
    signal.alarm(argument.seconds)
    started_at = perf_counter()
    status = "completed"
    value = None
    try:
        value = simulator.split_ev_finite(
            (argument.pair_rank, argument.pair_rank),
            argument.dealer,
            1.0,
            0,
            config,
            rank_counts,
            True,
        )
    except TimeoutExpired:
        status = "timeout"
    finally:
        signal.alarm(0)

    payload = {
        "status": status,
        "elapsed_seconds": perf_counter() - started_at,
        "value": value,
        "config": asdict(config),
        "pair_rank": argument.pair_rank,
        "dealer": argument.dealer,
        "cache": cache_report(),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
