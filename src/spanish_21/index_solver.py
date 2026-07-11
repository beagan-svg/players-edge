"""Paired finite-shoe initial-action index discovery."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from spanish_21.cli import candidate_from_file, count_system_from_file
from spanish_21.config import CountSystem, GameConfig
from spanish_21.simulator import (
    VALUE_BY_RANK,
    Card,
    CardLike,
    Hand,
    StrategyCandidate,
    basic_action,
    bet_for_count,
    card_rank,
    dealer_blackjack_profit,
    dealer_should_hit,
    draw_card,
    expose_card,
    fresh_shoe,
    hand_value,
    is_blackjack,
    play_hand,
    settle_hand,
    true_count,
)

BucketKey = tuple[str, int, str]


def _initial_state(card_list: list[CardLike], dealer_upcard: CardLike, can_split: bool) -> str:
    rank_list = [card_rank(card) for card in card_list]
    dealer_value = VALUE_BY_RANK[card_rank(dealer_upcard)]
    if can_split:
        return f"pair-{rank_list[0]}-vs-{dealer_value}"
    total, is_soft = hand_value(card_list)
    return f"{'soft' if is_soft else 'hard'}-{total}-vs-{dealer_value}"


def _branch_profit(
    action: str,
    initial_hand_list: list[Hand],
    dealer_upcard: Card,
    dealer_hole_card: Card,
    shoe_list: list[Card],
    count_state: dict[str, float],
    config: GameConfig,
    count_system: CountSystem,
    peek_no_blackjack: bool,
) -> float:
    branch_shoe = list(shoe_list)
    branch_count = dict(count_state)
    copied_hand_list = [Hand(list(hand.card_list), hand.bet) for hand in initial_hand_list]
    primary_bet = copied_hand_list[0].bet
    finished_by_player = [
        play_hand(
            copied_hand_list[0], dealer_upcard, branch_shoe, branch_count,
            config, count_system, None, peek_no_blackjack,
            forced_first_action=action,
        )
    ]
    for hand in copied_hand_list[1:]:
        finished_by_player.append(
            play_hand(hand, dealer_upcard, branch_shoe, branch_count, config, count_system, None, peek_no_blackjack)
        )
    dealer_cards: list[CardLike] = [dealer_upcard, dealer_hole_card]
    expose_card(dealer_hole_card, branch_count, count_system)
    while dealer_should_hit(dealer_cards, config):
        dealer_cards.append(draw_card(branch_shoe, branch_count, count_system))
    if is_blackjack(dealer_cards):
        profit = dealer_blackjack_profit(finished_by_player[0], primary_bet, config)
    else:
        profit = sum(settle_hand(hand, dealer_cards, config) for hand in finished_by_player[0])
    return profit


def simulate_index_session(task: tuple[GameConfig, CountSystem, StrategyCandidate, int, int, int, int]) -> dict[BucketKey, tuple[int, float]]:
    config, count_system, candidate, rounds, seed, minimum_true_count, maximum_true_count = task
    import random

    random_source = random.Random(seed)
    shoe_list, count_state = fresh_shoe(config, random_source, count_system)
    cut_card_position = int(config.deck_count * 48 * (1 - config.penetration))
    bucket: dict[BucketKey, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for _ in range(rounds):
        if len(shoe_list) <= cut_card_position:
            shoe_list, count_state = fresh_shoe(config, random_source, count_system)
        current_count = true_count(count_state, config)
        participating = bet_for_count(candidate, current_count, config) > 0
        active_players = config.player_count if participating else max(0, config.player_count - 1)
        initial_hands = [Hand([draw_card(shoe_list, count_state, count_system)], float(
            bet_for_count(candidate, current_count, config) if participating and index == 0 else config.min_bet
        )) for index in range(active_players)]
        dealer_upcard = draw_card(shoe_list, count_state, count_system)
        for hand in initial_hands:
            hand.card_list.append(draw_card(shoe_list, count_state, count_system))
        dealer_hole = draw_card(shoe_list, count_state, count_system, visible=False)
        dealer_blackjack = is_blackjack([dealer_upcard, dealer_hole])
        peek_applies = config.dealer_peeks and card_rank(dealer_upcard) in {"A", "J", "Q", "K"}
        peek_no_blackjack = peek_applies and not dealer_blackjack

        decision_count = true_count(count_state, config)
        if participating and not (peek_applies and dealer_blackjack):
            primary = initial_hands[0]
            total, _ = hand_value(primary.card_list)
            rank_list = [card_rank(card) for card in primary.card_list]
            can_split = len(rank_list) == 2 and VALUE_BY_RANK[rank_list[0]] == VALUE_BY_RANK[rank_list[1]] and config.max_split_hands > 1
            can_double = config.max_double_count > 0
            can_surrender = config.initial_surrender_allowed
            if total < 21 and minimum_true_count <= decision_count <= maximum_true_count:
                base = basic_action(primary.card_list, dealer_upcard, can_split, can_double, config, peek_no_blackjack)
                legal_actions = {"hit", "stand", "double"}
                if can_surrender:
                    legal_actions.add("surrender")
                if can_split:
                    legal_actions.add("split")
                state = _initial_state(primary.card_list, dealer_upcard, can_split)
                action_profit = {
                    action: _branch_profit(
                        action, initial_hands, dealer_upcard, dealer_hole, shoe_list, count_state,
                        config, count_system, peek_no_blackjack,
                    )
                    for action in legal_actions
                }
                base_profit = action_profit[base]
                for action, profit in action_profit.items():
                    if action == base:
                        continue
                    record = bucket[(state, decision_count, action)]
                    record[0] += 1
                    record[1] += profit - base_profit

        if peek_applies and dealer_blackjack:
            expose_card(dealer_hole, count_state, count_system)
            continue
        for hand in initial_hands:
            play_hand(hand, dealer_upcard, shoe_list, count_state, config, count_system, None, peek_no_blackjack)
        dealer_cards: list[CardLike] = [dealer_upcard, dealer_hole]
        expose_card(dealer_hole, count_state, count_system)
        while dealer_should_hit(dealer_cards, config):
            dealer_cards.append(draw_card(shoe_list, count_state, count_system))
    return {key: (int(value[0]), value[1]) for key, value in bucket.items()}


def solve_indices(
    config: GameConfig,
    count_system: CountSystem,
    candidate: StrategyCandidate,
    rounds: int,
    sessions: int,
    seed: int,
    workers: int,
    minimum_true_count: int,
    maximum_true_count: int,
    minimum_occurrences: int,
) -> list[dict]:
    task_list = [
        (config, count_system, candidate, rounds, seed + index * 10_003, minimum_true_count, maximum_true_count)
        for index in range(sessions)
    ]
    if workers == 1:
        session_list = [simulate_index_session(task) for task in task_list]
    else:  # pragma: no cover - real-CLI multiprocessing path, not unit tested
        with ProcessPoolExecutor(max_workers=workers) as executor:
            session_list = list(executor.map(simulate_index_session, task_list))
    state_action_set = {(state, action) for session in session_list for state, _, action in session}
    result_list = []
    for state, action in sorted(state_action_set):
        for direction in ("ge", "lt"):
            for threshold in range(minimum_true_count, maximum_true_count + 1):
                session_delta_per_round = []
                occurrence_count = 0
                for session in session_list:
                    total_delta = 0.0
                    for (record_state, record_count, record_action), (count, delta) in session.items():
                        if record_state != state or record_action != action:
                            continue
                        selected = record_count >= threshold if direction == "ge" else record_count < threshold
                        if selected:
                            occurrence_count += count
                            total_delta += delta
                    session_delta_per_round.append(total_delta / rounds)
                if occurrence_count < minimum_occurrences:
                    continue
                mean = statistics.mean(session_delta_per_round)
                standard_error = statistics.stdev(session_delta_per_round) / sessions ** 0.5 if sessions > 1 else 0.0
                result_list.append({
                    "index_key": f"{state}:{action}:{direction}",
                    "threshold": threshold,
                    "occurrences": occurrence_count,
                    "delta_ev_per_round": mean,
                    "standard_error": standard_error,
                    "lower_95": mean - 1.96 * standard_error,
                    "upper_95": mean + 1.96 * standard_error,
                })
    return sorted(result_list, key=lambda result: (result["lower_95"], result["delta_ev_per_round"]), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Paired finite-shoe initial-action index solver")
    parser.add_argument("--candidate-file", required=True)
    parser.add_argument("--candidate-rank", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=100_000)
    parser.add_argument("--sessions", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--minimum-true-count", type=int, default=-6)
    parser.add_argument("--maximum-true-count", type=int, default=8)
    parser.add_argument("--minimum-occurrences", type=int, default=200)
    parser.add_argument("--output-json")
    argument = parser.parse_args()
    if argument.rounds < 1 or argument.sessions < 2 or argument.workers < 1:
        raise ValueError("rounds/workers must be positive and sessions must be at least two")
    config = GameConfig()
    full_candidate = candidate_from_file(argument.candidate_file, argument.candidate_rank)
    candidate = replace(full_candidate, index_by_key={}, insurance_true_count=None)
    count_system = count_system_from_file(argument.candidate_file, argument.candidate_rank)
    result_list = solve_indices(
        config, count_system, candidate, argument.rounds, argument.sessions, argument.seed,
        argument.workers, argument.minimum_true_count, argument.maximum_true_count,
        argument.minimum_occurrences,
    )
    print("rank,index_key,threshold,occurrences,delta_ev_per_round,standard_error,lower_95,upper_95")
    for rank, result in enumerate(result_list[:30], start=1):
        print(f"{rank},{result['index_key']},{result['threshold']},{result['occurrences']},"
              f"{result['delta_ev_per_round']:.8f},{result['standard_error']:.8f},"
              f"{result['lower_95']:.8f},{result['upper_95']:.8f}")
    if argument.output_json:
        Path(argument.output_json).write_text(json.dumps({
            "game_config": asdict(config),
            "count_system": {"name": count_system.name, "tags": count_system.tags},
            "candidate": {
                "name": candidate.name,
                "bet_by_true_count": candidate.bet_by_true_count,
                "index_by_key": candidate.index_by_key,
            },
            "rounds_per_session": argument.rounds,
            "sessions": argument.sessions,
            "seed": argument.seed,
            "results": result_list,
        }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
