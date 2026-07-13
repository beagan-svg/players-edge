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
CountBasis = str


def _rule_matches(direction: str, threshold: int, true_count_value: int) -> bool:
    return true_count_value >= threshold if direction == "ge" else true_count_value < threshold


def _index_sheet_is_unambiguous(index_sheet: dict[str, int], minimum_true_count: int, maximum_true_count: int) -> bool:
    rule_by_state: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for key, threshold in index_sheet.items():
        state, action, direction = key.rsplit(":", 2)
        rule_by_state[state].append((threshold, action, direction))
    for rule_list in rule_by_state.values():
        for true_count_value in range(minimum_true_count - 1, maximum_true_count + 2):
            matched_rule_list = [
                rule
                for rule in rule_list
                if _rule_matches(rule[2], rule[0], true_count_value)
            ]
            ge_rules = [rule for rule in matched_rule_list if rule[2] == "ge"]
            lt_rules = [rule for rule in matched_rule_list if rule[2] == "lt"]
            best_rule_list: list[tuple[int, str, str]] = []
            if ge_rules:
                threshold = max(rule[0] for rule in ge_rules)
                best_rule_list.extend(rule for rule in ge_rules if rule[0] == threshold)
            if lt_rules:
                threshold = min(rule[0] for rule in lt_rules)
                best_rule_list.extend(rule for rule in lt_rules if rule[0] == threshold)
            if len({rule[1] for rule in best_rule_list}) > 1:
                return False
    return True


def selected_index_sheet(
    result_list: list[dict],
    minimum_lower_95: float,
    maximum_rules: int,
    minimum_true_count: int,
    maximum_true_count: int,
) -> dict[str, int]:
    if maximum_rules < 1:
        raise ValueError("maximum_rules must be positive")
    index_sheet: dict[str, int] = {}
    for result in result_list:
        if result["lower_95"] < minimum_lower_95:
            continue
        trial_sheet = {**index_sheet, result["index_key"]: result["threshold"]}
        if not _index_sheet_is_unambiguous(trial_sheet, minimum_true_count, maximum_true_count):
            continue
        index_sheet = trial_sheet
        if len(index_sheet) >= maximum_rules:
            break
    return index_sheet


def write_candidate_file(
    path: str,
    count_system: CountSystem,
    base_candidate: StrategyCandidate,
    index_sheet: dict[str, int],
    candidate_name: str,
) -> None:
    payload = {
        "candidate": {
            "name": candidate_name,
            "bet_by_true_count": [list(item) for item in base_candidate.bet_by_true_count],
            "index_by_key": index_sheet,
            "insurance_true_count": base_candidate.insurance_true_count,
        },
        "count_system": {
            "name": count_system.name,
            "tags": count_system.tags,
            "tag_offset_mode": count_system.tag_offset_mode,
            "initial_running_count": count_system.initial_running_count,
        },
    }
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _initial_state(card_list: list[CardLike], dealer_upcard: CardLike, can_split: bool) -> str:
    rank_list = [card_rank(card) for card in card_list]
    dealer_value = VALUE_BY_RANK[card_rank(dealer_upcard)]
    if can_split:
        return f"pair-{rank_list[0]}-vs-{dealer_value}"
    total, is_soft = hand_value(card_list)
    return f"{'soft' if is_soft else 'hard'}-{total}-vs-{dealer_value}"


def _count_state_after_player_hand(
    round_start_count_state: dict[str, float],
    card_list: list[CardLike],
    count_system: CountSystem,
) -> dict[str, float]:
    count_state = dict(round_start_count_state)
    for card in card_list:
        rank = card_rank(card)
        count_state["running_count"] += count_system.tags[rank] - count_system.tag_offset
        count_state["cards_seen"] += 1
        count_state["cards_dealt"] += 1
    return count_state


def _index_true_count(
    basis: CountBasis,
    live_count_state: dict[str, float],
    round_start_count_state: dict[str, float],
    card_list: list[CardLike],
    config: GameConfig,
    count_system: CountSystem,
) -> int:
    if basis == "live":
        return true_count(live_count_state, config)
    if basis == "walker":
        return true_count(_count_state_after_player_hand(round_start_count_state, card_list, count_system), config)
    raise ValueError("count basis must be live or walker")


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


def simulate_index_session(task: tuple[GameConfig, CountSystem, StrategyCandidate, int, int, int, int, CountBasis]) -> dict[BucketKey, tuple[int, float]]:
    config, count_system, candidate, rounds, seed, minimum_true_count, maximum_true_count, count_basis = task
    import random

    random_source = random.Random(seed)
    shoe_list, count_state = fresh_shoe(config, random_source, count_system)
    cut_card_position = int(config.deck_count * 48 * (1 - config.penetration))
    bucket: dict[BucketKey, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for _ in range(rounds):
        if len(shoe_list) <= cut_card_position:
            shoe_list, count_state = fresh_shoe(config, random_source, count_system)
        round_start_count_state = dict(count_state)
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

        if participating and not (peek_applies and dealer_blackjack):
            primary = initial_hands[0]
            decision_count = _index_true_count(
                count_basis,
                count_state,
                round_start_count_state,
                primary.card_list,
                config,
                count_system,
            )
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
    count_basis: CountBasis = "live",
) -> list[dict]:
    task_list = [
        (
            config,
            count_system,
            candidate,
            rounds,
            seed + index * 10_003,
            minimum_true_count,
            maximum_true_count,
            count_basis,
        )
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
    parser.add_argument("--minimum-lower-95", type=float, default=0.0)
    parser.add_argument("--maximum-rules", type=int, default=80)
    parser.add_argument("--count-basis", choices=["live", "walker"], default="live")
    parser.add_argument("--candidate-name", default="optimized-index-sheet")
    parser.add_argument("--candidate-output-json")
    parser.add_argument("--true-count-rounding", choices=["floor", "truncate", "nearest"], default="floor")
    parser.add_argument("--no-bonus-after-split", action="store_true")
    parser.add_argument("--stand-soft-17", action="store_true")
    parser.add_argument("--no-peek", action="store_true")
    parser.add_argument("--no-double-after-split", action="store_true")
    parser.add_argument("--no-redouble", action="store_true")
    parser.add_argument("--no-rescue", action="store_true")
    parser.add_argument("--no-initial-surrender", action="store_true")
    parser.add_argument("--max-split-hands", type=int, default=4)
    parser.add_argument("--max-double-count", type=int, default=3)
    parser.add_argument("--output-json")
    argument = parser.parse_args()
    if argument.rounds < 1 or argument.sessions < 2 or argument.workers < 1:
        raise ValueError("rounds/workers must be positive and sessions must be at least two")
    config = GameConfig(
        dealer_hits_soft_17=not argument.stand_soft_17,
        dealer_peeks=not argument.no_peek,
        double_after_split=not argument.no_double_after_split,
        redouble_allowed=not argument.no_redouble,
        double_down_rescue=not argument.no_rescue,
        initial_surrender_allowed=not argument.no_initial_surrender,
        max_split_hands=argument.max_split_hands,
        max_double_count=argument.max_double_count,
        bonus_after_split=not argument.no_bonus_after_split,
        true_count_rounding=argument.true_count_rounding,
    )
    full_candidate = candidate_from_file(argument.candidate_file, argument.candidate_rank)
    candidate = replace(full_candidate, index_by_key={}, insurance_true_count=None)
    count_system = count_system_from_file(argument.candidate_file, argument.candidate_rank)
    result_list = solve_indices(
        config, count_system, candidate, argument.rounds, argument.sessions, argument.seed,
        argument.workers, argument.minimum_true_count, argument.maximum_true_count,
        argument.minimum_occurrences,
        argument.count_basis,
    )
    print("rank,index_key,threshold,occurrences,delta_ev_per_round,standard_error,lower_95,upper_95")
    for rank, result in enumerate(result_list[:30], start=1):
        print(f"{rank},{result['index_key']},{result['threshold']},{result['occurrences']},"
              f"{result['delta_ev_per_round']:.8f},{result['standard_error']:.8f},"
              f"{result['lower_95']:.8f},{result['upper_95']:.8f}")
    index_sheet = selected_index_sheet(
        result_list,
        argument.minimum_lower_95,
        argument.maximum_rules,
        argument.minimum_true_count,
        argument.maximum_true_count,
    )
    print(f"selected_index_count={len(index_sheet)}")
    if argument.candidate_output_json:
        write_candidate_file(argument.candidate_output_json, count_system, full_candidate, index_sheet, argument.candidate_name)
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
            "count_basis": argument.count_basis,
            "results": result_list,
            "selected_index_sheet": index_sheet,
        }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
