"""Command-line interface and JSON reporting."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from dataclasses import asdict, replace
from pathlib import Path

from spanish_21 import candidates
from spanish_21.candidates import bet_only_candidate_list, broad_index_candidate_list, fallback_count_system_list
from spanish_21.config import (
    ACE_HEAVY_COUNT_TAGS,
    ACE_NEUTRAL_COUNT_TAGS,
    HI_LO_COUNT_TAGS,
    INVERSE_STARTING_COUNT_TAGS,
    LOW_CARD_HEAVY_COUNT_TAGS,
    CountSystem,
    GameConfig,
    SearchConfig,
)
from spanish_21.search import (
    CountSearchStage,
    exhaustive_count_sweep,
    search_strategies,
    staged_comprehensive_index_sweep,
    staged_count_sweep,
    staged_exhaustive_count_sweep,
    staged_index_sweep,
    staged_joint_count_search,
    staged_search,
    validate_candidate,
)


def candidate_to_dict(candidate) -> dict:
    return {
        "name": candidate.name,
        "bet_by_true_count": [list(item) for item in candidate.bet_by_true_count],
        "index_by_key": candidate.index_by_key,
        "insurance_true_count": candidate.insurance_true_count,
    }


def count_system_to_dict(count_system: CountSystem) -> dict:
    return {
        "name": count_system.name,
        "tags": count_system.tags,
        "tag_offset_mode": count_system.tag_offset_mode,
        "initial_running_count": count_system.initial_running_count,
    }


def _saved_result_payload(payload: dict, candidate_rank: int) -> dict:
    if candidate_rank < 1:
        raise ValueError("candidate rank must be positive")
    if "results" not in payload:
        if candidate_rank != 1:
            raise ValueError("standalone candidate files contain only rank 1")
        return payload
    if candidate_rank > len(payload["results"]):
        raise ValueError(f"candidate rank {candidate_rank} exceeds {len(payload['results'])} saved results")
    return payload["results"][candidate_rank - 1]


def _candidate_payload(saved_payload: dict) -> dict:
    if "score" in saved_payload:
        return saved_payload["score"]["candidate"]
    return saved_payload.get("candidate", saved_payload)


def candidate_from_file(path: str, candidate_rank: int = 1):
    from spanish_21.simulator import StrategyCandidate

    payload = json.loads(Path(path).read_text())
    candidate_payload = _candidate_payload(_saved_result_payload(payload, candidate_rank))
    return StrategyCandidate(
        candidate_payload["name"],
        tuple(tuple(item) for item in candidate_payload["bet_by_true_count"]),
        dict(candidate_payload.get("index_by_key", {})),
        candidate_payload.get("insurance_true_count"),
    )


def count_system_from_file(path: str, candidate_rank: int = 1) -> CountSystem:
    """Restore the count associated with a saved result, or use the default."""
    payload = json.loads(Path(path).read_text())
    result_payload = _saved_result_payload(payload, candidate_rank)
    count_payload = result_payload.get("count_system")
    tags = result_payload.get("tags")
    if tags is None and isinstance(count_payload, dict):
        tags = count_payload.get("tags")
    if tags is None:
        return CountSystem()
    name = count_payload.get("name") if isinstance(count_payload, dict) else count_payload
    tag_offset_mode = count_payload.get("tag_offset_mode", "centered") if isinstance(count_payload, dict) else "centered"
    initial_running_count = count_payload.get("initial_running_count", 0.0) if isinstance(count_payload, dict) else 0.0
    return CountSystem(name or "saved-count", tags, tag_offset_mode, initial_running_count)


def score_to_dict(score) -> dict:
    return {
        "candidate": candidate_to_dict(score.candidate),
        "average_profit": score.average_profit,
        "positive_session_rate": score.positive_session_rate,
        "standard_deviation": score.standard_deviation,
        "variance": score.variance,
        "standard_error": score.standard_error,
        "lower_95": score.lower_95,
        "ruin_rate": score.ruin_rate,
        "average_maximum_drawdown": score.average_maximum_drawdown,
        "worst_maximum_drawdown": score.worst_maximum_drawdown,
        "loss_25_percent_rate": score.bankroll_loss_rate(0.25),
        "loss_50_percent_rate": score.bankroll_loss_rate(0.50),
        "final_bankroll_percentiles": {
            "p05": score.final_bankroll_percentile(5),
            "p50": score.final_bankroll_percentile(50),
            "p95": score.final_bankroll_percentile(95),
        },
        "session_results": [asdict(result) for result in score.session_result_list],
    }


def count_score_to_dict(count_result) -> dict:
    return {
        "index": count_result.index,
        "count_system": count_system_to_dict(count_result.count_system),
        "score": score_to_dict(count_result.score),
    }


def paired_delta_summary(score, baseline_score) -> dict[str, float]:
    """Summarize paired session differences produced from common random seeds."""
    delta_list = [
        profit - baseline_profit
        for profit, baseline_profit in zip(score.session_profit_list, baseline_score.session_profit_list, strict=False)
    ]
    average = statistics.mean(delta_list) if delta_list else 0.0
    standard_error = statistics.stdev(delta_list) / len(delta_list) ** 0.5 if len(delta_list) > 1 else 0.0
    return {
        "average": average,
        "standard_error": standard_error,
        "lower_95": average - 1.96 * standard_error,
        "upper_95": average + 1.96 * standard_error,
    }


def write_output_json(path: str | None, game_config: GameConfig, search_config: SearchConfig, result_list: list[dict]) -> None:
    if path is None:
        return
    payload = {
        "game_config": asdict(game_config),
        "search_config": asdict(search_config),
        "results": result_list,
    }
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=10_000)
    parser.add_argument("--sessions", type=int, default=12)
    parser.add_argument("--final-rounds", type=int, default=100_000)
    parser.add_argument("--finalists", type=int, default=12)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--players", type=int, default=3)
    parser.add_argument("--decks", type=int, default=5)
    parser.add_argument("--bankroll", type=int, default=500)
    parser.add_argument("--min-bet", type=int, default=5)
    parser.add_argument("--max-bet", type=int, default=20)
    parser.add_argument("--penetration", type=float, default=0.75)
    parser.add_argument("--true-count-rounding", choices=["floor", "truncate", "nearest"], default="floor")
    parser.add_argument("--strategy-ev-model", choices=["infinite", "finite"], default="infinite")
    parser.add_argument("--finite-ev-max-cards", type=int, default=96)
    parser.add_argument("--split-dealer-model", choices=["exact", "infinite"], default="exact")
    parser.add_argument("--finite-split-max-cards", type=int, default=96)
    parser.add_argument("--stand-soft-17", action="store_true")
    parser.add_argument("--no-peek", action="store_true")
    parser.add_argument("--no-double-after-split", action="store_true")
    parser.add_argument("--no-redouble", action="store_true")
    parser.add_argument("--no-rescue", action="store_true")
    parser.add_argument("--no-initial-surrender", action="store_true")
    parser.add_argument("--max-split-hands", type=int, default=4)
    parser.add_argument("--max-double-count", type=int, default=3)
    parser.add_argument("--no-bonus-after-split", action="store_true")
    parser.add_argument("--full-no-peek-loss", action="store_true")
    parser.add_argument("--enforce-bankroll", action="store_true")
    parser.add_argument("--burn-cards", type=int, default=1)
    parser.add_argument("--burn-cards-visible", action="store_true")
    parser.add_argument("--basic-strategy-table")
    parser.add_argument("--all-counts", action="store_true")
    parser.add_argument(
        "--count-system",
        choices=["starting", "hi-lo", "ace-neutral", "ace-heavy", "low-card-heavy", "inverse"],
        default="starting",
    )
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--bet-only", action="store_true")
    parser.add_argument("--index-sweep", action="store_true")
    parser.add_argument("--staged-index-sweep", action="store_true")
    parser.add_argument("--staged-comprehensive-index-sweep", action="store_true")
    parser.add_argument("--staged-count-sweep", action="store_true")
    parser.add_argument("--staged-joint-count-sweep", action="store_true")
    parser.add_argument("--exhaustive-count-sweep", action="store_true")
    parser.add_argument("--staged-exhaustive-count-sweep", action="store_true")
    parser.add_argument(
        "--exhaustive-candidate",
        choices=[
            "play-all",
            "play-all-tc2-ramp",
            "wong-tc1-ramp",
            "wong-tc1-max",
            "wong-tc2-ramp",
            "wong-tc3-max",
        ],
        default="play-all",
    )
    parser.add_argument("--exhaustive-min-tag", type=int, default=-3)
    parser.add_argument("--exhaustive-max-tag", type=int, default=3)
    parser.add_argument("--exhaustive-top-count", type=int, default=20)
    parser.add_argument("--exhaustive-print-count", type=int, default=20)
    parser.add_argument("--exhaustive-checkpoint")
    parser.add_argument("--top-snapshot")
    parser.add_argument("--top-snapshot-interval", type=int, default=0)
    parser.add_argument("--resume-exhaustive", action="store_true")
    parser.add_argument("--stage-rounds", type=int, nargs="+", default=[1_000, 10_000, 150_000])
    parser.add_argument("--stage-sessions", type=int, nargs="+", default=[1, 1, 1])
    parser.add_argument("--stage-keep-counts", type=int, nargs="+", default=[10_000, 500, 40])
    parser.add_argument("--stage-checkpoint-dir", default="results/staged-count-search")
    parser.add_argument("--max-count-systems", type=int)
    parser.add_argument("--sample-count-systems", type=int)
    parser.add_argument("--sample-seed", type=int)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--progress-interval", type=int, default=1000)
    parser.add_argument("--task-batch-size", type=int, default=0)
    parser.add_argument("--process-chunksize", type=int, default=1)
    parser.add_argument("--allow-short-exhaustive", action="store_true")
    parser.add_argument("--compare-spread-only", action="store_true")
    parser.add_argument("--compare-index-components", action="store_true")
    parser.add_argument("--candidate-file")
    parser.add_argument("--candidate-rank", type=int, default=1)
    parser.add_argument("--count-from-file", metavar="PATH",
                        help="Load the count system from a saved search result and use it for staged sweeps.")
    parser.add_argument("--output-json")
    parser.add_argument("--compare-rules", action="store_true")
    argument = parser.parse_args()
    if (argument.compare_spread_only or argument.compare_index_components) and not argument.candidate_file:
        raise ValueError("--compare-spread-only and --compare-index-components require --candidate-file")
    if argument.exhaustive_print_count < 0:
        raise ValueError("--exhaustive-print-count cannot be negative")
    if argument.top_snapshot_interval < 0:
        raise ValueError("--top-snapshot-interval cannot be negative")

    worker_count = os.cpu_count() or 1
    if argument.workers != 0:
        worker_count = argument.workers

    game_config = GameConfig(
        deck_count=argument.decks,
        player_count=argument.players,
        starting_bankroll=argument.bankroll,
        min_bet=argument.min_bet,
        max_bet=argument.max_bet,
        dealer_hits_soft_17=not argument.stand_soft_17,
        dealer_peeks=not argument.no_peek,
        double_after_split=not argument.no_double_after_split,
        redouble_allowed=not argument.no_redouble,
        double_down_rescue=not argument.no_rescue,
        initial_surrender_allowed=not argument.no_initial_surrender,
        penetration=argument.penetration,
        true_count_rounding=argument.true_count_rounding,
        max_split_hands=argument.max_split_hands,
        max_double_count=argument.max_double_count,
        bonus_after_split=not argument.no_bonus_after_split,
        dealer_blackjack_original_bets_only=not argument.full_no_peek_loss,
        enforce_bankroll=argument.enforce_bankroll,
        burn_card_count=argument.burn_cards,
        burn_cards_visible=argument.burn_cards_visible,
        basic_strategy_table_path=argument.basic_strategy_table,
        strategy_ev_model=argument.strategy_ev_model,
        finite_ev_max_cards_remaining=argument.finite_ev_max_cards,
        split_dealer_model=argument.split_dealer_model,
        finite_split_max_cards_remaining=argument.finite_split_max_cards,
    )
    search_config = SearchConfig(
        rounds=argument.rounds,
        sessions_per_candidate=argument.sessions,
        worker_count=worker_count,
        seed=argument.seed,
        final_rounds=argument.final_rounds,
        finalist_count=argument.finalists,
    )
    count_system_by_name = {
        "starting": CountSystem(),
        "hi-lo": CountSystem("hi-lo-spanish", HI_LO_COUNT_TAGS),
        "ace-neutral": CountSystem("ace-neutral-spanish", ACE_NEUTRAL_COUNT_TAGS),
        "ace-heavy": CountSystem("ace-heavy-spanish", ACE_HEAVY_COUNT_TAGS),
        "low-card-heavy": CountSystem("low-card-heavy-spanish", LOW_CARD_HEAVY_COUNT_TAGS),
        "inverse": CountSystem("inverse-starting-count", INVERSE_STARTING_COUNT_TAGS),
    }
    if argument.count_from_file:
        count_system_list = [count_system_from_file(argument.count_from_file, argument.candidate_rank)]
    elif argument.all_counts:
        count_system_list = fallback_count_system_list()
    else:
        count_system_list = [count_system_by_name[argument.count_system]]
    print(f"game_config={json.dumps(asdict(game_config), sort_keys=True)}")
    print(f"search_config={json.dumps(asdict(search_config), sort_keys=True)}")
    if not game_config.enforce_bankroll:
        print("risk_note=ruin and bankroll-loss rates require --enforce-bankroll; drawdowns still describe round-end profit paths")

    if argument.staged_exhaustive_count_sweep:
        stage_lengths = {len(argument.stage_rounds), len(argument.stage_sessions), len(argument.stage_keep_counts)}
        if len(stage_lengths) != 1:
            raise ValueError("--stage-rounds, --stage-sessions, and --stage-keep-counts must have equal lengths")
        candidate = candidates.exhaustive_candidate_by_name(argument.exhaustive_candidate)
        stage_list = [
            CountSearchStage(
                f"stage-{index}",
                rounds,
                sessions,
                keep_count,
                seed_offset=(index - 1) * 1_000_000,
            )
            for index, (rounds, sessions, keep_count) in enumerate(
                zip(argument.stage_rounds, argument.stage_sessions, argument.stage_keep_counts, strict=True),
                start=1,
            )
        ]
        total_count_systems = candidates.exhaustive_count_system_count(
            argument.exhaustive_min_tag,
            argument.exhaustive_max_tag,
        )
        print(f"exhaustive_count_systems={total_count_systems}")
        if argument.sample_count_systems:
            print(f"sample_count_systems={argument.sample_count_systems}")
            print(f"sample_seed={argument.sample_seed if argument.sample_seed is not None else search_config.seed}")
        print(f"shard_index={argument.shard_index}")
        print(f"shard_count={argument.shard_count}")
        print(f"candidate={candidate_to_dict(candidate)}")
        print("stage,name,rounds,sessions,keep_count")
        for stage_index, stage in enumerate(stage_list, start=1):
            print(f"{stage_index},{stage.name},{stage.rounds},{stage.sessions},{stage.keep_count}")
        stage_result_list = staged_exhaustive_count_sweep(
            game_config,
            search_config,
            candidate,
            stage_list,
            argument.exhaustive_min_tag,
            argument.exhaustive_max_tag,
            argument.stage_checkpoint_dir,
            argument.max_count_systems,
            argument.shard_index,
            argument.shard_count,
            argument.progress_interval,
            argument.task_batch_size,
            argument.process_chunksize,
            argument.sample_count_systems,
            argument.sample_seed,
        )
        final_stage = stage_result_list[-1]
        print("rank,index,count_system,average_profit,ev_per_round,lower_95,standard_error,positive_session_rate,tags,session_profits")
        final_result_list = final_stage.result_list[:argument.exhaustive_print_count]
        for rank, count_result in enumerate(final_result_list, start=1):
            score = count_result.score
            print(
                f"{rank},{count_result.index},{count_result.count_system.name},{score.average_profit:.2f},"
                f"{score.average_profit / final_stage.stage.rounds:.6f},"
                f"{score.lower_95:.2f},"
                f"{score.standard_error:.2f},"
                f"{score.positive_session_rate:.2%},"
                f"{count_result.count_system.tags},"
                f"{score.session_profit_list}"
            )
        write_output_json(argument.output_json, game_config, search_config, [
            {
                "stage": asdict(stage_result.stage),
                "results": [count_score_to_dict(count_result) for count_result in stage_result.result_list],
            }
            for stage_result in stage_result_list
        ])
        return

    if argument.exhaustive_count_sweep:
        total_rounds_per_count = search_config.rounds * search_config.sessions_per_candidate
        if total_rounds_per_count < 150_000 and not argument.allow_short_exhaustive:
            raise ValueError(
                "--exhaustive-count-sweep requires at least 150000 total rounds per count "
                "(--rounds * --sessions), or pass --allow-short-exhaustive for a dry run"
            )
        candidate = candidates.exhaustive_candidate_by_name(argument.exhaustive_candidate)
        total_count_systems = candidates.exhaustive_count_system_count(
            argument.exhaustive_min_tag,
            argument.exhaustive_max_tag,
        )
        print(f"exhaustive_count_systems={total_count_systems}")
        if argument.sample_count_systems:
            print(f"sample_count_systems={argument.sample_count_systems}")
            print(f"sample_seed={argument.sample_seed if argument.sample_seed is not None else search_config.seed}")
        print(f"shard_index={argument.shard_index}")
        print(f"shard_count={argument.shard_count}")
        print(f"rounds_per_count={total_rounds_per_count}")
        print(f"candidate={candidate_to_dict(candidate)}")
        result_list = exhaustive_count_sweep(
            game_config,
            search_config,
            candidate,
            argument.exhaustive_min_tag,
            argument.exhaustive_max_tag,
            argument.exhaustive_top_count,
            argument.exhaustive_checkpoint,
            argument.resume_exhaustive,
            argument.max_count_systems,
            argument.shard_index,
            argument.shard_count,
            argument.progress_interval,
            argument.task_batch_size,
            argument.process_chunksize,
            argument.top_snapshot,
            argument.top_snapshot_interval,
            argument.sample_count_systems,
            argument.sample_seed,
        )
        print("rank,index,count_system,average_profit,ev_per_round,lower_95,standard_error,positive_session_rate,tags,session_profits")
        printed_result_list = result_list[:argument.exhaustive_print_count]
        for rank, count_result in enumerate(printed_result_list, start=1):
            score = count_result.score
            print(
                f"{rank},{count_result.index},{count_result.count_system.name},{score.average_profit:.2f},"
                f"{score.average_profit / search_config.rounds:.6f},"
                f"{score.lower_95:.2f},"
                f"{score.standard_error:.2f},"
                f"{score.positive_session_rate:.2%},"
                f"{count_result.count_system.tags},"
                f"{score.session_profit_list}"
            )
        write_output_json(argument.output_json, game_config, search_config, [
            count_score_to_dict(count_result)
            for count_result in result_list
        ])
        return

    if argument.compare_rules:
        if not argument.candidate_file:
            raise ValueError("--compare-rules requires --candidate-file")
        candidate = candidate_from_file(argument.candidate_file, argument.candidate_rank)
        candidate_count_system = count_system_from_file(argument.candidate_file, argument.candidate_rank)
        rule_variant_list = [
            ("configured-baseline", game_config),
            ("stand-soft-17", replace(game_config, dealer_hits_soft_17=False)),
            ("no-peek-obo", replace(game_config, dealer_peeks=False, dealer_blackjack_original_bets_only=True)),
            ("no-peek-full-loss", replace(game_config, dealer_peeks=False, dealer_blackjack_original_bets_only=False)),
            ("no-redouble", replace(game_config, redouble_allowed=False)),
            ("no-double-after-split", replace(game_config, double_after_split=False)),
            ("no-rescue", replace(game_config, double_down_rescue=False)),
            ("no-split-bonuses", replace(game_config, bonus_after_split=False)),
        ]
        scored_rule_list = [
            (rule_name, rule_config, validate_candidate(rule_config, candidate_count_system, search_config, candidate))
            for rule_name, rule_config in rule_variant_list
        ]
        baseline_score = scored_rule_list[0][2]
        print("rule_variant,average_profit,delta_vs_baseline,delta_standard_error,delta_lower_95,delta_upper_95,ev_per_round,standard_error,ruin_rate,average_drawdown")
        for rule_name, _, score in scored_rule_list:
            delta = paired_delta_summary(score, baseline_score)
            print(
                f"{rule_name},{score.average_profit:.2f},{delta['average']:.2f},"
                f"{delta['standard_error']:.2f},{delta['lower_95']:.2f},{delta['upper_95']:.2f},"
                f"{score.average_profit / argument.rounds:.6f},{score.standard_error:.2f},"
                f"{score.ruin_rate:.2%},{score.average_maximum_drawdown:.2f}"
            )
        write_output_json(argument.output_json, game_config, search_config, [
            {
                "rule_variant": rule_name,
                "game_config": asdict(rule_config),
                "score": score_to_dict(score),
                "paired_delta_vs_baseline": paired_delta_summary(score, baseline_score),
            }
            for rule_name, rule_config, score in scored_rule_list
        ])
        return

    if argument.candidate_file:
        candidate_list = [candidate_from_file(argument.candidate_file, argument.candidate_rank)]
        candidate_count_system = count_system_from_file(argument.candidate_file, argument.candidate_rank)
        if argument.compare_index_components:
            full_candidate = candidate_list[0]
            spread_only_candidate = replace(
                full_candidate,
                name=f"{full_candidate.name}-spread-only",
                index_by_key={},
                insurance_true_count=None,
            )
            single_index_candidate_list = [
                replace(
                    full_candidate,
                    name=f"{full_candidate.name}-only-{key}",
                    index_by_key={key: threshold},
                    insurance_true_count=None,
                )
                for key, threshold in sorted(full_candidate.index_by_key.items())
            ]
            candidate_list = [spread_only_candidate, *single_index_candidate_list, full_candidate]
        elif argument.compare_spread_only:
            full_candidate = candidate_list[0]
            candidate_list.insert(0, replace(
                full_candidate,
                name=f"{full_candidate.name}-spread-only",
                index_by_key={},
                insurance_true_count=None,
            ))
        validation_score_list = []
        for candidate in candidate_list:
            score = validate_candidate(game_config, candidate_count_system, search_config, candidate)
            validation_score_list.append(score)
            print(f"count_system={candidate_count_system.name}")
            print(f"count_tags={candidate_count_system.tags}")
            profit_list = score.session_profit_list
            average_profit = score.average_profit
            standard_deviation = statistics.stdev(profit_list) if len(profit_list) > 1 else 0.0
            standard_error = standard_deviation / len(profit_list) ** 0.5 if profit_list else 0.0
            print(f"candidate={candidate.name}")
            print(f"bet_spread={candidate.bet_by_true_count}")
            print(f"index_sheet={candidate.index_by_key}")
            print(f"insurance_true_count={candidate.insurance_true_count}")
            print(f"sessions={len(profit_list)}")
            print(f"rounds_per_session={argument.rounds}")
            print(f"total_rounds={len(profit_list) * argument.rounds}")
            print(f"average_profit={average_profit:.2f}")
            print(f"ev_per_hand={average_profit / argument.rounds:.6f}")
            print(f"positive_session_rate={score.positive_session_rate:.2%}")
            print(f"standard_deviation={standard_deviation:.2f}")
            print(f"variance={score.variance:.2f}")
            print(f"standard_error={standard_error:.2f}")
            print(f"approx_95_ci_profit=({average_profit - 1.96 * standard_error:.2f}, {average_profit + 1.96 * standard_error:.2f})")
            print(f"min_profit={min(profit_list)}")
            print(f"max_profit={max(profit_list)}")
            print(f"session_profits={profit_list}")
            print(f"ruin_rate={score.ruin_rate:.2%}")
            print(f"average_maximum_drawdown={score.average_maximum_drawdown:.2f}")
            print(f"worst_maximum_drawdown={score.worst_maximum_drawdown:.2f}")
            print(f"loss_25_percent_rate={score.bankroll_loss_rate(0.25):.2%}")
            print(f"loss_50_percent_rate={score.bankroll_loss_rate(0.50):.2%}")
            print(f"final_bankroll_p05={score.final_bankroll_percentile(5):.2f}")
            print(f"final_bankroll_p50={score.final_bankroll_percentile(50):.2f}")
            print(f"final_bankroll_p95={score.final_bankroll_percentile(95):.2f}")
        validation_output_list = [score_to_dict(score) for score in validation_score_list]
        for result in validation_output_list:
            result["count_system"] = candidate_count_system.name
            result["count_system_detail"] = count_system_to_dict(candidate_count_system)
            result["tags"] = candidate_count_system.tags
        if argument.compare_spread_only or argument.compare_index_components:
            for result_index in range(1, len(validation_score_list)):
                index_delta = paired_delta_summary(validation_score_list[result_index], validation_score_list[0])
                candidate_name = validation_score_list[result_index].candidate.name
                print(f"index_delta_vs_spread_only[{candidate_name}]={json.dumps(index_delta, sort_keys=True)}")
                validation_output_list[result_index]["paired_delta_vs_spread_only"] = index_delta
        write_output_json(argument.output_json, game_config, search_config, validation_output_list)
        return

    if argument.staged_count_sweep or argument.staged_joint_count_sweep:
        scored_count_system_list = (
            staged_joint_count_search(game_config, search_config)
            if argument.staged_joint_count_sweep
            else staged_count_sweep(game_config, search_config)
        )
        print("rank,count_system,candidate,average_profit,ev_per_round,positive_session_rate,standard_deviation,ruin_rate,average_drawdown,tags,bet_spread,index_sheet,insurance_true_count,session_profits")
        for rank, (count_system, score) in enumerate(scored_count_system_list[:10], start=1):
            print(
                f"{rank},{count_system.name},{score.candidate.name},{score.average_profit:.2f},"
                f"{score.average_profit / argument.final_rounds:.4f},"
                f"{score.positive_session_rate:.2%},"
                f"{score.standard_deviation:.2f},"
                f"{score.ruin_rate:.2%},"
                f"{score.average_maximum_drawdown:.2f},"
                f"{count_system.tags},"
                f"{score.candidate.bet_by_true_count},"
                f"{score.candidate.index_by_key},"
                f"{score.candidate.insurance_true_count},"
                f"{score.session_profit_list}"
            )
        write_output_json(argument.output_json, game_config, search_config, [
            {"count_system": count_system.name, "tags": count_system.tags, "score": score_to_dict(score)}
            for count_system, score in scored_count_system_list
        ])
        return

    output_result_list: list[dict] = []
    for count_system in count_system_list:
        if argument.staged:
            score_list = staged_search(game_config, count_system, search_config)
            ev_rounds = argument.final_rounds
        elif argument.staged_index_sweep:
            score_list = staged_index_sweep(game_config, count_system, search_config)
            ev_rounds = argument.final_rounds
        elif argument.staged_comprehensive_index_sweep:
            score_list = staged_comprehensive_index_sweep(game_config, count_system, search_config)
            ev_rounds = argument.final_rounds
        elif argument.index_sweep:
            score_list = search_strategies(game_config, count_system, search_config, broad_index_candidate_list())
            ev_rounds = argument.rounds
        elif argument.bet_only:
            score_list = search_strategies(game_config, count_system, search_config, bet_only_candidate_list())
            ev_rounds = argument.rounds
        else:
            score_list = search_strategies(game_config, count_system, search_config)
            ev_rounds = argument.rounds
        print(f"count_system={count_system.name}")
        print("rank,candidate,average_profit,ev_per_round,positive_session_rate,standard_deviation,variance,standard_error,lower_95,ruin_rate,average_completed_rounds,average_drawdown,worst_drawdown,loss_25_rate,loss_50_rate,bankroll_p05,bankroll_p50,bankroll_p95,bet_spread,index_sheet,insurance_true_count,session_profits")
        for rank, score in enumerate(score_list[:10], start=1):
            print(
                f"{rank},{score.candidate.name},{score.average_profit:.2f},"
                f"{score.average_profit / ev_rounds:.4f},"
                f"{score.positive_session_rate:.2%},"
                f"{score.standard_deviation:.2f},"
                f"{score.variance:.2f},"
                f"{score.standard_error:.2f},"
                f"{score.lower_95:.2f},"
                f"{score.ruin_rate:.2%},"
                f"{score.average_completed_rounds:.2f},"
                f"{score.average_maximum_drawdown:.2f},"
                f"{score.worst_maximum_drawdown:.2f},"
                f"{score.bankroll_loss_rate(0.25):.2%},"
                f"{score.bankroll_loss_rate(0.50):.2%},"
                f"{score.final_bankroll_percentile(5):.2f},"
                f"{score.final_bankroll_percentile(50):.2f},"
                f"{score.final_bankroll_percentile(95):.2f},"
                f"{score.candidate.bet_by_true_count},"
                f"{score.candidate.index_by_key},"
                f"{score.candidate.insurance_true_count},"
                f"{score.session_profit_list}"
            )
        output_result_list.extend(
            {"count_system": count_system.name, "tags": count_system.tags, "score": score_to_dict(score)}
            for score in score_list
        )
    write_output_json(argument.output_json, game_config, search_config, output_result_list)


if __name__ == "__main__":
    main()
