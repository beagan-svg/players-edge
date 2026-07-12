"""Command-line interface and JSON reporting."""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict, replace
from pathlib import Path

from spanish_21.candidates import bet_only_candidate_list, broad_index_candidate_list, fallback_count_system_list
from spanish_21.certification import (
    certification_status_from_file,
    certify_count_strategy,
    certify_true_count_buckets,
    certify_true_count_tail,
    run_bucket_certification_job,
    sample_true_count_tail_ev,
    search_bucket_counts_from_checkpoint,
    true_count_tail_probability_report,
)
from spanish_21.certified_search import (
    certification_aware_search,
    certified_search_status,
    staged_certification_aware_search,
    write_beginner_report,
)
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
from spanish_21.derivation import derive_count_from_exact_standing_eor
from spanish_21.reporting import write_strategy_evidence_report
from spanish_21.search import (
    search_strategies,
    staged_comprehensive_index_sweep,
    staged_count_sweep,
    staged_index_sweep,
    staged_joint_count_search,
    staged_search,
    validate_candidate,
)
from spanish_21.tag_optimizer import brute_force_composition_tag_search, brute_force_eor_tag_search


def candidate_to_dict(candidate) -> dict:
    return {
        "name": candidate.name,
        "bet_by_true_count": [list(item) for item in candidate.bet_by_true_count],
        "index_by_key": candidate.index_by_key,
        "insurance_true_count": candidate.insurance_true_count,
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
    return CountSystem(name or "saved-count", tags)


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
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--players", type=int, default=3)
    parser.add_argument("--decks", type=int, default=5)
    parser.add_argument("--bankroll", type=int, default=500)
    parser.add_argument("--min-bet", type=int, default=5)
    parser.add_argument("--max-bet", type=int, default=20)
    parser.add_argument("--penetration", type=float, default=0.75)
    parser.add_argument("--true-count-rounding", choices=["floor", "truncate", "nearest"], default="floor")
    parser.add_argument("--stand-soft-17", action="store_true")
    parser.add_argument("--no-peek", action="store_true")
    parser.add_argument("--no-double-after-split", action="store_true")
    parser.add_argument("--no-redouble", action="store_true")
    parser.add_argument("--no-redouble-after-split", action="store_true")
    parser.add_argument("--no-rescue", action="store_true")
    parser.add_argument("--no-initial-surrender", action="store_true")
    parser.add_argument("--max-split-hands", type=int, default=4)
    parser.add_argument("--max-double-count", type=int, default=3)
    parser.add_argument("--no-bonus-after-split", action="store_true")
    parser.add_argument("--full-no-peek-loss", action="store_true")
    parser.add_argument("--enforce-bankroll", action="store_true")
    parser.add_argument("--burn-cards", type=int, default=1)
    parser.add_argument("--burn-cards-visible", action="store_true")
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
    parser.add_argument(
        "--derive-count",
        action="store_true",
        help="Derive an exact finite-shoe standing-EOR count proxy and exit.",
    )
    parser.add_argument("--derived-count-level", type=int, default=3)
    parser.add_argument(
        "--optimize-tags",
        action="store_true",
        help="Exhaustively optimize normalized tag vectors against exact standing EOR.",
    )
    parser.add_argument("--tag-target", choices=["eor", "composition"], default="composition")
    parser.add_argument(
        "--composition-ev-target",
        choices=["standing-grid", "bounded-no-split-redouble-player", "bounded-split-redouble-player"],
        default="bounded-no-split-redouble-player",
    )
    parser.add_argument("--tag-level", type=int, default=1)
    parser.add_argument("--composition-samples", type=int, default=80)
    parser.add_argument("--compare-spread-only", action="store_true")
    parser.add_argument("--compare-index-components", action="store_true")
    parser.add_argument(
        "--certify-count",
        action="store_true",
        help="Run exact checkpointed rank-composition certification for a saved candidate.",
    )
    parser.add_argument(
        "--certify-count-buckets",
        action="store_true",
        help="Certify exact true-count EV buckets for a saved or selected count system.",
    )
    parser.add_argument(
        "--certify-count-tail",
        action="store_true",
        help="Certify only states at or above a true-count threshold.",
    )
    parser.add_argument(
        "--count-tail-probabilities",
        action="store_true",
        help="Report exact true-count and tail probabilities for a depth.",
    )
    parser.add_argument(
        "--sample-count-tail",
        action="store_true",
        help="Sample reachable compositions in a true-count tail and evaluate exact composition EV.",
    )
    parser.add_argument(
        "--search-certified-buckets",
        action="store_true",
        help="Search tag systems against an existing true-count bucket checkpoint.",
    )
    parser.add_argument(
        "--run-bucket-certification-job",
        action="store_true",
        help="Run staged bucket certification and tag search until a proof is found or a stage is incomplete.",
    )
    parser.add_argument("--certification-status", help="Summarize a saved certification JSON file and exit.")
    parser.add_argument(
        "--certified-search",
        action="store_true",
        help="Search counts and betting ramps by certification lower bound.",
    )
    parser.add_argument(
        "--certified-search-staged",
        action="store_true",
        help="Promote certification-search finalists through semicolon-separated depth stages.",
    )
    parser.add_argument("--certified-search-status", help="Summarize a saved certified-search JSON file and exit.")
    parser.add_argument("--certified-count-limit", type=int, default=25)
    parser.add_argument("--certified-checkpoint-dir")
    parser.add_argument("--certified-min-expected-bet", type=float, default=1.0)
    parser.add_argument("--report-md")
    parser.add_argument("--evidence-report", action="store_true")
    parser.add_argument("--validated-count-file")
    parser.add_argument("--certification-file")
    parser.add_argument(
        "--certify-depths",
        default="0,1,2",
        help="Comma-separated cards-dealt depths for --certify-count.",
    )
    parser.add_argument(
        "--certify-depth-stages",
        default="0,1;2",
        help="Semicolon-separated depth stages, e.g. 0,1;2,4;8.",
    )
    parser.add_argument("--certify-checkpoint")
    parser.add_argument("--bucket-search-checkpoint")
    parser.add_argument("--bucket-job-checkpoint-dir")
    parser.add_argument("--tail-cards-dealt", type=int)
    parser.add_argument("--tail-threshold", type=int)
    parser.add_argument("--tail-samples", type=int, default=50)
    parser.add_argument("--tail-max-attempts", type=int)
    parser.add_argument("--minimum-tail-probability", type=float, default=0.0)
    parser.add_argument("--certify-max-states", type=int)
    parser.add_argument("--bucket-search-max-counts", type=int)
    parser.add_argument("--certify-max-seconds", type=float)
    parser.add_argument("--certify-state-timeout", type=float)
    parser.add_argument(
        "--certify-ev-bound",
        type=float,
        help="Conservative absolute EV bound per initial unit for incomplete certification intervals.",
    )
    parser.add_argument("--candidate-file")
    parser.add_argument("--candidate-rank", type=int, default=1)
    parser.add_argument("--count-from-file", metavar="PATH",
                        help="Load the count system from a saved search result and use it for staged sweeps.")
    parser.add_argument("--output-json")
    parser.add_argument("--compare-rules", action="store_true")
    argument = parser.parse_args()
    if (argument.compare_spread_only or argument.compare_index_components) and not argument.candidate_file:
        raise ValueError("--compare-spread-only and --compare-index-components require --candidate-file")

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
        redouble_after_split=not argument.no_redouble_after_split,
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
    )
    search_config = SearchConfig(
        rounds=argument.rounds,
        sessions_per_candidate=argument.sessions,
        worker_count=argument.workers,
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

    if argument.derive_count:
        derived = derive_count_from_exact_standing_eor(game_config, argument.derived_count_level)
        payload = derived.as_dict()
        print(json.dumps(payload, indent=2, sort_keys=True))
        if argument.output_json:
            Path(argument.output_json).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return

    if argument.certification_status:
        payload = certification_status_from_file(argument.certification_status)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    if argument.evidence_report:
        if not argument.validated_count_file or not argument.certification_file or not argument.report_md:
            raise ValueError("--evidence-report requires --validated-count-file, --certification-file, and --report-md")
        write_strategy_evidence_report(
            argument.validated_count_file,
            argument.certification_file,
            argument.report_md,
        )
        print(f"wrote_report={argument.report_md}")
        return

    if argument.certified_search_status:
        payload = certified_search_status(argument.certified_search_status)
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    if argument.certified_search_staged:
        depth_stages = tuple(
            tuple(int(item.strip()) for item in stage.split(",") if item.strip())
            for stage in argument.certify_depth_stages.split(";")
            if stage.strip()
        )
        staged_result = staged_certification_aware_search(
            game_config,
            depth_stages,
            ev_target=argument.composition_ev_target,
            count_limit=argument.certified_count_limit,
            finalist_count=argument.finalists,
            checkpoint_dir=argument.certified_checkpoint_dir,
            max_states=argument.certify_max_states,
            ev_bound_per_unit=argument.certify_ev_bound,
            minimum_expected_bet=argument.certified_min_expected_bet,
            max_seconds=argument.certify_max_seconds,
            state_timeout_seconds=argument.certify_state_timeout,
        )
        payload = staged_result.as_dict()
        print(json.dumps(payload, indent=2, sort_keys=True))
        if argument.output_json:
            Path(argument.output_json).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return

    if argument.certified_search:
        depths = tuple(int(item.strip()) for item in argument.certify_depths.split(",") if item.strip())
        search_result = certification_aware_search(
            game_config,
            depths,
            ev_target=argument.composition_ev_target,
            count_limit=argument.certified_count_limit,
            finalist_count=argument.finalists,
            checkpoint_dir=argument.certified_checkpoint_dir,
            max_states=argument.certify_max_states,
            ev_bound_per_unit=argument.certify_ev_bound,
            minimum_expected_bet=argument.certified_min_expected_bet,
            max_seconds=argument.certify_max_seconds,
            state_timeout_seconds=argument.certify_state_timeout,
        )
        payload = search_result.as_dict()
        print(json.dumps(payload, indent=2, sort_keys=True))
        if argument.output_json:
            Path(argument.output_json).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        if argument.report_md:
            write_beginner_report(search_result, argument.report_md)
        return

    if argument.certify_count:
        if not argument.candidate_file:
            raise ValueError("--certify-count requires --candidate-file")
        candidate = candidate_from_file(argument.candidate_file, argument.candidate_rank)
        count_system = (
            count_system_from_file(argument.count_from_file, argument.candidate_rank)
            if argument.count_from_file
            else count_system_from_file(argument.candidate_file, argument.candidate_rank)
        )
        depths = tuple(int(item.strip()) for item in argument.certify_depths.split(",") if item.strip())
        certification = certify_count_strategy(
            game_config,
            count_system,
            candidate,
            depths,
            ev_target=argument.composition_ev_target,
            checkpoint_path=argument.certify_checkpoint,
            max_states=argument.certify_max_states,
            ev_bound_per_unit=argument.certify_ev_bound,
            max_seconds=argument.certify_max_seconds,
            state_timeout_seconds=argument.certify_state_timeout,
        )
        payload = certification.as_dict()
        print(json.dumps(payload, indent=2, sort_keys=True))
        if argument.output_json:
            Path(argument.output_json).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return

    if argument.certify_count_buckets:
        depths = tuple(int(item.strip()) for item in argument.certify_depths.split(",") if item.strip())
        count_system = count_system_list[0]
        bucket_certification = certify_true_count_buckets(
            game_config,
            count_system,
            depths,
            ev_target=argument.composition_ev_target,
            checkpoint_path=argument.certify_checkpoint,
            max_states=argument.certify_max_states,
            ev_bound_per_unit=argument.certify_ev_bound,
            max_seconds=argument.certify_max_seconds,
            state_timeout_seconds=argument.certify_state_timeout,
        )
        payload = bucket_certification.as_dict()
        print(json.dumps(payload, indent=2, sort_keys=True))
        if argument.output_json:
            Path(argument.output_json).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return

    if argument.certify_count_tail:
        if argument.tail_cards_dealt is None or argument.tail_threshold is None:
            raise ValueError("--certify-count-tail requires --tail-cards-dealt and --tail-threshold")
        tail_certification = certify_true_count_tail(
            game_config,
            count_system_list[0],
            argument.tail_cards_dealt,
            argument.tail_threshold,
            ev_target=argument.composition_ev_target,
            checkpoint_path=argument.certify_checkpoint,
            max_states=argument.certify_max_states,
            ev_bound_per_unit=argument.certify_ev_bound,
            max_seconds=argument.certify_max_seconds,
            state_timeout_seconds=argument.certify_state_timeout,
            minimum_tail_probability=argument.minimum_tail_probability,
        )
        payload = tail_certification.as_dict()
        print(json.dumps(payload, indent=2, sort_keys=True))
        if argument.output_json:
            Path(argument.output_json).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return

    if argument.count_tail_probabilities:
        if argument.tail_cards_dealt is None:
            raise ValueError("--count-tail-probabilities requires --tail-cards-dealt")
        probability_report = true_count_tail_probability_report(
            game_config,
            count_system_list[0],
            argument.tail_cards_dealt,
            argument.minimum_tail_probability,
        )
        payload = probability_report.as_dict()
        print(json.dumps(payload, indent=2, sort_keys=True))
        if argument.output_json:
            Path(argument.output_json).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return

    if argument.sample_count_tail:
        if argument.tail_cards_dealt is None or argument.tail_threshold is None:
            raise ValueError("--sample-count-tail requires --tail-cards-dealt and --tail-threshold")
        sample_result = sample_true_count_tail_ev(
            game_config,
            count_system_list[0],
            argument.tail_cards_dealt,
            argument.tail_threshold,
            argument.tail_samples,
            argument.seed,
            ev_target=argument.composition_ev_target,
            state_timeout_seconds=argument.certify_state_timeout,
            minimum_tail_probability=argument.minimum_tail_probability,
            max_attempts=argument.tail_max_attempts,
            max_seconds=argument.certify_max_seconds,
            checkpoint_path=argument.certify_checkpoint,
        )
        payload = sample_result.as_dict()
        print(json.dumps(payload, indent=2, sort_keys=True))
        if argument.output_json:
            Path(argument.output_json).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return

    if argument.search_certified_buckets:
        if not argument.bucket_search_checkpoint:
            raise ValueError("--search-certified-buckets requires --bucket-search-checkpoint")
        bucket_search_result = search_bucket_counts_from_checkpoint(
            game_config,
            argument.bucket_search_checkpoint,
            argument.tag_level,
            argument.finalists,
            max_counts=argument.bucket_search_max_counts,
            ev_target=argument.composition_ev_target,
        )
        payload = bucket_search_result.as_dict()
        print(json.dumps(payload, indent=2, sort_keys=True))
        if argument.output_json:
            Path(argument.output_json).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return

    if argument.run_bucket_certification_job:
        if not argument.bucket_job_checkpoint_dir:
            raise ValueError("--run-bucket-certification-job requires --bucket-job-checkpoint-dir")
        depth_stages = tuple(
            tuple(int(item.strip()) for item in stage.split(",") if item.strip())
            for stage in argument.certify_depth_stages.split(";")
            if stage.strip()
        )
        job_result = run_bucket_certification_job(
            game_config,
            count_system_list[0],
            depth_stages,
            argument.bucket_job_checkpoint_dir,
            ev_target=argument.composition_ev_target,
            tag_level=argument.tag_level,
            finalist_count=argument.finalists,
            max_counts=argument.bucket_search_max_counts,
            max_states=argument.certify_max_states,
            ev_bound_per_unit=argument.certify_ev_bound,
            max_seconds=argument.certify_max_seconds,
            state_timeout_seconds=argument.certify_state_timeout,
        )
        payload = job_result.as_dict()
        print(json.dumps(payload, indent=2, sort_keys=True))
        if argument.output_json:
            Path(argument.output_json).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return

    if argument.optimize_tags:
        if argument.tag_target == "eor":
            tag_search_result = brute_force_eor_tag_search(
                game_config,
                tag_level=argument.tag_level,
                finalist_count=argument.finalists,
            )
        else:
            tag_search_result = brute_force_composition_tag_search(
                game_config,
                tag_level=argument.tag_level,
                finalist_count=argument.finalists,
                sample_count=argument.composition_samples,
                seed=argument.seed,
                ev_target=argument.composition_ev_target,
            )
        payload = tag_search_result.as_dict()
        print(json.dumps(payload, indent=2, sort_keys=True))
        if argument.output_json:
            Path(argument.output_json).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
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
            ("no-redouble-after-split", replace(game_config, redouble_after_split=False)),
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
        for validation_payload in validation_output_list:
            validation_payload["count_system"] = candidate_count_system.name
            validation_payload["tags"] = candidate_count_system.tags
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
