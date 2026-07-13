from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from spanish_21 import candidates
from spanish_21.config import CountSystem, GameConfig, SearchConfig
from spanish_21.search import CountSystemScore, exhaustive_count_sweep_batch


def result_payload_list(payload: dict, input_stage: str) -> list[dict]:
    result_list = payload.get("results", [])
    if result_list and "stage" in result_list[0]:
        if input_stage == "all":
            return [
                result
                for stage in result_list
                for result in stage["results"]
            ]
        return result_list[-1]["results"]
    return result_list


def load_count_system_list(
    path_list: list[str],
    input_stage: str,
    input_top_count: int | None,
) -> list[tuple[int, CountSystem]]:
    count_system_list = []
    seen_tags = set()
    for path in path_list:
        payload = json.loads(Path(path).read_text())
        for result in result_payload_list(payload, input_stage):
            count_payload = result["count_system"]
            tags = count_payload["tags"]
            signature = tuple(sorted(tags.items()))
            if signature in seen_tags:
                continue
            seen_tags.add(signature)
            count_system_list.append((
                int(result["index"]),
                CountSystem(count_payload["name"], tags),
            ))
            if input_top_count is not None and len(count_system_list) >= input_top_count:
                return count_system_list
    return count_system_list


def count_score_to_dict(result: CountSystemScore) -> dict:
    score = result.score
    return {
        "index": result.index,
        "count_system": {
            "name": result.count_system.name,
            "tags": result.count_system.tags,
        },
        "score": {
            "candidate": {
                "name": score.candidate.name,
                "bet_by_true_count": [list(item) for item in score.candidate.bet_by_true_count],
                "index_by_key": score.candidate.index_by_key,
                "insurance_true_count": score.candidate.insurance_true_count,
            },
            "average_profit": score.average_profit,
            "positive_session_rate": score.positive_session_rate,
            "standard_deviation": score.standard_deviation,
            "variance": score.variance,
            "standard_error": score.standard_error,
            "lower_95": score.lower_95,
            "ruin_rate": score.ruin_rate,
            "session_profits": score.session_profit_list,
            "session_results": [asdict(session) for session in score.session_result_list],
        },
    }


def write_output_json(
    path: str,
    game_config: GameConfig,
    search_config: SearchConfig,
    result_list: list[CountSystemScore],
) -> None:
    payload = {
        "game_config": asdict(game_config),
        "search_config": asdict(search_config),
        "results": [count_score_to_dict(result) for result in result_list],
    }
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_json", nargs="+")
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--sessions", type=int, default=1)
    parser.add_argument("--keep-count", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--checkpoint-jsonl")
    parser.add_argument("--input-stage", choices=["last", "all"], default="last")
    parser.add_argument("--input-top-count", type=int)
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
    parser.add_argument("--progress-interval", type=int, default=1)
    parser.add_argument("--task-batch-size", type=int, default=0)
    parser.add_argument("--process-chunksize", type=int, default=1)
    parser.add_argument("--no-bonus-after-split", action="store_true")
    parser.add_argument("--enforce-bankroll", action="store_true")
    parser.add_argument("--strategy-ev-model", choices=["infinite", "finite"], default="infinite")
    parser.add_argument("--finite-ev-max-cards", type=int, default=96)
    parser.add_argument("--split-dealer-model", choices=["exact", "infinite"], default="exact")
    parser.add_argument("--finite-split-max-cards", type=int, default=96)
    argument = parser.parse_args()
    if argument.input_top_count is not None and argument.input_top_count < 1:
        raise ValueError("--input-top-count must be positive")
    if argument.progress_interval < 0:
        raise ValueError("--progress-interval cannot be negative")

    game_config = GameConfig(
        bonus_after_split=not argument.no_bonus_after_split,
        enforce_bankroll=argument.enforce_bankroll,
        strategy_ev_model=argument.strategy_ev_model,
        finite_ev_max_cards_remaining=argument.finite_ev_max_cards,
        split_dealer_model=argument.split_dealer_model,
        finite_split_max_cards_remaining=argument.finite_split_max_cards,
    )
    search_config = SearchConfig(
        rounds=argument.rounds,
        sessions_per_candidate=argument.sessions,
        worker_count=argument.workers,
        seed=argument.seed,
    )
    count_system_list = load_count_system_list(argument.input_json, argument.input_stage, argument.input_top_count)
    print(f"loaded_count_systems={len(count_system_list)}")
    result_list = exhaustive_count_sweep_batch(
        game_config,
        search_config,
        candidates.exhaustive_candidate_by_name(argument.exhaustive_candidate),
        count_system_list,
        argument.keep_count,
        argument.checkpoint_jsonl,
        argument.progress_interval,
        argument.task_batch_size,
        argument.process_chunksize,
    )
    print("rank,index,count_system,average_profit,ev_per_round,lower_95,standard_error,tags,session_profits")
    for rank, result in enumerate(result_list[:20], start=1):
        score = result.score
        print(
            f"{rank},{result.index},{result.count_system.name},{score.average_profit:.2f},"
            f"{score.average_profit / argument.rounds:.6f},"
            f"{score.lower_95:.2f},{score.standard_error:.2f},"
            f"{result.count_system.tags},{score.session_profit_list}"
        )
    write_output_json(argument.output_json, game_config, search_config, result_list)


if __name__ == "__main__":
    main()
