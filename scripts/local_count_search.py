from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from spanish_21 import candidates
from spanish_21.config import GameConfig, SearchConfig
from spanish_21.search import CountSystemScore, exhaustive_count_sweep_batch


def parse_fixed_tag_list(value_list: list[str]) -> dict[str, int]:
    fixed_tag_by_rank: dict[str, int] = {}
    for value in value_list:
        rank, separator, tag = value.partition("=")
        if separator != "=":
            raise ValueError(f"fixed tag must use RANK=VALUE: {value}")
        fixed_tag_by_rank[rank] = int(tag)
    return fixed_tag_by_rank


def top_result_tags(path: str) -> dict[str, int]:
    payload = json.loads(Path(path).read_text())
    result_list = payload["results"]
    if result_list and "stage" in result_list[0]:
        result = result_list[-1]["results"][0]
    else:
        result = result_list[0]
    if "tags" in result:
        return {rank: int(tag) for rank, tag in result["tags"].items()}
    return {rank: int(tag) for rank, tag in result["count_system"]["tags"].items()}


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
    center_tags: dict[str, int],
    radius: int,
) -> None:
    payload = {
        "center_tags": center_tags,
        "radius": radius,
        "game_config": asdict(game_config),
        "search_config": asdict(search_config),
        "results": [count_score_to_dict(result) for result in result_list],
    }
    Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--center-result-json", required=True)
    parser.add_argument("--radius", type=int, default=1)
    parser.add_argument("--minimum-tag", type=int, default=-2)
    parser.add_argument("--maximum-tag", type=int, default=2)
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--sessions", type=int, default=1)
    parser.add_argument("--keep-count", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--checkpoint-jsonl")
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
        default="wong-tc1-max",
    )
    parser.add_argument("--progress-interval", type=int, default=1000)
    parser.add_argument("--task-batch-size", type=int, default=0)
    parser.add_argument("--process-chunksize", type=int, default=1)
    parser.add_argument("--balanced-only", action="store_true")
    parser.add_argument("--fixed-tag", action="append", default=[])
    parser.add_argument("--no-bonus-after-split", action="store_true")
    argument = parser.parse_args()

    center_tags = top_result_tags(argument.center_result_json)
    fixed_tag_by_rank = parse_fixed_tag_list(argument.fixed_tag)
    count_system_list = candidates.local_count_system_list(
        center_tags,
        argument.minimum_tag,
        argument.maximum_tag,
        argument.radius,
        argument.balanced_only,
    )
    if fixed_tag_by_rank:
        count_system_list = [
            count_system_entry for count_system_entry in count_system_list
            if all(count_system_entry[1].tags.get(rank) == tag for rank, tag in fixed_tag_by_rank.items())
        ]
    game_config = GameConfig(bonus_after_split=not argument.no_bonus_after_split)
    search_config = SearchConfig(
        rounds=argument.rounds,
        sessions_per_candidate=argument.sessions,
        worker_count=argument.workers,
        seed=argument.seed,
    )
    print(f"center_tags={center_tags}")
    print(f"balanced_only={argument.balanced_only}")
    print(f"fixed_tags={fixed_tag_by_rank}")
    print(f"local_count_systems={len(count_system_list)}")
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
    write_output_json(argument.output_json, game_config, search_config, result_list, center_tags, argument.radius)


if __name__ == "__main__":
    main()
