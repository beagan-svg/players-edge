"""Scoring and staged-search orchestration."""

from __future__ import annotations

import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import islice
from pathlib import Path

import __main__
from spanish_21 import candidates
from spanish_21.config import CountSystem, GameConfig, SearchConfig
from spanish_21.simulator import SessionResult, StrategyCandidate, simulate_session


def _mapped(function, task_list: list, worker_count: int) -> list:
    """Use processes from real modules/CLI, but stay notebook and stdin safe."""
    main_file = getattr(__main__, "__file__", "")
    if worker_count <= 1 or not main_file or str(main_file).startswith("<"):
        return [function(task) for task in task_list]
    with ProcessPoolExecutor(max_workers=worker_count) as executor:  # pragma: no cover - real-CLI path, not unit tested
        return list(executor.map(function, task_list))


@dataclass(frozen=True)
class CandidateScore:
    """Aggregated Monte Carlo result for one candidate."""

    candidate: StrategyCandidate
    average_profit: float
    positive_session_rate: float
    session_profit_list: list[float]
    session_result_list: tuple[SessionResult, ...] = ()

    @property
    def standard_deviation(self) -> float:
        count = len(self.session_profit_list)
        if count < 2:
            return 0.0
        average = sum(self.session_profit_list) / count
        squared_error = sum((profit - average) ** 2 for profit in self.session_profit_list)
        return (squared_error / (count - 1)) ** 0.5

    @property
    def variance(self) -> float:
        standard_deviation = self.standard_deviation
        return standard_deviation * standard_deviation

    @property
    def standard_error(self) -> float:
        if len(self.session_profit_list) < 2:
            return 0.0
        return self.standard_deviation / len(self.session_profit_list) ** 0.5

    @property
    def lower_95(self) -> float:
        return self.average_profit - 1.96 * self.standard_error

    @property
    def ruin_rate(self) -> float:
        if not self.session_result_list:
            return 0.0
        return sum(result.ruined for result in self.session_result_list) / len(self.session_result_list)

    @property
    def average_maximum_drawdown(self) -> float:
        if not self.session_result_list:
            return 0.0
        return statistics.mean(result.maximum_drawdown for result in self.session_result_list)

    @property
    def worst_maximum_drawdown(self) -> float:
        return max((result.maximum_drawdown for result in self.session_result_list), default=0.0)

    @property
    def average_completed_rounds(self) -> float:
        if not self.session_result_list:
            return 0.0
        return statistics.mean(result.rounds for result in self.session_result_list)

    def bankroll_loss_rate(self, fraction: float) -> float:
        if not 0 <= fraction <= 1:
            raise ValueError("fraction must be between zero and one")
        if not self.session_result_list:
            return 0.0
        loss_count = 0
        for result in self.session_result_list:
            starting_bankroll = result.final_bankroll - result.profit
            if result.minimum_bankroll <= starting_bankroll * (1 - fraction):
                loss_count += 1
        return loss_count / len(self.session_result_list)

    def final_bankroll_percentile(self, percentile: float) -> float:
        if not 0 <= percentile <= 100:
            raise ValueError("percentile must be between zero and 100")
        value_list = sorted(result.final_bankroll for result in self.session_result_list)
        if not value_list:
            return 0.0
        position = (len(value_list) - 1) * percentile / 100
        lower_index = int(position)
        upper_index = min(lower_index + 1, len(value_list) - 1)
        weight = position - lower_index
        return value_list[lower_index] * (1 - weight) + value_list[upper_index] * weight


def _session_seed(search_config: SearchConfig, session_index: int) -> int:
    """Common random numbers: every candidate sees the same shoe seeds."""
    return search_config.seed + session_index * 10_003


def score_candidate(task: tuple[GameConfig, CountSystem, SearchConfig, StrategyCandidate]) -> CandidateScore:
    config, count_system, search_config, candidate = task
    session_result_list = []
    for session_index in range(search_config.sessions_per_candidate):
        seed = _session_seed(search_config, session_index)
        result = simulate_session(config, count_system, candidate, search_config.rounds, seed)
        session_result_list.append(result)
    session_profit_list = [result.profit for result in session_result_list]
    average_profit = sum(session_profit_list) / len(session_profit_list)
    positive_count = sum(1 for profit in session_profit_list if profit > 0)
    return CandidateScore(
        candidate,
        average_profit,
        positive_count / len(session_profit_list),
        session_profit_list,
        tuple(session_result_list),
    )


def score_session(task: tuple[GameConfig, CountSystem, StrategyCandidate, int, int]) -> float:
    config, count_system, candidate, rounds, seed = task
    result = simulate_session(config, count_system, candidate, rounds, seed)
    return result.profit


def score_session_result(task: tuple[GameConfig, CountSystem, StrategyCandidate, int, int]) -> SessionResult:
    config, count_system, candidate, rounds, seed = task
    return simulate_session(config, count_system, candidate, rounds, seed)


def validate_candidate(
    config: GameConfig,
    count_system: CountSystem,
    search_config: SearchConfig,
    candidate: StrategyCandidate,
) -> CandidateScore:
    """Score one candidate over the configured sessions (parallelizable entry point)."""
    task_list = [
        (config, count_system, candidate, search_config.rounds, _session_seed(search_config, session_index))
        for session_index in range(search_config.sessions_per_candidate)
    ]
    session_result_list = _mapped(score_session_result, task_list, search_config.worker_count)
    session_profit_list = [result.profit for result in session_result_list]
    average_profit = sum(session_profit_list) / len(session_profit_list)
    positive_count = sum(1 for profit in session_profit_list if profit > 0)
    return CandidateScore(
        candidate,
        average_profit,
        positive_count / len(session_profit_list),
        session_profit_list,
        tuple(session_result_list),
    )


@dataclass(frozen=True)
class CountSystemScore:
    """One scored count system and the fixed strategy used to score it."""

    count_system: CountSystem
    score: CandidateScore
    index: int


@dataclass(frozen=True)
class CountSearchStage:
    """One pass in an exhaustive-to-finalist count search."""

    name: str
    rounds: int
    sessions: int
    keep_count: int
    seed_offset: int = 0

    def __post_init__(self) -> None:
        if self.rounds < 1:
            raise ValueError("stage rounds must be positive")
        if self.sessions < 1:
            raise ValueError("stage sessions must be positive")
        if self.keep_count < 1:
            raise ValueError("stage keep_count must be positive")


@dataclass(frozen=True)
class CountSearchStageResult:
    """Ranked results retained after one count-search stage."""

    stage: CountSearchStage
    result_list: list[CountSystemScore]


def _checkpoint_resume_after_index(path: Path) -> int:
    if not path.exists():
        return -1
    import json

    last_index = -1
    with path.open() as handle:
        for line in handle:
            if line.strip():
                last_index = int(json.loads(line)["index"])
    return last_index


def _write_count_checkpoint(handle, result: CountSystemScore) -> None:
    import json

    handle.write(json.dumps(_count_score_payload(result), sort_keys=True) + "\n")
    handle.flush()


def _count_score_payload(result: CountSystemScore) -> dict:
    from dataclasses import asdict

    return {
        "index": result.index,
        "count_system": {
            "name": result.count_system.name,
            "tags": result.count_system.tags,
        },
        "score": {
            "candidate": {
                "name": result.score.candidate.name,
                "bet_by_true_count": [list(item) for item in result.score.candidate.bet_by_true_count],
                "index_by_key": result.score.candidate.index_by_key,
                "insurance_true_count": result.score.candidate.insurance_true_count,
            },
            "average_profit": result.score.average_profit,
            "positive_session_rate": result.score.positive_session_rate,
            "standard_deviation": result.score.standard_deviation,
            "variance": result.score.variance,
            "standard_error": result.score.standard_error,
            "lower_95": result.score.lower_95,
            "ruin_rate": result.score.ruin_rate,
            "average_maximum_drawdown": result.score.average_maximum_drawdown,
            "worst_maximum_drawdown": result.score.worst_maximum_drawdown,
            "session_results": [asdict(session) for session in result.score.session_result_list],
        },
    }


def _write_top_snapshot(
    path: Path,
    top_result_list: list[CountSystemScore],
    completed: int,
    last_index: int,
    shard_index: int,
    shard_count: int,
) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "completed": completed,
        "last_index": last_index,
        "shard_index": shard_index,
        "shard_count": shard_count,
        "results": [_count_score_payload(result) for result in _sorted_count_results(top_result_list)],
    }
    temporary_path = path.with_name(f"{path.name}.tmp")
    temporary_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary_path.replace(path)


def _score_count_system(task: tuple[int, CountSystem, GameConfig, SearchConfig, StrategyCandidate]) -> CountSystemScore:
    index, count_system, config, search_config, candidate = task
    session_config = replace(search_config, worker_count=1)
    return CountSystemScore(
        count_system,
        validate_candidate(config, count_system, session_config, candidate),
        index,
    )


def _exhaustive_task_iter(
    config: GameConfig,
    search_config: SearchConfig,
    candidate: StrategyCandidate,
    minimum_tag: int,
    maximum_tag: int,
    resume_after_index: int,
    shard_index: int,
    shard_count: int,
    index_list: tuple[int, ...] | None = None,
):
    if index_list is not None:
        for index in index_list:
            if index > resume_after_index and index % shard_count == shard_index:
                yield index, candidates.exhaustive_count_system_from_index(index, minimum_tag, maximum_tag), config, search_config, candidate
        return
    for index, count_system in enumerate(candidates.exhaustive_count_system_iter(minimum_tag, maximum_tag)):
        if index > resume_after_index and index % shard_count == shard_index:
            yield index, count_system, config, search_config, candidate


def _score_key(result: CountSystemScore) -> tuple[float, float, float]:
    return (
        result.score.average_profit,
        result.score.lower_95,
        result.score.positive_session_rate,
    )


def _append_top_result(top_result_list: list[CountSystemScore], result: CountSystemScore, top_count: int) -> None:
    if len(top_result_list) < top_count:
        top_result_list.append(result)
        return
    worst_result = min(top_result_list, key=_score_key)
    if _score_key(result) > _score_key(worst_result):
        top_result_list.remove(worst_result)
        top_result_list.append(result)


def _sorted_count_results(result_list: list[CountSystemScore]) -> list[CountSystemScore]:
    return sorted(result_list, key=_score_key, reverse=True)


def exhaustive_count_sweep(
    config: GameConfig,
    search_config: SearchConfig,
    candidate: StrategyCandidate,
    minimum_tag: int = -3,
    maximum_tag: int = 3,
    top_count: int = 20,
    checkpoint_path: str | None = None,
    resume: bool = False,
    max_count_systems: int | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
    progress_interval: int = 0,
    task_batch_size: int = 0,
    process_chunksize: int = 1,
    top_snapshot_path: str | None = None,
    top_snapshot_interval: int = 0,
    sample_count_systems: int | None = None,
    sample_seed: int | None = None,
) -> list[CountSystemScore]:
    """Score every tied-face count system in tag order, retaining the best scores."""
    if top_count < 1:
        raise ValueError("top_count must be positive")
    if max_count_systems is not None and max_count_systems < 1:
        raise ValueError("max_count_systems must be positive")
    if shard_count < 1:
        raise ValueError("shard_count must be positive")
    if not 0 <= shard_index < shard_count:
        raise ValueError("shard_index must be between zero and shard_count - 1")
    if progress_interval < 0:
        raise ValueError("progress_interval cannot be negative")
    if task_batch_size < 0:
        raise ValueError("task_batch_size cannot be negative")
    if process_chunksize < 1:
        raise ValueError("process_chunksize must be positive")
    if top_snapshot_interval < 0:
        raise ValueError("top_snapshot_interval cannot be negative")
    if sample_count_systems is not None and sample_count_systems < 1:
        raise ValueError("sample_count_systems must be positive")

    checkpoint = Path(checkpoint_path) if checkpoint_path else None
    top_snapshot = Path(top_snapshot_path) if top_snapshot_path else None
    resume_after_index = _checkpoint_resume_after_index(checkpoint) if checkpoint and resume else -1
    if checkpoint:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if checkpoint and resume else "w"
    checkpoint_handle = checkpoint.open(mode) if checkpoint else None
    top_result_list: list[CountSystemScore] = []
    started_at = time.monotonic()
    completed = 0
    last_index = resume_after_index
    sampled_index_list = None
    if sample_count_systems is not None:
        sampled_index_list = candidates.sampled_exhaustive_count_indices(
            sample_count_systems,
            search_config.seed if sample_seed is None else sample_seed,
            minimum_tag,
            maximum_tag,
        )

    def record_result(result: CountSystemScore) -> None:
        nonlocal completed, last_index
        if checkpoint_handle:
            _write_count_checkpoint(checkpoint_handle, result)
        _append_top_result(top_result_list, result, top_count)
        completed += 1
        last_index = result.index
        if progress_interval and completed % progress_interval == 0:
            elapsed = max(time.monotonic() - started_at, 1e-9)
            rate = completed / elapsed
            best = max(top_result_list, key=_score_key)
            print(
                "progress="
                f"{completed} scored, {rate:.2f}/s, shard={shard_index}/{shard_count}, "
                f"last_index={result.index}, best_index={best.index}, "
                f"best_profit={best.score.average_profit:.2f}",
                file=sys.stderr,
                flush=True,
            )
        if top_snapshot and top_snapshot_interval and completed % top_snapshot_interval == 0:
            _write_top_snapshot(top_snapshot, top_result_list, completed, last_index, shard_index, shard_count)

    task_iter = _exhaustive_task_iter(
        config=config,
        search_config=search_config,
        candidate=candidate,
        minimum_tag=minimum_tag,
        maximum_tag=maximum_tag,
        resume_after_index=resume_after_index,
        shard_index=shard_index,
        shard_count=shard_count,
        index_list=sampled_index_list,
    )
    if max_count_systems is not None:
        task_iter = islice(task_iter, max_count_systems)
    batch_size = task_batch_size or max(search_config.worker_count * 4, 1)
    try:
        main_file = getattr(__main__, "__file__", "")
        if search_config.worker_count <= 1 or not main_file or str(main_file).startswith("<"):
            for task in task_iter:
                record_result(_score_count_system(task))
            return _sorted_count_results(top_result_list)

        with ProcessPoolExecutor(max_workers=search_config.worker_count) as executor:
            while True:
                task_batch = list(islice(task_iter, batch_size))
                if not task_batch:
                    break
                for result in executor.map(_score_count_system, task_batch, chunksize=process_chunksize):
                    record_result(result)
    finally:
        if top_snapshot:
            _write_top_snapshot(top_snapshot, top_result_list, completed, last_index, shard_index, shard_count)
        if checkpoint_handle:
            checkpoint_handle.close()
    return _sorted_count_results(top_result_list)


def exhaustive_count_sweep_batch(
    config: GameConfig,
    search_config: SearchConfig,
    candidate: StrategyCandidate,
    count_system_list: list[tuple[int, CountSystem]],
    top_count: int,
    checkpoint_path: str | None = None,
    progress_interval: int = 0,
    task_batch_size: int = 0,
    process_chunksize: int = 1,
) -> list[CountSystemScore]:
    """Score a bounded list of count systems; primarily useful for tests and shards."""
    if top_count < 1:
        raise ValueError("top_count must be positive")
    if progress_interval < 0:
        raise ValueError("progress_interval cannot be negative")
    if task_batch_size < 0:
        raise ValueError("task_batch_size cannot be negative")
    if process_chunksize < 1:
        raise ValueError("process_chunksize must be positive")
    checkpoint = Path(checkpoint_path) if checkpoint_path else None
    if checkpoint:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_handle = checkpoint.open("w") if checkpoint else None
    task_list = [
        (index, count_system, config, search_config, candidate)
        for index, count_system in count_system_list
    ]
    top_result_list: list[CountSystemScore] = []
    started_at = time.monotonic()
    completed = 0

    def record_result(result: CountSystemScore) -> None:
        nonlocal completed
        if checkpoint_handle:
            _write_count_checkpoint(checkpoint_handle, result)
        _append_top_result(top_result_list, result, top_count)
        completed += 1
        if progress_interval and completed % progress_interval == 0:
            elapsed = max(time.monotonic() - started_at, 1e-9)
            best = max(top_result_list, key=_score_key)
            print(
                "batch_progress="
                f"{completed}/{len(task_list)} scored, {completed / elapsed:.2f}/s, "
                f"best_index={best.index}, best_profit={best.score.average_profit:.2f}",
                file=sys.stderr,
                flush=True,
            )

    try:
        main_file = getattr(__main__, "__file__", "")
        if search_config.worker_count <= 1 or not main_file or str(main_file).startswith("<"):
            for task in task_list:
                record_result(_score_count_system(task))
        else:
            batch_size = task_batch_size or max(search_config.worker_count * 4, 1)
            with ProcessPoolExecutor(max_workers=search_config.worker_count) as executor:
                task_iter = iter(task_list)
                while True:
                    task_batch = list(islice(task_iter, batch_size))
                    if not task_batch:
                        break
                    for result in executor.map(_score_count_system, task_batch, chunksize=process_chunksize):
                        record_result(result)
    finally:
        if checkpoint_handle:
            checkpoint_handle.close()
    return _sorted_count_results(top_result_list)


def _stage_search_config(base_config: SearchConfig, stage: CountSearchStage) -> SearchConfig:
    return SearchConfig(
        rounds=stage.rounds,
        sessions_per_candidate=stage.sessions,
        worker_count=base_config.worker_count,
        seed=base_config.seed + stage.seed_offset,
        final_rounds=base_config.final_rounds,
        finalist_count=base_config.finalist_count,
    )


def _stage_checkpoint_path(checkpoint_dir: str | None, stage_number: int, stage: CountSearchStage) -> str | None:
    if checkpoint_dir is None:
        return None
    safe_name = "".join(character if character.isalnum() or character in "-_" else "-" for character in stage.name)
    return str(Path(checkpoint_dir) / f"{stage_number:02d}-{safe_name}.jsonl")


def staged_exhaustive_count_sweep(
    config: GameConfig,
    search_config: SearchConfig,
    candidate: StrategyCandidate,
    stage_list: list[CountSearchStage],
    minimum_tag: int = -2,
    maximum_tag: int = 2,
    checkpoint_dir: str | None = None,
    max_count_systems: int | None = None,
    shard_index: int = 0,
    shard_count: int = 1,
    progress_interval: int = 0,
    task_batch_size: int = 0,
    process_chunksize: int = 1,
    sample_count_systems: int | None = None,
    sample_seed: int | None = None,
) -> list[CountSearchStageResult]:
    """Screen the full tied-face grid cheaply, then rescore retained finalists."""
    if not stage_list:
        raise ValueError("stage_list cannot be empty")

    stage_result_list: list[CountSearchStageResult] = []
    previous_result_list: list[CountSystemScore] | None = None
    for stage_number, stage in enumerate(stage_list, start=1):
        stage_config = _stage_search_config(search_config, stage)
        checkpoint_path = _stage_checkpoint_path(checkpoint_dir, stage_number, stage)
        if previous_result_list is None:
            result_list = exhaustive_count_sweep(
                config=config,
                search_config=stage_config,
                candidate=candidate,
                minimum_tag=minimum_tag,
                maximum_tag=maximum_tag,
                top_count=stage.keep_count,
                checkpoint_path=checkpoint_path,
                resume=False,
                max_count_systems=max_count_systems,
                shard_index=shard_index,
                shard_count=shard_count,
                progress_interval=progress_interval,
                task_batch_size=task_batch_size,
                process_chunksize=process_chunksize,
                sample_count_systems=sample_count_systems,
                sample_seed=sample_seed,
            )
        else:
            count_system_list = [(result.index, result.count_system) for result in previous_result_list]
            result_list = exhaustive_count_sweep_batch(
                config,
                stage_config,
                candidate,
                count_system_list,
                min(stage.keep_count, len(count_system_list)),
                checkpoint_path,
            )
        stage_result = CountSearchStageResult(stage, result_list)
        stage_result_list.append(stage_result)
        previous_result_list = result_list
    return stage_result_list


def score_count_system_probe(task: tuple[GameConfig, CountSystem, SearchConfig]) -> tuple[CountSystem, CandidateScore]:
    config, count_system, search_config = task
    score_list = [
        score_candidate((config, count_system, search_config, candidate))
        for candidate in candidates.count_probe_candidate_list()
    ]
    return count_system, max(score_list, key=lambda score: (score.average_profit, score.positive_session_rate))


def search_count_system_probes(
    config: GameConfig,
    search_config: SearchConfig,
    count_system_list: list[CountSystem],
) -> list[tuple[CountSystem, CandidateScore]]:
    task_list = [(config, count_system, search_config) for count_system in count_system_list]
    result_list = _mapped(score_count_system_probe, task_list, search_config.worker_count)
    return sorted(result_list, key=lambda item: (item[1].average_profit, item[1].positive_session_rate), reverse=True)


def search_strategies(
    config: GameConfig,
    count_system: CountSystem,
    search_config: SearchConfig,
    candidate_list: list[StrategyCandidate] | None = None,
) -> list[CandidateScore]:
    """Score every candidate on common seeds, best average profit first."""
    if candidate_list is None:
        candidate_list = candidates.starting_candidate_list()
    task_list = [(config, count_system, search_config, candidate) for candidate in candidate_list]
    score_list = _mapped(score_candidate, task_list, search_config.worker_count)
    return sorted(score_list, key=lambda score: (score.average_profit, score.positive_session_rate), reverse=True)


def staged_search(config: GameConfig, count_system: CountSystem, search_config: SearchConfig) -> list[CandidateScore]:
    bet_pass_config = SearchConfig(
        rounds=max(2_000, search_config.rounds // 4),
        sessions_per_candidate=max(4, search_config.sessions_per_candidate // 2),
        worker_count=search_config.worker_count,
        seed=search_config.seed,
        final_rounds=search_config.final_rounds,
        finalist_count=search_config.finalist_count,
    )
    bet_score_list = search_strategies(config, count_system, bet_pass_config, candidates.bet_only_candidate_list())
    best_bet_spread_list = [score.candidate.bet_by_true_count for score in bet_score_list[: search_config.finalist_count]]
    index_candidate_list = candidates.candidate_list_for_bet_spreads(best_bet_spread_list)
    index_pass_config = SearchConfig(
        rounds=max(1_000, search_config.rounds // 10),
        sessions_per_candidate=max(4, search_config.sessions_per_candidate // 4),
        worker_count=search_config.worker_count,
        seed=search_config.seed,
        final_rounds=search_config.final_rounds,
        finalist_count=search_config.finalist_count,
    )
    first_pass_score_list = search_strategies(config, count_system, index_pass_config, index_candidate_list)
    semifinal_candidate_list = candidates.insurance_variant_list(
        [score.candidate for score in first_pass_score_list[: search_config.finalist_count * 6]]
    )
    semifinal_score_list = search_strategies(config, count_system, search_config, semifinal_candidate_list)
    final_candidate_list = [score.candidate for score in semifinal_score_list[: search_config.finalist_count]]
    final_config = SearchConfig(
        rounds=search_config.final_rounds,
        sessions_per_candidate=search_config.sessions_per_candidate,
        worker_count=search_config.worker_count,
        seed=search_config.seed + 1_000_000,
        final_rounds=search_config.final_rounds,
        finalist_count=search_config.finalist_count,
    )
    return search_strategies(config, count_system, final_config, final_candidate_list)


def staged_index_sweep(config: GameConfig, count_system: CountSystem, search_config: SearchConfig) -> list[CandidateScore]:
    first_pass_config = SearchConfig(
        rounds=max(5_000, search_config.rounds // 20),
        sessions_per_candidate=max(4, search_config.sessions_per_candidate // 2),
        worker_count=search_config.worker_count,
        seed=search_config.seed,
        final_rounds=search_config.final_rounds,
        finalist_count=search_config.finalist_count,
    )
    first_score_list = search_strategies(config, count_system, first_pass_config, candidates.broad_index_candidate_list())
    final_candidate_list = [score.candidate for score in first_score_list[: search_config.finalist_count]]
    final_config = SearchConfig(
        rounds=search_config.final_rounds,
        sessions_per_candidate=search_config.sessions_per_candidate,
        worker_count=search_config.worker_count,
        seed=search_config.seed + 2_000_000,
        final_rounds=search_config.final_rounds,
        finalist_count=search_config.finalist_count,
    )
    return search_strategies(config, count_system, final_config, final_candidate_list)


def staged_comprehensive_index_sweep(
    config: GameConfig,
    count_system: CountSystem,
    search_config: SearchConfig,
) -> list[CandidateScore]:
    bet_config = SearchConfig(
        rounds=max(2_000, search_config.rounds // 4),
        sessions_per_candidate=max(4, search_config.sessions_per_candidate // 2),
        worker_count=search_config.worker_count,
        seed=search_config.seed,
        final_rounds=search_config.final_rounds,
        finalist_count=search_config.finalist_count,
    )
    bet_scores = search_strategies(config, count_system, bet_config, candidates.bet_only_candidate_list())
    spread_list = [score.candidate.bet_by_true_count for score in bet_scores[: min(3, search_config.finalist_count)]]
    single_candidate_list = [
        candidate
        for spread in spread_list
        for candidate in candidates.comprehensive_index_candidate_list(spread)
    ]
    single_config = SearchConfig(
        rounds=max(2_000, search_config.rounds // 10),
        sessions_per_candidate=max(4, search_config.sessions_per_candidate // 4),
        worker_count=search_config.worker_count,
        seed=search_config.seed + 200_000,
        final_rounds=search_config.final_rounds,
        finalist_count=search_config.finalist_count,
    )
    single_scores = search_strategies(config, count_system, single_config, single_candidate_list)
    top_single_list = [
        score.candidate
        for score in single_scores
        if score.candidate.index_by_key
    ][: max(12, search_config.finalist_count * 4)]
    combined_candidate_list = candidates.combine_index_finalists(top_single_list, maximum_rules=3)
    semifinal_scores = search_strategies(config, count_system, search_config, combined_candidate_list)
    insurance_candidate_list = candidates.insurance_variant_list(
        [score.candidate for score in semifinal_scores[: search_config.finalist_count]]
    )
    final_config = SearchConfig(
        rounds=search_config.final_rounds,
        sessions_per_candidate=search_config.sessions_per_candidate,
        worker_count=search_config.worker_count,
        seed=search_config.seed + 10_000_000,
        final_rounds=search_config.final_rounds,
        finalist_count=search_config.finalist_count,
    )
    return search_strategies(config, count_system, final_config, insurance_candidate_list)


def staged_count_sweep(config: GameConfig, search_config: SearchConfig) -> list[tuple[CountSystem, CandidateScore]]:
    first_pass_config = SearchConfig(
        rounds=max(5_000, search_config.rounds // 20),
        sessions_per_candidate=max(4, search_config.sessions_per_candidate // 4),
        worker_count=search_config.worker_count,
        seed=search_config.seed,
        final_rounds=search_config.final_rounds,
        finalist_count=search_config.finalist_count,
    )
    first_score_list = search_count_system_probes(config, first_pass_config, candidates.generated_count_system_list())
    final_count_system_list = [count_system for count_system, _ in first_score_list[: search_config.finalist_count]]
    final_config = SearchConfig(
        rounds=search_config.final_rounds,
        sessions_per_candidate=search_config.sessions_per_candidate,
        worker_count=search_config.worker_count,
        seed=search_config.seed + 8_000_000,
        final_rounds=search_config.final_rounds,
        finalist_count=search_config.finalist_count,
    )
    return search_count_system_probes(config, final_config, final_count_system_list)


def staged_joint_count_search(config: GameConfig, search_config: SearchConfig) -> list[tuple[CountSystem, CandidateScore]]:
    """Pre-screen counts with several ramps, then fully optimize each surviving count."""
    probe_config = SearchConfig(
        rounds=max(2_000, search_config.rounds // 20),
        sessions_per_candidate=max(4, search_config.sessions_per_candidate // 4),
        worker_count=search_config.worker_count,
        seed=search_config.seed,
        final_rounds=search_config.final_rounds,
        finalist_count=search_config.finalist_count,
    )
    probe_score_list = search_count_system_probes(config, probe_config, candidates.generated_count_system_list())
    finalist_count_system_list = [count_system for count_system, _ in probe_score_list[: search_config.finalist_count]]
    optimized_result_list = [
        (count_system, staged_search(config, count_system, search_config)[0])
        for count_system in finalist_count_system_list
    ]
    return sorted(
        optimized_result_list,
        key=lambda item: (item[1].average_profit, item[1].positive_session_rate),
        reverse=True,
    )
