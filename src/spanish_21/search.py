"""Scoring and staged-search orchestration."""

from __future__ import annotations

import statistics
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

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
        return statistics.stdev(self.session_profit_list) if len(self.session_profit_list) > 1 else 0.0

    @property
    def variance(self) -> float:
        return statistics.variance(self.session_profit_list) if len(self.session_profit_list) > 1 else 0.0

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
