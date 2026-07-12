"""Checkpointed exhaustive validators for count-derived betting strategies."""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from multiprocessing import Process, Queue
from pathlib import Path
from typing import Any

from spanish_21.compositions import CompositionEvTarget, composition_ev, shuffled_rank_shoe
from spanish_21.config import CountSystem, GameConfig
from spanish_21.exact import RankCounts
from spanish_21.simulator import RANK_LIST, StrategyCandidate, bet_for_count


@dataclass(frozen=True)
class CertifiedStateResult:
    cards_dealt: int
    removed_counts: tuple[int, ...]
    probability: float
    true_count: int
    bet: int
    composition_ev: float
    contribution: float

    @property
    def key(self) -> str:
        return f"{self.cards_dealt}:{','.join(str(count) for count in self.removed_counts)}"

    def as_dict(self) -> dict[str, object]:
        return {
            "cards_dealt": self.cards_dealt,
            "removed_counts": dict(zip(RANK_LIST, self.removed_counts, strict=True)),
            "probability": self.probability,
            "true_count": self.true_count,
            "bet": self.bet,
            "composition_ev": self.composition_ev,
            "contribution": self.contribution,
        }


@dataclass(frozen=True)
class CertifiedDepthResult:
    cards_dealt: int
    complete: bool
    state_count: int
    processed_probability: float
    expected_profit: float
    expected_bet: float
    lower_bound: float
    upper_bound: float
    remaining_probability: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CertificationResult:
    method: str
    ev_target: str
    certified: bool
    complete: bool
    depth_results: tuple[CertifiedDepthResult, ...]
    expected_profit: float
    expected_bet: float
    lower_bound: float
    upper_bound: float
    ev_bound_per_unit: float
    checkpoint_path: str | None

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "ev_target": self.ev_target,
            "certified": self.certified,
            "complete": self.complete,
            "depth_results": [result.as_dict() for result in self.depth_results],
            "expected_profit": self.expected_profit,
            "expected_bet": self.expected_bet,
            "lower_bound": self.lower_bound,
            "upper_bound": self.upper_bound,
            "ev_bound_per_unit": self.ev_bound_per_unit,
            "checkpoint_path": self.checkpoint_path,
        }


@dataclass(frozen=True)
class CertifiedBucketResult:
    true_count: int
    complete: bool
    state_count: int
    probability: float
    expected_ev_per_unit: float
    conditional_ev_per_unit: float
    lower_bound_per_unit: float
    upper_bound_per_unit: float

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BucketCertificationResult:
    method: str
    ev_target: str
    certified: bool
    complete: bool
    depths: tuple[int, ...]
    bucket_results: tuple[CertifiedBucketResult, ...]
    positive_true_counts: tuple[int, ...]
    recommended_ramp: tuple[tuple[int, int], ...] | None
    expected_profit_at_min_bet: float
    checkpoint_path: str | None

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "ev_target": self.ev_target,
            "certified": self.certified,
            "complete": self.complete,
            "depths": list(self.depths),
            "bucket_results": [bucket.as_dict() for bucket in self.bucket_results],
            "positive_true_counts": list(self.positive_true_counts),
            "recommended_ramp": [list(item) for item in self.recommended_ramp] if self.recommended_ramp else None,
            "expected_profit_at_min_bet": self.expected_profit_at_min_bet,
            "checkpoint_path": self.checkpoint_path,
        }


@dataclass(frozen=True)
class TailCertificationResult:
    method: str
    ev_target: str
    certified: bool
    complete: bool
    cards_dealt: int
    threshold: int
    state_count: int
    tail_probability: float
    processed_tail_probability: float
    minimum_tail_probability: float
    practical: bool
    expected_ev_per_unit: float
    conditional_ev_per_unit: float
    lower_bound_per_unit: float
    upper_bound_per_unit: float
    recommended_ramp: tuple[tuple[int, int], ...] | None
    checkpoint_path: str | None

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "ev_target": self.ev_target,
            "certified": self.certified,
            "complete": self.complete,
            "cards_dealt": self.cards_dealt,
            "threshold": self.threshold,
            "state_count": self.state_count,
            "tail_probability": self.tail_probability,
            "processed_tail_probability": self.processed_tail_probability,
            "minimum_tail_probability": self.minimum_tail_probability,
            "practical": self.practical,
            "expected_ev_per_unit": self.expected_ev_per_unit,
            "conditional_ev_per_unit": self.conditional_ev_per_unit,
            "lower_bound_per_unit": self.lower_bound_per_unit,
            "upper_bound_per_unit": self.upper_bound_per_unit,
            "recommended_ramp": [list(item) for item in self.recommended_ramp] if self.recommended_ramp else None,
            "checkpoint_path": self.checkpoint_path,
        }


@dataclass(frozen=True)
class TailProbabilityResult:
    method: str
    cards_dealt: int
    probabilities_by_true_count: tuple[tuple[int, float], ...]
    tail_probabilities: tuple[tuple[int, float], ...]
    practical_thresholds: tuple[int, ...]
    highest_practical_threshold: int | None
    minimum_tail_probability: float

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "cards_dealt": self.cards_dealt,
            "probabilities_by_true_count": [
                {"true_count": true_count, "probability": probability}
                for true_count, probability in self.probabilities_by_true_count
            ],
            "tail_probabilities": [
                {"threshold": threshold, "probability": probability}
                for threshold, probability in self.tail_probabilities
            ],
            "practical_thresholds": list(self.practical_thresholds),
            "highest_practical_threshold": self.highest_practical_threshold,
            "minimum_tail_probability": self.minimum_tail_probability,
        }


@dataclass(frozen=True)
class TailSampleResult:
    method: str
    ev_target: str
    complete: bool
    cards_dealt: int
    threshold: int
    target_sample_count: int
    sample_count: int
    attempt_count: int
    seed: int
    tail_probability: float
    average_ev_per_unit: float
    standard_error: float
    lower_95: float
    upper_95: float
    minimum_tail_probability: float
    practical: bool
    positive_95: bool
    checkpoint_path: str | None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BucketSearchItem:
    count_system: CountSystem
    bucket_result: BucketCertificationResult

    def as_dict(self) -> dict[str, object]:
        return {
            "count_system": {"name": self.count_system.name, "tags": self.count_system.tags},
            "bucket_result": self.bucket_result.as_dict(),
        }


@dataclass(frozen=True)
class BucketSearchResult:
    method: str
    tag_level: int
    evaluated_count: int
    checkpoint_path: str
    complete: bool
    best: BucketSearchItem | None
    finalists: tuple[BucketSearchItem, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "tag_level": self.tag_level,
            "evaluated_count": self.evaluated_count,
            "checkpoint_path": self.checkpoint_path,
            "complete": self.complete,
            "best": self.best.as_dict() if self.best else None,
            "finalists": [item.as_dict() for item in self.finalists],
        }


@dataclass(frozen=True)
class BucketCertificationStage:
    depth_list: tuple[int, ...]
    certification: BucketCertificationResult
    search: BucketSearchResult | None

    def as_dict(self) -> dict[str, object]:
        return {
            "depth_list": list(self.depth_list),
            "certification": self.certification.as_dict(),
            "search": self.search.as_dict() if self.search else None,
        }


@dataclass(frozen=True)
class BucketCertificationJobResult:
    method: str
    ev_target: str
    certified: bool
    checkpoint_dir: str
    stages: tuple[BucketCertificationStage, ...]
    best: BucketSearchItem | None

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "ev_target": self.ev_target,
            "certified": self.certified,
            "checkpoint_dir": self.checkpoint_dir,
            "stages": [stage.as_dict() for stage in self.stages],
            "best": self.best.as_dict() if self.best else None,
        }


def _rounded_true_count(running_count: float, cards_dealt: int, config: GameConfig) -> int:
    cards_left = config.deck_count * 48 - cards_dealt
    decks_left = max(cards_left / 48, 0.25)
    value = running_count / decks_left
    if config.true_count_rounding == "floor":
        return math.floor(value)
    if config.true_count_rounding == "nearest":
        return round(value)
    return math.trunc(value)


def true_count_for_removed_counts(
    removed_counts: tuple[int, ...],
    config: GameConfig,
    count_system: CountSystem,
) -> int:
    running_count = sum(
        removed * (count_system.tags[rank] - count_system.tag_offset)
        for rank, removed in zip(RANK_LIST, removed_counts, strict=True)
    )
    return _rounded_true_count(running_count, sum(removed_counts), config)


def _scaled_count_tags(count_system: CountSystem) -> tuple[int, ...]:
    tag_sum = sum(count_system.tags.values())
    scale = len(RANK_LIST)
    return tuple(scale * count_system.tags[rank] - tag_sum for rank in RANK_LIST)


def _true_count_from_scaled_running_count(scaled_running_count: int, cards_dealt: int, config: GameConfig) -> int:
    return _rounded_true_count(scaled_running_count / len(RANK_LIST), cards_dealt, config)


def true_count_probability_distribution(
    config: GameConfig,
    count_system: CountSystem,
    cards_dealt: int,
) -> dict[int, float]:
    full_rank_count = config.deck_count * 4
    if cards_dealt < 0 or cards_dealt > full_rank_count * len(RANK_LIST):
        raise ValueError("cards_dealt outside shoe")
    scaled_tags = _scaled_count_tags(count_system)
    state_weights: dict[tuple[int, int], int] = {(0, 0): 1}
    for scaled_tag in scaled_tags:
        next_weights: dict[tuple[int, int], int] = {}
        for (cards_used, scaled_running_count), weight in state_weights.items():
            remaining_needed = cards_dealt - cards_used
            for removed in range(min(full_rank_count, remaining_needed) + 1):
                next_key = (cards_used + removed, scaled_running_count + removed * scaled_tag)
                next_weights[next_key] = next_weights.get(next_key, 0) + weight * math.comb(full_rank_count, removed)
        state_weights = next_weights

    denominator = math.comb(config.deck_count * 48, cards_dealt)
    probability_by_true_count: dict[int, float] = {}
    for (cards_used, scaled_running_count), weight in state_weights.items():
        if cards_used != cards_dealt:
            continue
        true_count = _true_count_from_scaled_running_count(scaled_running_count, cards_dealt, config)
        probability_by_true_count[true_count] = probability_by_true_count.get(true_count, 0.0) + weight / denominator
    return probability_by_true_count


def true_count_tail_probability_report(
    config: GameConfig,
    count_system: CountSystem,
    cards_dealt: int,
    minimum_tail_probability: float,
) -> TailProbabilityResult:
    if minimum_tail_probability < 0:
        raise ValueError("minimum_tail_probability cannot be negative")
    probability_by_true_count = true_count_probability_distribution(config, count_system, cards_dealt)
    tail_probability_list = []
    cumulative = 0.0
    for true_count, probability in sorted(probability_by_true_count.items(), reverse=True):
        cumulative += probability
        tail_probability_list.append((true_count, cumulative))
    tail_probability_tuple = tuple(sorted(tail_probability_list))
    practical_thresholds = tuple(
        threshold for threshold, probability in tail_probability_tuple if probability >= minimum_tail_probability
    )
    return TailProbabilityResult(
        method="EXACT_TRUE_COUNT_PROBABILITY_DISTRIBUTION",
        cards_dealt=cards_dealt,
        probabilities_by_true_count=tuple(sorted(probability_by_true_count.items())),
        tail_probabilities=tail_probability_tuple,
        practical_thresholds=practical_thresholds,
        highest_practical_threshold=max(practical_thresholds) if practical_thresholds else None,
        minimum_tail_probability=minimum_tail_probability,
    )


def sample_true_count_tail_ev(
    config: GameConfig,
    count_system: CountSystem,
    cards_dealt: int,
    threshold: int,
    sample_count: int,
    seed: int,
    ev_target: CompositionEvTarget = "bounded-no-split-redouble-player",
    state_timeout_seconds: float | None = None,
    minimum_tail_probability: float = 0.0,
    max_attempts: int | None = None,
    max_seconds: float | None = None,
    checkpoint_path: str | None = None,
) -> TailSampleResult:
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if minimum_tail_probability < 0:
        raise ValueError("minimum_tail_probability cannot be negative")
    if max_attempts is not None and max_attempts < sample_count:
        raise ValueError("max_attempts must be at least sample_count")
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError("max_seconds must be positive")
    _validate_certification_limits(config, (cards_dealt,), None, None, None, state_timeout_seconds)
    tail_probability = sum(
        probability
        for true_count, probability in true_count_probability_distribution(config, count_system, cards_dealt).items()
        if true_count >= threshold
    )
    random_source = random.Random(seed)
    checkpoint = Path(checkpoint_path) if checkpoint_path else None
    if checkpoint:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    ev_list: list[float] = []
    if checkpoint and checkpoint.exists():
        for line in checkpoint.read_text().splitlines():
            if line.strip():
                ev_list.append(float(json.loads(line)["composition_ev"]))
    existing_sample_count = len(ev_list)
    attempt_count = 0
    skipped_accepted_samples = 0
    started_at = time.monotonic()
    attempt_limit = max_attempts or max(sample_count * 1000, sample_count)
    output = checkpoint.open("a") if checkpoint else None
    try:
        while len(ev_list) < sample_count and attempt_count < attempt_limit:
            if max_seconds is not None and time.monotonic() - started_at >= max_seconds:
                break
            attempt_count += 1
            shoe = shuffled_rank_shoe(config, random_source)
            removed_counts = tuple(shoe[:cards_dealt].count(rank) for rank in RANK_LIST)
            if true_count_for_removed_counts(removed_counts, config, count_system) < threshold:
                continue
            if skipped_accepted_samples < existing_sample_count:
                skipped_accepted_samples += 1
                continue
            rank_counts = rank_counts_after_removal(config, removed_counts)
            state_ev = composition_ev_with_timeout(config, rank_counts, ev_target, state_timeout_seconds)
            if state_ev is None:
                continue
            ev_list.append(state_ev)
            if output:
                output.write(json.dumps({"composition_ev": state_ev}, sort_keys=True) + "\n")
                output.flush()
    finally:
        if output:
            output.close()

    if not ev_list:
        raise RuntimeError("could not collect enough tail samples")
    average = sum(ev_list) / len(ev_list)
    if len(ev_list) > 1:
        variance = sum((value - average) ** 2 for value in ev_list) / (len(ev_list) - 1)
        standard_error = (variance / len(ev_list)) ** 0.5
    else:
        standard_error = 0.0
    lower_95 = average - 1.96 * standard_error
    upper_95 = average + 1.96 * standard_error
    practical = tail_probability >= minimum_tail_probability
    return TailSampleResult(
        method="SAMPLED_REACHABLE_TRUE_COUNT_TAIL_EV",
        ev_target=ev_target,
        complete=len(ev_list) >= sample_count,
        cards_dealt=cards_dealt,
        threshold=threshold,
        target_sample_count=sample_count,
        sample_count=len(ev_list),
        attempt_count=attempt_count,
        seed=seed,
        tail_probability=tail_probability,
        average_ev_per_unit=average,
        standard_error=standard_error,
        lower_95=lower_95,
        upper_95=upper_95,
        minimum_tail_probability=minimum_tail_probability,
        practical=practical,
        positive_95=lower_95 > 0,
        checkpoint_path=str(checkpoint) if checkpoint else None,
    )


def rank_counts_after_removal(config: GameConfig, removed_counts: tuple[int, ...]) -> RankCounts:
    full_count = config.deck_count * 4
    if len(removed_counts) != len(RANK_LIST):
        raise ValueError("removed_counts must contain one count per rank")
    if any(count < 0 or count > full_count for count in removed_counts):
        raise ValueError("removed_counts outside shoe")
    return tuple(full_count - count for count in removed_counts)


def removed_count_probability(config: GameConfig, removed_counts: tuple[int, ...]) -> float:
    full_rank_count = config.deck_count * 4
    cards_dealt = sum(removed_counts)
    total = config.deck_count * 48
    numerator = 1
    for removed in removed_counts:
        if removed < 0 or removed > full_rank_count:
            return 0.0
        numerator *= math.comb(full_rank_count, removed)
    return numerator / math.comb(total, cards_dealt)


def iter_removed_count_vectors(
    full_rank_count: int,
    rank_count: int,
    cards_dealt: int,
) -> Iterator[tuple[int, ...]]:
    """Enumerate rank-removal compositions for small or checkpointed depth slices."""
    if cards_dealt < 0 or cards_dealt > full_rank_count * rank_count:
        raise ValueError("cards_dealt outside shoe")

    def extend(
        prefix: tuple[int, ...],
        remaining_ranks: int,
        remaining_cards: int,
    ) -> Iterator[tuple[int, ...]]:
        if remaining_ranks == 0:
            if remaining_cards == 0:
                yield prefix
            return
        minimum_after = max(0, remaining_cards - full_rank_count * (remaining_ranks - 1))
        maximum_here = min(full_rank_count, remaining_cards)
        for count in range(minimum_after, maximum_here + 1):
            yield from extend((*prefix, count), remaining_ranks - 1, remaining_cards - count)

    yield from extend((), rank_count, cards_dealt)


def iter_removed_count_vectors_for_true_count_tail(
    config: GameConfig,
    count_system: CountSystem,
    cards_dealt: int,
    threshold: int,
) -> Iterator[tuple[int, ...]]:
    full_rank_count = config.deck_count * 4
    rank_count = len(RANK_LIST)
    if cards_dealt < 0 or cards_dealt > full_rank_count * rank_count:
        raise ValueError("cards_dealt outside shoe")
    cards_left = config.deck_count * 48 - cards_dealt
    decks_left = max(cards_left / 48, 0.25)
    required_running_count = threshold * decks_left
    tag_list = tuple(count_system.tags[rank] - count_system.tag_offset for rank in RANK_LIST)

    def remaining_bound(index: int, remaining_cards: int, reverse: bool) -> float:
        total = 0.0
        cards_left_to_place = remaining_cards
        for tag in sorted(tag_list[index:], reverse=reverse):
            count = min(full_rank_count, cards_left_to_place)
            total += count * tag
            cards_left_to_place -= count
            if cards_left_to_place == 0:
                break
        return total

    def extend(
        index: int,
        prefix: tuple[int, ...],
        remaining_cards: int,
        running_count: float,
    ) -> Iterator[tuple[int, ...]]:
        if index == rank_count:
            if remaining_cards == 0 and _rounded_true_count(running_count, cards_dealt, config) >= threshold:
                yield prefix
            return
        remaining_ranks = rank_count - index
        minimum_here = max(0, remaining_cards - full_rank_count * (remaining_ranks - 1))
        maximum_here = min(full_rank_count, remaining_cards)
        tag = tag_list[index]
        for count in range(minimum_here, maximum_here + 1):
            next_running_count = running_count + count * tag
            next_remaining_cards = remaining_cards - count
            ranks_after = remaining_ranks - 1
            if next_remaining_cards > full_rank_count * ranks_after:
                continue
            if next_running_count + remaining_bound(index + 1, next_remaining_cards, True) < required_running_count:
                continue
            yield from extend(index + 1, (*prefix, count), next_remaining_cards, next_running_count)

    yield from extend(0, (), cards_dealt, 0.0)


def _checkpoint_key(payload: dict[str, Any]) -> str:
    counts = payload["removed_counts"]
    return f"{payload['cards_dealt']}:{','.join(str(counts[rank]) for rank in RANK_LIST)}"


def read_checkpoint(path: Path) -> dict[str, CertifiedStateResult]:
    if not path.exists():
        return {}
    state_by_key: dict[str, CertifiedStateResult] = {}
    with path.open() as checkpoint:
        for line in checkpoint:
            if not line.strip():
                continue
            payload = json.loads(line)
            removed_counts = tuple(int(payload["removed_counts"][rank]) for rank in RANK_LIST)
            state = CertifiedStateResult(
                cards_dealt=int(payload["cards_dealt"]),
                removed_counts=removed_counts,
                probability=float(payload["probability"]),
                true_count=int(payload["true_count"]),
                bet=int(payload["bet"]),
                composition_ev=float(payload["composition_ev"]),
                contribution=float(payload["contribution"]),
            )
            state_by_key[_checkpoint_key(payload)] = state
    return state_by_key


def conservative_ev_bound_per_unit(config: GameConfig) -> float:
    """Return a deliberately wide per-unit bound for composition EV targets."""
    maximum_wager_multiplier = 2 ** config.max_double_count
    maximum_bonus_multiplier = 3.0
    return maximum_wager_multiplier * maximum_bonus_multiplier


def certification_status_from_file(path: str) -> dict[str, object]:
    payload = json.loads(Path(path).read_text())
    depth_results = payload.get("depth_results", [])
    return {
        "path": path,
        "certified": bool(payload.get("certified")),
        "complete": bool(payload.get("complete")),
        "ev_target": payload.get("ev_target"),
        "lower_bound": payload.get("lower_bound"),
        "upper_bound": payload.get("upper_bound"),
        "expected_profit": payload.get("expected_profit"),
        "depth_count": len(depth_results),
        "complete_depth_count": sum(1 for depth in depth_results if depth.get("complete")),
        "processed_probability_min": min(
            (float(depth.get("processed_probability", 0.0)) for depth in depth_results),
            default=0.0,
        ),
    }


def _composition_ev_worker(queue: Queue, config: GameConfig, rank_counts: RankCounts, ev_target: CompositionEvTarget) -> None:
    try:
        queue.put(("ok", composition_ev(config, rank_counts, ev_target)))
    except Exception as error:  # pragma: no cover - exercised through parent error path
        queue.put(("error", repr(error)))


def composition_ev_with_timeout(
    config: GameConfig,
    rank_counts: RankCounts,
    ev_target: CompositionEvTarget,
    timeout_seconds: float | None,
) -> float | None:
    if timeout_seconds is None:
        return composition_ev(config, rank_counts, ev_target)
    queue: Queue = Queue()
    process = Process(target=_composition_ev_worker, args=(queue, config, rank_counts, ev_target))
    process.start()
    process.join(timeout_seconds)
    if process.is_alive():
        process.terminate()
        process.join()
        return None
    status, payload = queue.get()
    if status == "error":
        raise RuntimeError(payload)
    return float(payload)


def _validate_certification_limits(
    config: GameConfig,
    depths: tuple[int, ...],
    max_states: int | None,
    ev_bound_per_unit: float | None,
    max_seconds: float | None,
    state_timeout_seconds: float | None,
) -> None:
    if not depths:
        raise ValueError("at least one depth is required")
    if any(depth < 0 or depth >= config.deck_count * 48 for depth in depths):
        raise ValueError("depths must be inside the shoe")
    if max_states is not None and max_states < 1:
        raise ValueError("max_states must be positive")
    if ev_bound_per_unit is not None and ev_bound_per_unit <= 0:
        raise ValueError("ev_bound_per_unit must be positive")
    if max_seconds is not None and max_seconds <= 0:
        raise ValueError("max_seconds must be positive")
    if state_timeout_seconds is not None and state_timeout_seconds <= 0:
        raise ValueError("state_timeout_seconds must be positive")


def _positive_threshold(bucket_results: tuple[CertifiedBucketResult, ...]) -> int | None:
    true_count_list = sorted({bucket.true_count for bucket in bucket_results})
    for threshold in true_count_list:
        active_bucket_list = [
            bucket
            for bucket in bucket_results
            if bucket.true_count >= threshold and bucket.probability > 0
        ]
        if active_bucket_list and all(bucket.lower_bound_per_unit > 0 for bucket in active_bucket_list):
            return threshold
    return None


def _bucket_result_from_states(
    config: GameConfig,
    count_system: CountSystem,
    states: tuple[CertifiedStateResult, ...],
    depths: tuple[int, ...],
    ev_target: CompositionEvTarget,
    complete: bool,
    checkpoint_path: str | None,
) -> BucketCertificationResult:
    probability_by_count: dict[int, float] = {}
    contribution_by_count: dict[int, float] = {}
    state_count_by_count: dict[int, int] = {}
    for state in states:
        probability = state.probability / len(depths)
        true_count = true_count_for_removed_counts(state.removed_counts, config, count_system)
        probability_by_count[true_count] = probability_by_count.get(true_count, 0.0) + probability
        contribution_by_count[true_count] = (
            contribution_by_count.get(true_count, 0.0) + probability * state.composition_ev
        )
        state_count_by_count[true_count] = state_count_by_count.get(true_count, 0) + 1

    bucket_results = []
    ev_bound = conservative_ev_bound_per_unit(config)
    for true_count in sorted(probability_by_count):
        probability = probability_by_count[true_count]
        expected_ev = contribution_by_count[true_count]
        conditional_ev = expected_ev / probability if probability else 0.0
        bucket_results.append(
            CertifiedBucketResult(
                true_count=true_count,
                complete=complete,
                state_count=state_count_by_count[true_count],
                probability=probability,
                expected_ev_per_unit=expected_ev,
                conditional_ev_per_unit=conditional_ev,
                lower_bound_per_unit=conditional_ev if complete else -ev_bound,
                upper_bound_per_unit=conditional_ev if complete else ev_bound,
            )
        )

    bucket_tuple = tuple(bucket_results)
    positive_true_counts = tuple(
        bucket.true_count
        for bucket in bucket_tuple
        if bucket.probability > 0 and bucket.lower_bound_per_unit > 0
    )
    threshold = _positive_threshold(bucket_tuple) if complete else None
    expected_profit_at_min_bet = (
        sum(
            bucket.probability * config.min_bet * bucket.conditional_ev_per_unit
            for bucket in bucket_tuple
            if threshold is not None and bucket.true_count >= threshold
        )
        if threshold is not None
        else 0.0
    )
    return BucketCertificationResult(
        method="EXACT_HYPERGEOMETRIC_TRUE_COUNT_BUCKET_CERTIFICATION",
        ev_target=ev_target,
        certified=threshold is not None and expected_profit_at_min_bet > 0,
        complete=complete,
        depths=depths,
        bucket_results=bucket_tuple,
        positive_true_counts=positive_true_counts,
        recommended_ramp=((-99, 0), (threshold, config.min_bet)) if threshold is not None else None,
        expected_profit_at_min_bet=expected_profit_at_min_bet,
        checkpoint_path=checkpoint_path,
    )


def certify_true_count_buckets(
    config: GameConfig,
    count_system: CountSystem,
    depths: tuple[int, ...],
    ev_target: CompositionEvTarget = "bounded-no-split-redouble-player",
    checkpoint_path: str | None = None,
    max_states: int | None = None,
    ev_bound_per_unit: float | None = None,
    max_seconds: float | None = None,
    state_timeout_seconds: float | None = None,
) -> BucketCertificationResult:
    """Certify count buckets before converting them into a betting ramp."""
    _validate_certification_limits(
        config,
        depths,
        max_states,
        ev_bound_per_unit,
        max_seconds,
        state_timeout_seconds,
    )
    checkpoint = Path(checkpoint_path) if checkpoint_path else None
    state_by_key = read_checkpoint(checkpoint) if checkpoint else {}
    if checkpoint:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    started_at = time.monotonic()

    processed_states: list[CertifiedStateResult] = []
    complete = True
    new_state_count = 0

    output = checkpoint.open("a") if checkpoint else None
    try:
        for depth in depths:
            for removed_counts in iter_removed_count_vectors(config.deck_count * 4, len(RANK_LIST), depth):
                if max_seconds is not None and time.monotonic() - started_at >= max_seconds:
                    complete = False
                    break
                if max_states is not None and new_state_count >= max_states:
                    complete = False
                    break

                key = f"{depth}:{','.join(str(count) for count in removed_counts)}"
                state_probability = removed_count_probability(config, removed_counts)
                true_count = true_count_for_removed_counts(removed_counts, config, count_system)
                cached = state_by_key.get(key)
                if cached is not None:
                    state = CertifiedStateResult(
                        cards_dealt=depth,
                        removed_counts=removed_counts,
                        probability=state_probability,
                        true_count=true_count,
                        bet=0,
                        composition_ev=cached.composition_ev,
                        contribution=state_probability * cached.composition_ev,
                    )
                else:
                    rank_counts = rank_counts_after_removal(config, removed_counts)
                    calculated_ev = composition_ev_with_timeout(
                        config,
                        rank_counts,
                        ev_target,
                        state_timeout_seconds,
                    )
                    if calculated_ev is None:
                        complete = False
                        break
                    state_ev = calculated_ev
                    state = CertifiedStateResult(
                        cards_dealt=depth,
                        removed_counts=removed_counts,
                        probability=state_probability,
                        true_count=true_count,
                        bet=0,
                        composition_ev=state_ev,
                        contribution=state_probability * state_ev,
                    )
                    state_by_key[state.key] = state
                    if output:
                        output.write(json.dumps(state.as_dict(), sort_keys=True) + "\n")
                        output.flush()
                    new_state_count += 1

                processed_states.append(state)
            if not complete:
                break
    finally:
        if output:
            output.close()

    probability_by_depth: dict[int, float] = {}
    for state in processed_states:
        probability_by_depth[state.cards_dealt] = probability_by_depth.get(state.cards_dealt, 0.0) + state.probability
    complete = complete and all(
        math.isclose(probability_by_depth.get(depth, 0.0), 1.0, abs_tol=1e-12)
        for depth in depths
    )
    return _bucket_result_from_states(
        config,
        count_system,
        tuple(processed_states),
        depths,
        ev_target,
        complete,
        str(checkpoint) if checkpoint else None,
    )


def certify_true_count_tail(
    config: GameConfig,
    count_system: CountSystem,
    cards_dealt: int,
    threshold: int,
    ev_target: CompositionEvTarget = "bounded-no-split-redouble-player",
    checkpoint_path: str | None = None,
    max_states: int | None = None,
    ev_bound_per_unit: float | None = None,
    max_seconds: float | None = None,
    state_timeout_seconds: float | None = None,
    minimum_tail_probability: float = 0.0,
) -> TailCertificationResult:
    if minimum_tail_probability < 0:
        raise ValueError("minimum_tail_probability cannot be negative")
    _validate_certification_limits(
        config,
        (cards_dealt,),
        max_states,
        ev_bound_per_unit,
        max_seconds,
        state_timeout_seconds,
    )
    checkpoint = Path(checkpoint_path) if checkpoint_path else None
    state_by_key = read_checkpoint(checkpoint) if checkpoint else {}
    if checkpoint:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    started_at = time.monotonic()
    complete = True
    new_state_count = 0
    processed_states: list[CertifiedStateResult] = []

    output = checkpoint.open("a") if checkpoint else None
    try:
        for removed_counts in iter_removed_count_vectors_for_true_count_tail(
            config,
            count_system,
            cards_dealt,
            threshold,
        ):
            if max_seconds is not None and time.monotonic() - started_at >= max_seconds:
                complete = False
                break
            if max_states is not None and new_state_count >= max_states:
                complete = False
                break

            key = f"{cards_dealt}:{','.join(str(count) for count in removed_counts)}"
            cached = state_by_key.get(key)
            if cached is not None:
                processed_states.append(cached)
                continue

            probability = removed_count_probability(config, removed_counts)
            rank_counts = rank_counts_after_removal(config, removed_counts)
            state_ev = composition_ev_with_timeout(
                config,
                rank_counts,
                ev_target,
                state_timeout_seconds,
            )
            if state_ev is None:
                complete = False
                break
            state = CertifiedStateResult(
                cards_dealt=cards_dealt,
                removed_counts=removed_counts,
                probability=probability,
                true_count=true_count_for_removed_counts(removed_counts, config, count_system),
                bet=config.min_bet,
                composition_ev=state_ev,
                contribution=probability * state_ev,
            )
            processed_states.append(state)
            state_by_key[state.key] = state
            if output:
                output.write(json.dumps(state.as_dict(), sort_keys=True) + "\n")
                output.flush()
            new_state_count += 1
    finally:
        if output:
            output.close()

    processed_tail_probability = sum(state.probability for state in processed_states)
    probability_by_true_count = true_count_probability_distribution(config, count_system, cards_dealt)
    tail_probability = sum(
        probability for true_count, probability in probability_by_true_count.items() if true_count >= threshold
    )
    expected_ev = sum(state.probability * state.composition_ev for state in processed_states)
    conditional_ev = expected_ev / processed_tail_probability if processed_tail_probability else 0.0
    ev_bound = ev_bound_per_unit or conservative_ev_bound_per_unit(config)
    lower_bound = conditional_ev if complete else -ev_bound
    upper_bound = conditional_ev if complete else ev_bound
    certified = complete and tail_probability > 0 and lower_bound > 0
    practical = certified and tail_probability >= minimum_tail_probability
    return TailCertificationResult(
        method="EXACT_HYPERGEOMETRIC_TRUE_COUNT_TAIL_CERTIFICATION",
        ev_target=ev_target,
        certified=certified,
        complete=complete,
        cards_dealt=cards_dealt,
        threshold=threshold,
        state_count=len(processed_states),
        tail_probability=tail_probability,
        processed_tail_probability=processed_tail_probability,
        minimum_tail_probability=minimum_tail_probability,
        practical=practical,
        expected_ev_per_unit=expected_ev,
        conditional_ev_per_unit=conditional_ev,
        lower_bound_per_unit=lower_bound,
        upper_bound_per_unit=upper_bound,
        recommended_ramp=((-99, 0), (threshold, config.min_bet)) if practical else None,
        checkpoint_path=str(checkpoint) if checkpoint else None,
    )


def _states_from_checkpoint(path: Path) -> tuple[CertifiedStateResult, ...]:
    state_by_key = read_checkpoint(path)
    return tuple(sorted(state_by_key.values(), key=lambda state: (state.cards_dealt, state.removed_counts)))


def _checkpoint_is_complete(states: tuple[CertifiedStateResult, ...], depths: tuple[int, ...]) -> bool:
    probability_by_depth: dict[int, float] = {}
    for state in states:
        if state.cards_dealt in depths:
            probability_by_depth[state.cards_dealt] = probability_by_depth.get(state.cards_dealt, 0.0) + state.probability
    return all(math.isclose(probability_by_depth.get(depth, 0.0), 1.0, abs_tol=1e-12) for depth in depths)


def _checkpoint_orientation_target(states: tuple[CertifiedStateResult, ...], config: GameConfig) -> tuple[float, ...]:
    depths = sorted({state.cards_dealt for state in states})
    depth_count = max(len(depths), 1)
    target = []
    for rank_index, _ in enumerate(RANK_LIST):
        value = sum(
            state.probability * state.removed_counts[rank_index] * state.composition_ev / depth_count
            for state in states
        )
        target.append(value)
    if all(math.isclose(value, target[0], abs_tol=1e-18) for value in target):
        return tuple(float(config.deck_count * 4 - index) for index, _ in enumerate(RANK_LIST))
    return tuple(target)


def search_bucket_counts_from_checkpoint(
    config: GameConfig,
    checkpoint_path: str,
    tag_level: int,
    finalist_count: int,
    max_counts: int | None = None,
    ev_target: CompositionEvTarget = "standing-grid",
) -> BucketSearchResult:
    from spanish_21.tag_optimizer import exhaustive_tag_vectors, normalize_tag_vector

    if tag_level < 1:
        raise ValueError("tag_level must be positive")
    if finalist_count < 1:
        raise ValueError("finalist_count must be positive")
    if max_counts is not None and max_counts < 1:
        raise ValueError("max_counts must be positive")

    path = Path(checkpoint_path)
    states = _states_from_checkpoint(path)
    depths = tuple(sorted({state.cards_dealt for state in states}))
    complete = _checkpoint_is_complete(states, depths)
    target = _checkpoint_orientation_target(states, config)
    seen: set[tuple[int, ...]] = set()
    finalists: list[BucketSearchItem] = []
    evaluated_count = 0

    for raw_tags in exhaustive_tag_vectors(tag_level):
        if all(tag == 0 for tag in raw_tags):
            continue
        tags = normalize_tag_vector(raw_tags, target)
        if len(set(tags)) == 1:
            continue
        if tags in seen:
            continue
        seen.add(tags)
        count_system = CountSystem(f"checkpoint-bucket-count-{evaluated_count + 1}", dict(zip(RANK_LIST, tags, strict=True)))
        bucket_result = _bucket_result_from_states(
            config,
            count_system,
            states,
            depths,
            ev_target,
            complete,
            checkpoint_path,
        )
        finalists.append(BucketSearchItem(count_system, bucket_result))
        finalists.sort(
            key=lambda item: (
                item.bucket_result.certified,
                item.bucket_result.expected_profit_at_min_bet,
                max(item.bucket_result.positive_true_counts, default=-99),
            ),
            reverse=True,
        )
        del finalists[finalist_count:]
        evaluated_count += 1
        if max_counts is not None and evaluated_count >= max_counts:
            break

    return BucketSearchResult(
        method="EXHAUSTIVE_TAG_SEARCH_OVER_CERTIFIED_BUCKET_CHECKPOINT",
        tag_level=tag_level,
        evaluated_count=evaluated_count,
        checkpoint_path=checkpoint_path,
        complete=complete,
        best=finalists[0] if finalists else None,
        finalists=tuple(finalists),
    )


def run_bucket_certification_job(
    config: GameConfig,
    count_system: CountSystem,
    depth_stages: tuple[tuple[int, ...], ...],
    checkpoint_dir: str,
    ev_target: CompositionEvTarget = "bounded-no-split-redouble-player",
    tag_level: int = 1,
    finalist_count: int = 20,
    max_counts: int | None = None,
    max_states: int | None = None,
    ev_bound_per_unit: float | None = None,
    max_seconds: float | None = None,
    state_timeout_seconds: float | None = None,
) -> BucketCertificationJobResult:
    if not depth_stages:
        raise ValueError("at least one depth stage is required")
    if finalist_count < 1:
        raise ValueError("finalist_count must be positive")
    output_dir = Path(checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stage_result_list: list[BucketCertificationStage] = []
    best: BucketSearchItem | None = None
    for stage_index, depth_list in enumerate(depth_stages, start=1):
        checkpoint_path = output_dir / f"bucket-stage-{stage_index}.jsonl"
        certification = certify_true_count_buckets(
            config,
            count_system,
            depth_list,
            ev_target=ev_target,
            checkpoint_path=str(checkpoint_path),
            max_states=max_states,
            ev_bound_per_unit=ev_bound_per_unit,
            max_seconds=max_seconds,
            state_timeout_seconds=state_timeout_seconds,
        )
        search = None
        if certification.complete:
            search = search_bucket_counts_from_checkpoint(
                config,
                str(checkpoint_path),
                tag_level,
                finalist_count,
                max_counts=max_counts,
                ev_target=ev_target,
            )
            if search.best and (best is None or _bucket_search_score(search.best) > _bucket_search_score(best)):
                best = search.best
        stage_result_list.append(BucketCertificationStage(depth_list, certification, search))
        if best and best.bucket_result.certified:
            break
        if not certification.complete:
            break

    return BucketCertificationJobResult(
        method="STAGED_TRUE_COUNT_BUCKET_CERTIFICATION_JOB",
        ev_target=ev_target,
        certified=bool(best and best.bucket_result.certified),
        checkpoint_dir=str(output_dir),
        stages=tuple(stage_result_list),
        best=best,
    )


def _bucket_search_score(item: BucketSearchItem) -> tuple[bool, float, int]:
    return (
        item.bucket_result.certified,
        item.bucket_result.expected_profit_at_min_bet,
        max(item.bucket_result.positive_true_counts, default=-99),
    )


def certify_count_strategy(
    config: GameConfig,
    count_system: CountSystem,
    candidate: StrategyCandidate,
    depths: tuple[int, ...],
    ev_target: CompositionEvTarget = "bounded-no-split-redouble-player",
    checkpoint_path: str | None = None,
    max_states: int | None = None,
    ev_bound_per_unit: float | None = None,
    max_seconds: float | None = None,
    state_timeout_seconds: float | None = None,
) -> CertificationResult:
    """Compute exact composition-weighted EV for configured depth slices.

    The certification domain is explicit: rank-only shoe compositions at the
    requested depths, weighted by the exact hypergeometric probability of those
    compositions. A positive result is a proof for this finite composition-EV
    proxy, not for every future full-game implementation detail.
    """
    _validate_certification_limits(
        config,
        depths,
        max_states,
        ev_bound_per_unit,
        max_seconds,
        state_timeout_seconds,
    )

    checkpoint = Path(checkpoint_path) if checkpoint_path else None
    state_by_key = read_checkpoint(checkpoint) if checkpoint else {}
    if checkpoint:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
    started_at = time.monotonic()

    depth_results: list[CertifiedDepthResult] = []
    total_expected_profit = 0.0
    total_expected_bet = 0.0
    total_lower_bound = 0.0
    total_upper_bound = 0.0
    complete = True
    ev_bound = ev_bound_per_unit or conservative_ev_bound_per_unit(config)

    for depth in depths:
        processed_states: list[CertifiedStateResult] = []
        depth_complete = True
        new_state_count = 0

        output = checkpoint.open("a") if checkpoint else None
        try:
            for removed_counts in iter_removed_count_vectors(config.deck_count * 4, len(RANK_LIST), depth):
                if max_seconds is not None and time.monotonic() - started_at >= max_seconds:
                    depth_complete = False
                    break
                key = f"{depth}:{','.join(str(count) for count in removed_counts)}"
                cached = state_by_key.get(key)
                if cached is not None:
                    processed_states.append(cached)
                    continue
                if max_states is not None and new_state_count >= max_states:
                    depth_complete = False
                    break

                probability = removed_count_probability(config, removed_counts)
                rank_counts = rank_counts_after_removal(config, removed_counts)
                state_true_count = true_count_for_removed_counts(removed_counts, config, count_system)
                bet = bet_for_count(candidate, state_true_count, config)
                state_ev = composition_ev_with_timeout(
                    config,
                    rank_counts,
                    ev_target,
                    state_timeout_seconds,
                )
                if state_ev is None:
                    depth_complete = False
                    break
                state = CertifiedStateResult(
                    cards_dealt=depth,
                    removed_counts=removed_counts,
                    probability=probability,
                    true_count=state_true_count,
                    bet=bet,
                    composition_ev=state_ev,
                    contribution=probability * bet * state_ev,
                )
                processed_states.append(state)
                state_by_key[state.key] = state
                if output:
                    output.write(json.dumps(state.as_dict(), sort_keys=True) + "\n")
                    output.flush()
                new_state_count += 1
        finally:
            if output:
                output.close()

        if max_seconds is not None and time.monotonic() - started_at >= max_seconds:
            depth_complete = False
            # Do not start later depths after the time budget is spent.
            # They will be represented by no processed states in this run.
            remaining_depths = depths[len(depth_results) + 1:]
        else:
            remaining_depths = ()

        processed_probability = sum(state.probability for state in processed_states)
        expected_profit = sum(state.contribution for state in processed_states)
        expected_bet = sum(state.probability * state.bet for state in processed_states)
        remaining_probability = max(0.0, 1.0 - processed_probability)
        depth_complete = depth_complete and math.isclose(processed_probability, 1.0, abs_tol=1e-12)
        unprocessed_risk = remaining_probability * config.max_bet * ev_bound
        lower_bound = expected_profit - unprocessed_risk
        upper_bound = expected_profit + unprocessed_risk
        complete = complete and depth_complete
        total_expected_profit += expected_profit / len(depths)
        total_expected_bet += expected_bet / len(depths)
        total_lower_bound += lower_bound / len(depths)
        total_upper_bound += upper_bound / len(depths)
        depth_results.append(
            CertifiedDepthResult(
                cards_dealt=depth,
                complete=depth_complete,
                state_count=len(processed_states),
                processed_probability=processed_probability,
                expected_profit=expected_profit,
                expected_bet=expected_bet,
                lower_bound=lower_bound,
                upper_bound=upper_bound,
                remaining_probability=remaining_probability,
            )
        )

        for skipped_depth in remaining_depths:
            complete = False
            lower_bound = -(config.max_bet * ev_bound)
            upper_bound = config.max_bet * ev_bound
            total_lower_bound += lower_bound / len(depths)
            total_upper_bound += upper_bound / len(depths)
            depth_results.append(
                CertifiedDepthResult(
                    cards_dealt=skipped_depth,
                    complete=False,
                    state_count=0,
                    processed_probability=0.0,
                    expected_profit=0.0,
                    expected_bet=0.0,
                    lower_bound=lower_bound,
                    upper_bound=upper_bound,
                    remaining_probability=1.0,
                )
            )
        if remaining_depths:
            break

    return CertificationResult(
        method="EXACT_HYPERGEOMETRIC_RANK_COMPOSITION_CERTIFICATION",
        ev_target=ev_target,
        certified=total_lower_bound > 0,
        complete=complete,
        depth_results=tuple(depth_results),
        expected_profit=total_expected_profit,
        expected_bet=total_expected_bet,
        lower_bound=total_lower_bound,
        upper_bound=total_upper_bound,
        ev_bound_per_unit=ev_bound,
        checkpoint_path=str(checkpoint) if checkpoint else None,
    )
