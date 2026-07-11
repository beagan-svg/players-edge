"""Brute-force count-tag optimization against finite-shoe EV targets."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass

from spanish_21.compositions import CompositionEvTarget, CompositionTarget, reachable_composition_targets
from spanish_21.config import GameConfig
from spanish_21.derivation import exact_standing_eor
from spanish_21.simulator import RANK_LIST


@dataclass(frozen=True)
class TagCandidateScore:
    tags: dict[str, int]
    mse: float
    mae: float
    correlation: float
    ev_captured: float
    slope: float
    intercept: float
    balanced: bool
    initial_running_count: int

    def as_dict(self) -> dict[str, object]:
        return {
            "tags": self.tags,
            "mse": self.mse,
            "mae": self.mae,
            "correlation": self.correlation,
            "ev_captured": self.ev_captured,
            "slope": self.slope,
            "intercept": self.intercept,
            "balanced": self.balanced,
            "initial_running_count": self.initial_running_count,
        }


@dataclass(frozen=True)
class TagSearchResult:
    method: str
    tag_level: int
    candidate_count: int
    target_summary: dict[str, object]
    best: TagCandidateScore
    finalists: tuple[TagCandidateScore, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "tag_level": self.tag_level,
            "candidate_count": self.candidate_count,
            "target_summary": self.target_summary,
            "best": self.best.as_dict(),
            "finalists": [candidate.as_dict() for candidate in self.finalists],
        }


def _center(values: tuple[float, ...]) -> tuple[float, ...]:
    average = sum(values) / len(values)
    return tuple(value - average for value in values)


def _dot(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return sum(a * b for a, b in zip(left, right, strict=True))


def _tag_gcd(tags: tuple[int, ...]) -> int:
    nonzero = [abs(tag) for tag in tags if tag]
    if not nonzero:
        return 1
    divisor = nonzero[0]
    for tag in nonzero[1:]:
        divisor = math.gcd(divisor, tag)
    return divisor


def normalize_tag_vector(tags: tuple[int, ...], target: tuple[float, ...]) -> tuple[int, ...]:
    """Normalize scalar/sign-equivalent tag vectors.

    Sign is oriented so a higher tag means higher finite-shoe EOR for the target
    vector. This avoids ranking a count separately from its sign-flipped twin.
    """
    if len(tags) != len(RANK_LIST):
        raise ValueError("tag vector must contain one value per rank")
    if all(tag == 0 for tag in tags):
        raise ValueError("tag vector cannot be all zero")
    divisor = _tag_gcd(tags)
    normalized = tuple(tag // divisor for tag in tags)
    target_centered = _center(target)
    tag_centered = _center(tuple(float(tag) for tag in normalized))
    target_dot = _dot(tag_centered, target_centered)
    first_nonzero = next(tag for tag in normalized if tag)
    if target_dot < 0 or (target_dot == 0 and first_nonzero < 0):
        normalized = tuple(-tag for tag in normalized)
    return normalized


def score_tag_vector(
    tags: tuple[int, ...],
    eor_by_rank: dict[str, float],
    config: GameConfig,
) -> TagCandidateScore:
    """Score tags by linear fit against rank EOR."""
    y = tuple(eor_by_rank[rank] for rank in RANK_LIST)
    x = tuple(float(tag) for tag in tags)
    x_centered = _center(x)
    y_centered = _center(y)
    x_var = _dot(x_centered, x_centered)
    y_var = _dot(y_centered, y_centered)
    slope = _dot(x_centered, y_centered) / x_var if x_var else 0.0
    intercept = sum(y) / len(y) - slope * sum(x) / len(x)
    prediction = tuple(intercept + slope * value for value in x)
    errors = tuple(predicted - actual for predicted, actual in zip(prediction, y, strict=True))
    mse = sum(error * error for error in errors) / len(errors)
    mae = sum(abs(error) for error in errors) / len(errors)
    correlation = _dot(x_centered, y_centered) / (x_var * y_var) ** 0.5 if x_var and y_var else 0.0
    ev_captured = 1.0 - mse / (y_var / len(y)) if y_var else 0.0
    tag_map = dict(zip(RANK_LIST, tags, strict=True))
    balanced = sum(tag_map[rank] * 4 for rank in RANK_LIST) == 0
    initial_running_count = -sum(tag_map[rank] * config.deck_count * 4 for rank in RANK_LIST)
    return TagCandidateScore(
        tags=tag_map,
        mse=mse,
        mae=mae,
        correlation=correlation,
        ev_captured=ev_captured,
        slope=slope,
        intercept=intercept,
        balanced=balanced,
        initial_running_count=initial_running_count,
    )


def _linear_fit(signal: tuple[float, ...], target: tuple[float, ...]) -> tuple[float, float]:
    signal_centered = _center(signal)
    target_centered = _center(target)
    signal_var = _dot(signal_centered, signal_centered)
    slope = _dot(signal_centered, target_centered) / signal_var if signal_var else 0.0
    intercept = sum(target) / len(target) - slope * sum(signal) / len(signal)
    return intercept, slope


def score_tag_vector_on_compositions(
    tags: tuple[int, ...],
    targets: tuple[CompositionTarget, ...],
    config: GameConfig,
) -> TagCandidateScore:
    """Score tags by linear fit from removed-card count signal to composition EV."""
    tag_map = dict(zip(RANK_LIST, tags, strict=True))
    signal = tuple(
        float(sum(tag * removed for tag, removed in zip(tags, target.removed_counts(config.deck_count), strict=True)))
        for target in targets
    )
    y = tuple(target.ev for target in targets)
    intercept, slope = _linear_fit(signal, y)
    prediction = tuple(intercept + slope * value for value in signal)
    errors = tuple(predicted - actual for predicted, actual in zip(prediction, y, strict=True))
    mse = sum(error * error for error in errors) / len(errors)
    mae = sum(abs(error) for error in errors) / len(errors)
    signal_centered = _center(signal)
    y_centered = _center(y)
    signal_var = _dot(signal_centered, signal_centered)
    y_var = _dot(y_centered, y_centered)
    correlation = (
        _dot(signal_centered, y_centered) / (signal_var * y_var) ** 0.5
        if signal_var and y_var
        else 0.0
    )
    ev_captured = 1.0 - mse / (y_var / len(y)) if y_var else 0.0
    balanced = sum(tag_map[rank] * 4 for rank in RANK_LIST) == 0
    initial_running_count = -sum(tag_map[rank] * config.deck_count * 4 for rank in RANK_LIST)
    return TagCandidateScore(
        tags=tag_map,
        mse=mse,
        mae=mae,
        correlation=correlation,
        ev_captured=ev_captured,
        slope=slope,
        intercept=intercept,
        balanced=balanced,
        initial_running_count=initial_running_count,
    )


def exhaustive_tag_vectors(tag_level: int) -> Iterator[tuple[int, ...]]:
    if tag_level < 1:
        raise ValueError("tag_level must be positive")
    return itertools.product(range(-tag_level, tag_level + 1), repeat=len(RANK_LIST))


def brute_force_eor_tag_search(
    config: GameConfig,
    tag_level: int = 1,
    finalist_count: int = 20,
) -> TagSearchResult:
    """Exhaustively search normalized tag vectors against exact standing EOR."""
    if finalist_count < 1:
        raise ValueError("finalist_count must be positive")
    eor_by_rank = exact_standing_eor(config)
    target = tuple(eor_by_rank[rank] for rank in RANK_LIST)
    seen: set[tuple[int, ...]] = set()
    finalists: list[TagCandidateScore] = []
    candidate_count = 0

    for raw_tags in exhaustive_tag_vectors(tag_level):
        if all(tag == 0 for tag in raw_tags):
            continue
        normalized = normalize_tag_vector(raw_tags, target)
        if normalized in seen:
            continue
        seen.add(normalized)
        candidate_count += 1
        score = score_tag_vector(normalized, eor_by_rank, config)
        finalists.append(score)
        finalists.sort(key=lambda item: (item.ev_captured, -item.mse, item.correlation), reverse=True)
        del finalists[finalist_count:]

    return TagSearchResult(
        method="EXHAUSTIVE_NORMALIZED_TAG_SEARCH_OVER_EXACT_STANDING_EOR",
        tag_level=tag_level,
        candidate_count=candidate_count,
        target_summary={"kind": "exact_standing_eor", "eor_by_rank": eor_by_rank},
        best=finalists[0],
        finalists=tuple(finalists),
    )


def brute_force_composition_tag_search(
    config: GameConfig,
    tag_level: int = 1,
    finalist_count: int = 20,
    sample_count: int = 80,
    seed: int = 21,
    ev_target: CompositionEvTarget = "standing-grid",
) -> TagSearchResult:
    """Exhaustively search normalized tags against reachable composition EV targets."""
    if finalist_count < 1:
        raise ValueError("finalist_count must be positive")
    targets = reachable_composition_targets(config, sample_count, seed, ev_target)
    target_ev = tuple(target.ev for target in targets)
    eor_by_rank = exact_standing_eor(config)
    sign_target = tuple(eor_by_rank[rank] for rank in RANK_LIST)
    seen: set[tuple[int, ...]] = set()
    finalists: list[TagCandidateScore] = []
    candidate_count = 0

    for raw_tags in exhaustive_tag_vectors(tag_level):
        if all(tag == 0 for tag in raw_tags):
            continue
        normalized = normalize_tag_vector(raw_tags, sign_target)
        if normalized in seen:
            continue
        seen.add(normalized)
        candidate_count += 1
        score = score_tag_vector_on_compositions(normalized, targets, config)
        finalists.append(score)
        finalists.sort(key=lambda item: (item.ev_captured, -item.mse, item.correlation), reverse=True)
        del finalists[finalist_count:]

    return TagSearchResult(
        method="EXHAUSTIVE_NORMALIZED_TAG_SEARCH_OVER_REACHABLE_COMPOSITION_EV",
        tag_level=tag_level,
        candidate_count=candidate_count,
        target_summary={
            "kind": "reachable_composition_ev",
            "ev_target": ev_target,
            "sample_count": len(targets),
            "seed": seed,
            "min_cards_dealt": min(target.cards_dealt for target in targets),
            "max_cards_dealt": max(target.cards_dealt for target in targets),
            "ev_min": min(target_ev),
            "ev_max": max(target_ev),
        },
        best=finalists[0],
        finalists=tuple(finalists),
    )
