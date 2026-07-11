"""Checkpointed exhaustive validators for count-derived betting strategies."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from multiprocessing import Process, Queue
from pathlib import Path
from typing import Any

from spanish_21.compositions import CompositionEvTarget, composition_ev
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
