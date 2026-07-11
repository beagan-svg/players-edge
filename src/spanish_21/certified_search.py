"""Certification-aware count and betting-ramp search."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from spanish_21 import candidates
from spanish_21.certification import CertificationResult, certify_count_strategy
from spanish_21.compositions import CompositionEvTarget
from spanish_21.config import CountSystem, GameConfig
from spanish_21.simulator import RANK_LIST, StrategyCandidate


@dataclass(frozen=True)
class CertifiedSearchItem:
    count_system: CountSystem
    candidate: StrategyCandidate
    certification: CertificationResult

    def as_dict(self) -> dict[str, object]:
        return {
            "count_system": {
                "name": self.count_system.name,
                "tags": self.count_system.tags,
            },
            "candidate": {
                "name": self.candidate.name,
                "bet_by_true_count": [list(item) for item in self.candidate.bet_by_true_count],
                "index_by_key": self.candidate.index_by_key,
                "insurance_true_count": self.candidate.insurance_true_count,
            },
            "certification": self.certification.as_dict(),
        }


@dataclass(frozen=True)
class CertifiedSearchResult:
    method: str
    depths: tuple[int, ...]
    ev_target: str
    evaluated_count: int
    eligible_count: int
    best: CertifiedSearchItem
    finalists: tuple[CertifiedSearchItem, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "depths": list(self.depths),
            "ev_target": self.ev_target,
            "evaluated_count": self.evaluated_count,
            "eligible_count": self.eligible_count,
            "best": self.best.as_dict(),
            "finalists": [item.as_dict() for item in self.finalists],
        }


@dataclass(frozen=True)
class StagedCertifiedSearchResult:
    method: str
    stages: tuple[CertifiedSearchResult, ...]

    @property
    def best(self) -> CertifiedSearchItem:
        return self.stages[-1].best

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "best": self.best.as_dict(),
            "stages": [stage.as_dict() for stage in self.stages],
        }


def _score_key(item: CertifiedSearchItem) -> tuple[bool, float, float, float]:
    result = item.certification
    return (
        result.certified,
        result.lower_bound,
        result.expected_profit,
        -result.expected_bet,
    )


def _checkpoint_path(directory: Path | None, count_system: CountSystem, candidate: StrategyCandidate) -> str | None:
    if directory is None:
        return None
    safe_name = f"{count_system.name}-{candidate.name}".replace("/", "_").replace(" ", "_")
    return str(directory / f"{safe_name}.jsonl")


def _unique_counts(items: tuple[CertifiedSearchItem, ...]) -> tuple[CountSystem, ...]:
    seen: set[tuple[str, tuple[tuple[str, int], ...]]] = set()
    result: list[CountSystem] = []
    for item in items:
        key = (item.count_system.name, tuple(sorted(item.count_system.tags.items())))
        if key in seen:
            continue
        seen.add(key)
        result.append(item.count_system)
    return tuple(result)


def _unique_candidates(items: tuple[CertifiedSearchItem, ...]) -> tuple[StrategyCandidate, ...]:
    seen: set[tuple[tuple[tuple[int, int], ...], tuple[tuple[str, int], ...], int | None]] = set()
    result: list[StrategyCandidate] = []
    for item in items:
        candidate = item.candidate
        key = (
            candidate.bet_by_true_count,
            tuple(sorted(candidate.index_by_key.items())),
            candidate.insurance_true_count,
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(candidate)
    return tuple(result)


def certification_aware_search(
    config: GameConfig,
    depths: tuple[int, ...],
    ev_target: CompositionEvTarget = "standing-grid",
    count_limit: int = 25,
    finalist_count: int = 10,
    checkpoint_dir: str | None = None,
    max_states: int | None = None,
    ev_bound_per_unit: float | None = None,
    minimum_expected_bet: float = 1.0,
    count_system_list: tuple[CountSystem, ...] | None = None,
    candidate_list: tuple[StrategyCandidate, ...] | None = None,
    max_seconds: float | None = None,
    state_timeout_seconds: float | None = None,
) -> CertifiedSearchResult:
    if count_limit < 1 or finalist_count < 1:
        raise ValueError("count_limit and finalist_count must be positive")
    if minimum_expected_bet < 0:
        raise ValueError("minimum_expected_bet cannot be negative")
    checkpoint_directory = Path(checkpoint_dir) if checkpoint_dir else None
    if checkpoint_directory:
        checkpoint_directory.mkdir(parents=True, exist_ok=True)

    count_system_tuple = count_system_list or tuple(candidates.generated_count_system_list()[:count_limit])
    candidate_tuple = candidate_list or tuple(candidates.count_probe_candidate_list())
    finalists: list[CertifiedSearchItem] = []
    evaluated_count = 0
    eligible_count = 0

    for count_system in count_system_tuple:
        for candidate in candidate_tuple:
            certification = certify_count_strategy(
                config,
                count_system,
                candidate,
                depths,
                ev_target=ev_target,
                checkpoint_path=_checkpoint_path(checkpoint_directory, count_system, candidate),
                max_states=max_states,
                ev_bound_per_unit=ev_bound_per_unit,
                max_seconds=max_seconds,
                state_timeout_seconds=state_timeout_seconds,
            )
            item = CertifiedSearchItem(count_system, candidate, certification)
            evaluated_count += 1
            if certification.expected_bet < minimum_expected_bet:
                continue
            eligible_count += 1
            finalists.append(item)
            finalists.sort(key=_score_key, reverse=True)
            del finalists[finalist_count:]

    if not finalists:
        raise ValueError("no candidates met the minimum expected bet requirement")

    return CertifiedSearchResult(
        method="CERTIFICATION_AWARE_COUNT_AND_RAMP_SEARCH",
        depths=depths,
        ev_target=ev_target,
        evaluated_count=evaluated_count,
        eligible_count=eligible_count,
        best=finalists[0],
        finalists=tuple(finalists),
    )


def staged_certification_aware_search(
    config: GameConfig,
    depth_stages: tuple[tuple[int, ...], ...],
    ev_target: CompositionEvTarget = "standing-grid",
    count_limit: int = 25,
    finalist_count: int = 10,
    checkpoint_dir: str | None = None,
    max_states: int | None = None,
    ev_bound_per_unit: float | None = None,
    minimum_expected_bet: float = 1.0,
    max_seconds: float | None = None,
    state_timeout_seconds: float | None = None,
) -> StagedCertifiedSearchResult:
    if not depth_stages:
        raise ValueError("at least one depth stage is required")
    stage_results: list[CertifiedSearchResult] = []
    promoted_counts: tuple[CountSystem, ...] | None = None
    promoted_candidates: tuple[StrategyCandidate, ...] | None = None

    for stage_index, depths in enumerate(depth_stages, start=1):
        stage_checkpoint_dir = str(Path(checkpoint_dir) / f"stage-{stage_index}") if checkpoint_dir else None
        result = certification_aware_search(
            config,
            depths,
            ev_target=ev_target,
            count_limit=count_limit,
            finalist_count=finalist_count,
            checkpoint_dir=stage_checkpoint_dir,
            max_states=max_states,
            ev_bound_per_unit=ev_bound_per_unit,
            minimum_expected_bet=minimum_expected_bet,
            count_system_list=promoted_counts,
            candidate_list=promoted_candidates,
            max_seconds=max_seconds,
            state_timeout_seconds=state_timeout_seconds,
        )
        stage_results.append(result)
        promoted_counts = _unique_counts(result.finalists)
        promoted_candidates = _unique_candidates(result.finalists)

    return StagedCertifiedSearchResult(
        method="STAGED_CERTIFICATION_AWARE_COUNT_AND_RAMP_SEARCH",
        stages=tuple(stage_results),
    )


def write_beginner_report(search_result: CertifiedSearchResult, output_path: str) -> None:
    best = search_result.best
    certification = best.certification
    tags = best.count_system.tags
    lines = [
        "# Spanish 21 Count Search Report",
        "",
        "## Plain-English Result",
        "",
        "The best supported strategy in this run is shown below. This is evidence from exact certification slices, not a promise that the strategy wins in every future shoe.",
        "",
        "```text",
        "FINAL SUPPORTED COUNT",
        "",
        *[f"{rank} = {tags[rank]}" for rank in RANK_LIST],
        "```",
        "",
        "## Betting Ramp",
        "",
        "```text",
        *[f"true count >= {threshold}: bet {bet}" for threshold, bet in best.candidate.bet_by_true_count],
        "```",
        "",
        "## Support Evidence",
        "",
        f"- Certification target: `{search_result.ev_target}`",
        f"- Depths checked: `{', '.join(str(depth) for depth in search_result.depths)}` cards dealt",
        f"- Strategies evaluated: `{search_result.evaluated_count}`",
        f"- Active strategies ranked: `{search_result.eligible_count}`",
        f"- Conservative lower bound: `{certification.lower_bound:.6f}`",
        f"- Expected profit estimate on certified slices: `{certification.expected_profit:.6f}`",
        f"- Upper bound: `{certification.upper_bound:.6f}`",
        f"- Certified positive: `{'yes' if certification.certified else 'no'}`",
        "",
        "## How To Read This",
        "",
        "The lower bound is the important number. If it is above zero, the checked slice is proven positive under the selected EV model. If it is below zero, the run did not prove a winning strategy.",
        "",
        "## Next Work",
        "",
        "Promote only finalists with the strongest lower bounds to deeper and more complete certification runs.",
        "",
    ]
    Path(output_path).write_text("\n".join(lines))


def certified_search_status(path: str) -> dict[str, object]:
    payload = json.loads(Path(path).read_text())
    best = payload["best"]
    certification = best["certification"]
    evaluated_count = payload.get("evaluated_count")
    eligible_count = payload.get("eligible_count")
    if evaluated_count is None and "stages" in payload:
        evaluated_count = sum(stage["evaluated_count"] for stage in payload["stages"])
        eligible_count = payload["stages"][-1]["eligible_count"]
    return {
        "path": path,
        "evaluated_count": evaluated_count,
        "eligible_count": eligible_count,
        "best_count": best["count_system"]["name"],
        "best_candidate": best["candidate"]["name"],
        "lower_bound": certification["lower_bound"],
        "expected_profit": certification["expected_profit"],
        "certified": certification["certified"],
    }
