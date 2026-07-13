"""Candidate and count-system builders."""

from __future__ import annotations

import random
from collections.abc import Iterator
from itertools import combinations, islice, product

from spanish_21.config import (
    ACE_HEAVY_COUNT_TAGS,
    ACE_NEUTRAL_COUNT_TAGS,
    HI_LO_COUNT_TAGS,
    INVERSE_STARTING_COUNT_TAGS,
    LOW_CARD_HEAVY_COUNT_TAGS,
    CountSystem,
)
from spanish_21.simulator import StrategyCandidate, parse_index_key


def _index_sheet_is_unambiguous(index_sheet: dict[str, int]) -> bool:
    """Return false when two rules can demand different actions at the same TC."""
    rule_by_state: dict[str, list[tuple[int, str, str]]] = {}
    for key, threshold in index_sheet.items():
        state, action, direction = parse_index_key(key)
        rule_by_state.setdefault(state, []).append((threshold, action, direction))
    for rule_list in rule_by_state.values():
        probe_set = {
            probe
            for threshold, _, _ in rule_list
            for probe in (threshold - 1, threshold, threshold + 1)
        }
        for current_true_count in probe_set:
            matched = [
                rule for rule in rule_list
                if rule[2] == "ge" and current_true_count >= rule[0]
            ]
            matched.extend(
                rule for rule in rule_list
                if rule[2] == "lt" and current_true_count < rule[0]
            )
            ge_rules = [rule for rule in matched if rule[2] == "ge"]
            lt_rules = [rule for rule in matched if rule[2] == "lt"]
            best_rules: list[tuple[int, str, str]] = []
            if ge_rules:
                best_threshold = max(rule[0] for rule in ge_rules)
                best_rules.extend(rule for rule in ge_rules if rule[0] == best_threshold)
            if lt_rules:
                best_threshold = min(rule[0] for rule in lt_rules)
                best_rules.extend(rule for rule in lt_rules if rule[0] == best_threshold)
            if len({rule[1] for rule in best_rules}) > 1:
                return False
    return True


def starting_candidate_list() -> list[StrategyCandidate]:
    bet_spread_list = [
        ((0, 5), (2, 10), (4, 15), (6, 20)),
        ((0, 5), (1, 10), (3, 15), (5, 20)),
        ((0, 5), (1, 15), (3, 20)),
        ((-99, 5), (0, 10), (2, 20)),
        ((0, 5), (1, 20)),
        ((-2, 5), (0, 10), (1, 15), (2, 20)),
        ((-4, 5), (-1, 10), (1, 20)),
    ]
    index_sheet_list = [
        {},
        {"hard-16-vs-10": 0, "hard-15-vs-10": 3, "hard-16-vs-9": 4},
        {"hard-16-vs-10": -1, "hard-15-vs-10": 2, "hard-15-vs-9": 4, "hard-12-vs-3": 2},
        {"hard-16-vs-10": -2, "hard-15-vs-10": 1, "hard-14-vs-10": 4, "hard-13-vs-10": 6},
        {"hard-16-vs-10": -3, "hard-15-vs-10": 0, "hard-14-vs-10": 3, "hard-13-vs-10": 5, "hard-12-vs-2": 3},
        {"hard-17-vs-10": 4, "hard-16-vs-10": -4, "hard-15-vs-10": -1, "hard-15-vs-9": 2, "hard-14-vs-10": 2},
    ]
    candidate_list = []
    for bet_index, bet_spread in enumerate(bet_spread_list):
        for sheet_index, index_sheet in enumerate(index_sheet_list):
            candidate_list.append(StrategyCandidate(f"spread-{bet_index + 1}-index-{sheet_index + 1}", bet_spread, index_sheet))
    return candidate_list


def generated_bet_spread_list() -> list[tuple[tuple[int, int], ...]]:
    """Enumerate monotone $5-chip ramps over the practical TC -2..+7 range."""
    bet_spread_set: set[tuple[tuple[int, int], ...]] = set()
    threshold_pool = range(-2, 8)
    positive_bet_sequences = [
        bet_sequence
        for sequence_length in range(1, 5)
        for bet_sequence in combinations((5, 10, 15, 20), sequence_length)
    ]
    for bet_sequence in positive_bet_sequences:
        if bet_sequence[0] == 5:
            for threshold_list in combinations(threshold_pool, len(bet_sequence) - 1):
                ramp = ((-99, 5), *tuple(zip(threshold_list, bet_sequence[1:], strict=False)))
                bet_spread_set.add(ramp)
        for wong_in in range(-2, 4):
            later_threshold_pool = range(wong_in + 1, 8)
            for later_thresholds in combinations(later_threshold_pool, len(bet_sequence) - 1):
                ramp = ((-99, 0), (wong_in, bet_sequence[0]), *tuple(zip(later_thresholds, bet_sequence[1:], strict=False)))
                bet_spread_set.add(ramp)
    return sorted(bet_spread_set)


def generated_index_sheet_list() -> list[dict[str, int]]:
    important_play_list = [
        ("hard-17-vs-10", "surrender"),
        ("hard-17-vs-10", "stand"),
        ("hard-16-vs-10", "surrender"),
        ("hard-16-vs-10", "stand"),
        ("hard-16-vs-9", "stand"),
        ("hard-15-vs-10", "surrender"),
        ("hard-15-vs-10", "stand"),
        ("hard-15-vs-9", "stand"),
        ("hard-14-vs-10", "surrender"),
        ("hard-14-vs-10", "stand"),
        ("hard-13-vs-10", "stand"),
        ("hard-12-vs-2", "stand"),
        ("hard-12-vs-3", "stand"),
        ("hard-11-vs-10", "double"),
        ("hard-10-vs-10", "double"),
        ("hard-9-vs-7", "double"),
        ("soft-18-vs-9", "hit"),
        ("soft-18-vs-10", "hit"),
        ("soft-19-vs-6", "double"),
        ("hard-17-vs-11", "hit"),
        ("hard-16-vs-11", "surrender"),
        ("hard-15-vs-11", "surrender"),
        ("hard-14-vs-11", "surrender"),
        ("hard-11-vs-11", "double"),
        ("soft-18-vs-11", "hit"),
        ("pair-8-vs-11", "surrender"),
    ]
    template_list = [
        {},
        {"hard-16-vs-10:stand": -4, "hard-15-vs-10:stand": -1, "hard-14-vs-10:stand": 2},
        {"hard-16-vs-10:stand": -3, "hard-15-vs-10:stand": 0, "hard-15-vs-9:stand": 2, "hard-14-vs-10:stand": 4},
        {"hard-16-vs-10:surrender": 1, "hard-15-vs-10:surrender": 2, "hard-14-vs-10:surrender": 4},
        {"hard-11-vs-10:double": -1, "hard-10-vs-10:double": 2, "soft-19-vs-6:double": 1},
    ]
    index_sheet_list = list(template_list)
    for state_key, action in important_play_list:
        for threshold in range(-4, 7):
            index_sheet_list.append({f"{state_key}:{action}": threshold})
    for first_play, second_play in combinations(important_play_list, 2):
        first_key = f"{first_play[0]}:{first_play[1]}"
        second_key = f"{second_play[0]}:{second_play[1]}"
        for first_threshold in range(-3, 5, 2):
            for second_threshold in range(-3, 5, 2):
                index_sheet_list.append({first_key: first_threshold, second_key: second_threshold})
    return [sheet for sheet in index_sheet_list if _index_sheet_is_unambiguous(sheet)]


def generated_candidate_iter() -> Iterator[StrategyCandidate]:
    yield from starting_candidate_list()
    for bet_index, bet_spread in enumerate(generated_bet_spread_list(), start=1):
        for sheet_index, index_sheet in enumerate(generated_index_sheet_list(), start=1):
            yield StrategyCandidate(f"generated-spread-{bet_index}-index-{sheet_index}", bet_spread, index_sheet)


def generated_candidate_list(max_candidates: int = 100_000) -> list[StrategyCandidate]:
    """Materialize a bounded prefix; use generated_candidate_iter for streaming."""
    if max_candidates < 1:
        raise ValueError("max_candidates must be positive")
    return list(islice(generated_candidate_iter(), max_candidates))


def bet_only_candidate_list() -> list[StrategyCandidate]:
    candidate_list = []
    for bet_index, bet_spread in enumerate(generated_bet_spread_list(), start=1):
        candidate_list.append(StrategyCandidate(f"bet-only-spread-{bet_index}", bet_spread, {}))
    return candidate_list


def candidate_list_for_bet_spreads(bet_spread_list: list[tuple[tuple[int, int], ...]]) -> list[StrategyCandidate]:
    candidate_list = []
    index_sheet_list = generated_index_sheet_list()
    for bet_index, bet_spread in enumerate(bet_spread_list, start=1):
        for sheet_index, index_sheet in enumerate(index_sheet_list, start=1):
            candidate_list.append(StrategyCandidate(f"stage-spread-{bet_index}-index-{sheet_index}", bet_spread, index_sheet))
    return candidate_list


def insurance_variant_list(candidate_list: list[StrategyCandidate]) -> list[StrategyCandidate]:
    variant_list: list[StrategyCandidate] = []
    for candidate in candidate_list:
        variant_list.append(candidate)
        for threshold in range(-1, 9):
            variant_list.append(
                StrategyCandidate(
                    f"{candidate.name}-insurance-{threshold}",
                    candidate.bet_by_true_count,
                    candidate.index_by_key,
                    threshold,
                )
            )
    return variant_list


def broad_index_candidate_list() -> list[StrategyCandidate]:
    best_bet_spread = ((0, 5), (1, 10), (2, 20))
    index_play_list = [
        ("hard-17-vs-10", "surrender"),
        ("hard-17-vs-10", "stand"),
        ("hard-16-vs-10", "surrender"),
        ("hard-16-vs-10", "stand"),
        ("hard-16-vs-9", "surrender"),
        ("hard-16-vs-9", "stand"),
        ("hard-15-vs-10", "surrender"),
        ("hard-15-vs-10", "stand"),
        ("hard-15-vs-9", "surrender"),
        ("hard-15-vs-9", "stand"),
        ("hard-14-vs-10", "surrender"),
        ("hard-14-vs-10", "stand"),
        ("hard-14-vs-9", "surrender"),
        ("hard-14-vs-9", "stand"),
        ("hard-14-vs-8", "stand"),
        ("hard-14-vs-7", "stand"),
        ("hard-14-vs-6", "hit"),
        ("hard-14-vs-5", "hit"),
        ("hard-14-vs-4", "hit"),
        ("hard-14-vs-3", "stand"),
        ("hard-14-vs-2", "stand"),
        ("hard-13-vs-10", "surrender"),
        ("hard-13-vs-10", "stand"),
        ("hard-13-vs-9", "surrender"),
        ("hard-13-vs-9", "stand"),
        ("hard-13-vs-8", "stand"),
        ("hard-13-vs-7", "stand"),
        ("hard-13-vs-6", "hit"),
        ("hard-13-vs-5", "hit"),
        ("hard-13-vs-4", "hit"),
        ("hard-13-vs-3", "stand"),
        ("hard-13-vs-2", "stand"),
        ("hard-12-vs-10", "surrender"),
        ("hard-12-vs-10", "stand"),
        ("hard-12-vs-9", "surrender"),
        ("hard-12-vs-9", "stand"),
        ("hard-12-vs-8", "stand"),
        ("hard-12-vs-7", "stand"),
        ("hard-12-vs-6", "hit"),
        ("hard-12-vs-5", "hit"),
        ("hard-12-vs-4", "hit"),
        ("hard-12-vs-3", "stand"),
        ("hard-12-vs-2", "stand"),
        ("hard-11-vs-10", "double"),
        ("hard-10-vs-10", "double"),
        ("hard-10-vs-9", "double"),
        ("hard-9-vs-7", "double"),
        ("hard-9-vs-6", "double"),
        ("soft-19-vs-6", "double"),
        ("soft-18-vs-10", "hit"),
        ("soft-18-vs-9", "hit"),
        ("soft-18-vs-6", "double"),
        ("soft-17-vs-6", "double"),
        ("soft-17-vs-5", "double"),
    ]
    split_play_list = [
        ("pair-A-vs-5", "split"),
        ("pair-A-vs-6", "split"),
        ("pair-A-vs-7", "split"),
        ("pair-A-vs-8", "split"),
        ("pair-A-vs-9", "split"),
        ("pair-A-vs-10", "split"),
        ("pair-9-vs-7", "split"),
        ("pair-9-vs-10", "split"),
        ("pair-8-vs-9", "split"),
        ("pair-8-vs-10", "split"),
        ("pair-7-vs-8", "split"),
        ("pair-7-vs-9", "split"),
        ("pair-6-vs-7", "split"),
        ("pair-6-vs-8", "split"),
        ("pair-5-vs-9", "split"),
        ("pair-5-vs-10", "split"),
        ("pair-4-vs-5", "split"),
        ("pair-4-vs-6", "split"),
        ("pair-3-vs-8", "split"),
        ("pair-3-vs-9", "split"),
        ("pair-2-vs-8", "split"),
        ("pair-2-vs-9", "split"),
        ("pair-8-vs-10", "surrender"),
        ("pair-7-vs-10", "surrender"),
        ("pair-6-vs-10", "surrender"),
        ("pair-5-vs-10", "double"),
        ("pair-5-vs-9", "double"),
    ]
    all_play_list = [*index_play_list, *split_play_list]
    candidate_list = [StrategyCandidate("broad-index-base", best_bet_spread, {})]
    threshold_list = [-5, -3, -1, 0, 1, 2, 3, 4, 5, 6]
    for play_index, (state_key, action) in enumerate(all_play_list, start=1):
        for threshold in threshold_list:
            index_key = f"{state_key}:{action}"
            candidate_list.append(StrategyCandidate(f"broad-index-{play_index}-{threshold}", best_bet_spread, {index_key: threshold}))
    for first_index, first_play in enumerate(all_play_list[:32], start=1):
        for second_index, second_play in enumerate(all_play_list[first_index:48], start=first_index + 1):
            for threshold in (-3, 0, 2, 4):
                first_key = f"{first_play[0]}:{first_play[1]}"
                second_key = f"{second_play[0]}:{second_play[1]}"
                index_sheet = {first_key: threshold, second_key: threshold}
                if not _index_sheet_is_unambiguous(index_sheet):
                    continue
                candidate_list.append(
                    StrategyCandidate(f"broad-pair-{first_index}-{second_index}-{threshold}", best_bet_spread, index_sheet)
                )
    return candidate_list


def comprehensive_index_candidate_list(
    bet_spread: tuple[tuple[int, int], ...],
) -> list[StrategyCandidate]:
    """Generate every single-rule deviation in the declared state/TC grid."""
    play_set: set[tuple[str, str]] = set()
    dealer_value_list = range(2, 12)
    for total in range(8, 21):
        for dealer_value in dealer_value_list:
            for action in ("hit", "stand", "double", "surrender"):
                play_set.add((f"hard-{total}-vs-{dealer_value}", action))
    for total in range(13, 21):
        for dealer_value in dealer_value_list:
            for action in ("hit", "stand", "double", "surrender"):
                play_set.add((f"soft-{total}-vs-{dealer_value}", action))
    for pair in ("A", "2", "3", "4", "5", "6", "7", "8", "9", "J"):
        for dealer_value in dealer_value_list:
            for action in ("hit", "stand", "double", "split", "surrender"):
                play_set.add((f"pair-{pair}-vs-{dealer_value}", action))
    for total in range(8, 21):
        for dealer_value in dealer_value_list:
            for action in ("stand", "double", "surrender"):
                play_set.add((f"doubled-hard-{total}-vs-{dealer_value}", action))
    for total in range(13, 21):
        for dealer_value in dealer_value_list:
            for action in ("stand", "double", "surrender"):
                play_set.add((f"doubled-soft-{total}-vs-{dealer_value}", action))
    for card_count in range(3, 8):
        for total in range(12, 21):
            for dealer_value in dealer_value_list:
                for action in ("hit", "stand", "double"):
                    play_set.add((f"{card_count}card-hard-{total}-vs-{dealer_value}", action))
        for total in range(13, 21):
            for dealer_value in dealer_value_list:
                for action in ("hit", "stand", "double"):
                    play_set.add((f"{card_count}card-soft-{total}-vs-{dealer_value}", action))
    candidate_list = [StrategyCandidate("comprehensive-base", bet_spread, {})]
    for play_index, (state_key, action) in enumerate(sorted(play_set), start=1):
        for threshold in range(-6, 9):
            key = f"{state_key}:{action}"
            candidate_list.append(
                StrategyCandidate(f"comprehensive-{play_index}-{threshold}", bet_spread, {key: threshold})
            )
    return candidate_list


def combine_index_finalists(candidate_list: list[StrategyCandidate], maximum_rules: int = 3) -> list[StrategyCandidate]:
    combined_list = list(candidate_list)
    seen_set = {(candidate.bet_by_true_count, tuple(sorted(candidate.index_by_key.items()))) for candidate in combined_list}
    for rule_count in range(2, maximum_rules + 1):
        for selection in combinations(candidate_list, rule_count):
            if len({candidate.bet_by_true_count for candidate in selection}) != 1:
                continue
            index_sheet: dict[str, int] = {}
            state_set: set[str] = set()
            valid = True
            for candidate in selection:
                if len(candidate.index_by_key) != 1:
                    valid = False
                    break
                key, threshold = next(iter(candidate.index_by_key.items()))
                state = key.split(":", 1)[0]
                if state in state_set:
                    valid = False
                    break
                state_set.add(state)
                index_sheet[key] = threshold
            if not valid:
                continue
            spread = selection[0].bet_by_true_count
            signature = (spread, tuple(sorted(index_sheet.items())))
            if signature in seen_set:
                continue
            seen_set.add(signature)
            combined_list.append(
                StrategyCandidate(f"combined-{len(combined_list)}", spread, index_sheet)
            )
    return combined_list


def fallback_count_system_list() -> list[CountSystem]:
    return [
        CountSystem(),
        CountSystem("hi-lo-spanish", HI_LO_COUNT_TAGS),
        CountSystem("ace-neutral-spanish", ACE_NEUTRAL_COUNT_TAGS),
        CountSystem("ace-heavy-spanish", ACE_HEAVY_COUNT_TAGS),
        CountSystem("low-card-heavy-spanish", LOW_CARD_HEAVY_COUNT_TAGS),
        CountSystem("inverse-starting-count", INVERSE_STARTING_COUNT_TAGS),
    ]


def _effective_tag_signature(tag_by_rank: dict[str, int]) -> tuple[tuple[str, int], ...]:
    tag_sum = sum(tag_by_rank.values())
    return tuple(sorted((rank, len(tag_by_rank) * tag - tag_sum) for rank, tag in tag_by_rank.items()))


def generated_count_system_list() -> list[CountSystem]:
    count_system_list = [
        CountSystem(),
        CountSystem("hi-lo-spanish", HI_LO_COUNT_TAGS),
        CountSystem("ace-neutral-spanish", ACE_NEUTRAL_COUNT_TAGS),
        CountSystem("ace-heavy-spanish", ACE_HEAVY_COUNT_TAGS),
        CountSystem("low-card-heavy-spanish", LOW_CARD_HEAVY_COUNT_TAGS),
    ]
    rank_option_by_rank = {
        "A": [-3, -2, -1, 0],
        "faces": [-2, -1, 0],
        "9": [-1, 0, 1],
        "8": [-1, 0, 1],
        "7": [-1, 0, 1],
        "6": [0, 1, 2],
        "5": [1, 2, 3],
        "4": [1, 2, 3],
        "3": [0, 1, 2],
        "2": [0, 1, 2],
    }
    random_source = random.Random(144)
    seen_tag_set = {_effective_tag_signature(count_system.tags) for count_system in count_system_list}
    while len(count_system_list) < 401:
        tag_by_rank = dict(LOW_CARD_HEAVY_COUNT_TAGS)
        changed_rank_count = random_source.randint(1, 5)
        for rank in random_source.sample(list(rank_option_by_rank), changed_rank_count):
            tag = random_source.choice(rank_option_by_rank[rank])
            if rank == "faces":
                tag_by_rank.update(dict.fromkeys(("J", "Q", "K"), tag))
            else:
                tag_by_rank[rank] = tag
        tag_key = _effective_tag_signature(tag_by_rank)
        if tag_key in seen_tag_set:
            continue
        seen_tag_set.add(tag_key)
        count_system_list.append(CountSystem(f"generated-count-{len(count_system_list)}", tag_by_rank))
    return count_system_list


def count_probe_candidate_list() -> list[StrategyCandidate]:
    return [
        StrategyCandidate("probe-flat", ((-99, 5),), {}),
        StrategyCandidate("probe-conservative", ((-99, 5), (2, 10), (4, 20)), {}),
        StrategyCandidate("probe-aggressive", ((-99, 5), (1, 10), (2, 20)), {}),
        StrategyCandidate("probe-wong", ((-99, 0), (1, 5), (2, 20)), {}),
    ]


EXHAUSTIVE_COUNT_RANKS = ("A", "2", "3", "4", "5", "6", "7", "8", "9", "faces")


def count_tag_sum(tags: dict[str, int]) -> int:
    return tags["A"] + sum(tags[rank] for rank in "23456789") + tags["J"] + tags["Q"] + tags["K"]


def exhaustive_count_system_count(minimum_tag: int = -3, maximum_tag: int = 3) -> int:
    """Return the number of count systems when J/Q/K share one tag."""
    if minimum_tag > maximum_tag:
        raise ValueError("minimum_tag cannot exceed maximum_tag")
    return (maximum_tag - minimum_tag + 1) ** len(EXHAUSTIVE_COUNT_RANKS)


def exhaustive_count_system_from_index(
    index: int,
    minimum_tag: int = -3,
    maximum_tag: int = 3,
) -> CountSystem:
    """Return the tied-face count system at a stable base-N grid index."""
    total_count = exhaustive_count_system_count(minimum_tag, maximum_tag)
    if not 0 <= index < total_count:
        raise ValueError("count-system index is outside the exhaustive grid")
    tag_width = maximum_tag - minimum_tag + 1
    remaining_index = index
    tag_list = [minimum_tag] * len(EXHAUSTIVE_COUNT_RANKS)
    for position in range(len(EXHAUSTIVE_COUNT_RANKS) - 1, -1, -1):
        tag_list[position] = minimum_tag + remaining_index % tag_width
        remaining_index //= tag_width
    tag_by_rank = dict(zip(EXHAUSTIVE_COUNT_RANKS, tag_list, strict=True))
    face_tag = tag_by_rank.pop("faces")
    tag_by_rank.update({"J": face_tag, "Q": face_tag, "K": face_tag})
    return CountSystem(f"exhaustive-{minimum_tag}-to-{maximum_tag}-{index}", tag_by_rank)


def sampled_exhaustive_count_indices(
    sample_count: int,
    seed: int,
    minimum_tag: int = -3,
    maximum_tag: int = 3,
) -> tuple[int, ...]:
    """Deterministically sample grid indices without replacement."""
    total_count = exhaustive_count_system_count(minimum_tag, maximum_tag)
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    if sample_count > total_count:
        raise ValueError("sample_count cannot exceed the exhaustive grid size")
    random_source = random.Random(seed)
    return tuple(sorted(random_source.sample(range(total_count), sample_count)))


def exhaustive_count_system_index(
    tags: dict[str, int],
    minimum_tag: int = -3,
    maximum_tag: int = 3,
) -> int:
    if not (tags["J"] == tags["Q"] == tags["K"]):
        raise ValueError("count-system index requires tied J/Q/K tags")
    tag_by_rank = {rank: tags["J"] if rank == "faces" else tags[rank] for rank in EXHAUSTIVE_COUNT_RANKS}
    tag_width = maximum_tag - minimum_tag + 1
    index = 0
    for rank in EXHAUSTIVE_COUNT_RANKS:
        tag = tag_by_rank[rank]
        if tag < minimum_tag or tag > maximum_tag:
            raise ValueError("count tag is outside the exhaustive grid")
        index = index * tag_width + tag - minimum_tag
    return index


def sampled_balanced_count_system_list(
    sample_count: int,
    seed: int,
    minimum_tag: int = -2,
    maximum_tag: int = 2,
    fixed_tags: dict[str, int] | None = None,
) -> list[tuple[int, CountSystem]]:
    if sample_count < 1:
        raise ValueError("sample_count must be positive")
    fixed_tags = fixed_tags or {}
    total_count = exhaustive_count_system_count(minimum_tag, maximum_tag)
    random_source = random.Random(seed)
    seen_index_set: set[int] = set()
    result_list: list[tuple[int, CountSystem]] = []
    while len(result_list) < sample_count:
        index = random_source.randrange(total_count)
        if index in seen_index_set:
            continue
        count_system = exhaustive_count_system_from_index(index, minimum_tag, maximum_tag)
        if any(count_system.tags[rank] != tag for rank, tag in fixed_tags.items()):
            continue
        if count_tag_sum(count_system.tags) != 0:
            continue
        seen_index_set.add(index)
        result_list.append((index, count_system))
    return result_list


def exhaustive_count_system_iter(
    minimum_tag: int = -3,
    maximum_tag: int = 3,
) -> Iterator[CountSystem]:
    """Yield every integer tag vector with J/Q/K tied together."""
    if minimum_tag > maximum_tag:
        raise ValueError("minimum_tag cannot exceed maximum_tag")
    for index in range(exhaustive_count_system_count(minimum_tag, maximum_tag)):
        yield exhaustive_count_system_from_index(index, minimum_tag, maximum_tag)


def local_count_system_list(
    center_tags: dict[str, int],
    minimum_tag: int = -2,
    maximum_tag: int = 2,
    radius: int = 1,
    balanced_only: bool = False,
) -> list[tuple[int, CountSystem]]:
    """Return tied-face count systems within a Chebyshev tag radius of a center."""
    if radius < 0:
        raise ValueError("radius cannot be negative")
    center = CountSystem("local-center", center_tags)
    if not (center.tags["J"] == center.tags["Q"] == center.tags["K"]):
        raise ValueError("local search requires tied J/Q/K tags")
    option_list = []
    for rank in EXHAUSTIVE_COUNT_RANKS:
        center_tag = center.tags["J"] if rank == "faces" else center.tags[rank]
        option_list.append(range(max(minimum_tag, center_tag - radius), min(maximum_tag, center_tag + radius) + 1))

    result_list: list[tuple[int, CountSystem]] = []
    for local_index, tag_tuple in enumerate(product(*option_list)):
        tag_by_rank = dict(zip(EXHAUSTIVE_COUNT_RANKS, tag_tuple, strict=True))
        face_tag = tag_by_rank.pop("faces")
        tag_by_rank.update({"J": face_tag, "Q": face_tag, "K": face_tag})
        if balanced_only and count_tag_sum(tag_by_rank) != 0:
            continue
        result_list.append((local_index, CountSystem(f"local-{local_index}", tag_by_rank)))
    return result_list


PRACTICAL_HARD_16_INDEX = {
    "hard-16-vs-10:surrender:ge": 0,
    "hard-16-vs-10:hit:lt": 0,
    "hard-16-vs-11:surrender:ge": 0,
    "hard-16-vs-11:hit:lt": 0,
}


def practical_exhaustive_candidate() -> StrategyCandidate:
    """Fixed play-all ramp and the requested hard-16 surrender exception."""
    return StrategyCandidate(
        "practical-tc-ramp",
        ((-99, 5), (2, 10), (3, 20)),
        PRACTICAL_HARD_16_INDEX,
    )


def exhaustive_candidate_by_name(name: str) -> StrategyCandidate:
    play_all_tc2_ramp = practical_exhaustive_candidate()
    candidate_by_name = {
        "play-all": play_all_tc2_ramp,
        "play-all-tc2-ramp": play_all_tc2_ramp,
        "wong-tc1-ramp": StrategyCandidate(
            "wong-tc1-ramp",
            ((-99, 0), (1, 5), (2, 10), (3, 20)),
            PRACTICAL_HARD_16_INDEX,
        ),
        "wong-tc1-max": StrategyCandidate(
            "wong-tc1-max",
            ((-99, 0), (1, 20)),
            PRACTICAL_HARD_16_INDEX,
        ),
        "wong-tc2-ramp": StrategyCandidate(
            "wong-tc2-ramp",
            ((-99, 0), (2, 10), (3, 20)),
            PRACTICAL_HARD_16_INDEX,
        ),
        "wong-tc3-max": StrategyCandidate(
            "wong-tc3-max",
            ((-99, 0), (3, 20)),
            PRACTICAL_HARD_16_INDEX,
        ),
    }
    try:
        return candidate_by_name[name]
    except KeyError as error:
        raise ValueError(f"unknown exhaustive candidate: {name}") from error
