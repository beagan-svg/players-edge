"""Human-readable reports for supported count strategies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from spanish_21.simulator import RANK_LIST


def _load(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def write_strategy_evidence_report(
    validated_count_path: str,
    certification_path: str,
    output_path: str,
) -> None:
    validated = _load(validated_count_path)
    certification_payload = _load(certification_path)
    certification = certification_payload.get("best", {}).get("certification", certification_payload)
    tags = validated["tags"]
    candidate = validated["candidate"]
    validation = validated["validation"]

    lines = [
        "# Spanish 21 Count Strategy Evidence Report",
        "",
        "## Bottom Line",
        "",
        "This report recommends the count with the strongest support currently produced by the project. It is not labeled guaranteed unless the certification lower bound is positive.",
        "",
        "```text",
        "COUNT TAGS",
        "",
        *[f"{rank} = {tags[rank]}" for rank in RANK_LIST],
        "```",
        "",
        "## Betting Ramp",
        "",
        "```text",
        *[f"true count >= {threshold}: bet {bet}" for threshold, bet in candidate["bet_by_true_count"]],
        "```",
        "",
        "## Evidence",
        "",
        f"- Simulated rounds: `{validation['rounds_total']}`",
        f"- Simulated EV per hand: `{validation['ev_per_hand']:.6f}`",
        f"- 95% lower profit bound per session: `{validation['lower_95_profit_per_session']:.2f}`",
        f"- Certification target checked: `{certification['ev_target']}`",
        f"- Certification complete: `{'yes' if certification['complete'] else 'no'}`",
        f"- Certification lower bound: `{certification['lower_bound']:.6f}`",
        f"- Certified positive: `{'yes' if certification['certified'] else 'no'}`",
        "",
        "## Beginner Translation",
        "",
        "The simulation says this count made money over the tested rounds. The certification check is stricter: it tries to prove the result on exact shoe-composition slices. Right now the certification lower bound is not positive, so the strategy is supported by simulation but not proven positive.",
        "",
        "## Next Step",
        "",
        "Keep promoting candidates through deeper certification slices and replace the bounded EV target with fuller exact split-aware player EV before calling any strategy proven.",
        "",
    ]
    Path(output_path).write_text("\n".join(lines))
