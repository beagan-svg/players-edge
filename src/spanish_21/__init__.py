"""Spanish 21 simulator and counting strategy search.

Public layering:

- :mod:`spanish_21.config` - immutable ``GameConfig``, ``CountSystem``, and
  ``SearchConfig`` value objects plus the named count-tag tables.
- :mod:`spanish_21.simulator` - the finite-shoe game engine and a single
  deterministic ``simulate_session`` entry point.
- :mod:`spanish_21.candidates` - pure builders for bet ramps, index sheets,
  strategy candidates, and card-count systems.
- :mod:`spanish_21.search` - Monte Carlo scoring and staged-search orchestration.
- :mod:`spanish_21.index_solver` - paired finite-shoe initial-action discovery.
"""

from spanish_21.config import CountSystem, GameConfig, SearchConfig
from spanish_21.simulator import StrategyCandidate, simulate_session

__all__ = [
    "CountSystem",
    "GameConfig",
    "SearchConfig",
    "StrategyCandidate",
    "simulate_session",
]
