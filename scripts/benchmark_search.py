from __future__ import annotations

import argparse
import itertools
import time
from dataclasses import dataclass

from spanish_21 import candidates
from spanish_21.config import GameConfig, SearchConfig
from spanish_21.search import exhaustive_count_sweep


@dataclass(frozen=True)
class BenchmarkResult:
    workers: int
    batch_size: int
    chunksize: int
    count_systems: int
    elapsed: float

    @property
    def count_systems_per_second(self) -> float:
        return self.count_systems / self.elapsed if self.elapsed else 0.0


def run_trial(workers: int, batch_size: int, chunksize: int, count_systems: int, rounds: int) -> BenchmarkResult:
    game_config = GameConfig(bonus_after_split=False)
    search_config = SearchConfig(rounds=rounds, sessions_per_candidate=1, worker_count=workers)
    started_at = time.perf_counter()
    exhaustive_count_sweep(
        game_config,
        search_config,
        candidates.practical_exhaustive_candidate(),
        minimum_tag=-2,
        maximum_tag=2,
        max_count_systems=count_systems,
        task_batch_size=batch_size,
        process_chunksize=chunksize,
    )
    return BenchmarkResult(workers, batch_size, chunksize, count_systems, time.perf_counter() - started_at)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--count-systems", type=int, default=20)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8, 11])
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[0, 4, 11, 22, 44, 88])
    parser.add_argument("--chunksizes", type=int, nargs="+", default=[1])
    args = parser.parse_args()

    result_list = [
        run_trial(workers, batch_size, chunksize, args.count_systems, args.rounds)
        for workers, batch_size, chunksize in itertools.product(args.workers, args.batch_sizes, args.chunksizes)
    ]
    print("rank,workers,batch_size,chunksize,count_systems,elapsed,count_systems_per_second")
    for rank, result in enumerate(
        sorted(result_list, key=lambda item: item.count_systems_per_second, reverse=True),
        start=1,
    ):
        print(
            f"{rank},{result.workers},{result.batch_size},{result.chunksize},{result.count_systems},"
            f"{result.elapsed:.3f},{result.count_systems_per_second:.3f}"
        )


if __name__ == "__main__":
    main()
