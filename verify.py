from __future__ import annotations

import atexit
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import os

import numpy as np

from config import PhysicsConfig, PruneConfig
from sim import FlappySim

NumpyWeights = list[tuple[np.ndarray, np.ndarray, bool]]


@dataclass(frozen=True)
class VerifyReport:
    passed: bool
    pipes_cleared: int
    failure_reason: str | None = None


def build_adversarial_suites(cfg: PhysicsConfig) -> dict[str, list[float]]:
    lo = cfg.pipe_min_y
    hi = cfg.pipe_max_y
    mid = 0.5 * (lo + hi)
    return {
        "max_to_min_alternating": [lo, hi] * 25,
        "min_to_max_alternating": [hi, lo] * 25,
        "ceiling_hug": [hi] * 40,
        "floor_hug": [lo] * 40,
        "staircase": [lo, mid, hi, mid] * 15,
    }


def _numpy_predict(weights: NumpyWeights, state: np.ndarray) -> int:
    x = state
    for w, b, use_relu in weights:
        x = w @ x + b
        if use_relu:
            x = np.maximum(0.0, x)
    return int(x[0] > 0.0)


def _run_seed_batch(
    args: tuple[PhysicsConfig, NumpyWeights, list[int], int],
) -> tuple[bool, int, str | None]:
    """Top level worker function (picklable for Windows multiprocessing)."""
    phys_cfg, weights, seeds, pipes_per_seed = args
    cleared_total = 0
    for seed in seeds:
        sim = FlappySim(phys_cfg, seed=10_000 + seed)
        state = sim.extract_features()
        while sim.alive and sim.score < pipes_per_seed:
            action = _numpy_predict(weights, state)
            state, _ = sim.step(flap=bool(action))
        cleared_total += sim.score
        if not sim.alive:
            return False, cleared_total, f"Seed {seed} crashed at pipe {sim.score}"
    return True, cleared_total, None


class Verifier:
    """Deterministic 0 crash verification gate using parallel CPU workers."""

    def __init__(
        self,
        phys_cfg: PhysicsConfig,
        prune_cfg: PruneConfig,
        max_workers: int | None = None,
    ) -> None:
        self.phys_cfg = phys_cfg
        self.prune_cfg = prune_cfg
        self.adversarial = build_adversarial_suites(phys_cfg)
        self.max_workers = max_workers or max(1, (os.cpu_count() or 4) - 1)
        self._pool = ProcessPoolExecutor(max_workers=self.max_workers)
        atexit.register(self._pool.shutdown, wait=False)

    def evaluate(self, weights: NumpyWeights, quick: bool = False) -> VerifyReport:
        total_pipes = 0

        # Gate 1: Fast sequential check on adversarial suites (fails fast in <50ms)
        for name, gaps in self.adversarial.items():
            sim = FlappySim(self.phys_cfg, scripted_gaps=gaps)
            state = sim.extract_features()
            while sim.alive and sim.score < len(gaps):
                action = _numpy_predict(weights, state)
                state, _ = sim.step(flap=bool(action))
            total_pipes += sim.score
            if not sim.alive:
                return VerifyReport(
                    passed=False,
                    pipes_cleared=total_pipes,
                    failure_reason=f"Adversarial suite '{name}' crashed at pipe {sim.score}",
                )

        # Gate 2: Parallel multi-seed rollout across all CPU cores
        n_seeds = 10 if quick else self.prune_cfg.verify_seeds
        pipes_per = 200 if quick else self.prune_cfg.pipes_per_seed

        chunks = [list(range(i, n_seeds, self.max_workers)) for i in range(self.max_workers)]
        tasks = [(self.phys_cfg, weights, c, pipes_per) for c in chunks if c]

        for ok, cleared, err in self._pool.map(_run_seed_batch, tasks):
            total_pipes += cleared
            if not ok:
                return VerifyReport(passed=False, pipes_cleared=total_pipes, failure_reason=err)

        return VerifyReport(passed=True, pipes_cleared=total_pipes)
