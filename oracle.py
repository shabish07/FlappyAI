from __future__ import annotations

import numpy as np

from config import (
    ARTIFACTS_DIR,
    DATASET_PATH,
    FP_SCALE,
    PhysicsConfig,
    PruneConfig,
    TrainConfig,
    to_fp,
)
from sim import FlappySim
from verify import Verifier


class RolloutOracle:
    """Physics-exact ballistic-apex expert for 120 Hz flappybird.io."""

    def __init__(self, hover_offset: float = 0.11) -> None:
        self._hover_offset_fp = to_fp(hover_offset)

    def _is_flap_arc_safe(self, sim: FlappySim) -> bool:
        probe = sim.clone()
        rise_ticks = int((probe.cfg.flap_velocity / probe.cfg.gravity) * probe.cfg.tick_hz) + 4
        for i in range(rise_ticks):
            _, alive = probe.step(flap=(i == 0))
            if not alive:
                return False
        return True

    def decide(self, sim: FlappySim) -> int:
        noop_probe = sim.clone()
        _, alive_after_noop = noop_probe.step(flap=False)
        if not alive_after_noop:
            return 1

        p1, _ = sim.upcoming_pipes()
        if p1 is None:
            target_y = (sim._pipe_min_y + sim._pipe_max_y) // 2 - self._hover_offset_fp
        else:
            target_y = p1.gap_y - self._hover_offset_fp

        if sim.bird_vy > 0:
            vy = sim.bird_vy / FP_SCALE
            projected_y = sim.bird_y + to_fp((vy * vy) / (2.0 * sim.cfg.gravity))
        else:
            projected_y = sim.bird_y

        if projected_y <= target_y and self._is_flap_arc_safe(sim):
            return 1
        return 0


def verify_oracle(phys_cfg: PhysicsConfig, oracle: RolloutOracle, verifier: Verifier) -> None:
    for name, gaps in verifier.adversarial.items():
        sim = FlappySim(phys_cfg, scripted_gaps=gaps)
        while sim.alive and sim.score < len(gaps):
            sim.step(flap=bool(oracle.decide(sim)))
        if not sim.alive:
            raise RuntimeError(f"Oracle failed adversarial suite '{name}' at pipe {sim.score}")

    for seed in range(10):
        sim = FlappySim(phys_cfg, seed=50_000 + seed)
        while sim.alive and sim.score < 200:
            sim.step(flap=bool(oracle.decide(sim)))
        if not sim.alive:
            raise RuntimeError(f"Oracle failed random seed {seed} at pipe {sim.score}")

    print("[Oracle] Verified 0 crashes across all adversarial suites and sanity rollouts.")


def collect_dataset(
    phys_cfg: PhysicsConfig,
    oracle: RolloutOracle,
    verifier: Verifier,
    num_samples: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    states: list[np.ndarray] = []
    labels: list[float] = []

    for gaps in verifier.adversarial.values():
        sim = FlappySim(phys_cfg, scripted_gaps=gaps)
        while sim.alive and sim.score < len(gaps):
            s = sim.extract_features()
            a = oracle.decide(sim)
            states.append(s)
            labels.append(float(a))
            sim.step(flap=bool(a))

    ep_seed = seed
    while len(states) < num_samples:
        sim = FlappySim(phys_cfg, seed=ep_seed)
        ep_seed += 1
        while sim.alive and len(states) < num_samples and sim.score < 150:
            s = sim.extract_features()
            a = oracle.decide(sim)
            states.append(s)
            labels.append(float(a))
            sim.step(flap=bool(a))

    return np.stack(states), np.array(labels, dtype=np.float32)


def main() -> None:
    phys_cfg, train_cfg, prune_cfg = PhysicsConfig(), TrainConfig(), PruneConfig()
    verifier = Verifier(phys_cfg, prune_cfg)
    oracle = RolloutOracle()

    verify_oracle(phys_cfg, oracle, verifier)
    x_data, y_data = collect_dataset(
        phys_cfg, oracle, verifier, train_cfg.oracle_samples, seed=train_cfg.seed
    )

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    np.savez_compressed(DATASET_PATH, x=x_data, y=y_data)
    print(f"[Oracle] Saved {len(x_data):,} labeled states -> {DATASET_PATH}")


if __name__ == "__main__":
    main()