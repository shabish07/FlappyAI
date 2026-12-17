from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

FP_SCALE: int = 1 << 20  # 1,048,576 (exact flappybird.io fixed point unit)

ARTIFACTS_DIR = Path("artifacts")
DATASET_PATH = ARTIFACTS_DIR / "oracle_dataset.npz"
BASE_POLICY_PATH = ARTIFACTS_DIR / "policy.pt"
PRUNED_POLICY_PATH = ARTIFACTS_DIR / "pruned_policy.pt"
BASE_AGENT_JS_PATH = ARTIFACTS_DIR / "agent_base.js"
PRUNED_AGENT_JS_PATH = ARTIFACTS_DIR / "agent_pruned.js"


def to_fp(value: float) -> int:
    return int(round(value * FP_SCALE))


def trunc_div(a: int, b: int) -> int:
    """Exact JS Math.trunc(a / b) integer division toward zero."""
    return a // b if a >= 0 else -((-a) // b)


@dataclass(frozen=True)
class PhysicsConfig:
    """Bit-exact flappybird.io v4 physics constants (120 Hz, +Y up, bird at x=0)."""

    tick_hz: int = 120
    gravity: float = 5.0
    flap_velocity: float = 1.4
    fall_cap: float = 2.2
    ground_y: float = -0.975
    bird_radius: float = 0.068
    pipe_width: float = 0.26
    pipe_speed: float = 0.6
    pipe_spawn_x: float = 1.2
    pipe_despawn_x: float = -1.2
    pipe_spacing: float = 1.0
    first_pipe_step: int = 180
    pipe_gap: float = 0.47
    opening_pipe_gaps: tuple[float, ...] = (0.62, 0.59, 0.56, 0.53, 0.50)
    pipe_min_y: float = -0.2
    pipe_max_y: float = 0.8


@dataclass(frozen=True)
class TrainConfig:
    hidden_dims: tuple[int, ...] = (32, 32)
    oracle_samples: int = 60_000
    dagger_rounds: int = 15
    epochs_per_round: int = 12
    batch_size: int = 2048
    lr: float = 3e-3
    weight_decay: float = 1e-4
    seed: int = 42


@dataclass(frozen=True)
class PruneConfig:
    finetune_epochs: int = 6
    finetune_lr: float = 1e-3
    batch_size: int = 2048
    imp_step_fraction: float = 0.20
    greedy_threshold: int = 24
    verify_seeds: int = 100
    pipes_per_seed: int = 1_000  # 100,000 total verification pipes
