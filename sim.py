from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Sequence

import numpy as np

from config import FP_SCALE, PhysicsConfig, to_fp, trunc_div

FEATURE_NAMES: tuple[str, ...] = (
    "dy_gap",       # Vertical distance from bird to upcoming gap center (+ when below)
    "vy",           # Bird vertical velocity (+ when rising)
    "dx_pipe",      # Horizontal distance to upcoming pipe's trailing edge
    "dy_next_gap",  # Height delta from current pipe gap to the following pipe gap
)


@dataclass
class Pipe:
    x: int
    gap_y: int
    half_gap: int
    passed: bool = False

    def clone(self) -> Pipe:
        return Pipe(self.x, self.gap_y, self.half_gap, self.passed)


class FlappySim:
    """Bit exact headless replica of the flappybird.io 120 Hz fixed point engine."""

    def __init__(
        self,
        cfg: PhysicsConfig | None = None,
        seed: int = 0,
        scripted_gaps: Sequence[float] | None = None,
    ) -> None:
        self.cfg = cfg or PhysicsConfig()
        self.rng = random.Random(seed)
        self.scripted_gaps = [to_fp(g) for g in scripted_gaps] if scripted_gaps is not None else None
        self._script_idx = 0

        self._gravity = trunc_div(to_fp(self.cfg.gravity), self.cfg.tick_hz)
        self._flap_vy = to_fp(self.cfg.flap_velocity)
        self._fall_cap = to_fp(self.cfg.fall_cap)
        self._ground_y = to_fp(self.cfg.ground_y)
        self._radius = to_fp(self.cfg.bird_radius)
        self._radius_sq = self._radius * self._radius
        self._pipe_half_w = trunc_div(26 * to_fp(0.01), 2)
        self._pipe_dx = trunc_div(to_fp(self.cfg.pipe_speed), self.cfg.tick_hz)
        self._spawn_x = to_fp(self.cfg.pipe_spawn_x)
        self._despawn_x = to_fp(self.cfg.pipe_despawn_x)
        self._spacing = to_fp(self.cfg.pipe_spacing)
        self._half_gap = trunc_div(to_fp(self.cfg.pipe_gap), 2)
        self._opening_half_gaps = tuple(
            trunc_div(to_fp(g), 2) for g in self.cfg.opening_pipe_gaps
        )
        self._pipe_min_y = to_fp(self.cfg.pipe_min_y)
        self._pipe_max_y = to_fp(self.cfg.pipe_max_y)
        self._world_min_y = to_fp(-10.0)
        self._world_max_y = to_fp(10.0)

        self.reset()

    def reset(self) -> np.ndarray:
        self.bird_y: int = 0
        self.bird_vy: int = self._flap_vy
        self.pipes: list[Pipe] = []
        self.spawn_count: int = 0
        self.score: int = 0
        self.frames: int = 0
        self.alive: bool = True
        self._script_idx = 0
        return self.extract_features()

    def clone(self) -> FlappySim:
        copy = FlappySim.__new__(FlappySim)
        copy.__dict__.update(self.__dict__)
        copy.rng = random.Random()
        copy.rng.setstate(self.rng.getstate())
        copy.pipes = [p.clone() for p in self.pipes]
        return copy

    def _next_gap_y(self) -> int:
        if self.scripted_gaps is not None:
            val = self.scripted_gaps[self._script_idx % len(self.scripted_gaps)]
            self._script_idx += 1
            return val
        return self.rng.randint(self._pipe_min_y, self._pipe_max_y)

    def _half_gap_for(self, spawn_idx: int) -> int:
        if spawn_idx < len(self._opening_half_gaps):
            return self._opening_half_gaps[spawn_idx]
        return self._half_gap

    def step(self, flap: bool) -> tuple[np.ndarray, bool]:
        """Advance simulation by one 120 Hz fixed-point tick."""
        if not self.alive:
            return self.extract_features(), False

        if flap:
            self.bird_vy = self._flap_vy

        if self.bird_vy < -self._fall_cap:
            self.bird_vy = -self._fall_cap

        self.bird_vy -= self._gravity
        self.bird_y += trunc_div(self.bird_vy, self.cfg.tick_hz)

        if self.bird_y - self._radius < self._ground_y:
            self.alive = False
            return self.extract_features(), False

        for pipe in self.pipes:
            if self._collides_pipe(pipe):
                self.alive = False
                return self.extract_features(), False

        last = self.pipes[-1] if self.pipes else None
        should_spawn = (
            (self._spawn_x - last.x >= self._spacing)
            if last is not None
            else (self.frames >= self.cfg.first_pipe_step)
        )
        if should_spawn:
            self.pipes.append(
                Pipe(
                    x=self._spawn_x,
                    gap_y=self._next_gap_y(),
                    half_gap=self._half_gap_for(self.spawn_count),
                )
            )
            self.spawn_count += 1

        for pipe in self.pipes:
            pipe.x -= self._pipe_dx
            if not pipe.passed and pipe.x <= 0:
                pipe.passed = True
                self.score += 1

        if self.pipes and self.pipes[0].x < self._despawn_x:
            self.pipes.pop(0)

        self.frames += 1
        return self.extract_features(), True

    def _collides_pipe(self, pipe: Pipe) -> bool:
        left = pipe.x - self._pipe_half_w
        right = pipe.x + self._pipe_half_w
        dx = -max(left, min(0, right))
        if abs(dx) >= self._radius:
            return False

        dx_sq = dx * dx

        bot_top = pipe.gap_y - pipe.half_gap
        cy_bot = max(self._world_min_y, min(self.bird_y, bot_top))
        dy_bot = self.bird_y - cy_bot
        if dx_sq + dy_bot * dy_bot < self._radius_sq:
            return True

        top_bot = pipe.gap_y + pipe.half_gap
        cy_top = max(top_bot, min(self.bird_y, self._world_max_y))
        dy_top = self.bird_y - cy_top
        return dx_sq + dy_top * dy_top < self._radius_sq

    def upcoming_pipes(self) -> tuple[Pipe | None, Pipe | None]:
        clearance_x = -(self._pipe_half_w + self._radius)
        active = [p for p in self.pipes if p.x >= clearance_x]
        first = active[0] if len(active) > 0 else None
        second = active[1] if len(active) > 1 else None
        return first, second

    def extract_features(self) -> np.ndarray:
        p1, p2 = self.upcoming_pipes()

        if p1 is None:
            default_y = (self._pipe_min_y + self._pipe_max_y) // 2
            dy_gap = (default_y - self.bird_y) / FP_SCALE
            dx_pipe = self.cfg.pipe_spawn_x
            dy_next_gap = 0.0
        else:
            dy_gap = (p1.gap_y - self.bird_y) / FP_SCALE
            dx_pipe = (p1.x + self._pipe_half_w) / FP_SCALE
            dy_next_gap = ((p2.gap_y - p1.gap_y) / FP_SCALE) if p2 is not None else 0.0

        vy = self.bird_vy / FP_SCALE
        return np.array([dy_gap, vy, dx_pipe, dy_next_gap], dtype=np.float32)
