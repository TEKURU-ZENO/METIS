"""Noise trajectories S1 to S7: how each qubit's log-multiplier changes by epoch."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SCENARIOS = ("S1", "S2", "S3", "S4", "S5", "S6", "S7")
DESCRIPTIONS = {
    "S1": "stationary", "S2": "uniform drift", "S3": "independent per-qubit drift",
    "S4": "moving hotspot", "S5": "abrupt shift", "S6": "bursts", "S7": "fast oscillation",
}
SPLITS = {"tune": 1, "validation": 2, "test": 3}
Z0_SD = 0.3
MAX_DELTA = np.log(10)


@dataclass(frozen=True)
class Trajectory:
    z0: np.ndarray      # initial calibration, known to every decoder
    delta: np.ndarray   # epochs x qubits, change since calibration (hidden)

    @property
    def z(self) -> np.ndarray:
        return self.z0 + self.delta


def seed_for(root: int, split: str, scenario: str, distance: int, index: int):
    return np.random.SeedSequence(
        [root, SPLITS[split], SCENARIOS.index(scenario), distance, index])


def _spot(coords, centre, width):
    # Neighbouring data qubits are 2 apart in Stim's coordinates.
    d2 = ((coords - centre) ** 2).sum(1) / 4
    return np.exp(-d2 / (2 * width ** 2))


def make_trajectory(name: str, code, epochs: int, rng: np.random.Generator) -> Trajectory:
    n, xy = code.num_qubits, code.coords
    z0 = rng.normal(0, Z0_SD, n)
    t = np.arange(epochs)
    delta = np.zeros((epochs, n))
    lo, hi = xy.min(0), xy.max(0)
    if name == "S2":
        delta += (np.log(rng.uniform(1.5, 3.0)) * t / epochs)[:, None]
    elif name == "S3":
        # Smooth drift: each qubit's velocity wanders slowly.
        v = rng.normal(0, 0.02, n)
        for k in range(1, epochs):
            v = 0.95 * v + rng.normal(0, 0.02 * np.sqrt(1 - 0.95 ** 2), n)
            delta[k] = delta[k - 1] + v
    elif name == "S4":
        a, b = rng.uniform(lo, hi), rng.uniform(lo, hi)
        peak = np.log(rng.uniform(4, 8))
        for k in t:
            f = k / max(epochs - 1, 1)
            delta[k] = peak * min(1.0, 2 * f) * _spot(xy, a + f * (b - a), 0.8)
    elif name == "S5":
        for start in (rng.integers(epochs // 6, epochs // 2),
                      rng.integers(epochs // 2, 5 * epochs // 6)):
            hit = rng.choice(n, max(1, round(0.2 * n)), replace=False)
            delta[start:, hit] += np.log(rng.uniform(3, 6))
    elif name == "S6":
        k = int(rng.integers(5, 15))
        while k < epochs:
            length = int(rng.integers(5, 16))
            shape = np.log(rng.uniform(4, 10)) * _spot(xy, rng.uniform(lo, hi), 1.0)
            delta[k:k + length] += shape
            k += length + int(rng.integers(8, 20))
    elif name == "S7":
        period, phase = rng.uniform(5, 12, n), rng.uniform(0, 2 * np.pi, n)
        wave = lambda s: np.sin(2 * np.pi * s[:, None] / period + phase)
        delta = 1.0 * (wave(t) - wave(np.zeros(1)))
    elif name != "S1":
        raise ValueError(f"unknown scenario {name!r}")
    return Trajectory(z0, np.clip(delta, -MAX_DELTA, MAX_DELTA))
