"""Rotated surface-code memory circuits with a separate noise rate per qubit."""
from __future__ import annotations

import numpy as np
import stim

# Highest probability allowed for any channel. Well below every channel's limit.
RATE_CAP = 0.15
_NOISE = {"DEPOLARIZE1": 1, "DEPOLARIZE2": 2, "X_ERROR": 1, "Z_ERROR": 1}


class SurfaceMemory:
    """A memory experiment whose noise is set by one log-multiplier per qubit.

    A *location* is a (channel kind, qubits) pair. Its rate is
    base_p * exp(mean of z over its qubits), and applies in every round.
    """

    def __init__(self, distance: int, rounds: int | None = None, basis: str = "x",
                 base_p: float = 0.003):
        self.distance = distance
        self.rounds = 3 * distance if rounds is None else rounds
        self.basis = basis
        self.base_p = base_p
        self.template = stim.Circuit.generated(
            f"surface_code:rotated_memory_{basis}", distance=distance, rounds=self.rounds,
            after_clifford_depolarization=base_p, before_round_data_depolarization=base_p,
            after_reset_flip_probability=base_p, before_measure_flip_probability=base_p)
        coords = self.template.get_final_qubit_coordinates()
        self.qubits = sorted(coords)
        self.coords = np.array([coords[q] for q in self.qubits], dtype=float)
        self._index = {q: i for i, q in enumerate(self.qubits)}
        self._loc_index: dict[tuple, int] = {}
        self._collect(self.template)
        self.locations = list(self._loc_index)
        self._lines = list(self._make_lines(self.template))
        # Averages z over the qubits of each location.
        self.mix = np.zeros((len(self.locations), len(self.qubits)))
        for i, (_, qs) in enumerate(self.locations):
            for q in qs:
                self.mix[i, self._index[q]] += 1 / len(qs)

    @property
    def num_qubits(self) -> int:
        return len(self.qubits)

    @staticmethod
    def _groups(inst):
        size = _NOISE[inst.name]
        t = [x.value for x in inst.targets_copy()]
        for i in range(0, len(t), size):
            # X and Z flips are the same kind of fault: a reset or readout flip.
            kind = "FLIP" if inst.name.endswith("_ERROR") else inst.name
            yield (kind, tuple(sorted(t[i:i + size]))), t[i:i + size]

    def _collect(self, circuit):
        for inst in circuit:
            if isinstance(inst, stim.CircuitRepeatBlock):
                self._collect(inst.body_copy())
            elif inst.name in _NOISE:
                for key, _ in self._groups(inst):
                    self._loc_index.setdefault(key, len(self._loc_index))

    def location_rates(self, z: np.ndarray) -> np.ndarray:
        return np.minimum(self.base_p * np.exp(self.mix @ z), RATE_CAP)

    def circuit(self, loc_rates: np.ndarray) -> stim.Circuit:
        # Parsing filled-in text is far faster than appending instructions one by one.
        text = [f"{r:.17g}" for r in loc_rates]
        return stim.Circuit("\n".join(
            part if loc is None else f"{part[0]}({text[loc]}) {part[1]}"
            for part, loc in self._lines if loc is None or loc_rates[loc] > 0))

    def _make_lines(self, circuit):
        """(text, None) for fixed lines, ((name, targets), location) for noise."""
        for inst in circuit:
            if isinstance(inst, stim.CircuitRepeatBlock):
                yield f"REPEAT {inst.repeat_count} {{", None
                yield from self._make_lines(inst.body_copy())
                yield "}", None
            elif inst.name in _NOISE:
                for key, targets in self._groups(inst):
                    yield (inst.name, " ".join(map(str, targets))), self._loc_index[key]
            else:
                yield str(inst), None
