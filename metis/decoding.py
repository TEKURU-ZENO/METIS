"""Turn noise rates into decoders, and decide when adapting is safe."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
import pymatching

DECODERS = ("matching", "correlated")


class RateDecoder:
    """Standard and correlated matching, weighted by the given location rates."""

    def __init__(self, code, loc_rates: np.ndarray):
        dem = code.circuit(loc_rates).detector_error_model(decompose_errors=True)
        self._graph = pymatching.Matching.from_detector_error_model(dem, enable_correlations=True)

    def failures(self, detections, observables) -> dict[str, np.ndarray]:
        out = {}
        for name in DECODERS:
            guess = self._graph.decode_batch(detections, enable_correlations=name == "correlated")
            out[name] = (guess != observables).any(axis=1)
        return out


@dataclass(frozen=True)
class GateParams:
    window: int = 5          # epochs of evidence considered
    margin: float = 10.0     # log-score lead needed over the static model
    max_nis: float = 2.0     # mean squared normalised error allowed, per feature


class Gate:
    """Adapt only while the filter predicts syndromes better than calibration does.

    Uses past syndrome statistics only: never logical outcomes or true rates.
    """

    def __init__(self, params: GateParams, use_uncertainty: bool = True):
        self.params, self.use_uncertainty = params, use_uncertainty
        self._lead: deque = deque(maxlen=params.window)
        self._nis: deque = deque(maxlen=params.window)

    @property
    def open(self) -> bool:
        if not self._lead or sum(self._lead) <= self.params.margin:
            return False
        return not self.use_uncertainty or np.mean(self._nis) <= self.params.max_nis

    def update(self, lead: float, nis_per_feature: float) -> None:
        self._lead.append(lead)
        self._nis.append(nis_per_feature)
