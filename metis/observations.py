"""Syndrome statistics that respond linearly to noise strength.

With spins s = 1 - 2x and mechanism strengths a = -ln(1 - 2p):
  -ln<s_i>                          = sum of a over mechanisms touching detector i
  0.5 * ln(<s_i s_j> / <s_i><s_j>)  = sum of a over mechanisms touching both
The noise channels used here split exactly into independent mechanisms, so both
features are exactly linear in one strength per location.
"""
from __future__ import annotations

import numpy as np

# kind -> (number in the log, weight): strength = -weight * ln(1 - number * p)
_STRENGTH = {"FLIP": (2.0, 1.0), "DEPOLARIZE1": (4 / 3, 1 / 2), "DEPOLARIZE2": (16 / 15, 1 / 8)}
_PROBE = 1e-3


class ObservationModel:
    def __init__(self, code, reference_shots: int = 40_000, seed: int = 12345):
        self.code = code
        const = np.array([_STRENGTH[kind] for kind, _ in code.locations])
        self._c, self._w = const[:, 0], const[:, 1]
        self._build_classes()
        self._build_response()
        self._build_noise(reference_shots, seed)

    def strength(self, rates):
        return -self._w * np.log1p(-self._c * rates)

    # Feature definitions -------------------------------------------------
    def _bulk_pairs(self, dem):
        """Yield (strength, detectors) for each mechanism of a flattened DEM."""
        for inst in dem.flattened():
            if inst.type == "error":
                dets = sorted(t.val for t in inst.targets_copy() if t.is_relative_detector_id())
                yield -np.log1p(-2 * inst.args_copy()[0]), dets

    def _build_classes(self):
        circuit = self.code.template
        coords = circuit.get_detector_coordinates()
        self.num_detectors = circuit.num_detectors
        # Rounds 1..R-1 all look alike; the first and last layers do not.
        self._bulk = {d: (c[0], c[1], int(c[2])) for d, c in coords.items()
                      if 1 <= c[2] <= self.code.rounds - 1}
        singles: dict = {}
        for d, (x, y, _) in self._bulk.items():
            singles.setdefault((x, y), []).append(d)
        self._pair_class, pairs = {}, {}
        for _, dets in self._bulk_pairs(circuit.detector_error_model(flatten_loops=True)):
            for i, a in enumerate(dets):
                for b in dets[i + 1:]:
                    if a in self._bulk and b in self._bulk and (a, b) not in self._pair_class:
                        (xa, ya, ta), (xb, yb, tb) = self._bulk[a], self._bulk[b]
                        key = (xa, ya, xb, yb, tb - ta)
                        self._pair_class[a, b] = key
                        pairs.setdefault(key, []).append((a, b))
        self._singles = [np.array(v) for v in singles.values()]
        self._pairs = [np.array(v) for v in pairs.values()]
        self.num_singles = len(self._singles)
        single_id = {k: i for i, k in enumerate(singles)}
        self._ends = np.array([[single_id[k[0], k[1]], single_id[k[2], k[3]]] for k in pairs])
        self.num_features = len(self._singles) + len(self._pairs)
        self._feature_of_det = {d: i for i, v in enumerate(singles.values()) for d in v}
        self._feature_of_pair = {tuple(p): self.num_singles + i
                                 for i, v in enumerate(pairs.values()) for p in v}
        self._counts = np.array([len(v) for v in self._singles + self._pairs], dtype=float)

    def _build_response(self):
        n = len(self.code.locations)
        self.response = np.zeros((self.num_features, n))
        for loc in range(n):
            rates = np.zeros(n)
            rates[loc] = _PROBE
            dem = self.code.circuit(rates).detector_error_model(flatten_loops=True)
            for a, dets in self._bulk_pairs(dem):
                for i, d in enumerate(dets):
                    if d in self._feature_of_det:
                        self.response[self._feature_of_det[d], loc] += a
                    for e in dets[i + 1:]:
                        k = self._feature_of_pair.get((d, e))
                        if k is not None:
                            self.response[k, loc] += a
            self.response[:, loc] /= self.strength(rates)[loc]
        self.response /= self._counts[:, None]

    # Measurement ---------------------------------------------------------
    def _shot_moments(self, detections):
        """Per-shot detection fraction and pair-disagreement fraction."""
        x = detections.astype(np.uint8)
        out = np.empty((len(x), self.num_features), dtype=np.float32)
        for i, d in enumerate(self._singles):
            out[:, i] = x[:, d].mean(1)
        for i, p in enumerate(self._pairs):
            out[:, self.num_singles + i] = (x[:, p[:, 0]] ^ x[:, p[:, 1]]).mean(1)
        return out

    def _to_features(self, mean):
        # Floor keeps the logs finite even if the noise is near-random.
        spin = np.log(np.maximum(1 - 2 * np.asarray(mean, dtype=float), 1e-3))
        s, e = self.num_singles, self._ends
        return np.concatenate([-spin[:s], 0.5 * (spin[s:] - spin[e[:, 0]] - spin[e[:, 1]])])

    def features(self, detections: np.ndarray) -> np.ndarray:
        x = detections.astype(np.uint8)
        fire = x.mean(0)
        mean = np.empty(self.num_features)
        for i, d in enumerate(self._singles):
            mean[i] = fire[d].mean()
        # P(disagree) = P(a) + P(b) - 2 P(both), from one co-occurrence matrix.
        xf = x.astype(np.float32)
        both = xf.T @ xf / len(x)
        for i, p in enumerate(self._pairs):
            a, b = p[:, 0], p[:, 1]
            mean[self.num_singles + i] = (fire[a] + fire[b] - 2 * both[a, b]).mean()
        return self._to_features(mean)

    # Prediction ----------------------------------------------------------
    def predict(self, rates: np.ndarray) -> np.ndarray:
        return self.response @ self.strength(rates)

    def jacobian(self, z: np.ndarray) -> np.ndarray:
        """Derivative of predict(location_rates(z)) with respect to z."""
        rates = self.code.location_rates(z)
        dstrength = self._w * self._c / (1 - self._c * rates) * rates
        return (self.response * dstrength) @ self.code.mix

    def _build_noise(self, shots, seed):
        circuit = self.code.template
        det = circuit.compile_detector_sampler(seed=seed).sample(shots)
        m = self._shot_moments(det)
        mean = m.mean(0)
        cov = np.cov(m, rowvar=False)
        # First-order map from moment errors to feature errors.
        s, e, k = self.num_singles, self._ends, np.arange(len(self._pairs))
        dspin = -2 / (1 - 2 * mean)
        jac = np.zeros((self.num_features, self.num_features))
        jac[np.arange(s), np.arange(s)] = -dspin[:s]
        jac[s + k, s + k] = 0.5 * dspin[s:]
        for side in (0, 1):
            np.add.at(jac, (s + k, e[:, side]), -0.5 * dspin[e[:, side]])
        self._ref_cov = jac @ cov @ jac.T
        # Tiny ridge keeps the matrix safely invertible.
        self._ref_cov[np.diag_indices_from(self._ref_cov)] *= 1.001
        self._ref_inv = np.linalg.inv(self._ref_cov)
        self._ref_logdet = np.linalg.slogdet(self._ref_cov)[1]
        self._ref = self.predict(np.full(len(self.code.locations), self.code.base_p))

    def _scale(self, predicted, shots):
        return np.sqrt(np.maximum(predicted / self._ref, 0.05) / shots)

    def noise_cov(self, predicted: np.ndarray, shots: int) -> np.ndarray:
        """Covariance of features(shots), scaling like counts with the noise level."""
        g = self._scale(predicted, shots)
        return self._ref_cov * np.outer(g, g)

    def noise_precision(self, predicted: np.ndarray, shots: int):
        """(inverse, log-determinant) of noise_cov, without a fresh inversion."""
        g = self._scale(predicted, shots)
        return self._ref_inv / np.outer(g, g), self._ref_logdet + 2 * np.log(g).sum()

    def log_score(self, features: np.ndarray, rates: np.ndarray, shots: int) -> float:
        """Log density of the features if these rates were exactly right."""
        pred = self.predict(rates)
        prec, logdet = self.noise_precision(pred, shots)
        r = features - pred
        return -0.5 * float(r @ prec @ r + logdet + len(r) * np.log(2 * np.pi))
