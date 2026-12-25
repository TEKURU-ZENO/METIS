"""Track per-qubit noise from past syndromes: sliding window and the METIS filter."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, ndtr


class SlidingWindow:
    """Regularised fit of per-qubit rates to the last few epochs of features."""

    def __init__(self, obs, z0, window: int, prior_sd: float):
        self.obs, self.z0, self.prior_sd = obs, z0, prior_sd
        self._past: deque = deque(maxlen=window)
        self._z = z0.copy()

    def rates(self) -> np.ndarray:
        return self.obs.code.location_rates(self._z)

    def update(self, features: np.ndarray, shots: int) -> None:
        self._past.append(features)
        f, n = np.mean(self._past, axis=0), shots * len(self._past)
        z, obs = self._z, self.obs
        ridge = np.eye(len(z)) / self.prior_sd ** 2
        for _ in range(4):  # Gauss-Newton, warm-started from the previous fit
            pred, h = obs.predict(obs.code.location_rates(z)), obs.jacobian(z)
            prec, _ = obs.noise_precision(pred, n)
            hp = h.T @ prec
            z = self.z0 + np.linalg.solve(hp @ h + ridge, hp @ (f - pred + h @ (z - self.z0)))
            z = np.clip(z, self.z0 - 4, self.z0 + 4)
        self._z = z


@dataclass(frozen=True)
class FilterParams:
    quiet_sd: float = 0.01      # change per epoch when nothing is happening
    drift_sd: float = 0.01      # change in velocity per epoch when drifting
    jump_sd: float = 0.7        # size of a sudden change
    persistence: float = 0.95   # how long a drift velocity lasts
    stay: float = 0.9           # chance a regime continues to the next epoch
    jump_prob: float = 0.05     # chance of a jump next epoch
    spatial: float = 0.5        # share of change that neighbours have in common
    length: float = 1.0         # how far that sharing reaches, in data-qubit spacings


REGIMES = ("quiet", "drifting", "jump")


@dataclass(frozen=True)
class Belief:
    """Gaussian mixture over each qubit's log-multiplier z."""
    weights: np.ndarray
    means: np.ndarray   # regimes x qubits
    covs: np.ndarray    # regimes x qubits x qubits

    @property
    def mean(self):
        return self.weights @ self.means

    def rates(self, code, use_uncertainty: bool) -> np.ndarray:
        if not use_uncertainty:
            return code.location_rates(self.mean)
        # Posterior mean of exp(.) raises uncertain rates: E[e^u] = e^(m + v/2).
        out = 0.0
        for w, m, p in zip(self.weights, self.means, self.covs):
            var = np.einsum("ij,jk,ik->i", code.mix, p, code.mix)
            out = out + w * code.base_p * np.exp(code.mix @ m + np.minimum(var, 2.0) / 2)
        return np.minimum(out, code.location_rates(np.full(code.num_qubits, 50.0)))

    def cdf(self, z: np.ndarray) -> np.ndarray:
        sd = np.sqrt(np.maximum(np.diagonal(self.covs, axis1=1, axis2=2), 1e-12))
        return self.weights @ ndtr((z - self.means) / sd)


class MetisFilter:
    """Switching Kalman filter (interacting multiple models) over all qubits.

    Call forecast() for the epoch about to be decoded, then update() with that
    epoch's syndromes. The state is each qubit's change since calibration and
    its velocity.
    """

    def __init__(self, obs, z0, params: FilterParams, joint: bool = True):
        self.obs, self.z0, self.params = obs, z0, params
        n = self.n = len(z0)
        d2 = ((obs.code.coords[:, None] - obs.code.coords[None]) ** 2).sum(-1) / 4
        share = params.spatial if joint else 0.0
        kernel = share * np.exp(-d2 / (2 * params.length ** 2)) + (1 - share) * np.eye(n)
        eye, zero = np.eye(n), np.zeros((n, n))
        still = np.block([[eye, zero], [zero, zero]])
        moving = np.block([[eye, eye], [zero, params.persistence * eye]])
        self._f = np.stack([still, moving, still])
        self._q = np.zeros((3, 2 * n, 2 * n))
        self._q[0, :n, :n] = params.quiet_sd ** 2 * kernel
        self._q[1, :n, :n] = params.quiet_sd ** 2 * kernel
        self._q[1, n:, n:] = params.drift_sd ** 2 * kernel
        self._q[2, :n, :n] = params.jump_sd ** 2 * kernel
        j, s = params.jump_prob, params.stay
        self._switch = np.array([[s, 1 - s, 0], [1 - s, s, 0], [0.5, 0.5, 0]]) * (1 - j)
        self._switch[:, 2] = j
        self._w = np.array([0.8, 0.2, 0.0])
        self._x = np.zeros((3, 2 * n))
        self._p = np.tile(1e-6 * np.eye(2 * n), (3, 1, 1))
        self._pred = None
        self.last_log_score = self.last_nis = np.nan

    def _belief(self, w, x, p):
        n = self.n
        return Belief(w.copy(), self.z0 + x[:, :n], p[:, :n, :n].copy())

    def filtered(self) -> Belief:
        """What is known after the last update, without looking ahead."""
        return self._belief(self._w, self._x, self._p)

    def forecast(self) -> Belief:
        joint = self._w[:, None] * self._switch
        w = joint.sum(0)
        mix = joint / np.maximum(w, 1e-300)
        x, p = np.empty_like(self._x), np.empty_like(self._p)
        for r in range(3):
            m = mix[:, r] @ self._x
            dev = self._x - m
            c = np.einsum("i,ijk->jk", mix[:, r], self._p) + (mix[:, r, None] * dev).T @ dev
            x[r] = self._f[r] @ m
            p[r] = self._f[r] @ c @ self._f[r].T + self._q[r]
        self._pred = (w, x, p)
        return self._belief(w, x, p)

    def update(self, features: np.ndarray, shots: int) -> None:
        if self._pred is None:
            self.forecast()
        w, x, p = self._pred
        self._pred = None
        logp, nis = np.empty(3), np.empty(3)
        for r in range(3):
            self._x[r], self._p[r], logp[r], nis[r] = self._update_one(x[r], p[r], features, shots)
        score = np.log(np.maximum(w, 1e-300)) + logp
        self.last_log_score = float(logsumexp(score))
        self._w = np.exp(score - self.last_log_score)
        self.last_nis = float(self._w @ nis) / len(features)

    def _update_one(self, x, p, f, shots):
        n, obs, code = self.n, self.obs, self.obs.code
        logp = nis = None
        d = x[:n]
        for step in range(3):  # relinearise around the updated estimate
            z = self.z0 + np.clip(d, -4, 4)
            pred, h = obs.predict(code.location_rates(z)), obs.jacobian(z)
            prec, logdet = obs.noise_precision(pred, shots)
            hp = h.T @ prec
            info = hp @ h
            resid = f - pred - h @ (x[:n] - (z - self.z0))
            a = np.eye(n) + info @ p[:n, :n]
            gain_vec = np.linalg.solve(a, hp @ resid)
            if step == 0:  # evidence uses the forecast, before seeing f
                nis = resid @ prec @ resid - (hp @ resid) @ p[:n, :n] @ gain_vec
                logp = -0.5 * (nis + logdet + np.linalg.slogdet(a)[1] + len(f) * np.log(2 * np.pi))
            d = x[:n] + p[:n, :n] @ gain_vec
        new_x = x + p[:, :n] @ gain_vec
        new_x[:n] = np.clip(new_x[:n], -4, 4)
        new_p = p - p[:, :n] @ np.linalg.solve(a, info) @ p[:n, :]
        return new_x, 0.5 * (new_p + new_p.T), logp, nis
