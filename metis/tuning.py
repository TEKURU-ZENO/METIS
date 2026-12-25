"""Choose settings on tuning seeds only. No logical outcomes are used.

The filter is scored by how well it predicts the next epoch's syndromes, which
rewards honest uncertainty. The sliding window and the fallback gate are scored by
squared error against the true log-rates, the quantity decoding depends on. S7 is
left out because it is meant to break the filter's assumptions.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import product

import numpy as np

from .decoding import Gate, GateParams
from .estimators import FilterParams, MetisFilter, SlidingWindow
from .runner import EpochStream, Settings, _model, _one_thread
from .scenarios import make_trajectory, seed_for

TUNE_ON = ("S1", "S2", "S3", "S4", "S5", "S6")
FILTER_GRID = {
    "quiet_sd": (0.003, 0.01, 0.03), "drift_sd": (0.003, 0.01, 0.02, 0.04),
    "jump_sd": (0.4, 0.7, 1.0, 1.4), "persistence": (0.8, 0.9, 0.95, 0.99),
    "stay": (0.8, 0.9, 0.97), "jump_prob": (0.01, 0.03, 0.06, 0.12),
    "spatial": (0.0, 0.3, 0.6, 0.9), "length": (0.5, 0.8, 1.2, 2.0),
}
GATE_GRID = ((1, 3, 6, 10, 15), (0.0, 1.0, 3.0, 10.0, 30.0), (1.3, 2.0, 4.0, 8.0))  # window, margin, max_nis
WINDOWS, PRIOR_SDS = (1, 2, 3, 4, 6, 8, 12), (0.1, 0.15, 0.2, 0.3, 0.5, 0.8)


def _simulate(args):
    """Syndrome features for one trajectory: small enough to send to workers."""
    (distance, scenario, index), s, split = args
    obs = _model(distance, "x", s.base_p)
    a, b = seed_for(s.root_seed, split, scenario, distance, index).spawn(2)
    traj = make_trajectory(scenario, obs.code, s.epochs, np.random.default_rng(a))
    stream = EpochStream(obs.code, traj.z, s.shots, b.spawn(s.epochs))
    return distance, traj, [obs.features(stream.draw()[0]) for _ in range(s.epochs)]


def score_filter(args):
    (distance, traj, feats), params, s = args
    obs = _model(distance, "x", s.base_p)
    filt, total, cover = MetisFilter(obs, traj.z0, params), 0.0, []
    for k, f in enumerate(feats):
        pit = filt.forecast().cdf(traj.z[k])
        filt.update(f, s.shots)
        total += filt.last_log_score - obs.log_score(f, obs.code.location_rates(traj.z[k]), s.shots)
        after = filt.filtered().cdf(traj.z[k])
        cover.append([np.mean((p > 0.05) & (p < 0.95)) for p in (pit, after)])
    return total / len(feats), np.mean(cover, axis=0)


def _rate_error(obs, rates, z_true):
    return np.mean((np.log(rates) - np.log(obs.code.location_rates(z_true))) ** 2)


def score_window(args):
    """Mean squared log-rate error of one-epoch-ahead estimates (lower is better)."""
    (distance, traj, feats), (window, sd), s = args
    obs = _model(distance, "x", s.base_p)
    slide, total = SlidingWindow(obs, traj.z0, window, sd), 0.0
    for k, f in enumerate(feats):
        total += _rate_error(obs, slide.rates(), traj.z[k])
        slide.update(f, s.shots)
    return total / len(feats)


def score_gates(args):
    """Same error when each gate chooses between the filter and calibration."""
    (distance, traj, feats), gates, s = args
    obs = _model(distance, "x", s.base_p)
    code, filt = obs.code, MetisFilter(obs, traj.z0, s.filter)
    static = code.location_rates(traj.z0)
    live, total = [Gate(g) for g in gates], np.zeros(len(gates))
    for k, f in enumerate(feats):
        adapt = _rate_error(obs, filt.forecast().rates(code, True), traj.z[k])
        stay = _rate_error(obs, static, traj.z[k])
        total += [adapt if g.open else stay for g in live]
        filt.update(f, s.shots)
        lead = filt.last_log_score - obs.log_score(f, static, s.shots)
        for g in live:
            g.update(lead, filt.last_nis)
    return total / len(feats)


def tune(s: Settings, workers: int, per_scenario: int = 4, sweeps: int = 2, log=print) -> Settings:
    keys = [(d, sc, i) for d in (5, 3) for sc in TUNE_ON for i in range(per_scenario)]
    _one_thread()
    with ProcessPoolExecutor(workers) as pool:
        cases = list(pool.map(_simulate, [(k, s, "tune") for k in keys]))
        combos = [(w, sd) for w in WINDOWS for sd in PRIOR_SDS]
        got = list(pool.map(score_window, [(c, x, s) for c in cases for x in combos],
                            chunksize=4))
        mean = np.reshape(got, (len(cases), len(combos))).mean(0)
        window, sd = combos[int(np.argmin(mean))]
        log(f"sliding window: {window} epochs, prior sd {sd}, rate error {mean.min():.4f}")
        best, best_score = s.filter, -np.inf
        for sweep in range(sweeps):
            before = best
            for name, values in FILTER_GRID.items():
                options = [replace(best, **{name: v}) for v in values]
                got = list(pool.map(score_filter, [(c, p, s) for c in cases for p in options]))
                mean = np.reshape([g[0] for g in got], (len(cases), len(options))).mean(0)
                if mean.max() > best_score:
                    best, best_score = options[int(np.argmax(mean))], mean.max()
                log(f"  {name}: {getattr(best, name)} (score {best_score:.3f})")
            if best == before:
                break
        s = replace(s, window=window, window_prior_sd=sd, filter=best)
        gates = [GateParams(*g) for g in product(*GATE_GRID)]
        mean = np.mean(list(pool.map(score_gates, [(c, gates, s) for c in cases])), axis=0)
        gate = gates[int(np.argmin(mean))]
        log(f"gate: {gate}, rate error {mean.min():.4f}")
    return replace(s, gate=gate)


def check_coverage(s: Settings, workers: int, per_scenario: int = 12) -> dict:
    """Stage 3 gate: 90% interval coverage on validation trajectories, by scenario."""
    keys = [(d, sc, i) for d in (5, 3) for sc in TUNE_ON for i in range(per_scenario)]
    _one_thread()
    with ProcessPoolExecutor(workers) as pool:
        cases = list(pool.map(_simulate, [(k, s, "validation") for k in keys]))
        got = list(pool.map(score_filter, [(c, s.filter, s) for c in cases]))
    out: dict = {}
    for (d, sc, _), (_, cover) in zip(keys, got):
        out.setdefault(f"{sc} d={d}", []).append(cover)
    table = {k: [float(x) for x in np.mean(v, axis=0)] for k, v in out.items()}
    table["all"] = [float(x) for x in np.mean([g[1] for g in got], axis=0)]
    return table
