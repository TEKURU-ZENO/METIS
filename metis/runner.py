"""Run trajectories: every rate source decodes the same shots."""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .circuits import SurfaceMemory
from .decoding import DECODERS, Gate, GateParams, RateDecoder
from .estimators import FilterParams, MetisFilter, SlidingWindow
from .observations import ObservationModel
from .scenarios import make_trajectory, seed_for

REFERENCE = ("static_initial", "static_average", "true_rates")
VARIANTS = ("metis_full", "no_forecast", "no_uncertainty", "no_fallback", "no_joint", "plain_filter")
SOURCES = REFERENCE[:2] + ("sliding_window",) + VARIANTS + REFERENCE[2:]


@dataclass(frozen=True)
class Settings:
    root_seed: int = 20261224
    epochs: int = 100
    shots: int = 1000
    base_p: float = 0.003
    window: int = 5
    window_prior_sd: float = 1.0
    filter: FilterParams = field(default_factory=FilterParams)
    gate: GateParams = field(default_factory=GateParams)


@dataclass(frozen=True)
class Task:
    split: str
    scenario: str
    distance: int
    index: int
    basis: str = "x"
    headroom_only: bool = False


@lru_cache(maxsize=4)
def _model(distance, basis, base_p):
    return ObservationModel(SurfaceMemory(distance, basis=basis, base_p=base_p))


class EpochStream:
    """Hands out one epoch at a time, so nothing can read ahead."""

    def __init__(self, code, z, shots, seeds):
        self.code, self.z, self.shots, self.seeds = code, z, shots, seeds
        self._next = 0

    def draw(self):
        k, self._next = self._next, self._next + 1
        seed = int(self.seeds[k].generate_state(1, np.uint64)[0] >> np.uint64(2))
        circuit = self.code.circuit(self.code.location_rates(self.z[k]))
        return circuit.compile_detector_sampler(seed=seed).sample(
            self.shots, separate_observables=True)


class Tracker:
    """All adaptive sources. rates() may use only what update() has been given."""

    def __init__(self, obs, z0, s: Settings):
        self.obs, self.code, self.s = obs, obs.code, s
        self.static = self.code.location_rates(z0)
        self.slide = SlidingWindow(obs, z0, s.window, s.window_prior_sd)
        self.joint = MetisFilter(obs, z0, s.filter, joint=True)
        self.solo = MetisFilter(obs, z0, s.filter, joint=False)
        self.gates = {"joint": Gate(s.gate), "point": Gate(s.gate, use_uncertainty=False),
                      "solo": Gate(s.gate)}

    def rates(self):
        c = self.code
        joint_now, solo_now = self.joint.filtered(), self.solo.filtered()
        self.next_joint, self.next_solo = self.joint.forecast(), self.solo.forecast()
        self._point = self.next_joint.rates(c, False)
        return {
            "sliding_window": self.slide.rates(),
            "no_fallback": self.next_joint.rates(c, True),
            "raw_no_forecast": joint_now.rates(c, True),
            "raw_no_uncertainty": self._point,
            "raw_no_joint": self.next_solo.rates(c, True),
            "plain_filter": solo_now.rates(c, False),
        }

    def update(self, detections):
        n = len(detections)
        f = self.obs.features(detections)
        base = self.obs.log_score(f, self.static, n)
        point = self.obs.log_score(f, self._point, n) - base
        self.slide.update(f, n)
        self.joint.update(f, n)
        self.solo.update(f, n)
        self.gates["joint"].update(self.joint.last_log_score - base, self.joint.last_nis)
        self.gates["point"].update(point, 0.0)
        self.gates["solo"].update(self.solo.last_log_score - base, self.solo.last_nis)


# variant -> (rates it uses when adapting, gate that decides)
_GATED = {"metis_full": ("no_fallback", "joint"), "no_forecast": ("raw_no_forecast", "joint"),
          "no_uncertainty": ("raw_no_uncertainty", "point"), "no_joint": ("raw_no_joint", "solo")}


def _recovery(delta, estimates, z0):
    """Epochs until an estimate closes half of each abrupt change, on the qubits that moved."""
    out, step = [], np.abs(np.diff(delta, axis=0))
    for k in np.flatnonzero(step.max(1) > 0.5) + 1:
        hit = step[k - 1] > 0.5
        target = z0[hit] + delta[k, hit]
        gap = np.sqrt(np.mean((estimates[k:, hit] - target) ** 2, axis=1))
        done = np.flatnonzero(gap < 0.5 * np.sqrt(np.mean(step[k - 1, hit] ** 2)))
        out.append(int(done[0]) if len(done) else len(gap))
    return out


def run_trajectory(task: Task, s: Settings) -> dict:
    obs = _model(task.distance, task.basis, s.base_p)
    code = obs.code
    seq = seed_for(s.root_seed, task.split, task.scenario, task.distance, task.index)
    if task.basis == "z":
        seq = np.random.SeedSequence(list(seq.entropy) + [1])
    path_seed, shot_seed = seq.spawn(2)
    traj = make_trajectory(task.scenario, code, s.epochs, np.random.default_rng(path_seed))
    true = np.array([code.location_rates(z) for z in traj.z])
    stream = EpochStream(code, traj.z, s.shots, shot_seed.spawn(s.epochs))
    static = {"static_initial": code.location_rates(traj.z0), "static_average": true.mean(0)}
    if np.allclose(true, true[0], rtol=1e-12):  # stationary: all three references coincide
        static["static_average"] = static["static_initial"]
    fixed = {n: RateDecoder(code, r) for n, r in static.items()}
    tracker = None if task.headroom_only else Tracker(obs, traj.z0, s)
    names = REFERENCE if task.headroom_only else SOURCES
    fails = {n: np.zeros((s.epochs, len(DECODERS)), dtype=int) for n in names}
    inside = {"forecast": [], "filtered": []}
    z_hat = {"sliding_window": [], "metis": []}
    clock = {"decode": 0.0, "track": 0.0}
    opened, errors = 0, {"sliding_window": [], "metis": []}
    for k in range(s.epochs):
        start = time.perf_counter()
        rates = tracker.rates() if tracker else {}
        clock["track"] += time.perf_counter() - start
        is_open = {g: gate.open for g, gate in tracker.gates.items()} if tracker else {}
        det, flips = stream.draw()
        got = {"static_initial": fixed["static_initial"].failures(det, flips)}
        same = static["static_average"] is static["static_initial"]
        got["static_average"] = (got["static_initial"] if same
                                 else fixed["static_average"].failures(det, flips))
        start = time.perf_counter()
        got["true_rates"] = (got["static_initial"] if same
                             else RateDecoder(code, true[k]).failures(det, flips))
        clock["decode"] += 0 if same else time.perf_counter() - start
        for n, r in rates.items():
            got[n] = RateDecoder(code, r).failures(det, flips)
        for n, (raw, gate) in _GATED.items():
            if tracker:
                got[n] = got[raw] if is_open[gate] else got["static_initial"]
        for n in names:
            fails[n][k] = [got[n][d].sum() for d in DECODERS]
        if tracker:
            log_true = np.log(true[k])
            errors["sliding_window"].append(np.mean((np.log(rates["sliding_window"]) - log_true) ** 2))
            errors["metis"].append(np.mean((np.log(rates["raw_no_uncertainty"]) - log_true) ** 2))
            pit = tracker.next_joint.cdf(traj.z[k])
            inside["forecast"].append(np.mean((pit > 0.05) & (pit < 0.95)))
            opened += is_open["joint"]
            z_hat["sliding_window"].append(tracker.slide._z)
            z_hat["metis"].append(tracker.next_joint.mean)
            start = time.perf_counter()
            tracker.update(det)
            clock["track"] += time.perf_counter() - start
            pit = tracker.joint.filtered().cdf(traj.z[k])
            inside["filtered"].append(np.mean((pit > 0.05) & (pit < 0.95)))
    out = {"split": task.split, "scenario": task.scenario, "distance": task.distance,
           "index": task.index, "basis": task.basis, "shots": s.epochs * s.shots,
           "failures": {n: {d: int(v[:, j].sum()) for j, d in enumerate(DECODERS)}
                        for n, v in fails.items()}}
    if tracker:
        # Wall-clock cost per epoch. The tracker figure covers all adaptive sources together.
        out["ms_per_epoch"] = {k: round(1e3 * v / s.epochs, 2) for k, v in clock.items()}
        if task.scenario == "S5":
            out["recovery_epochs"] = {k: _recovery(traj.delta, np.array(v), traj.z0)
                                      for k, v in z_hat.items()}
        out |= {"adapting_fraction": opened / s.epochs,
                "coverage": {k: float(np.mean(v)) for k, v in inside.items()},
                "log_rate_rmse": {k: float(np.sqrt(np.mean(v))) for k, v in errors.items()}}
    return out


def _one_thread():
    # Parallelism is across trajectories; nested BLAS threads would fight over cores.
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"


def run_all(tasks: list[Task], s: Settings, workers: int, progress=lambda done, total: None):
    # Longest jobs first, results returned in task order whatever finishes first.
    order = sorted(range(len(tasks)), key=lambda i: -tasks[i].distance)
    results: list = [None] * len(tasks)
    if workers == 1:
        for done, i in enumerate(order, 1):
            results[i] = run_trajectory(tasks[i], s)
            progress(done, len(tasks))
        return results
    _one_thread()  # inherited by the spawned workers before they import NumPy
    with ProcessPoolExecutor(workers) as pool:
        futures = {i: pool.submit(run_trajectory, tasks[i], s) for i in order}
        for done, i in enumerate(order, 1):
            results[i] = futures[i].result()
            progress(done, len(tasks))
    return results
