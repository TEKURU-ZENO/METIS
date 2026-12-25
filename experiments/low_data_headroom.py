"""Exploratory check: is there room for better noise tracking at 50-100 shots per epoch?

Uses the metis package unchanged. Rules fixed before running:
- New root seed (20261225), so nothing overlaps the v0.1 study.
- Trajectories change per epoch exactly as in v0.1; only the data per epoch shrinks.
- The sliding window is retuned for each data level on separate tuning trajectories.
- Room = 1 - errors(true rates) / errors(better of sliding window and time-averaged static).
  A case is worth pursuing if room >= 5% in S3-S6. This is a ceiling, not an achievable gain.
- The frozen v0.1 filter is also run, without retuning or fallback, as a preview of what is
  achievable: "metis" = forecasting + uncertainty + joint inference, "plain" = none of them.
- Estimators see only the 50/100/1000 shots of past epochs. Error rates are measured on
  separate shots from the same epoch, which only makes the measurement more precise.
"""
import json
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from metis.__main__ import load_settings  # noqa: E402
from metis.decoding import DECODERS, RateDecoder  # noqa: E402
from metis.estimators import MetisFilter, SlidingWindow  # noqa: E402
from metis.runner import _model, _one_thread  # noqa: E402
from metis.scenarios import SCENARIOS, make_trajectory, seed_for  # noqa: E402
from metis.tuning import TUNE_ON, _simulate, score_window  # noqa: E402

ROOT, LEVELS, TRAJECTORIES, EVAL_SHOTS = 20261225, (50, 100, 1000), 12, 400
WINDOWS, SDS = (1, 2, 3, 5, 8, 12, 20, 35), (0.1, 0.2, 0.3, 0.5, 0.8)
OUT = Path("experiments/low_data_headroom.json")


def base_settings():
    study = tomllib.loads(Path("configs/v0.1.toml").read_text(encoding="utf-8"))
    return replace(load_settings(study), root_seed=ROOT)


def measure(args):
    d, scenario, index, s, tuned = args
    obs = _model(d, "x", s.base_p)
    code = obs.code
    path, look, judge = seed_for(ROOT, "validation", scenario, d, index).spawn(3)
    traj = make_trajectory(scenario, code, s.epochs, np.random.default_rng(path))
    true = np.array([code.location_rates(z) for z in traj.z])
    average = RateDecoder(code, true.mean(0))
    seeds = [[int(x.generate_state(1, np.uint64)[0] >> np.uint64(2)) for x in q.spawn(s.epochs)]
             for q in (look, judge)]
    slide = {n: SlidingWindow(obs, traj.z0, *tuned[n]) for n in LEVELS}
    joint = {n: MetisFilter(obs, traj.z0, s.filter, joint=True) for n in LEVELS}
    solo = {n: MetisFilter(obs, traj.z0, s.filter, joint=False) for n in LEVELS}
    names = ["average", "true"] + [f"{m}_{n}" for n in LEVELS for m in ("slide", "metis", "plain")]
    fails, rmse = {k: np.zeros(2, int) for k in names}, {k: [] for k in names[2:]}
    for k in range(s.epochs):
        rates = {}
        for n in LEVELS:
            plain = solo[n].filtered().rates(code, False)
            solo[n].forecast()
            rates |= {f"slide_{n}": slide[n].rates(), f"plain_{n}": plain,
                      f"metis_{n}": joint[n].forecast().rates(code, True)}
        for name, r in rates.items():
            rmse[name].append(np.mean((np.log(r) - np.log(true[k])) ** 2))
        circuit = code.circuit(true[k])
        if k % 2 == index % 2:  # track every epoch, decode every other one
            det, flips = circuit.compile_detector_sampler(seed=seeds[1][k]).sample(
                EVAL_SHOTS, separate_observables=True)
            decoders = {"average": average, "true": RateDecoder(code, true[k])}
            decoders |= {name: RateDecoder(code, r) for name, r in rates.items()}
            for name, dec in decoders.items():
                got = dec.failures(det, flips)
                fails[name] += [got[x].sum() for x in DECODERS]
        seen = circuit.compile_detector_sampler(seed=seeds[0][k]).sample(max(LEVELS))
        for n in LEVELS:
            f = obs.features(seen[:n])
            for est in (slide[n], joint[n], solo[n]):
                est.update(f, n)
    return {"distance": d, "scenario": scenario, "index": index,
            "failures": {k: dict(zip(DECODERS, map(int, v))) for k, v in fails.items()},
            "rmse": {k: float(np.sqrt(np.mean(v))) for k, v in rmse.items()}}


def main():
    start, s = time.time(), base_settings()
    _one_thread()
    tuned = {1000: (s.window, s.window_prior_sd)}
    combos = [(w, sd) for w in WINDOWS for sd in SDS]
    with ProcessPoolExecutor(7) as pool:
        for n in LEVELS[:2]:
            low = replace(s, shots=n)
            keys = [(d, sc, i) for d in (5, 3) for sc in TUNE_ON for i in range(3)]
            cases = list(pool.map(_simulate, [(k, low, "tune") for k in keys]))
            got = list(pool.map(score_window, [(c, x, low) for c in cases for x in combos], chunksize=8))
            mean = np.reshape(got, (len(cases), len(combos))).mean(0)
            tuned[n] = combos[int(np.argmin(mean))]
            print(f"{n} shots: window {tuned[n][0]}, prior sd {tuned[n][1]}, "
                  f"rate error {mean.min():.4f}  [{time.time() - start:.0f}s]", flush=True)
        jobs = [(d, sc, i, s, tuned) for d in (5, 3) for sc in SCENARIOS for i in range(TRAJECTORIES)]
        results = list(pool.map(measure, jobs))
    OUT.write_text(json.dumps({"root_seed": ROOT, "eval_shots": EVAL_SHOTS, "epochs": s.epochs,
                               "tuned": {str(k): v for k, v in tuned.items()},
                               "results": results}, indent=1), encoding="utf-8")
    print(f"wrote {OUT} in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
