"""Does a rule fitted at distances 3 and 5 predict the cost of bad noise tracking at 7, 9 and 11?

Rule:  ln(errors with estimated rates / errors with true rates) = k * distance * v
       v = mean squared error of the log noise rates the decoder actually used

Run `calibrate`, then `distance_rule_report.py lock`, then `test`. The test refuses to start until
the predictions are locked, or if the measurement code has changed since.
Each finished trajectory is saved at once, so an interrupted run can simply be restarted.
"""
import ctypes
import hashlib
import inspect
import json
import pickle
import sys
import tempfile
import time
import tomllib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from metis.__main__ import load_settings  # noqa: E402
from metis.decoding import DECODERS, RateDecoder  # noqa: E402
from metis.estimators import MetisFilter, SlidingWindow  # noqa: E402
from metis.runner import _model, _one_thread  # noqa: E402
from metis.scenarios import make_trajectory, seed_for  # noqa: E402

ROOT = 20261226                       # new; v0.1 used ...24 and the low-data check ...25
SCENARIOS = ("S2", "S3", "S4", "S5", "S6", "S7")
TRACKERS = ("sliding_window", "metis")
SOURCES = ("static_average",) + TRACKERS + ("random_error",)
# distance -> (trajectories per scenario, decoded shots per epoch)
PLAN = {"validation": {3: (12, 1000), 5: (12, 1000)},
        "test": {7: (12, 1000), 9: (12, 500), 11: (12, 500)}}
WORKERS = 7
HERE = Path("experiments")
DATA = {s: HERE / f"distance_rule_{s}.jsonl" for s in PLAN}
LOCK = HERE / "distance_rule_predictions.json"


def settings():
    study = tomllib.loads(Path("configs/v0.1.toml").read_text(encoding="utf-8"))
    return replace(load_settings(study), root_seed=ROOT)


def model_file(d):
    return Path(tempfile.gettempdir()) / f"metis_model_{d}.pkl"


def build_model(d, base_p):
    # Built once and shared: building needs over 1 GB at distance 11, using it needs little.
    model_file(d).write_bytes(pickle.dumps(_model(d, "x", base_p)))
    return d


@lru_cache(maxsize=1)
def shared_model(d):
    return pickle.loads(model_file(d).read_bytes())


def measure(split, scenario, d, index, shots, s):
    start = time.time()
    obs = shared_model(d)
    code = obs.code
    path, look, noise = seed_for(ROOT, split, scenario, d, index).spawn(3)
    traj = make_trajectory(scenario, code, s.epochs, np.random.default_rng(path))
    true = np.array([code.location_rates(z) for z in traj.z])
    log_true, rng = np.log(true), np.random.default_rng(noise)
    seeds = [int(q.generate_state(1, np.uint64)[0] >> np.uint64(2)) for q in look.spawn(s.epochs)]
    slide = SlidingWindow(obs, traj.z0, s.window, s.window_prior_sd)
    filt = MetisFilter(obs, traj.z0, s.filter, joint=True)
    average = true.mean(0)
    fixed = RateDecoder(code, average)
    fails = {n: [] for n in SOURCES + ("true_rates",)}
    total, spread = {n: [] for n in SOURCES}, {n: [] for n in SOURCES}
    for k in range(s.epochs):
        # Rates use past epochs only; this epoch's shots are drawn afterwards.
        rates = {"static_average": average, "sliding_window": slide.rates(),
                 "metis": filt.forecast().rates(code, True)}
        # Control: same error size as the sliding window, but independent at every location.
        size = np.sqrt(np.mean((np.log(rates["sliding_window"]) - log_true[k]) ** 2))
        rates["random_error"] = np.minimum(true[k] * np.exp(rng.normal(0, size, len(true[k]))), 0.5)
        for n, r in rates.items():
            e = np.log(r) - log_true[k]
            total[n].append(float(np.mean(e ** 2)))
            spread[n].append(float(np.var(e)))
        det, flips = code.circuit(true[k]).compile_detector_sampler(seed=seeds[k]).sample(
            s.shots, separate_observables=True)
        judge = {n: fixed if n == "static_average" else RateDecoder(code, r) for n, r in rates.items()}
        judge["true_rates"] = RateDecoder(code, true[k])
        for n, dec in judge.items():
            got = dec.failures(det[:shots], flips[:shots])
            fails[n].append([int(got[x].sum()) for x in DECODERS])
        f = obs.features(det)
        slide.update(f, s.shots)
        filt.update(f, s.shots)
    return {"split": split, "scenario": scenario, "distance": d, "index": index,
            "shots": shots * s.epochs, "seconds": round(time.time() - start),
            "failures": fails, "total": total, "spread": spread}


def code_hash():
    return hashlib.sha256(inspect.getsource(measure).encode()).hexdigest()


def load(split):
    if not DATA[split].exists():
        return []
    return [json.loads(x) for x in DATA[split].read_text(encoding="utf-8").splitlines()]


def free_gb():
    """Physical memory available to new work (Windows)."""
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in "total free page_total page_free virt_total virt_free ext".split()]
    status = Status(length=ctypes.sizeof(Status))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.free / 2 ** 30


def low_priority():
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass(ctypes.c_void_p(kernel.GetCurrentProcess()), 0x4000)  # below normal


def wait_for_memory(gb):
    if free_gb() < gb:
        print(f"waiting for {gb} GB of free memory", flush=True)
    while free_gb() < gb:
        time.sleep(20)


def run_politely(jobs, on_result):
    """Up to WORKERS at once, adding one only while memory is free, so other work is not squeezed."""
    todo, running = list(jobs), set()
    with ProcessPoolExecutor(WORKERS, initializer=low_priority) as pool:
        while todo or running:
            if todo and len(running) < WORKERS and free_gb() > 1.5:
                running.add(pool.submit(measure, *todo.pop(0)))
                time.sleep(4)  # let the new worker claim its memory before checking again
                continue
            finished, running = wait(running, timeout=15, return_when=FIRST_COMPLETED) if running \
                else (time.sleep(15) or (set(), set()))
            for job in finished:
                on_result(job.result(), len(running))


def collect(split):
    start, s = time.time(), settings()
    have = {(r["scenario"], r["distance"], r["index"]) for r in load(split)}
    # Work through indices in turn, so a partial run is still balanced across cases.
    jobs = [(split, sc, d, i, shots, s) for i in range(max(n for n, _ in PLAN[split].values()))
            for d, (n, shots) in sorted(PLAN[split].items(), reverse=True)
            for sc in SCENARIOS if i < n and (sc, d, i) not in have]
    print(f"{len(have)} already done, {len(jobs)} to run", flush=True)
    _one_thread()
    wait_for_memory(3)
    with ProcessPoolExecutor(1, initializer=low_priority) as pool:
        list(pool.map(build_model, sorted({j[2] for j in jobs}, reverse=True), [s.base_p] * 9))
    print(f"models ready after {time.time() - start:.0f}s", flush=True)
    done = 0
    with DATA[split].open("a", encoding="utf-8") as out:
        def save(result, active):
            nonlocal done
            done += 1
            out.write(json.dumps(result) + "\n")
            out.flush()
            if done % 6 == 0 or done == len(jobs):
                print(f"{done}/{len(jobs)} in {(time.time() - start) / 60:.1f} min, "
                      f"{active} running, {free_gb():.1f} GB free", flush=True)
        run_politely(jobs, save)


# Analysis ----------------------------------------------------------------
def by_case(rows):
    out = {}
    for r in sorted(rows, key=lambda r: r["index"]):
        # Compact arrays: per-trajectory failures (decoders) and mean errors.
        r = {"fail": {n: np.sum(v, axis=0) for n, v in r["failures"].items()},
             "total": {n: np.mean(v) for n, v in r["total"].items()},
             "spread": {n: np.mean(v) for n, v in r["spread"].items()}, **{
                 k: r[k] for k in ("scenario", "distance")}}
        out.setdefault((r["scenario"], r["distance"]), []).append(r)
    return out


def points(cases, sources, scenarios=SCENARIOS, distances=None):
    """Columns: distance, v (total), v (spread), log error ratio."""
    out = []
    for (sc, d), rows in cases.items():
        if sc not in scenarios or (distances and d not in distances):
            continue
        truth = sum(r["fail"]["true_rates"] for r in rows)
        for n in sources:
            ratio = np.log(sum(r["fail"][n] for r in rows) / truth)
            v = [np.mean([r[m][n] for r in rows]) for m in ("total", "spread")]
            out += [(d, *v, y) for y in ratio]
    return np.array(out)


def strength(p, column=1):
    x = p[:, 0] * p[:, column]
    return float(x @ p[:, 3] / (x @ x))


def resample(cases, rng):
    return {c: [rows[i] for i in rng.integers(0, len(rows), len(rows))] for c, rows in cases.items()}


def interval(cases, fn, n=1000, seed=1):
    rng = np.random.default_rng(seed)
    return np.percentile([fn(resample(cases, rng)) for _ in range(n)], [2.5, 97.5], axis=0)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "calibrate":
        collect("validation")
    elif command == "test":
        lock = json.loads(LOCK.read_text(encoding="utf-8"))
        assert lock["measure_sha256"] == code_hash(), "measurement code changed after locking"
        assert lock["plan"] == {str(d): list(v) for d, v in PLAN["test"].items()}, "plan changed"
        collect("test")
    else:
        sys.exit("use calibrate or test; analysis is in distance_rule_report.py")
