"""Lock the distance-rule predictions, then score them against the test. See distance_rule.py."""
import json
import sys
from datetime import datetime

import numpy as np

from distance_rule import (DATA, HERE, LOCK, PLAN, SCENARIOS, SOURCES, TRACKERS, by_case, code_hash,
                           interval, load, points, strength)
from metis.decoding import DECODERS

BAND = (0.5, 2.0)          # 1: fitted k at each distance, relative to calibration
EXPONENT = (0.5, 1.5)      # 2: cost grows like distance ** b; the rule says 1, "no effect" says 0
MIN_GAP, MIN_RIGHT = 0.02, 0.9   # 4: direction calls where the predicted difference is at least 2%
PAIRS = (("sliding_window", "static_average"), ("metis", "static_average"), ("metis", "sliding_window"))
RULES = [
    "1 (decides the project). Rule strength k, fitted separately at distances 7, 9 and 11, is between "
    "half and twice the calibrated k at every distance. If not, stop pursuing the rule.",
    "2. Fitting cost = c * v * distance^b over all five distances gives b between 0.5 and 1.5, with a "
    "95% interval that excludes 0.",
    "3. Counting only errors that differ between locations predicts the test costs better than counting "
    "all errors (smaller root-mean-square miss, 95% interval of the difference below 0).",
    "4. Where the rule predicts a difference of at least 2% between two methods, it picks the better one "
    "at least 90% of the time.",
]


def exponent(p, column=1):
    """Least-squares b in y = c * v * d**b."""
    grid = np.arange(-1, 3.001, 0.02)
    x = p[:, column] * p[:, 0] ** grid[:, None]
    c = (x @ p[:, 3]) / (x ** 2).sum(1)
    return float(grid[np.argmin(((c[:, None] * x - p[:, 3]) ** 2).sum(1))])


def mean_v(rows, name, kind="total"):
    return float(np.mean([r[kind][name] for r in rows]))


def lock():
    assert not LOCK.exists(), "predictions already locked"
    assert not DATA["test"].exists(), "test data already exist"
    cases = by_case(load("validation"))
    assert {k: len(v) for k, v in cases.items()} == {
        (sc, d): n for d, (n, _) in PLAN["validation"].items() for sc in SCENARIOS}
    p = points(cases, TRACKERS)
    k = {"total": strength(p, 1), "spread": strength(p, 2)}
    ci = {name: interval(cases, lambda c, i=i: strength(points(c, TRACKERS), i)).round(4).tolist()
          for i, name in ((1, "total"), (2, "spread"))}
    # Concrete forecasts: assume tracking error stays as it was at distance 5.
    forecast = {sc: {n: {str(d): float(np.exp(k["total"] * d * mean_v(cases[sc, 5], n)) - 1)
                         for d in PLAN["test"]} for n in SOURCES[:3]} for sc in SCENARIOS}
    LOCK.write_text(json.dumps({
        "locked_at": datetime.now().isoformat(timespec="seconds"), "rules": RULES,
        "k": k, "k_interval": ci, "k_in_literature_review": 0.065,
        "plan": {str(d): list(v) for d, v in PLAN["test"].items()},
        "measure_sha256": code_hash(), "extra_errors_forecast": forecast}, indent=1), encoding="utf-8")
    print("k", {a: round(b, 4) for a, b in k.items()}, ci)
    for sc in SCENARIOS:
        print(sc, {n: [f"{v:.1%}" for v in x.values()] for n, x in forecast[sc].items()})
    print("calibration exponent b (3 and 5 only):", exponent(p), "| random-error k by distance:",
          {d: round(strength(points(cases, ("random_error",), distances=(d,))), 3) for d in (3, 5)})
    print("tracker k by distance:",
          {d: round(strength(points(cases, TRACKERS, distances=(d,))), 3) for d in (3, 5)})


def misses(cases, k):
    p = points(cases, TRACKERS)
    return [float(np.sqrt(np.mean((k[n] * p[:, 0] * p[:, i] - p[:, 3]) ** 2)))
            for i, n in ((1, "total"), (2, "spread"))]


def calls(cases, k):
    """(scenario, distance, decoder, pair, predicted, observed) log ratios, first over second."""
    out = []
    for (sc, d), rows in cases.items():
        fail = {n: sum(r["fail"][n] for r in rows) for n in SOURCES}
        for a, b in PAIRS:
            pred = k["total"] * d * (mean_v(rows, a) - mean_v(rows, b))
            out += [(sc, d, x, (a, b), pred, float(np.log(fail[a][j] / fail[b][j])))
                    for j, x in enumerate(DECODERS)]
    return out


def score():
    saved = json.loads(LOCK.read_text(encoding="utf-8"))
    k, test, cal = saved["k"], by_case(load("test")), by_case(load("validation"))
    done = {c: len(v) for c, v in test.items()}
    complete = done == {(sc, d): n for d, (n, _) in PLAN["test"].items() for sc in SCENARIOS}
    out = {"complete": complete}
    by_d = {}
    for d in PLAN["test"]:
        sub = {c: v for c, v in test.items() if c[1] == d}
        f = lambda c: strength(points(c, TRACKERS))
        by_d[d] = {"k": f(sub), "interval": interval(sub, f).tolist(), "ratio": f(sub) / k["total"]}
    out["1"] = {"met": all(BAND[0] <= x["ratio"] <= BAND[1] for x in by_d.values()), "by_distance": by_d}
    both = cal | test
    b, bi = exponent(points(both, TRACKERS)), interval(both, lambda c: exponent(points(c, TRACKERS)))
    out["2"] = {"met": bool(EXPONENT[0] <= b <= EXPONENT[1] and bi[0] > 0), "b": b, "interval": bi.tolist()}
    m = misses(test, k)
    mi = interval(test, lambda c: np.subtract(*misses(c, k)[::-1]))
    out["3"] = {"met": bool(mi[1] < 0), "miss_total": m[0], "miss_spread": m[1], "interval": mi.tolist()}
    c = calls(test, k)
    big = [x for x in c if abs(x[4]) >= np.log(1 + MIN_GAP)]
    right = sum(x[4] * x[5] > 0 for x in big)
    out["4"] = {"met": bool(big) and right / len(big) >= MIN_RIGHT, "right": right, "of": len(big),
                "wrong": [x for x in big if x[4] * x[5] <= 0]}
    return out, saved, test, cal


if __name__ == "__main__":
    if sys.argv[1] == "lock":
        lock()
    else:
        out, *_ = score()
        print(json.dumps(out, indent=1))
