"""Exploratory follow-up, written after seeing the locked scores. It suggests explanations; it confirms none."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from distance_rule import LOCK, SCENARIOS, SOURCES, TRACKERS, by_case, interval, load, points, strength
from distance_rule_report import MIN_GAP, PAIRS, mean_v
from distance_rule_writeup import NOT_S7, log_cost

K = json.loads(LOCK.read_text(encoding="utf-8"))["k"]
MIXED = SCENARIOS[1:]   # everything except drift shared by all qubits


def weighted_cases(distance):
    """Per trajectory: failures, and tracking error summed over epochs with equal or failure weights."""
    out = {}
    for split in ("validation", "test"):
        for r in load(split):
            if r["distance"] == distance:
                fail = {n: np.array(v) for n, v in r["failures"].items()}
                w = fail["true_rates"]                                   # epochs x decoders
                out.setdefault((r["scenario"], distance), []).append({
                    "fail": {n: f.sum(0) for n, f in fail.items()},
                    "equal": {n: np.repeat(np.mean(r["total"][n]), 2) for n in SOURCES},
                    "weighted": {n: np.array(r["total"][n]) @ w for n in SOURCES}})
    return out


def k_fit(cases, how, scenarios):
    x, y = [], []
    for (sc, d), rows in cases.items():
        if sc in scenarios:
            truth = sum(r["fail"]["true_rates"] for r in rows)
            for n in TRACKERS:
                v = sum(r[how][n] for r in rows) / (truth if how == "weighted" else len(rows))
                x.extend(d * v), y.extend(np.log(sum(r["fail"][n] for r in rows) / truth))
    return np.dot(x, y) / np.dot(x, x)


def weighting(d):
    cases = weighted_cases(d)
    return [f"d={d} {how:8s} {name}: %.3f (%.3f to %.3f)" % (k_fit(cases, how, sc), *interval(
        cases, lambda c: k_fit(c, how, sc))) for name, sc in (("all", SCENARIOS), ("without S7", NOT_S7))
        for how in ("equal", "weighted")]


def rest(_):
    test, out = by_case(load("test")), []
    for d in (7, 9, 11):
        for a, b in (("metis", "static_average"), ("metis", "sliding_window"), ("sliding_window", "static_average")):
            f = lambda c: 100 * np.expm1(log_cost(c[0], a) - log_cost(c[0], b))
            c = {0: test["S7", d]}
            out.append(f"S7 d={d} {a} vs {b}: %.1f%% (%.1f to %.1f)" % (f(c), *interval(c, f)))

    def miss_gap(c):
        p = points(c, ("static_average",))
        return [float(np.sqrt(np.mean((K[n] * p[:, 0] * p[:, i] - p[:, 3]) ** 2))) for i, n in ((1, "total"), (2, "spread"))]
    out.append(f"static average, miss total and spread: {np.round(miss_gap(test), 4)}, spread minus total "
               f"{interval(test, lambda c: np.subtract(*miss_gap(c)[::-1])).round(4)}")
    right = of = 0
    for (sc, d), rows in test.items():
        fail = {n: sum(r["fail"][n] for r in rows) for n in SOURCES}
        for a, b in PAIRS:
            guess = K["spread"] * d * (mean_v(rows, a, "spread") - mean_v(rows, b, "spread"))
            if abs(guess) >= np.log(1 + MIN_GAP):
                right, of = right + sum(guess * np.log(fail[a] / fail[b]) > 0), of + 2
    out.append(f"direction calls using unshared error only: {right}/{of}")
    gap = [abs(100 * np.expm1(K["total"] * d * mean_v(rows, n)) - 100 * np.expm1(log_cost(rows, n)))
           for (sc, d), rows in test.items() if sc != "S7" for n in TRACKERS]
    out.append(f"trackers without S7, rule vs observed cost: mean gap {np.mean(gap):.2f} points, largest {max(gap):.2f}")
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        jobs = [pool.submit(weighting, d) for d in (3, 5, 7, 9, 11)] + [pool.submit(rest, 0)]
        for j in jobs:
            print(*j.result(), sep="\n")
