"""Post-hoc check on saved v0.1 results; runs no new simulations.

Aitchison et al. (arXiv 2611.26506, Eq. 82) imply that a matching decoder using rates with
log-error variance v makes about exp(d * v / 8) times the errors of one using true rates.
They tested artificial random errors. Here the errors come from real trackers under drift.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from metis.decoding import DECODERS  # noqa: E402

RESULTS = json.loads(Path("results/test.json").read_text(encoding="utf-8"))["results"]
CHANGING = ("S2", "S3", "S4", "S5", "S6", "S7")
# Approximate for METIS: the recorded error is for its best-guess rates, while "no_fallback"
# decodes with slightly raised, uncertainty-adjusted ones. distance_rule.py measures this exactly.
TRACKERS = {"sliding_window": "sliding_window", "no_fallback": "metis"}


def pick(sc, d):
    return [r for r in RESULTS if r["scenario"] == sc and r["distance"] == d]


def total(sc, d, dec, src):
    return sum(r["failures"][src][dec] for r in pick(sc, d))


def variance(sc, d, src):
    return float(np.mean([r["log_rate_rmse"][TRACKERS[src]] ** 2 for r in pick(sc, d)]))


def slope(points):
    x, y = np.array([(p[1] * p[3], p[4]) for p in points]).T
    return x @ y / (x @ x), np.corrcoef(x, y)[0, 1]


points = [(sc, d, dec, variance(sc, d, s), np.log(total(sc, d, dec, s) / total(sc, d, dec, "true_rates")))
          for sc in CHANGING for d in (3, 5) for dec in DECODERS for s in TRACKERS]
print("penalty = k * d * v; published theory k = 0.125")
for name, keep in (("all", CHANGING), ("without S7", CHANGING[:-1])):
    sub = [p for p in points if p[0] in keep]
    print(f"  {name}: k = %.3f, correlation %.3f" % slope(sub),
          "| by distance and decoder:", {f"d={d} {x}": round(slope([p for p in sub if p[1:3] == (d, x)])[0], 3)
                                          for d in (3, 5) for x in DECODERS})
k = slope(points)[0]
print("\nshare of the static-average to true-rate gain captured (correlated)")
for sc in ("S3", "S4", "S5", "S6", "S7"):
    for d in (3, 5):
        a, t = total(sc, d, "correlated", "static_average"), total(sc, d, "correlated", "true_rates")
        print(f"  {sc} d={d}", {s: f"{(a - total(sc, d, 'correlated', s)) / (a - t):.0%}" for s in TRACKERS})
print(f"\npredicted METIS gain over the sliding window at larger distance, k from {k:.3f} to 0.125")
for sc in ("S3", "S4", "S5", "S6", "S7"):
    dv = variance(sc, 5, "sliding_window") - variance(sc, 5, "no_fallback")
    print(f"  {sc} (v gap {dv:.4f})", {d: f"{1 - np.exp(-k * d * dv):.1%} to {1 - np.exp(-.125 * d * dv):.1%}"
                                       for d in (5, 7, 11, 15, 25)})

# 95% intervals from resampling whole trajectories
rng = np.random.default_rng(1)
cases = {(sc, d): pick(sc, d) for sc in CHANGING for d in (3, 5)}


def fails(rows, src, dec):
    return sum(r["failures"][src][dec] for r in rows)


def fit(sample, keep):
    x, y = [], []
    for (sc, d), rows in sample.items():
        for dec in DECODERS if sc in keep else ():
            for src, key in TRACKERS.items():
                x.append(d * np.mean([r["log_rate_rmse"][key] ** 2 for r in rows]))
                y.append(np.log(fails(rows, src, dec) / fails(rows, "true_rates", dec)))
    return np.dot(x, y) / np.dot(x, x)


def captured(sample, d, src):
    a, b, c = (sum(fails(sample[sc, d], name, "correlated") for sc in ("S3", "S4", "S5", "S6"))
               for name in ("static_average", src, "true_rates"))
    return (a - b) / (a - c)


boot = [{key: [rows[i] for i in rng.integers(0, len(rows), len(rows))] for key, rows in cases.items()}
        for _ in range(1000)]
print("\n95% intervals")
for name, keep in (("k, all", CHANGING), ("k, without S7", CHANGING[:-1])):
    print(f"  {name}: {fit(cases, keep):.3f}", np.percentile([fit(b, keep) for b in boot], [2.5, 97.5]).round(3))
for d in (3, 5):
    for src in TRACKERS:
        print(f"  share captured, S3-S6 pooled, d={d}, {src}: {captured(cases, d, src):.0%}",
              np.percentile([captured(b, d, src) for b in boot], [2.5, 97.5]).round(3))
print("\nmean squared error and implied k, correlated, d=5")
for sc in CHANGING:
    print(f"  {sc}", {s: (round(variance(sc, 5, s), 4), round(float(np.log(
        total(sc, 5, "correlated", s) / total(sc, 5, "correlated", "true_rates")) / (5 * variance(sc, 5, s))), 3))
        for s in TRACKERS})

fig, ax = plt.subplots(figsize=(7.5, 4.6))
for d, colour, marker in ((3, "#257de0", "o"), (5, "#f47230", "s")):
    q = [p for p in points if p[1] == d]
    ax.plot([d * p[3] for p in q], [100 * (np.exp(p[4]) - 1) for p in q], marker, color=colour,
            markersize=8, markeredgecolor="white", label=f"distance {d}")
x = np.linspace(0, max(p[1] * p[3] for p in points) * 1.03, 100)
for slope_, style, text in ((0.125, "--", "published rule (0.125)"), (k, "-", f"fit to our data ({k:.3f})")):
    ax.plot(x, 100 * (np.exp(slope_ * x) - 1), style, color="#666666", linewidth=1.5, label=text)
ax.set_xlabel("Distance × mean squared error in log noise rate", color="#666666")
ax.set_ylabel("Extra logical errors vs true rates (%)", color="#666666")
ax.set_title("Worse noise tracking costs more, in proportion to distance", loc="left", color="#191919")
ax.spines[["top", "right"]].set_visible(False)
ax.spines[["left", "bottom"]].set_color("#cccccc")
ax.tick_params(colors="#666666", length=0)
ax.grid(color="#ececec", linewidth=0.8)
ax.set_axisbelow(True)
ax.legend(frameon=False, labelcolor="#191919")
fig.tight_layout()
fig.savefig("experiments/error_rule_check.png", dpi=150, facecolor="white")
