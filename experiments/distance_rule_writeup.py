"""Figure and tables for the distance-rule test. Written before any test result was looked at.

    distance_rule_writeup.py            final figure and tables; refuses an incomplete test
    distance_rule_writeup.py dry OUT    same code on calibration data only, figure saved to OUT

The "without S7" fits are secondary: they were added after the predictions were locked (but before the
test data were seen), because S7 has by far the largest tracking errors and dominates the main fit.
"""
import json
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from distance_rule import LOCK, SCENARIOS, SOURCES, TRACKERS, by_case, interval, load, points, strength  # noqa: E402
from distance_rule_report import BAND, score  # noqa: E402

COLOURS = {7: ("#257de0", "o"), 9: ("#f47230", "s"), 11: ("#00b894", "^"), 3: ("#257de0", "o"), 5: ("#f47230", "s")}
INK, MUTED = "#191919", "#666666"
NOT_S7 = tuple(s for s in SCENARIOS if s != "S7")


def log_cost(rows, name):
    """Log ratio of failures to the true-rate decoder's, pooled over both decoders."""
    return float(np.log(sum(r["fail"][name].sum() for r in rows) / sum(r["fail"]["true_rates"].sum() for r in rows)))


def fits(cases, scenarios=SCENARIOS, sources=TRACKERS):
    out = {}
    for d in sorted({c[1] for c in cases}):
        sub = {c: v for c, v in cases.items() if c[1] == d}
        f = lambda c: strength(points(c, sources, scenarios))
        out[d] = (f(sub), *interval(sub, f))
    return out


def tables(cases, saved):
    print("\nk by distance (95% interval)")
    for name, args in (("trackers, all scenarios", {}), ("trackers, without S7", {"scenarios": NOT_S7}),
                       ("random-error control", {"sources": ("random_error",)}),
                       ("static average, without S2", {"sources": ("static_average",), "scenarios": SCENARIOS[1:]})):
        print(f"  {name}:", {d: "%.3f (%.3f to %.3f)" % v for d, v in fits(cases, **args).items()})
    print("\nextra errors: forecast before the test | observed (95% interval) | mean squared log-rate error")
    for (sc, d), rows in sorted(cases.items()):
        for n in SOURCES[:3]:
            seen = [100 * np.expm1(x) for x in (log_cost(rows, n), *interval({0: rows}, lambda c: log_cost(c[0], n)))]
            told = saved["extra_errors_forecast"][sc][n].get(str(d))
            print(f"  {sc} d={d} {n}: {'-' if told is None else f'{100 * told:.1f}%'} |",
                  "%.1f%% (%.1f to %.1f)" % tuple(seen), f"| {np.mean([r['total'][n] for r in rows]):.4f}")
    print("\nMETIS errors vs sliding window, S3-S6 pooled (negative = METIS better)")
    for d in sorted({c[1] for c in cases}):
        sub = {c: v for c, v in cases.items() if c[1] == d and c[0] in SCENARIOS[1:5]}
        f = lambda c: 100 * np.expm1(np.mean([log_cost(r, "metis") - log_cost(r, "sliding_window") for r in c.values()]))
        print(f"  d={d}: {f(sub):.2f}%", interval(sub, f).round(2))


def figure(cal, new, k, path):
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6), width_ratios=(1.45, 1))
    top = 0
    for d in sorted({c[1] for c in new}):
        p = points({c: v for c, v in new.items() if c[1] == d}, TRACKERS)
        x, (colour, marker) = p[:, 0] * p[:, 1], COLOURS[d]
        top = max(top, x.max())
        left.plot(x, 100 * np.expm1(p[:, 3]), marker, color=colour, markersize=8, markeredgecolor="white",
                  label=f"distance {d}", zorder=3)
    x = np.linspace(0, top * 1.04, 200)
    left.fill_between(x, *(100 * np.expm1(b * k * x) for b in BAND), color="#ececec", label="allowed range")
    left.plot(x, 100 * np.expm1(k * x), color=MUTED, linewidth=2, label="prediction (locked)")
    left.set_ylim(top=100 * np.expm1(1.5 * k * top))
    left.set_xlabel("Distance × mean squared error in log noise rate")
    left.set_ylabel("Extra logical errors vs true rates (%)")
    left.set_title("Cost of imperfect tracking", loc="left", color=INK)
    left.legend(frameon=False, labelcolor=INK, loc="upper left")
    both = cal | new
    ds = sorted({c[1] for c in both})
    right.axhspan(BAND[0] * k, BAND[1] * k, color="#ececec")
    right.axhline(k, color=MUTED, linewidth=2)
    for shift, scen, colour, marker, name in ((-0.15, SCENARIOS, "#257de0", "o", "all scenarios"),
                                              (0.15, NOT_S7, "#f47230", "s", "without fast oscillation")):
        f = np.array([fits(both, scen)[d] for d in ds])
        right.errorbar(np.array(ds) + shift, f[:, 0], [f[:, 0] - f[:, 1], f[:, 2] - f[:, 0]], fmt=marker,
                       color=colour, markersize=8, markeredgecolor="white", elinewidth=2, label=name, zorder=3)
    right.set_xticks(ds)
    right.set_ylim(bottom=0)
    right.set_xlabel("Code distance (3 and 5 set the prediction)")
    right.set_ylabel("Fitted rule strength k")
    right.set_title("Rule strength at each distance", loc="left", color=INK)
    right.legend(frameon=False, labelcolor=INK, loc="lower left")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#cccccc")
        ax.tick_params(colors=MUTED, length=0)
        ax.xaxis.label.set_color(MUTED), ax.yaxis.label.set_color(MUTED)
        ax.set_axisbelow(True)
    left.grid(color="#e2e2e2", linewidth=0.8)
    right.grid(axis="y", color="#e2e2e2", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")


if __name__ == "__main__":
    if sys.argv[1:2] == ["dry"]:
        saved, cal = json.loads(LOCK.read_text(encoding="utf-8")), by_case(load("validation"))
        tables(cal, saved)
        figure({}, cal, saved["k"]["total"], sys.argv[2])
    else:
        out, saved, test, cal = score()
        assert out["complete"], "the test is not complete"
        print(json.dumps(out, indent=1))
        tables(test, saved)
        figure(cal, test, saved["k"]["total"], "experiments/distance_rule.png")
