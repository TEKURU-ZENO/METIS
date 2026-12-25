"""Turn saved results into reports/v0.1.md. Every verdict is computed, not typed."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .decoding import DECODERS  # noqa: E402
from .evaluation import holm, ratio_ci  # noqa: E402
from .scenarios import DESCRIPTIONS  # noqa: E402

RESULTS, OUT = Path("results"), Path("reports")
BASELINES = ("static_initial", "static_average", "sliding_window")
ABLATIONS = {"no_forecast": "Forecasting", "no_uncertainty": "Uncertainty",
             "no_fallback": "Safe fallback", "no_joint": "Joint inference"}
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def cells(study):
    return [(sc, d, dec) for sc in study["scenarios"] for d in study["distances"] for dec in DECODERS]


def fails(data, cell, source):
    sc, d, dec = cell
    return np.array([r["failures"][source][dec] for r in data["results"]
                     if r["scenario"] == sc and r["distance"] == d])


def ler(data, cell, source):
    f = fails(data, cell, source)
    return f.sum() / (len(f) * data["results"][0]["shots"])


def ratio(data, cell, a, b):
    return ratio_ci(fails(data, cell, a), fails(data, cell, b))


def headroom(data, cell, source="static_average"):
    return 1 - ratio(data, cell, "true_rates", source)[0]


def eligible(study, head):
    """Cells allowed to support the main claim: primary scenario, enough headroom."""
    return [c for c in cells(study) if c[0] in study["primary"]
            and headroom(head, c) >= study["headroom_cutoff"]]


def analyse(data, head) -> dict:
    study = data["study"]
    main = {}
    for c in eligible(study, head):
        tests = {b: ratio(data, c, "metis_full", b) for b in BASELINES}
        # METIS must beat every baseline, so the weakest comparison decides.
        p = max(t[3] if t[0] < 1 else 1.0 for t in tests.values())
        main[c] = {"tests": tests, "p": p}
    for c, p in holm({c: m["p"] for c, m in main.items()}).items():
        main[c]["p_holm"] = p
        main[c]["win"] = p < 0.05 and all(t[2] < 1 for t in main[c]["tests"].values())
    harm = {c: ratio(data, c, "metis_full", "static_average") for c in cells(study) if c[0] == "S1"}
    ablation = {(c, a): ratio(data, c, a, "metis_full")
                for c in cells(study) if c[0] != "S1" for a in ABLATIONS}
    adjusted = holm({k: v[3] for k, v in ablation.items()})
    return {"main": main, "harm": harm, "ablation": ablation, "ablation_p": adjusted,
            "criterion_1": any(m["win"] for m in main.values()),
            "criterion_2": all(h[2] <= study["harm_limit"] for h in harm.values())}


# Figures -----------------------------------------------------------------
def _style(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="x", color="#ececec", linewidth=0.8)
    ax.set_axisbelow(True)


def _interval(ax, r, y, colour, marker):
    ax.plot(r[1:3], [y, y], color=colour, linewidth=2, solid_capstyle="round")
    ax.plot(r[0], y, marker, color=colour, markersize=8, markeredgecolor="white")


def plot_ratios(data, path):
    study = data["study"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True, sharex=True)
    names = study["scenarios"]
    for ax, d in zip(axes, study["distances"]):
        for i, sc in enumerate(names):
            c, y = (sc, d, "correlated"), len(names) - 1 - i
            _interval(ax, ratio(data, c, "metis_full", "static_average"), y + 0.16, BLUE, "o")
            _interval(ax, ratio(data, c, "metis_full", "sliding_window"), y - 0.16, ORANGE, "s")
        ax.axvline(1, color=INK, linewidth=1)
        ax.set_yticks(range(len(names)), [f"{s}  {DESCRIPTIONS[s]}" for s in reversed(names)])
        ax.set_title(f"Distance {d}", loc="left", color=INK, fontsize=11)
        ax.set_xlabel("Logical error rate ratio (below 1: METIS better)", color=MUTED, fontsize=9)
        _style(ax)
    handles = [plt.Line2D([], [], color=BLUE, marker="o", label="against time-averaged static"),
               plt.Line2D([], [], color=ORANGE, marker="s", label="against sliding window")]
    fig.legend(handles=handles, loc="upper right", ncols=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("METIS with correlated matching, 95% intervals", x=0.01, ha="left",
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_ablation(data, path):
    study = data["study"]
    names = [s for s in study["scenarios"] if s != "S1"]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.9), sharey=True, sharex=True)
    for ax, (a, label) in zip(axes, ABLATIONS.items()):
        for i, sc in enumerate(names):
            y = len(names) - 1 - i
            for d, dy, colour, marker in zip(study["distances"], (0.16, -0.16), (BLUE, ORANGE), "os"):
                _interval(ax, ratio(data, (sc, d, "correlated"), a, "metis_full"), y + dy, colour, marker)
        ax.axvline(1, color=INK, linewidth=1)
        ax.set_yticks(range(len(names)), [f"{s}  {DESCRIPTIONS[s]}" for s in reversed(names)])
        ax.set_title(f"Without {label.lower()}", loc="left", color=INK, fontsize=10)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.set_xlabel("Error rate / METIS full", color=MUTED, fontsize=9)
        _style(ax)
    handles = [plt.Line2D([], [], color=c, marker=m, label=f"distance {d}")
               for d, c, m in zip(study["distances"], (BLUE, ORANGE), "os")]
    fig.legend(handles=handles, loc="upper right", ncols=2, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle("Effect of removing each ability (right of 1: the ability helps)", x=0.01,
                 ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# Text --------------------------------------------------------------------
def _r(r):
    return f"{r[0]:.3f} ({r[1]:.3f} to {r[2]:.3f})"


def _table(head, rows):
    line = lambda xs: "| " + " | ".join(str(x) for x in xs) + " |"
    return "\n".join([line(head), line(["---"] * len(head)), *map(line, rows)])


def write_report(split: str = "test") -> Path:
    OUT.mkdir(exist_ok=True)
    data, head = load(split), load("headroom")
    coverage = json.loads((RESULTS / "calibration.json").read_text(encoding="utf-8"))
    study, a = data["study"], analyse(data, head)
    tag = "" if split == "test" else f"-{split}"
    plot_ratios(data, OUT / f"ratios{tag}.png")
    plot_ablation(data, OUT / f"ablations{tag}.png")
    label = lambda c: f"{c[0]} {DESCRIPTIONS[c[0]]}, d={c[1]}, {c[2]}"
    verdict = lambda ok: "**Met**" if ok else "**Not met**"
    mean = lambda key, sub, sc=None: np.mean([r[key][sub] for r in data["results"]
                                              if sc is None or r["scenario"] == sc])
    p = []
    p.append(f"# METIS v0.1 results ({split} split)\n")
    p.append("Generated by `python -m metis report`. Ratios are logical error rates on the same shots; "
             "below 1 means the first method is better. Intervals are 95%, from a bootstrap over trajectories.\n")
    p.append("## Verdict\n")
    p.append(_table(["Criterion, fixed before the test run", "Result"], [
        ["1. Beats both static decoders and the sliding window in at least one eligible scenario",
         verdict(a["criterion_1"])],
        [f"2. Stationary noise: upper bound on error increase at most {study['harm_limit'] - 1:.0%}",
         verdict(a["criterion_2"])]]) + "\n")
    notes = OUT / "notes.md"  # hand-written reading of the test results
    if split == "test" and notes.exists():
        p.append(notes.read_text(encoding="utf-8"))
    p.append("## Main comparison\n")
    p.append(f"Eligible cases had at least {study['headroom_cutoff']:.0%} to gain, measured earlier on "
             "validation data. The p-value is for the weakest of the three comparisons, Holm-adjusted.\n")
    p.append(_table(["Case", *(f"vs {b.replace('_', ' ')}" for b in BASELINES), "p", "Beats all"],
                    [[label(c), *(_r(m["tests"][b]) for b in BASELINES), f"{m['p_holm']:.4f}",
                      "yes" if m["win"] else "no"] for c, m in a["main"].items()]) + "\n")
    p.append(f"![Ratios](ratios{tag}.png)\n")
    p.append("## Stationary noise\n")
    p.append(_table(["Case", "METIS vs static"], [[label(c), _r(h)] for c, h in a["harm"].items()]) + "\n")
    p.append("## Logical error rates and headroom\n")
    p.append("Headroom is the gain from knowing the true rates, relative to the time-averaged static "
             "decoder, on validation data.\n")
    p.append(_table(["Case", "Static initial", "Static average", "Sliding", "METIS", "True rates",
                     "Headroom", "METIS vs sliding"],
                    [[label(c), *(f"{ler(data, c, s):.5f}" for s in
                                  (*BASELINES, "metis_full", "true_rates")),
                      f"{headroom(head, c):.1%}", _r(ratio(data, c, "metis_full", "sliding_window"))]
                     for c in cells(study)]) + "\n")
    p.append("## What each ability contributes\n")
    p.append("Error rate without the ability, divided by METIS full. Above 1 means the ability helps. "
             "Bold: significant after Holm correction over the whole table.\n")
    rows = []
    for c in cells(study):
        if c[0] != "S1":
            rows.append([label(c)] + [("**%s**" if a["ablation_p"][c, k] < 0.05 else "%s")
                                      % _r(a["ablation"][c, k]) for k in ABLATIONS])
    p.append(_table(["Case", *ABLATIONS.values()], rows) + "\n")
    p.append(f"![Ablations](ablations{tag}.png)\n")
    p.append("## Tracking\n")
    p.append(_table(["Scenario", "Rate error, sliding", "Rate error, METIS", "Epochs spent adapting"],
                    [[f"{sc} {DESCRIPTIONS[sc]}", f"{mean('log_rate_rmse', 'sliding_window', sc):.3f}",
                      f"{mean('log_rate_rmse', 'metis', sc):.3f}",
                      f"{np.mean([r['adapting_fraction'] for r in data['results'] if r['scenario'] == sc]):.0%}"]
                     for sc in study["scenarios"]]) + "\n")
    rec = {k: [e for r in data["results"] if "recovery_epochs" in r for e in r["recovery_epochs"][k]]
           for k in ("sliding_window", "metis")}
    p.append(f"Median epochs to close half of an abrupt shift (S5): sliding window "
             f"{np.median(rec['sliding_window']):.0f}, METIS {np.median(rec['metis']):.0f}.\n")
    p.append(f"90% interval coverage on validation data: {coverage['all'][0]:.1%} for forecasts, "
             f"{coverage['all'][1]:.1%} after the update, pooled over S1 to S6. By scenario:\n")
    p.append(_table(["Case", "Forecast", "After update"],
                    [[k, f"{v[0]:.1%}", f"{v[1]:.1%}"] for k, v in coverage.items() if k != "all"]) + "\n")
    ms = {d: {k: np.mean([r["ms_per_epoch"][k] for r in data["results"] if r["distance"] == d and r["scenario"] != "S1"])
              for k in ("decode", "track")} for d in study["distances"]}
    p.append("Time per epoch of %d shots, measured while other work shared the machine: " % data["settings"]["shots"]
             + "; ".join(f"d={d}, {v['decode']:.0f} ms to rebuild one decoder and run both kinds, "
                         f"{v['track']:.0f} ms for all trackers together" for d, v in ms.items()) + ".\n")
    p.append("## Reproduce\n")
    count = len(data["results"]) // len(study["scenarios"]) // len(study["distances"])
    p.append(f"{count} trajectories per case, {data['settings']['epochs']} epochs of "
             f"{data['settings']['shots']} shots, root seed {study['root_seed']}. Python {data['python']}, "
             + ", ".join(f"{k} {v}" for k, v in data["packages"].items()) + ".\n")
    out = OUT / f"v0.1{tag}.md"
    out.write_text("\n".join(p), encoding="utf-8")
    return out
