import numpy as np

from metis.report import analyse
from metis.runner import SOURCES
from metis.decoding import DECODERS

STUDY = {"scenarios": ["S1", "S5", "S6"], "distances": [3], "primary": ["S5", "S6"],
         "headroom_cutoff": 0.05, "harm_limit": 1.02}


def fake(metis, truth):
    rng, results = np.random.default_rng(0), []
    for sc in STUDY["scenarios"]:
        for i in range(10):
            base = int(rng.integers(900, 1100))
            f = {s: {d: base for d in DECODERS} for s in SOURCES}
            f["metis_full"] = {d: int(base * metis[sc]) for d in DECODERS}
            f["true_rates"] = {d: int(base * truth[sc]) for d in DECODERS}
            results.append({"scenario": sc, "distance": 3, "shots": 10_000, "failures": f})
    return {"study": STUDY, "results": results}


def test_low_headroom_scenarios_cannot_support_the_claim():
    truth = {"S1": 1.0, "S5": 0.98, "S6": 0.8}
    a = analyse(fake({"S1": 1.0, "S5": 0.9, "S6": 1.0}, truth), fake(truth, truth))
    assert {c[0] for c in a["main"]} == {"S6"}
    assert not a["criterion_1"] and a["criterion_2"]


def test_real_win_and_harm_are_detected():
    truth = {"S1": 1.0, "S5": 0.98, "S6": 0.8}
    a = analyse(fake({"S1": 1.05, "S5": 1.0, "S6": 0.85}, truth), fake(truth, truth))
    assert a["criterion_1"] and not a["criterion_2"]
