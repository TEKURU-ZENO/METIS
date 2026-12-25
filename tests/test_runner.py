import numpy as np

from metis.circuits import SurfaceMemory
from metis.observations import ObservationModel
from metis.runner import SOURCES, Settings, Task, Tracker, run_all

SMALL = Settings(epochs=6, shots=200, base_p=0.006)


def test_worker_count_does_not_change_results():
    tasks = [Task("tune", s, 3, 0) for s in ("S1", "S5", "S6")]
    one, two = run_all(tasks, SMALL, 1), run_all(tasks, SMALL, 2)
    for r in one + two:
        r.pop("ms_per_epoch")
    assert one == two
    assert set(one[0]["failures"]) == set(SOURCES)


def test_stationary_sources_agree_when_rates_agree():
    r = run_all([Task("tune", "S1", 3, 0)], SMALL, 1)[0]["failures"]
    assert r["static_initial"] == r["static_average"] == r["true_rates"]


def test_rates_for_an_epoch_ignore_that_epoch_and_later():
    """Causality: change epochs t onward; decoding rates up to t must not move."""
    obs = ObservationModel(SurfaceMemory(3))
    n, t = obs.code.num_qubits, 4
    rng = np.random.default_rng(0)
    a = [rng.random((300, obs.num_detectors)) < 0.03 for _ in range(8)]
    b = a[:t] + [rng.random((300, obs.num_detectors)) < 0.2 for _ in range(8 - t)]

    def history(data):
        tracker, out = Tracker(obs, np.zeros(n), Settings()), []
        for det in data:
            r = tracker.rates()
            r["gate"] = np.array([g.open for g in tracker.gates.values()])
            out.append(r)
            tracker.update(det)
        return out

    ha, hb = history(a), history(b)
    for k in range(t + 1):
        assert all(np.array_equal(ha[k][s], hb[k][s]) for s in ha[k])
    assert not np.array_equal(ha[t + 1]["no_fallback"], hb[t + 1]["no_fallback"])
