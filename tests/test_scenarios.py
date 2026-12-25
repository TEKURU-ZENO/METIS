import numpy as np
import pytest

from metis.circuits import SurfaceMemory
from metis.scenarios import SCENARIOS, make_trajectory, seed_for

CODE = SurfaceMemory(3)


def traj(name, split="tune", i=0):
    return make_trajectory(name, CODE, 60, np.random.default_rng(seed_for(1, split, name, 3, i)))


def test_shapes_of_change():
    assert not traj("S1").delta.any()
    assert np.ptp(traj("S2").delta, axis=1).max() < 1e-12
    moved = np.abs(np.diff(traj("S5").delta, axis=0)).max(0) > 0
    assert 0 < moved.sum() < CODE.num_qubits


@pytest.mark.parametrize("name", SCENARIOS)
def test_reproducible_and_starts_at_calibration(name):
    a, b = traj(name), traj(name)
    assert np.array_equal(a.z, b.z) and np.isfinite(a.z).all()
    if name != "S4":
        assert np.allclose(a.delta[0], 0)


def test_splits_are_disjoint():
    assert not np.allclose(traj("S1", "tune").z0, traj("S1", "test").z0)
