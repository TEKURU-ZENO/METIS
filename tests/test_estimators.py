import numpy as np
import pytest

from metis.circuits import SurfaceMemory
from metis.estimators import FilterParams, MetisFilter, SlidingWindow
from metis.observations import ObservationModel

SHOTS = 1000


@pytest.fixture(scope="module")
def obs():
    return ObservationModel(SurfaceMemory(3))


def epochs(obs, z, count, seed):
    c = obs.code
    det = c.circuit(c.location_rates(z)).compile_detector_sampler(seed=seed).sample(SHOTS * count)
    return [obs.features(d) for d in np.split(det, count)]


def test_both_estimators_recover_a_shift(obs):
    z0 = np.zeros(obs.code.num_qubits)
    z = z0.copy()
    z[[2, 9]] = np.log(5)
    filt, slide = MetisFilter(obs, z0, FilterParams()), SlidingWindow(obs, z0, 20, 1.0)
    for f in epochs(obs, z0, 5, 1) + epochs(obs, z, 20, 2):
        filt.forecast()
        filt.update(f, SHOTS)
        slide.update(f, SHOTS)
    assert np.sqrt(np.mean((filt.filtered().mean - z) ** 2)) < 0.2
    assert np.sqrt(np.mean((slide._z - z) ** 2)) < 0.2


def test_stationary_noise_stays_near_calibration(obs):
    z0 = np.random.default_rng(0).normal(0, 0.3, obs.code.num_qubits)
    filt = MetisFilter(obs, z0, FilterParams())
    for f in epochs(obs, z0, 30, 4):
        filt.forecast()
        filt.update(f, SHOTS)
    assert np.sqrt(np.mean((filt.filtered().mean - z0) ** 2)) < 0.12


def test_uncertainty_raises_rates_and_silent_epoch_is_safe(obs):
    filt = MetisFilter(obs, np.zeros(obs.code.num_qubits), FilterParams())
    filt.forecast()
    filt.update(obs.features(np.zeros((SHOTS, obs.num_detectors), bool)), SHOTS)
    b = filt.forecast()
    assert np.isfinite(b.mean).all()
    assert (b.rates(obs.code, True) >= 0.999 * b.rates(obs.code, False)).all()
    eig = np.linalg.eigvalsh(filt._p)
    assert eig.min() > -1e-9
