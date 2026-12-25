import numpy as np
import pytest

from metis.circuits import SurfaceMemory
from metis.observations import ObservationModel


@pytest.fixture(scope="module")
def obs():
    return ObservationModel(SurfaceMemory(3))


def test_prediction_matches_samples(obs):
    code, shots = obs.code, 200_000
    z = np.random.default_rng(0).normal(0, 0.6, code.num_qubits)
    rates = code.location_rates(z)
    det = code.circuit(rates).compile_detector_sampler(seed=3).sample(shots)
    pred = obs.predict(rates)
    score = (obs.features(det) - pred) / np.sqrt(np.diag(obs.noise_cov(pred, shots)))
    assert 0.6 < np.mean(score ** 2) < 1.5
    assert np.abs(score).max() < 5


def test_noise_covariance_is_calibrated(obs):
    """Whitened feature errors should have unit variance on repeated epochs."""
    code, shots, epochs = obs.code, 1000, 150
    rates = code.location_rates(np.zeros(code.num_qubits))
    det = code.circuit(rates).compile_detector_sampler(seed=5).sample(shots * epochs)
    pred = obs.predict(rates)
    inv = np.linalg.inv(obs.noise_cov(pred, shots))
    nis = [(f := obs.features(d) - pred) @ inv @ f for d in np.split(det, epochs)]
    assert 0.85 < np.mean(nis) / obs.num_features < 1.2


def test_jacobian_matches_finite_difference(obs):
    z = np.random.default_rng(1).normal(0, 0.5, obs.code.num_qubits)
    f = lambda v: obs.predict(obs.code.location_rates(v))
    num = np.stack([(f(z + h) - f(z - h)) / 2e-5 for h in 1e-5 * np.eye(len(z))], axis=1)
    assert np.allclose(obs.jacobian(z), num, atol=1e-7)


def test_silent_epoch_is_finite(obs):
    f = obs.features(np.zeros((100, obs.num_detectors), dtype=bool))
    assert np.isfinite(f).all() and np.isfinite(obs.noise_cov(f, 100)).all()
