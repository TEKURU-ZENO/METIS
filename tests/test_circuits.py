import numpy as np
import pytest

from metis.circuits import RATE_CAP, SurfaceMemory


@pytest.mark.parametrize("basis", ["x", "z"])
def test_zero_multiplier_matches_stim(basis):
    code = SurfaceMemory(3, basis=basis)
    ours = code.circuit(code.location_rates(np.zeros(code.num_qubits)))
    assert ours.detector_error_model().approx_equals(
        code.template.detector_error_model(), atol=1e-9)


def test_only_touching_locations_change():
    code = SurfaceMemory(3)
    z = np.zeros(code.num_qubits)
    z[4] = 1.0
    changed = ~np.isclose(code.location_rates(z), code.base_p)
    touching = np.array([code.qubits[4] in qs for _, qs in code.locations])
    assert (changed == touching).all() and touching.any()


def test_extreme_drift_is_capped():
    code = SurfaceMemory(3)
    rates = code.location_rates(np.full(code.num_qubits, 50.0))
    assert rates.max() <= RATE_CAP
    code.circuit(rates).detector_error_model()
