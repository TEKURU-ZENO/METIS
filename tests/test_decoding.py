import numpy as np
import pymatching

from metis.circuits import SurfaceMemory
from metis.decoding import Gate, GateParams, RateDecoder


def test_matches_pymatching_reference():
    code = SurfaceMemory(3, base_p=0.006)
    det, obs = code.template.compile_detector_sampler(seed=1).sample(5000, separate_observables=True)
    got = RateDecoder(code, code.location_rates(np.zeros(code.num_qubits))).failures(det, obs)
    dem = code.template.detector_error_model(decompose_errors=True)
    plain = pymatching.Matching.from_detector_error_model(dem).decode_batch(det)
    want = (plain != obs).any(1)
    # Ties between equal-weight matchings may resolve differently.
    assert (got["matching"] != want).mean() < 0.005
    assert got["correlated"].mean() < got["matching"].mean()


def test_gate_opens_on_evidence_and_closes_on_inconsistency():
    gate = Gate(GateParams(window=3, margin=10, max_nis=2))
    assert not gate.open
    for _ in range(3):
        gate.update(5.0, 1.0)
    assert gate.open
    for _ in range(3):
        gate.update(5.0, 9.0)
    assert not gate.open
    point_only = Gate(GateParams(window=3, margin=10, max_nis=2), use_uncertainty=False)
    for _ in range(3):
        point_only.update(5.0, 9.0)
    assert point_only.open
