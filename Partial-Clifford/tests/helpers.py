"""
Helpers for the tests. Every test runs offline: no IBM account, no QPU.

    - OfflineIBM: patches qiskit-ibm-runtime so that the IBM platform uses
      the fake backends without downloading calibrations, and replaces
      SamplerV2 by MockSampler, which simulates the circuits ideally (or with
      a chosen corruption). It also allows the "real" mode to be tested.
    - write_qmio_calibration: writes a synthetic QMIO calibration file, so
      that QmioBackend/FakeQmio can be built without access to QMIO.
"""

import contextlib
import io
import json
import math
import os
import random
import sys
import warnings
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

warnings.filterwarnings("ignore")

# The qmio package (used by qmiotools) reads this variable when imported; on
# QMIO it is set by the modules. The tests never connect to the QPU.
os.environ.setdefault("ZMQ_SERVER", "tcp://localhost:0")

from qiskit import QuantumCircuit                                   # noqa: E402
from qiskit.primitives import StatevectorSampler                    # noqa: E402


def seed(value=1234):
    random.seed(value)
    np.random.seed(value)


@contextlib.contextmanager
def quiet():
    """Silence the (rich) console output of the code under test."""
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def has_qmiotools():
    try:
        import qmiotools.integrations.qiskitqmio  # noqa: F401
        return True
    except Exception:
        return False


def compact_circuit(circuit):
    """Copy of a transpiled circuit restricted to its active qubits (for simulation)."""
    active = sorted({circuit.find_bit(q).index for inst in circuit.data
                     if inst.operation.name != "barrier" for q in inst.qubits})
    index = {q: i for i, q in enumerate(active)}
    compact = QuantumCircuit(len(active), circuit.num_clbits)
    for inst in circuit.data:
        if inst.operation.name == "barrier":
            continue
        compact.append(inst.operation,
                       [index[circuit.find_bit(q).index] for q in inst.qubits],
                       [circuit.find_bit(c).index for c in inst.clbits])
    return compact


def ideal_counts(circuits, shots):
    result = StatevectorSampler(seed=7).run([compact_circuit(c) for c in circuits], shots=shots).result()
    return [r.join_data().get_counts() for r in result]


def random_counts(circuits, shots, rng=None):
    """Uniformly random bitstrings: a completely depolarised processor."""
    rng = rng or np.random.default_rng(3)
    out = []
    for c in circuits:
        n = c.num_clbits
        bits = rng.integers(0, 2, size=(shots, n))
        counts = {}
        for row in bits:
            key = "".join(str(b) for b in row)
            counts[key] = counts.get(key, 0) + 1
        out.append(counts)
    return out


class MockJob:
    def __init__(self, job_id, pub_results):
        self._id = job_id
        self._results = pub_results

    def job_id(self):
        return self._id

    def result(self):
        return self._results

    def metrics(self):
        return {"timestamps": {"created": "t0", "running": "t1", "finished": "t2"}}


class _PubResult:
    """Minimal stand-in of a SamplerV2 PubResult (join_data().get_counts())."""

    def __init__(self, counts):
        self._counts = counts

    def join_data(self):
        return self

    def get_counts(self):
        return self._counts


class OfflineIBM:
    """
    Context manager that makes the IBM platform work offline.

    Args:
        counts_fn (callable): counts_fn(circuits, shots) -> list of counts;
            default: ideal simulation.
        fail_after_jobs (int | None): raise RuntimeError("simulated
            interruption") when this many jobs have been run (to test resume).
        recalibrate_at_refresh (int | None): from this call of
            backend.refresh() on, properties() reports a new calibration date.

    Attributes:
        jobs (list[int]): Number of circuits of each job run.
        refreshes (int): Calls of backend.refresh() (real mode).
        sessions_closed (int)
    """

    def __init__(self, counts_fn=None, fail_after_jobs=None, recalibrate_at_refresh=None):
        self.counts_fn = counts_fn or ideal_counts
        self.fail_after_jobs = fail_after_jobs
        self.recalibrate_at_refresh = recalibrate_at_refresh
        self.jobs = []
        self.refreshes = 0
        self.sessions_closed = 0
        self._patches = []

    def _make_backend(self, name):
        from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2
        import datetime
        backend = FakeProviderForBackendV2().backend(name)
        original_properties = backend.properties
        env = self

        def refresh(*args, **kwargs):
            env.refreshes += 1

        def properties(*args, **kwargs):
            props = original_properties()
            if env.recalibrate_at_refresh is not None and env.refreshes >= env.recalibrate_at_refresh:
                props.last_update_date = datetime.datetime(2030, 1, 1)
            return props

        backend.refresh = refresh
        backend.properties = properties
        return backend

    def __enter__(self):
        import qiskit_ibm_runtime
        from qiskit_ibm_runtime.fake_provider.fake_backend import FakeBackendV2
        env = self

        class Service:
            def __init__(self, *args, **kwargs):
                pass

            def backend(self, name):
                return env._make_backend(name)

        class Sampler:
            def __init__(self, *args, **kwargs):
                pass

            def run(self, circuits, shots):
                if env.fail_after_jobs is not None and len(env.jobs) >= env.fail_after_jobs:
                    raise RuntimeError("simulated interruption")
                env.jobs.append(len(circuits))
                counts = env.counts_fn(circuits, shots)
                return MockJob(f"mock-{len(env.jobs)}", [_PubResult(c) for c in counts])

        class Session:
            def __init__(self, *args, **kwargs):
                pass

            def close(self):
                env.sessions_closed += 1

        self._patches = [
            mock.patch.object(qiskit_ibm_runtime, "QiskitRuntimeService", Service),
            mock.patch.object(qiskit_ibm_runtime, "SamplerV2", Sampler),
            mock.patch.object(qiskit_ibm_runtime, "Session", Session),
            mock.patch.object(FakeBackendV2, "refresh", lambda self, *a, **k: None),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patches):
            p.stop()
        return False


def make_cp(qubits=2, depths=(1, 2, 4), backend="fake_jakarta", sim_type="noiseless",
            percent=1.0, circuits_per_depth=6, shots=40, reference_tries=40,
            calibration_layers=40, **kwargs):
    """BiRBTestCP for tests (must be called inside OfflineIBM for platform 'ibm')."""
    from core.benchmark_cp import BiRBTestCP
    with quiet():
        return BiRBTestCP(qubits, list(depths), sim_type, "job", backend, "test-account",
                          circuits_per_depth, shots, percent,
                          reference_tries=reference_tries,
                          calibration_layers=calibration_layers, **kwargs)


def pauli_eigenvalue(bitstring, pauli):
    """Eigenvalue of a measured bitstring (Qiskit order) for a signed Pauli."""
    label = str(pauli)
    value = 1
    if label.startswith("-"):
        label, value = label[1:], -1
    for j, p in enumerate(label):
        if p != "I" and bitstring[j] == "1":
            value *= -1
    return value


# --------------------------------------------------------------------------
# Synthetic QMIO calibration
# --------------------------------------------------------------------------

# Positions of the 32 qubits of QMIO (qmiotools.data.QUBIT_POSITIONS); the
# couplers of the synthetic calibration join qubits closer than 1.12.
QMIO_POSITIONS = [(5, -7), (4, -7), (3, -7), (2, -7), (1, -7),
                  (0.5, -6), (2.5, -6), (4.5, -6),
                  (6, -5), (5, -5), (4, -5), (3, -5), (2, -5),
                  (1.5, -4), (3.5, -4), (5.5, -4),
                  (6, -3), (5, -3), (4, -3), (3, -3), (2, -3), (1, -3),
                  (0.5, -2), (2.5, -2), (4.5, -2), (6.5, -2),
                  (6, -1), (5, -1), (4, -1), (3, -1), (2, -1), (1, -1)]
QMIO_PHYSICAL = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22,
                 23, 24, 25, 26, 27, 29, 30, 31, 32, 33, 34, 35]


def qmio_couplers():
    return [(i, j) for i in range(32) for j in range(i + 1, 32)
            if math.dist(QMIO_POSITIONS[i], QMIO_POSITIONS[j]) <= 1.12]


def write_qmio_calibration(folder, name="2026_01_01__00_00_00", seed_value=0,
                           broken_couplers=(), readout_error=0.1):
    """
    Write a synthetic QMIO calibration file in the format read by qmiotools
    (Calibrations / QmioBackend) and return its path.

    Args:
        broken_couplers (iterable[tuple[int, int]]): couplers (logical
            qubits) with ECR fidelity 0, i.e. error 1.
    """
    rng = np.random.default_rng(seed_value)
    keys = [f"q[{p}]" for p in QMIO_PHYSICAL]
    qubits, q1 = {}, {}
    for k in keys:
        qubits[k] = {"T1 (s)": float(rng.uniform(40e-6, 80e-6)),
                     "T2 (s)": float(rng.uniform(30e-6, 70e-6)),
                     "Drive Frequency (Hz)": float(rng.uniform(4.0e9, 4.5e9)),
                     "Fidelity readout": float(1 - readout_error),
                     "Readout duration (s)": 2.8e-6}
        q1[k] = {"SX": {"Fidelity(RB)": float(1 - rng.uniform(1e-4, 1e-3)),
                        "Gate duration (s)": 4e-8}}
    broken = {tuple(sorted(c)) for c in broken_couplers}
    q2 = {}
    for n, (i, j) in enumerate(qmio_couplers()):
        fidelity = 0.0 if (i, j) in broken else float(1 - rng.uniform(0.01, 0.05))
        q2[f"pair{n}"] = {"ECR": {"Control": i, "Target": j,
                                  "Fidelity(RB)": fidelity, "Duration (s)": 4e-7}}
    path = os.path.join(folder, name + ".json")
    with open(path, "w") as f:
        json.dump({"Qubits": qubits, "Q1Gates": q1, "Q2Gates(RB)": q2}, f)
    return path
