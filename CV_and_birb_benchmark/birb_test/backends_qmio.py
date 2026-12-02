"""
QMIO (CESGA) platform, through qmiotools.

    - sim_type "real": QmioBackend, the QPU (must run on a QMIO node, e.g.
      SLURM partition qpu). Execution is synchronous.
    - sim_type "fake": FakeQmio, an AerSimulator built from the same
      calibration file, with thermal relaxation, gate errors and readout
      errors. Used to test the whole workflow before using the QPU.

In both modes the Target used for transpilation is the one of QmioBackend
built from the calibration file, so the circuits are identical.

Missing data in the calibration files: some qubits of the real QPU have an SX
fidelity of exactly 0 with no fidelity error, while ECR gates on them have a
measured RB fidelity (e.g. 0.987 on qubit 12 on 2026-11-27); two-qubit RB is impossible if the
single-qubit gates of a qubit do not work, so that 0 is a missing value, not
a broken qubit. fill_missing_sx() gives those qubits (only when at least one of
their ECR has a fidelity > 0.5) the median SX error of the qubits with a
measured fidelity, in the Target used for transpilation and in the noise model
of "fake". Qubits with SX fidelity 0 and no working ECR (dead qubits, readout
fidelity ~0.5) keep error 1. In "fake" mode the missing T2 (stored as 0 or
1e-15) are also filled, with min(median T2, 2*T1), because otherwise the
simulator fully dephases those qubits (fill_missing_t2()). What was filled is
stored in config.json ("calibration") and in the calibration files of each
execution; the raw calibration copy is never modified.

Calibrations are JSON files named YYYY_MM_DD__HH_MM_SS.json in the folder
given by the option calibrations_path or by the environment variable
QMIO_CALIBRATIONS (set by the qmio modules). The calibration taken before and
after an execution is the latest file of that folder; if it changed during the
execution, the change is recorded.
"""

import glob
import json
import os
import statistics
from datetime import datetime

from birb_test.backends import Platform, _now, qubit_properties_from_target


CALIBRATION_PATTERN = "????_??_??__??_??_??.json"


def latest_calibration_file(path):
    """
    Latest calibration file of a folder (by the date in its name).

    Raises:
        FileNotFoundError: if the folder has no calibration file
    """
    if path is None:
        raise FileNotFoundError("No QMIO calibration folder: set 'config.qmio_calibrations_path' "
                                "or the environment variable QMIO_CALIBRATIONS")
    files = glob.glob(os.path.join(path, CALIBRATION_PATTERN))
    if not files:
        raise FileNotFoundError(f"No QMIO calibration files ({CALIBRATION_PATTERN}) in {path}")
    return max(files, key=os.path.basename)


def calibration_date(calibration_file):
    """Date in the name of a calibration file, in ISO format (or None)."""
    name = os.path.splitext(os.path.basename(calibration_file))[0]
    try:
        return datetime.strptime(name, "%Y_%m_%d__%H_%M_%S").isoformat()
    except ValueError:
        return None


# Below this value a T2 in the calibration file is a missing value (stored as 0 or 1e-15)
MISSING_T2 = 1e-9
# An ECR with a lower RB fidelity counts as not working (broken couplers are
# stored with fidelity 0 or 1e-10)
WORKING_ECR_FIDELITY = 0.5


def read_calibration(calibration_file):
    """Raw content of a calibration file (None if it cannot be read)."""
    try:
        with open(calibration_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def missing_sx_qubits(raw):
    """
    Qubits (Target indices) whose SX fidelity is a missing value in a raw
    calibration: fidelity exactly 0, no fidelity error, and at least one ECR on
    the qubit with fidelity > WORKING_ECR_FIDELITY. The i-th key of "Qubits" is Target qubit i
    (as in QmioBackend); ECR "Control"/"Target" are Target indices.

    Returns:
        tuple: (sorted list of qubits, median SX error of the qubits with a
                measured fidelity, or None if there is none)
    """
    keys = list(raw.get("Qubits", {}).keys())
    working = set()
    for pair in raw.get("Q2Gates(RB)", {}).values():
        ecr = pair.get("ECR", {})
        if (ecr.get("Fidelity(RB)") or 0) > WORKING_ECR_FIDELITY:
            working.update((int(ecr["Control"]), int(ecr["Target"])))
    missing, measured = [], []
    for i, key in enumerate(keys):
        sx = raw.get("Q1Gates", {}).get(key, {}).get("SX", {})
        fidelity = sx.get("Fidelity(RB)")
        if fidelity is None:
            continue
        if fidelity > 0:
            measured.append(1.0 - fidelity)
        elif not sx.get("Fidelity error") and i in working:
            missing.append(i)
    return sorted(missing), (statistics.median(measured) if measured else None)


def fill_missing_sx(target, raw):
    """
    Give the qubits with a missing SX fidelity (see missing_sx_qubits) the
    median SX error, for 'sx' and 'x' (QmioBackend uses the SX error for both).

    Returns:
        dict | None: {"qubits": [...], "error": value} if something was filled
    """
    if raw is None:
        return None
    qubits, median_error = missing_sx_qubits(raw)
    if not qubits or median_error is None:
        return None
    from qiskit.transpiler import InstructionProperties
    for q in qubits:
        for name in ("sx", "x"):
            if name in target.operation_names and (q,) in target[name]:
                old = target[name][(q,)]
                target.update_instruction_properties(
                    name, (q,), InstructionProperties(duration=getattr(old, "duration", None),
                                                      error=median_error))
    return {"qubits": qubits, "error": median_error}


def fill_missing_t2(target):
    """
    Replace the missing T2 of the Target (below MISSING_T2) by
    min(median of the measured T2, 2*T1). Only for the simulator.

    Returns:
        dict | None: {"qubits": [...], "t2": {qubit: value}} if something was filled
    """
    from qiskit.providers import QubitProperties
    properties = list(target.qubit_properties or [])   # the Target returns a copy
    measured = [p.t2 for p in properties if p is not None and p.t2 is not None and p.t2 >= MISSING_T2]
    if not measured:
        return None
    median_t2 = statistics.median(measured)
    filled = {}
    for q, p in enumerate(properties):
        if p is None or (p.t2 is not None and p.t2 >= MISSING_T2):
            continue
        t2 = median_t2 if p.t1 is None or p.t1 <= 0 else min(median_t2, 2 * p.t1)
        properties[q] = QubitProperties(t1=p.t1, t2=t2, frequency=p.frequency)
        filled[q] = t2
    if not filled:
        return None
    target.qubit_properties = properties
    return {"qubits": sorted(filled), "t2": filled}


class QmioPlatform(Platform):

    name = "qmio"
    # The QPU runs the circuits one after the other inside each call; the
    # progress is saved after every chunk (SLURM jobs on QMIO last at most 2 h)
    default_chunk_size = 100

    def __init__(self, sim_type, calibrations_path=None, calibration_file=None):
        """
        Args:
            sim_type (str): "real" (QPU) or "fake" (FakeQmio simulator)
            calibrations_path (str | None): Folder of the calibration files
                (default: environment variable QMIO_CALIBRATIONS)
            calibration_file (str | None): Calibration file to use instead of
                the latest one (only for tests and simulations)
        """
        from qmiotools.integrations.qiskitqmio import QmioBackend

        if sim_type not in ("real", "fake"):
            raise ValueError(f"QMIO supports simulation_type 'real' or 'fake', got {sim_type!r}")

        self.sim_type = sim_type
        self.runs_prepared_circuits = True
        self.calibrations_path = calibrations_path or os.getenv("QMIO_CALIBRATIONS")
        self.fixed_calibration_file = calibration_file
        self.calibration_file = calibration_file or latest_calibration_file(self.calibrations_path)
        self._QmioBackend = QmioBackend

        # Target for transpilation (building QmioBackend does not connect to the QPU)
        self.backend, self.missing_data_filled = self._make_backend(self.calibration_file)

        if sim_type == "real":
            self._executor = self.backend
        else:
            # Same construction as qmiotools' FakeQmio, from a QmioBackend with
            # the missing SX fidelities and T2 filled
            from qiskit_aer import AerSimulator
            from qiskit_aer.noise import NoiseModel
            fake_backend, _ = self._make_backend(self.calibration_file)
            t2_filled = fill_missing_t2(fake_backend.target)
            if t2_filled is not None:
                self.missing_data_filled = dict(self.missing_data_filled or {},
                                                t2_simulator=t2_filled)
            noise_model = NoiseModel.from_backend(fake_backend, thermal_relaxation=True,
                                                  temperature=0, gate_error=True,
                                                  readout_error=True)
            self._executor = AerSimulator.from_backend(fake_backend, noise_model=noise_model)

    def _make_backend(self, calibration_file):
        """QmioBackend of a calibration file with the missing SX fidelities filled."""
        backend = self._QmioBackend(calibration_file=calibration_file)
        sx = fill_missing_sx(backend.target, read_calibration(calibration_file))
        if sx is not None:
            print(f"[QMIO] Missing SX fidelity (0, but working ECR) on qubits {sx['qubits']}: "
                  f"median SX error {sx['error']:.2e} used")
        return backend, (None if sx is None else {"sx": sx})

    def calibration_info(self):
        return {"file": os.path.basename(self.calibration_file),
                "last_update_date": calibration_date(self.calibration_file),
                "missing_data_filled": self.missing_data_filled}

    def _current_calibration_file(self):
        if self.fixed_calibration_file is not None:
            return self.fixed_calibration_file
        return latest_calibration_file(self.calibrations_path)

    def run(self, circuits, shots):
        submitted = _now()
        job = self._executor.run(circuits, shots=shots)
        result = job.result()
        finished = _now()
        counts = [{str(k): int(v) for k, v in result.get_counts(i).items()}
                  for i in range(len(circuits))]
        return counts, {"job_id": str(job.job_id()),
                        "submitted_utc": submitted,
                        "finished_utc": finished,
                        "calibration_file": os.path.basename(self._current_calibration_file())}

    def close(self):
        if self.sim_type == "real":
            try:
                self.backend.disconnect()
            except Exception:
                pass

    def calibration_snapshot(self):
        calibration_file = self._current_calibration_file()
        if calibration_file == self.calibration_file:
            backend, filled = self.backend, self.missing_data_filled
        else:
            backend, filled = self._make_backend(calibration_file)
        raw = read_calibration(calibration_file)

        return {
            "time": _now(),
            "last_update_date": calibration_date(calibration_file),
            "source": calibration_file,
            "target": backend.target,
            "qubit_properties": qubit_properties_from_target(backend, backend.target,
                                                             backend.num_qubits),
            "raw_calibration": raw,
            "missing_data_filled": filled,
        }
