"""
QMIO (CESGA) platform, through qmiotools.

    - sim_type "real": QmioBackend, the QPU (must run on a QMIO node, e.g.
      SLURM partition qpu). Execution is synchronous.
    - sim_type "fake": FakeQmio, an AerSimulator built from the same
      calibration file, with thermal relaxation, gate errors and readout
      errors. Used to test the whole workflow before using the QPU.

In both modes the Target used for transpilation is the one of QmioBackend
built from the calibration file, so the circuits are identical.

Calibrations are JSON files named YYYY_MM_DD__HH_MM_SS.json in the folder
given by the option calibrations_path or by the environment variable
QMIO_CALIBRATIONS (set by the qmio modules). The calibration taken before and
after an execution is the latest file of that folder; if it changed during the
execution, the change is recorded.
"""

import glob
import json
import os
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
        from qmiotools.integrations.qiskitqmio import QmioBackend, FakeQmio

        if sim_type not in ("real", "fake"):
            raise ValueError(f"QMIO supports simulation_type 'real' or 'fake', got {sim_type!r}")

        self.sim_type = sim_type
        self.runs_prepared_circuits = True
        self.calibrations_path = calibrations_path or os.getenv("QMIO_CALIBRATIONS")
        self.fixed_calibration_file = calibration_file
        self.calibration_file = calibration_file or latest_calibration_file(self.calibrations_path)
        self._QmioBackend = QmioBackend

        # Target for transpilation (building QmioBackend does not connect to the QPU)
        self.backend = QmioBackend(calibration_file=self.calibration_file)

        if sim_type == "real":
            self._executor = self.backend
        else:
            self._executor = FakeQmio(self.calibration_file, thermal_relaxation=True,
                                      gate_error=True, readout_error=True)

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
            backend = self.backend
        else:
            backend = self._QmioBackend(calibration_file=calibration_file)

        try:
            with open(calibration_file, "r", encoding="utf-8") as f:
                raw = json.load(f)
        except Exception:
            raw = None

        return {
            "time": _now(),
            "last_update_date": calibration_date(calibration_file),
            "source": calibration_file,
            "target": backend.target,
            "qubit_properties": qubit_properties_from_target(backend, backend.target,
                                                             backend.num_qubits),
            "raw_calibration": raw,
        }
