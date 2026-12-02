"""
Platform layer: the interface between the benchmark and the provider of the
quantum processor. Each platform lives in platforms/<name>/platform.py
(platforms/ibm, platforms/qmio); a new platform implements Platform and is
added to make_platform().

The benchmark itself (circuit generation, binary search, layout selection,
transpilation, fit) is shared by every platform. A platform only has to:

    1. create the backend whose Target is used for transpilation;
    2. execute a list of transpiled circuits and return their counts;
    3. take a snapshot of the current calibration.

Provider packages are imported only when the platform is used, so the IBM
packages are not needed on QMIO and qmiotools is not needed for IBM.
"""

from abc import ABC, abstractmethod
from datetime import datetime, timezone


# Keys of the per-qubit calibration stored in qubit_properties_*.json
QUBIT_PROPERTY_KEYS = ("T1", "T2", "frequency", "anharmonicity", "readout_error",
                       "prob_meas0_prep1", "prob_meas1_prep0", "readout_length")


def _now():
    return datetime.now(timezone.utc).isoformat()


def qubit_properties_from_target(backend, target, num_qubits):
    """
    Per-qubit calibration of a BackendV2 without backend.properties()
    (QMIO): T1, T2 and frequency from backend.qubit_properties and the
    readout error and duration from the 'measure' instruction of the Target.

    Returns:
        list[dict]: One dictionary per qubit with QUBIT_PROPERTY_KEYS
    """
    qubit_properties_list = []
    for i in range(num_qubits):
        q_dict = {"number": i}
        qprop = None
        try:
            qprop = backend.qubit_properties(i)
        except Exception:
            qprop = None
        q_dict["T1"] = getattr(qprop, "t1", None)
        q_dict["T2"] = getattr(qprop, "t2", None)
        q_dict["frequency"] = getattr(qprop, "frequency", None)
        q_dict["anharmonicity"] = getattr(qprop, "anharmonicity", None)

        meas = None
        if target is not None and "measure" in target.operation_names:
            meas = target["measure"].get((i,))
        q_dict["readout_error"] = getattr(meas, "error", None)
        q_dict["readout_length"] = getattr(meas, "duration", None)
        q_dict["prob_meas0_prep1"] = None
        q_dict["prob_meas1_prep0"] = None
        qubit_properties_list.append(q_dict)
    return qubit_properties_list


class Platform(ABC):
    """
    Provider of the quantum processor.

    Attributes:
        name (str): "ibm" or "qmio"
        backend: BackendV2 used for transpilation (its Target holds the
                 calibration: gates, connectivity and error rates)
        runs_prepared_circuits (bool): True if run() executes the circuits
                 prepared by 'transpile' (the pickles). False for the IBM
                 simulation modes, which generate their circuits on the fly.
    """

    name = None
    runs_prepared_circuits = True
    # Maximum number of circuits per execution call (None: all at once)
    default_chunk_size = None

    @abstractmethod
    def run(self, circuits, shots):
        """
        Execute circuits and wait for their results.

        Args:
            circuits (list[QuantumCircuit]): Transpiled circuits
            shots (int): Shots per circuit

        Returns:
            tuple: (counts, job_record) with counts a list of dict[str, int]
                   in Qiskit bit order (clbit 0 rightmost), one per circuit,
                   and job_record a dict with the job id(s) and timestamps.
        """

    @abstractmethod
    def calibration_snapshot(self):
        """
        Current calibration of the processor.

        Returns:
            dict | None: {"time": UTC ISO time,
                          "last_update_date": str | None (date of the calibration),
                          "source": str | None (where it was read from),
                          "target": Target,
                          "qubit_properties": list[dict] for every qubit}
        """

    def calibration_info(self):
        """
        Calibration used for transpilation, stored in config.json by
        'transpile' (None when the platform has nothing to add).
        """
        return None

    def close(self):
        """Release resources (sessions); called at the end of an execution."""


def make_platform(platform, backend_name, sim_type, execution_mode, account_name, **options):
    """
    Create the platform of an experiment.

    Args:
        platform (str): "ibm" or "qmio"
        backend_name (str): Name of the backend (IBM device or fake backend)
        sim_type (str): "real", "fake", "noiseless" or "aer" (IBM); "real" or
                        "fake" (QMIO)
        execution_mode (str): "job" or "session" (IBM only)
        account_name (str): IBM account name (IBM only)
        options: Platform-specific options (QMIO: calibrations_path)

    Returns:
        Platform
    """
    if platform == "ibm":
        from platforms.ibm.platform import IBMPlatform
        return IBMPlatform(backend_name, sim_type, execution_mode, account_name)
    if platform == "qmio":
        from platforms.qmio.platform import QmioPlatform
        return QmioPlatform(sim_type, **options)
    raise ValueError(f"Unknown platform '{platform}': use 'ibm' or 'qmio'")
