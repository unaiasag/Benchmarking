"""
Platform layer: everything that depends on the provider of the quantum
processor (IBM or QMIO).

The benchmark itself (circuit generation, binary search, layout selection,
transpilation, fit) is shared by every platform. A platform only has to:

    1. create the backend whose Target is used for transpilation;
    2. execute a list of transpiled circuits and return their counts;
    3. take a snapshot of the current calibration.

Provider packages are imported only when the platform is used, so the IBM
packages are not needed on QMIO and qmiotools is not needed for IBM.
"""

import copy
import sys
from abc import ABC, abstractmethod
from datetime import datetime, timezone


# Keys of the per-qubit calibration stored in qubit_properties_*.json
QUBIT_PROPERTY_KEYS = ("T1", "T2", "frequency", "anharmonicity", "readout_error",
                       "prob_meas0_prep1", "prob_meas1_prep0", "readout_length")


def _now():
    return datetime.now(timezone.utc).isoformat()


def counts_from_pub_result(pub_result):
    """
    Counts of one SamplerV2 PubResult, joining all classical registers.

    Args:
        pub_result: Result of one circuit of a SamplerV2 job

    Returns:
        dict[str, int]: Counts with Qiskit bit order (clbit 0 rightmost)
    """
    try:
        return pub_result.join_data().get_counts()
    except Exception:
        data_bin = pub_result.data
        if hasattr(data_bin, "meas"):
            return data_bin.meas.get_counts()
        for name in dir(data_bin):
            if name.startswith("_"):
                continue
            attr = getattr(data_bin, name)
            if hasattr(attr, "get_counts"):
                return attr.get_counts()
    raise RuntimeError("No classical register with get_counts() found in the DataBin")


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


class IBMPlatform(Platform):
    """
    IBM Quantum processors (real, fake or simulated), through
    qiskit-ibm-runtime and qiskit-aer.

    sim_type:
        - "real": IBM device; circuits run with SamplerV2 (job or session mode)
        - "fake": fake backend with the calibration of the device
        - "noiseless": ideal simulation with the connectivity of the device
        - "aer": AerSimulator with the noise model of the device
    """

    name = "ibm"

    def __init__(self, backend_name, sim_type, execution_mode, account_name):
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        from qiskit.transpiler import PassManager
        from qiskit.transpiler.passes import (OptimizeSwapBeforeMeasure, RemoveBarriers,
                                              BarrierBeforeFinalMeasurements)
        from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
        from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2

        self.sim_type = sim_type
        self.execution_mode = execution_mode
        self.runs_prepared_circuits = (sim_type == "real")
        self.backend = None
        self.sampler = None
        self.sim_noise = None
        self.passmanager = None
        self._session = None

        def post_optimization():
            return PassManager([OptimizeSwapBeforeMeasure(),
                                RemoveBarriers(),                 # harmless clean-up
                                BarrierBeforeFinalMeasurements(), # preserves measurement structure
                                ])

        service = QiskitRuntimeService(name=account_name)

        if sim_type == "aer":
            from qiskit_aer import AerSimulator
            from qiskit_aer.noise import NoiseModel
            try:
                backend = service.backend(backend_name)
            except Exception:
                print("Error: Backend " + backend_name + " not found.")
                sys.exit(1)

            noise_real_model = NoiseModel.from_backend(backend)
            self.sim_noise = AerSimulator(noise_model=noise_real_model,
                                          basis_gates=backend.configuration().basis_gates,
                                          coupling_map=backend.configuration().coupling_map)
            self.passmanager = generate_preset_pass_manager(optimization_level=3,
                                                            backend=self.sim_noise)
            self.passmanager.post_optimization = post_optimization()

        elif sim_type in ("fake", "noiseless"):
            try:
                self.backend = FakeProviderForBackendV2().backend(backend_name)
            except Exception:
                print("Error: Backend " + backend_name + " not found.")
                sys.exit(1)

            self.backend.refresh(service)
            self.sampler = SamplerV2(self.backend)
            self.passmanager = generate_preset_pass_manager(optimization_level=3,
                                                            backend=self.backend)
            self.passmanager.post_optimization = post_optimization()

        elif sim_type == "real":
            try:
                self.backend = service.backend(backend_name)
                self.sampler = SamplerV2(self.backend)
            except Exception:
                print("Error: Backend " + backend_name + " not found.")
                sys.exit(1)

        else:
            print("Select a valid simulator: 'fake', 'noiseless', 'aer' or 'real'")
            sys.exit(1)

    def run(self, circuits, shots):
        from qiskit_ibm_runtime import SamplerV2, Session

        sampler = self.sampler
        if self.execution_mode == "session":
            if self._session is None:
                self._session = Session(self.backend)
            sampler = SamplerV2(mode=self._session)

        submitted = _now()
        job = sampler.run(circuits, shots=shots)
        job_id = job.job_id()
        print(f"Job id: {job_id}")
        results = job.result()
        finished = _now()
        try:
            timestamps = {k: str(v) for k, v in job.metrics().get("timestamps", {}).items()}
        except Exception:
            timestamps = None

        counts = [counts_from_pub_result(r) for r in results]
        return counts, {"job_id": job_id,
                        "submitted_utc": submitted,
                        "finished_utc": finished,
                        "ibm_timestamps": timestamps}

    def close(self):
        if self._session is not None:
            self._session.close()
            self._session = None

    def calibration_snapshot(self):
        if self.backend is None:
            return None

        # Real devices: download the calibration again, so that a
        # recalibration during the execution is detected
        if self.sim_type == "real":
            self.backend.refresh()

        try:
            properties = self.backend.properties()
        except Exception:
            properties = None

        qubit_properties = []
        if properties is not None:
            for i in range(self.backend.num_qubits):
                q_dict = {"number": i}
                for key in QUBIT_PROPERTY_KEYS:
                    try:
                        q_dict[key] = properties.qubit_property(i).get(key, [None])[0]
                    except Exception:
                        q_dict[key] = None
                qubit_properties.append(q_dict)

        last_update = getattr(properties, "last_update_date", None)
        return {
            "time": _now(),
            "last_update_date": None if last_update is None else str(last_update),
            "source": None,
            "target": copy.deepcopy(self.backend.target),
            "qubit_properties": qubit_properties,
        }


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
        return IBMPlatform(backend_name, sim_type, execution_mode, account_name)
    if platform == "qmio":
        from birb_test.backends_qmio import QmioPlatform
        return QmioPlatform(sim_type, **options)
    raise ValueError(f"Unknown platform '{platform}': use 'ibm' or 'qmio'")
