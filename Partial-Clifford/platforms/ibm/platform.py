"""
IBM Quantum platform (qiskit-ibm-runtime): real devices through SamplerV2 in
job or session mode, and the fake, noiseless and Aer simulators. See
core/platform.py for the interface.
"""

import copy
import sys

from core.platform import Platform, _now, qubit_properties_from_target, QUBIT_PROPERTY_KEYS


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
