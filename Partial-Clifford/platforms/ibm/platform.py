"""
IBM Quantum platform (qiskit-ibm-runtime): real devices through SamplerV2 in
job or session mode, and their simulation with qiskit-aer ("fake" with the
noise of a fake backend, "noiseless"). See core/platform.py for the interface.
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
    IBM Quantum processors, through qiskit-ibm-runtime, and their simulation
    with qiskit-aer. Every mode executes the prepared circuits (transpiled on
    the fixed layout and stored by 'transpile'), so a simulation runs exactly
    the circuits that would run on the device.

    sim_type:
        - "real": IBM device; circuits run with SamplerV2 (job or session
          mode). Needs the IBM account.
        - "fake": AerSimulator with the noise model of the fake backend
          (qiskit-ibm-runtime fake provider), built from the calibration
          stored in the fake backend, so the simulation is reproducible and
          needs no IBM account.
        - "noiseless": ideal AerSimulator (no noise); the expected value of
          every circuit is 1, so it checks the circuits.
    """

    name = "ibm"
    SIM_TYPES = ("real", "fake", "noiseless")

    def __init__(self, backend_name, sim_type, execution_mode, account_name):
        if sim_type not in self.SIM_TYPES:
            raise ValueError(f"simulation_type {sim_type!r} is not valid for IBM: "
                             f"use one of {', '.join(self.SIM_TYPES)}")
        self.sim_type = sim_type
        self.execution_mode = execution_mode
        self.backend = None
        self.sampler = None
        self.simulator = None
        self._session = None

        if sim_type == "real":
            from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2
            service = QiskitRuntimeService(name=account_name)
            try:
                self.backend = service.backend(backend_name)
                self.sampler = SamplerV2(self.backend)
            except Exception:
                print("Error: Backend " + backend_name + " not found.")
                sys.exit(1)
        else:
            from qiskit_ibm_runtime.fake_provider import FakeProviderForBackendV2
            from qiskit_aer import AerSimulator
            try:
                self.backend = FakeProviderForBackendV2().backend(backend_name)
            except Exception:
                print("Error: Backend " + backend_name + " not found.")
                sys.exit(1)
            self.simulator = (AerSimulator.from_backend(self.backend) if sim_type == "fake"
                              else AerSimulator())

    def run(self, circuits, shots):
        if self.simulator is not None:
            submitted = _now()
            result = self.simulator.run(circuits, shots=shots).result()
            counts = [result.get_counts(i) for i in range(len(circuits))]
            return counts, {"job_id": None,
                            "simulator": f"aer ({self.sim_type})",
                            "submitted_utc": submitted,
                            "finished_utc": _now()}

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
