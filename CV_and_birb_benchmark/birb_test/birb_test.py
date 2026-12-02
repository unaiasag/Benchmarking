import copy
import math
import os
import pickle
from collections import Counter, deque
import random
import sys
import statistics
import time
from datetime import datetime, timezone
from abc import ABC, abstractmethod

from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import random_pauli, Statevector
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.transpiler import PassManager, CouplingMap, Layout, StagedPassManager, Target
from qiskit.transpiler.passes import (
    #Optimize1qGatesDecomposition,
    Optimize1qGates,
    #CXCancellation,
    CommutativeCancellation,
    RemoveResetInZeroState,
    RemoveFinalReset,
    RemoveIdentityEquivalent,
    OptimizeSwapBeforeMeasure,
    RemoveFinalMeasurements,
    BarrierBeforeFinalMeasurements,
    RemoveBarriers,
    # NOTE: we intentionally *do not* import RemoveDiagonalGatesBeforeMeasure
)
from qiskit.transpiler.passes import ApplyLayout, VF2Layout
from qiskit.transpiler.passes.layout.vf2_layout import VF2LayoutStopReason

from rich.progress import Progress, TextColumn, BarColumn, TimeElapsedColumn
from rich.console import Console
from rich.panel import Panel
from rich.align import Align
import networkx as nx

from birb_test.backends import make_platform
from birb_test.execution_checkpoint import ExecutionCheckpoint, files_fingerprint
from birb_test.execution_plan import (INTERLEAVED_ORDER, DEFAULT_REFERENCE_EVERY, execution_plan,
                                      reference_circuits, readout_summary)

from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor, as_completed

def _worker_generate(args):

        obj, depth = args
        return obj._generateCircuit(depth)

def couplingmap_to_nx_graph(cm, nodes=None, undirected=True):
    # Materialize edges into a plain list of (int, int)
    edges = [(int(u), int(v)) for (u, v) in list(cm.get_edges())]

    G = nx.Graph() if undirected else nx.DiGraph()
    G.add_edges_from(edges)

    # Add nodes explicitly (critical if there are isolated qubits / zero edges)
    if nodes is not None:
        G.add_nodes_from([int(x) for x in nodes])

    return G

def is_connected_subset(backend, subset):
    cm = restricted_coupling_map(backend, subset)
    G = couplingmap_to_nx_graph(cm, nodes=subset, undirected=True)

    # For size 0/1 subsets, treat as connected
    if len(subset) <= 1:
        return True

    return nx.is_connected(G)

def restricted_coupling_map(backend, subset):
    subset = set(subset)
    full_cm = backend.coupling_map

    # Keep only edges fully inside the subset
    edges = [(u, v) for (u, v) in full_cm.get_edges()
             if u in subset and v in subset]

    return CouplingMap(edges)

def restricted_target(target, subset):
    """
    Copy of `target` that keeps only the instructions acting inside `subset`,
    with their error rates and durations. Used instead of passing a
    restricted `coupling_map` together with the backend, which makes the
    transpiler discard the error rates of the backend.

    Args:
        target (Target): Target of the backend.
        subset (iterable[int]): Physical qubits that may be used.

    Returns:
        Target: Target with the same number of qubits, where the qubits outside
        `subset` have no instructions and only the couplings inside `subset`
        are available.
    """
    subset = {int(q) for q in subset}
    new_target = Target(
        description=target.description,
        num_qubits=target.num_qubits,
        dt=target.dt,
        granularity=target.granularity,
        min_length=target.min_length,
        pulse_alignment=target.pulse_alignment,
        acquire_alignment=target.acquire_alignment,
        qubit_properties=target.qubit_properties,
        concurrent_measurements=target.concurrent_measurements,
    )
    for name in target.operation_names:
        operation = target.operation_from_name(name)
        properties = target[name]
        if None in properties:
            # Global instruction (e.g. control flow): available everywhere
            new_target.add_instruction(operation, name=name)
            continue
        kept = {qargs: props for qargs, props in properties.items()
                if set(qargs) <= subset}
        if kept:
            new_target.add_instruction(operation, kept, name=name)
    return new_target

def log_success_probability(circuit, target):
    """
    Logarithm of the estimated success probability of a transpiled circuit:
    sum of log(1 - error) over its instructions, with the error rates of
    `target` (the same kind of score that Qiskit's VF2Layout/VF2PostLayout
    use to rank layouts, here evaluated on the native routed circuit).
    Readout errors are included through the measurements.

    Returns -inf if the circuit uses an instruction with error >= 1.
    """
    total = 0.0
    for instruction in circuit.data:
        name = instruction.operation.name
        if name == "barrier" or name not in target.operation_names:
            continue
        qargs = tuple(circuit.find_bit(q).index for q in instruction.qubits)
        properties = target[name].get(qargs)
        if properties is None or properties.error is None:
            continue
        if properties.error >= 1:
            return -math.inf
        total += math.log1p(-properties.error)
    return total

def initial_layout_for_subset(circuit, subset):
    if len(circuit.qubits) != len(subset):
        raise ValueError("Subset size must equal number of logical qubits in the circuit.")
    return Layout({circuit.qubits[i]: subset[i] for i in range(len(subset))})

def _is_2q_gate(instruction):
    """True for gates acting on two or more qubits (barriers excluded)."""
    return instruction.operation.name != "barrier" and len(instruction.qubits) >= 2

# Version of the format of the files written by this code (config.json,
# results_*.json, qubit_properties_*.json). Files without "format_version"
# were written by the code before the fix/pcrb-errors branch, whose fields
# have a different meaning (for example, depth_2q_gate was the binary-search
# estimate with a free layout instead of the value measured on the executed
# circuits). Increase it whenever a field is added, removed or changes meaning
# in files that are used for data.
FORMAT_VERSION = 2


def count_2q_gates(circuit):
    """Number of two-qubit gates in a circuit (barriers are not counted)."""
    return sum(1 for instruction in circuit.data if _is_2q_gate(instruction))

def depth_2q_gates(circuit):
    """Depth of the circuit counting only two-qubit gates (barriers are not counted)."""
    return circuit.depth(_is_2q_gate)

def _backend_to_coupling_map(backend) -> CouplingMap:
    """
    Best-effort extraction of a CouplingMap from a Qiskit backend.
    Handles both backend.configuration().coupling_map and backend.target cases.
    """
    # Classic backends
    if hasattr(backend, "configuration"):
        cfg = backend.configuration()
        if hasattr(cfg, "coupling_map") and cfg.coupling_map:
            return CouplingMap(cfg.coupling_map)

    # Target-based backends (Qiskit Runtime / newer providers)
    if hasattr(backend, "target") and backend.target is not None:
        # Target has a build_coupling_map() helper in many Qiskit versions
        if hasattr(backend.target, "build_coupling_map"):
            return backend.target.build_coupling_map()

        # Fallback: try to infer edges from target instruction properties
        # (This is a last resort; build_coupling_map is preferred.)
        edges = set()
        for inst, qargs in getattr(backend.target, "qargs", {}).items():
            # Not all versions expose this in the same way; keep it defensive.
            pass

    raise ValueError("Could not extract a coupling map from backend.")

def _find_any_connected_subset(cm: CouplingMap, k: int) -> list[int]:
    """
    Returns a list of k physical qubits that form a connected subset
    in the undirected version of the coupling graph.
    Uses BFS expansion from each node until k nodes are collected.
    """
    if k <= 0:
        return []

    # CouplingMap edges are directed; we treat connectivity as undirected here.
    undirected_adj = {i: set() for i in range(cm.size())}
    for u, v in cm.get_edges():
        undirected_adj[u].add(v)
        undirected_adj[v].add(u)

    # Try BFS from each node; pick the first that can reach k nodes.
    for start in range(cm.size()):
        visited = []
        seen = set([start])
        q = deque([start])

        while q and len(visited) < k:
            node = q.popleft()
            visited.append(node)
            for nb in undirected_adj[node]:
                if nb not in seen:
                    seen.add(nb)
                    q.append(nb)

        if len(visited) >= k:
            return visited[:k]

    raise ValueError(f"No connected subset of size {k} exists on this hardware.")


class BiRBTest(ABC):
    """
    Abstract class that encapsulates the BiRB benchmark for different types of
    circuits on an IBM processor, either real or simulated.
    """

    def __init__(self, qubits, depths, sim_type, execution_mode, backend_name, account_name, circuits_per_depth = int(1e5), shots_per_circuit = int(1e5),
                 platform="ibm", platform_options=None):
        """
        Constructor for the benchmark test class.

        Args:
            qubits (int): Number of qubits available on the target quantum processor.

            depths (list[int]): List of circuit depths to be tested.

            sim_type (str): Type of simulation to use. Options include:
                - "aer": Use Qiskit's AerSimulator with a noise model.
                - "fake": Use Qiskit's Fake Backends to simulate a real device.
                - "real": Use IBM's real devices.

            backend_name (str): Name of the IBM quantum backend (real or simulated) to run the tests on.

            account_name (str): Name of the IBM account to access the cloud.

            circuits_per_depth (int): Number of random circuits to generate and test for each depth.

            shots_per_circuit (int): Number of shots we make for each circuit.

            platform (str): Provider of the processor: "ibm" (default) or "qmio".

            platform_options (dict | None): Platform-specific options (QMIO:
                calibrations_path).
        """

        self.qubits = qubits
        self.depths = depths
        self.circuits_per_depth = circuits_per_depth
        self.shots_per_circuit = shots_per_circuit
        self.backend_name = backend_name
        self.sim_type = sim_type
        self.execution_mode = execution_mode

        # Physical qubits on which every circuit of the experiment is
        # transpiled and executed. Selected once (see prepareCircuits).
        self.subset = None
        # Details of the layout selection (candidates and scores)
        self.layout_selection = None
        # Circuits used to score each candidate layout
        self.layout_scoring_circuits = 10
        # Calibration taken right before and right after the execution, and
        # details of the execution (jobs, timestamps); filled by run()
        self.calibration_before = None
        self.calibration_after = None
        self.execution_info = None
        # Counts of every executed circuit, by depth, and checkpoint of the
        # execution of the prepared circuits; filled by run()
        self.counts_per_depth = None
        self.checkpoint = None

        # Provider of the processor (IBM or QMIO): backend, execution and
        # calibration. See birb_test/backends.py
        self.platform = make_platform(platform, backend_name, sim_type, execution_mode,
                                      account_name, **(platform_options or {}))
        self.backend = self.platform.backend
        # Used by the IBM simulation modes (fake, noiseless, aer)
        self.sampler = getattr(self.platform, "sampler", None)
        self.sim_noise = getattr(self.platform, "sim_noise", None)
        self.passmanager = getattr(self.platform, "passmanager", None)
        # Circuits per execution call when running prepared circuits
        # (None: all the circuits of a percent at once)
        self.chunk_size = self.platform.default_chunk_size
        # Benchmark circuits between two pairs of readout reference circuits
        # (0: none). See birb_test/execution_plan.py
        self.reference_every = DEFAULT_REFERENCE_EVERY
        # Filled by run() for prepared circuits: counts of the readout
        # references and position of every circuit in the execution
        self.reference_counts = None
        self.execution_positions = None

    def _getEigenVectorGates(self, gate, eigenvalue):
        """
        Given a single-qubit Pauli operator and one of its eigenvalues (+1 or -1), 
        returns a list of quantum gates that prepare an eigenstate corresponding to 
        the specified eigenvalue.

        Args:
            gate (str): A single-qubit Pauli gate, one of "X", "Y", "Z", or "I".
            
            eigenvalue (int): The desired eigenvalue of the state to prepare.
                              Must be either +1 or -1.

        Returns:
            str: A string of gate names that, when applied to |0⟩, prepare the
                 corresponding eigenstate.
        """

        X = ['H','XH']
        Y = ['HS','XHS']
        Z = ['I','X']

        if(gate == 'X'):
            if(eigenvalue == 1): return X[0]
            else: return X[1]

        if(gate == 'Y'):
            if(eigenvalue == 1): return Y[0]
            else: return Y[1]

        if(gate == 'Z'):
            if(eigenvalue == 1): return Z[0]
            else: return Z[1]
        
        return 'I'

    def _randomStabilizerState(self, pauli):
        """
        Generates a quantum circuit that prepares a state sampled uniformly at
        random from the tensor-product stabilizer states stabilized by the
        given signed Pauli operator P, i.e. P|psi> = |psi> (QuSquare, PCRB
        protocol step 2.a.i; BiRB).

        A tensor-product stabilizer state is a product of single-qubit
        eigenstates of X, Y or Z. It is stabilized by P = s * P_{n-1} ... P_0
        (s = +1 or -1) if and only if:
            - on every qubit where P_q != I, the state is an eigenstate of P_q
              with eigenvalue l_q = +1 or -1, and s * prod_q l_q = +1;
            - on every qubit where P_q = I, the state is any of the 6
              single-qubit stabilizer states.
        Uniform sampling: the eigenvalues of all the non-identity qubits but
        one are chosen uniformly and the last one is fixed by the parity
        condition (2^(w-1) equally likely assignments for w non-identity
        qubits); every identity qubit gets a uniformly random single-qubit
        stabilizer state (random Pauli in {X, Y, Z} and random eigenvalue).

        Args:
            pauli (Pauli): Signed Pauli operator (sign +1 or -1), different
                from the identity.

        Returns:
            QuantumCircuit: A circuit that prepares the sampled state from |0...0>.
        """

        qubits = pauli.num_qubits

        label = pauli.to_label()
        if label.startswith('-i') or label.startswith('i'):
            raise ValueError(f"The Pauli operator must have sign +1 or -1, got {label}")
        sign = -1 if label.startswith('-') else 1
        label = label.lstrip('-')

        # Qiskit labels are little-endian: label[0] acts on the last qubit.
        paulis_per_qubit = [label[qubits - 1 - q] for q in range(qubits)]
        non_identity = [q for q in range(qubits) if paulis_per_qubit[q] != 'I']

        # Eigenvalues of the non-identity qubits with sign * prod = +1
        eigenvalues = {q: random.choice([1, -1]) for q in non_identity}
        if sign * math.prod(eigenvalues.values()) != 1:
            eigenvalues[non_identity[-1]] *= -1

        qc = QuantumCircuit(qubits)

        for q in range(qubits):
            if q in eigenvalues:
                p, eigenvalue = paulis_per_qubit[q], eigenvalues[q]
            else:
                # Identity: any of the 6 single-qubit stabilizer states
                p, eigenvalue = random.choice('XYZ'), random.choice([1, -1])

            # Gates (applied left to right) preparing the eigenstate of p with
            # the selected eigenvalue from |0>.
            for g in self._getEigenVectorGates(p, eigenvalue):
                if(g == 'S'): qc.s(q)
                if(g == 'H'): qc.h(q)
                if(g == 'X'): qc.x(q)

        qc.barrier()

        return qc

    def _prepareRandomPauli(self):
        """
        Generates a random Pauli operator along with a circuit that prepares
        one of its stabilizer states.

        Returns:
            pauli (Pauli): The randomly generated Pauli operator, including its
                           sign.

            stabilizer (QuantumCircuit): A circuit that prepares one of the
                                        stabilizer states of the Pauli operator.
        """


        # Generate a random Pauli operator different from the identity, with
        # either a positive or negative sign.
        pauli = random_pauli(self.qubits)
        while(str(pauli) == 'I'*self.qubits):
            pauli = random_pauli(self.qubits)

        if(random.choices([0,1])[0]):
            pauli = -pauli

        # Generate the circuit to prepare the Pauli operator.
        return pauli, self._randomStabilizerState(pauli)

    def _getEigenvalue(self, bitstring, pauli):
        """
        Given a bitstring and a Pauli operator, returns the eigenvalue.

        Args:
            bitstring (int or str): The bitstring represented as a decimal
            integer or binary string.

            pauli (Pauli): The Pauli operator for which to check the
            eigenvalue.

        Returns:
            int: The eigenvalue of the bitstring with respect to the Pauli
            operator, either +1 or -1.
        """

        if isinstance(bitstring, str): binary = bitstring
        else: binary = f'{bitstring:0{self.qubits}b}'

        str_pauli = str(pauli)
        final_value = 1

        if(str_pauli[0] == '-'): 
            str_pauli = str_pauli[1:]
            final_value = -1
        
        for j, p in enumerate(str_pauli):
            if(p != 'I' and binary[j] == '1'): final_value *= -1

        return final_value

    @abstractmethod
    def _generateRandomLayer(self):
        """
        Generates the circuit for each layer of the test. This is an abstract method
        that must be implemented by each subclass.
        """
        pass

    def _generateRandomCircuit(self, depth):
        """
        Generates a quantum circuit composed of 'depth' layers, each formed by
        single- and two-qubit Clifford gates.

        Returns:
            QuantumCircuit: The constructed quantum circuit.
        """
        qc = QuantumCircuit(self.qubits) 
        cliffords = []
        for _ in range(0, depth):
            clifford, clifford_circuit = self._generateRandomLayer()
            cliffords.append(clifford)
            qc = qc.compose(clifford_circuit) 
            qc.barrier()

        return cliffords, qc

    def _pauliMeasurementCircuit(self, pauli):
        """
        Builds a quantum circuit to perform measurement in the specified Pauli basis.

        Args:
            pauli (Pauli): The Pauli operator defining the measurement basis.

        Returns:
            QuantumCircuit: A circuit that transforms states from the given Pauli basis 
            to the computational basis for measurement.
        """

        pauli_str = str(pauli)

        # Le quitamos el signo
        if(pauli_str[0] == '-'):
            pauli_str = pauli_str[1:]

        qc = QuantumCircuit(pauli.num_qubits)
        for i, p in enumerate(reversed(pauli_str)):
            if p == 'X':
                qc.h(i)
            elif p == 'Y':
                qc.sdg(i)
                qc.h(i)

        return qc

    def test(self):
        """
            Run several tests for debugging purposes.
        """

        # 1. Verify that the circuit preparing the stabilizer actually produces
        # a valid stabilizer state.
        print("1. Stabilizer test:")
        initial_pauli, estabilizer_circuit = self._prepareRandomPauli() 
        v = Statevector(estabilizer_circuit)
        s = v.evolve(initial_pauli)
        print("Is stabilizer ?: ", v == s)

        # 2. Verify that the Pauli matrix has been correctly evolved through the
        # randomly generated Clifford circuit. To do this, we take U|ψ⟩ from the circuit
        # and compute s'·U|ψ⟩, which should return the same vector since s' = U·s·U†.
        print("\n2. Random circuit evolution:")
        random_circuit = self._generateRandomCircuit(1)
        final_pauli = initial_pauli.evolve(random_circuit, frame='s')
        mid_circuit = estabilizer_circuit.compose(random_circuit)        
        v = Statevector(mid_circuit)
        s = v.evolve(final_pauli)
        print("Is the state generated by the circuit an stabilizer of s'?: ",
              v == s)

        # 3. Generate the final circuit, including the basis change for measurement.
        print("\n3. Measurement in the s' basis':")

        all_right = True

        # Generate the final circuit
        final_circuit = estabilizer_circuit.compose(random_circuit)\
                                           .compose(self._pauliMeasurementCircuit(final_pauli))

        # Obtain the final state vector and the probability of each bitstring.
        v = Statevector(final_circuit).probabilities()

        # Verify that the bitstrings with probability 1 correspond to those
        # with eigenvalue +1.
        EPS = 1e-20
        for i, prob in enumerate(v):
            if(prob > EPS):
                if(self._getEigenvalue(i, final_pauli) == -1):
                    print("Error: Obtained -1")
                    print("Index: ", i)
                    print("Probability: ", prob)
                    print(v)
                    all_right = False

        print("All right?", all_right)
                
    def _runCircuitSimulation(self, circuit):
        """
        Given a quantum circuit, transpiles and executes it on the specified backend.
            
        Args:
            circuit (QuantumCircuit): circuit to transpile and execute in the backend.
            
        Returns:
            count_sim (dict): A dictionary where each key is a bitstring and each value is 
            the number of times that bitstring was observed.
        """

        target = self.backend.target
        pm3 = generate_preset_pass_manager(optimization_level=3, backend=self.backend, target=target)
        pm3.post_optimization = PassManager([
                                OptimizeSwapBeforeMeasure(),
                                RemoveBarriers(),                 # harmless clean-up
                                BarrierBeforeFinalMeasurements(), # preserves measurement structure
                                ])
        transpiled_circuit = pm3.run(circuit)

        if(self.sim_type == 'fake'):
            pub_result = self.sampler.run([transpiled_circuit],
                                          shots=self.shots_per_circuit).result()[0]

            counts_sim = pub_result.data.meas.get_counts()

        elif(self.sim_type == 'noiseless'):

            from qiskit_aer import AerSimulator
            simulator = AerSimulator(
                basis_gates=self.backend.configuration().basis_gates,
                coupling_map=self.backend.configuration().coupling_map
            )

            result = simulator.run(transpiled_circuit, 
                                   shots=self.shots_per_circuit).result()
            counts_sim = result.get_counts(0)
            
        else:
            circuit_noise = self.passmanager.run(circuit) 
            result_sim = self.sim_noise.run(circuit_noise,
                                            shots=self.shots_per_circuit).result()
            counts_sim = result_sim.get_counts(0)

        return counts_sim

    def _runCircuit(self, depth):
        """
        Creates and executes a complete quantum circuit of the specified depth,
        performing multiple shots on it.

        Args:
            depth (int): Number of layers of the circuit.

        Returns:
            float: The average of the output eigenvalues obtained from the circuit.
        """

        # Initial Pauli and stabilizer state
        initial_pauli, estabilizer_circuit = self._prepareRandomPauli() 

        # Random circuit
        _, random_circuit = self._generateRandomCircuit(depth)

        # Pauli for measurement
        final_pauli = initial_pauli.evolve(random_circuit, frame='s') 

        # Complete circuit
        final_circuit = (
            estabilizer_circuit
            .compose(random_circuit)
            .compose(self._pauliMeasurementCircuit(final_pauli)))

        final_circuit.measure_all()
 
        # Run the circuit 
        counts_sim = self._runCircuitSimulation(final_circuit)

        mean = 0 
        total_num_shots = 0
        for bitstring, count in counts_sim.items():
            mean += self._getEigenvalue(bitstring, final_pauli) * count
            total_num_shots += count

        # Check that the computer is making the correct number of shots
        assert self.shots_per_circuit == total_num_shots, "Number of shots less than expected"
        mean /= self.shots_per_circuit

        return mean

    def _generateCircuit(self, depth):
        """
        Creates a quantum circuit with the specified depth.

        Args:
            depth (int): Number of layers of the circuit.

        Returns:
            final_circuit (QuantumCircuit): Circuit including preparation, random layers,
                                            and measurement.

            final_pauli (Pauli): The Pauli operator used for final measurement.
        """

        # Initial Pauli and stabilizer state
        initial_pauli, estabilizer_circuit = self._prepareRandomPauli() 

        # Random circuit
        cliffords, random_circuit = self._generateRandomCircuit(depth)

        # Pauli for measurement
        final_pauli = initial_pauli.evolve(random_circuit, frame='s') 

        # Complete circuit
        final_circuit = (
            estabilizer_circuit
            .compose(random_circuit)
            .compose(self._pauliMeasurementCircuit(final_pauli)))

        final_circuit.measure_all()

        return initial_pauli, estabilizer_circuit, cliffords, final_circuit, final_pauli
    
    def _selectTranspileSubset(self):
        circuits = []
        for depth in self.depths:
            for _ in range(100):
                _, _, _, circuit, _ = self._generateCircuit(depth)
                circuits.append(circuit)

        pm3 = generate_preset_pass_manager(optimization_level=3, backend=self.backend)
        pm3.post_optimization = PassManager([
            OptimizeSwapBeforeMeasure(),
            RemoveBarriers(),
            BarrierBeforeFinalMeasurements(),
        ])

        transpiled = pm3.run(circuits)

        counter = Counter()
        for tc in transpiled:
            fl = tc.layout.final_layout  # Layout
            phys_subset = tuple(sorted(fl.get_physical_bits().keys()))
            if is_connected_subset(self.backend, phys_subset):
                counter[phys_subset] += 1

        most_common_subset, _ = counter.most_common(1)[0]
        return list(most_common_subset)  # sorted physical indices

    def _buildPassManager(self, subset, seed_transpiler=None):
        """
        Pass manager used for every circuit of the experiment: optimization
        level 3, virtual qubit i fixed to physical qubit subset[i], and routing
        restricted to the couplings inside `subset`. The Target keeps the
        error rates of the backend for the qubits and couplings of `subset`.

        Any metric that describes the executed circuits (e.g. the number of
        two-qubit gates per layer) must be computed with this same pass manager,
        otherwise it does not reflect the routing overhead of the fixed layout.

        Args:
            subset (list[int]): Physical qubits, one per virtual qubit.
            seed_transpiler (int | None): Seed of the stochastic passes
                (used by the binary search to get reproducible metrics).

        Returns:
            StagedPassManager: The configured pass manager.
        """
        # Restricted Target (keeps the error rates of the backend). Passing a
        # restricted coupling_map together with the backend would discard them.
        pm = generate_preset_pass_manager(optimization_level=3,
                                          target=restricted_target(self.backend.target, subset),
                                          initial_layout=list(subset),
                                          seed_transpiler=seed_transpiler)
        pm.post_optimization = PassManager([
                                OptimizeSwapBeforeMeasure(),
                                RemoveBarriers(),                 # harmless clean-up
                                BarrierBeforeFinalMeasurements(), # preserves measurement structure
                                ])
        return pm

    def _selectTranspileLayout(self, circuits=None):
        """
        Selects the physical qubits of the experiment as the transpiler would,
        without manual thresholds:

        1. Candidates: the circuits are transpiled with the full backend
           (optimization level 3, no fixed layout, i.e. what a user that only
           wants the circuit to run as well as possible would get; this
           includes Qiskit's noise-aware VF2PostLayout). Each circuit gives the
           set of physical qubits that hold its virtual qubits; the connected
           sets are the candidates.
        2. Choice: each candidate is scored with the estimated success
           probability (product of 1 - error, see `log_success_probability`)
           of the same `layout_scoring_circuits` circuits routed on it with
           the experiment pass manager, and the best one is kept. Candidates
           that use an instruction with error 1 get probability 0.
        3. If there is no connected candidate, or all of them have probability
           0, VF2Layout searches the whole chip for the best placement of the
           workload routed on a compact connected set (`_vf2SearchLayout`).
           If nothing usable is found an error is raised.

        The details of the selection are stored in `self.layout_selection`.

        Args:
            circuits (list[QuantumCircuit] | None): Circuits used to select the
                layout. If None, 100 benchmark circuits per depth are generated.

        Returns:
            list[int]: The selected physical qubits.
        """
        # Generate and transpile the circuits
        if circuits is None:
            circuits = []
            for depth in self.depths:
                for _ in range(100):
                    _, _, _, circuit, _ = self._generateCircuit(depth)
                    circuits.append(circuit)

        if not circuits:
            raise ValueError("No circuits generated; cannot select a transpile layout.")

        # 1. Candidates from the free transpilation
        pm3 = generate_preset_pass_manager(optimization_level=3, backend=self.backend)
        pm3.post_optimization = PassManager([
            OptimizeSwapBeforeMeasure(),
            RemoveBarriers(),
            BarrierBeforeFinalMeasurements(),
        ])
        transpiled_circuits = pm3.run(circuits)

        counter = Counter()
        for circuit in transpiled_circuits:
            layout_set = frozenset(circuit.layout.final_index_layout())
            if is_connected_subset(self.backend, layout_set):
                counter[layout_set] += 1

        # 2. Score every candidate on the same workload (with measurements,
        # so that readout errors are included)
        scoring_circuits = []
        for circuit in circuits[:getattr(self, "layout_scoring_circuits", 10)]:
            if not any(i.operation.name == "measure" for i in circuit.data):
                circuit = circuit.copy()
                circuit.measure_all()
            scoring_circuits.append(circuit)

        candidates = []
        for layout_set, frequency in counter.items():
            subset = sorted(int(q) for q in layout_set)
            candidates.append({
                "layout": subset,
                "frequency": frequency,
                "log_success_probability": self._scoreLayout(subset, scoring_circuits),
            })
        candidates.sort(key=lambda c: c["log_success_probability"], reverse=True)

        self.layout_selection = {
            "num_selection_circuits": len(circuits),
            "num_scoring_circuits": len(scoring_circuits),
            "num_connected_candidates": len(candidates),
            "candidates": candidates,
        }

        if candidates and candidates[0]["log_success_probability"] > -math.inf:
            best = candidates[0]
            self.layout_selection.update({
                "method": "best_candidate",
                "layout": best["layout"],
                "log_success_probability": best["log_success_probability"],
            })
            return best["layout"]

        # 3. No usable candidate: search the whole chip
        return self._vf2SearchLayout(scoring_circuits)

    def _scoreLayout(self, subset, circuits):
        """
        Mean log estimated success probability of `circuits` routed on
        `subset` with the experiment pass manager (-inf if any of them uses an
        instruction with error 1).
        """
        routed = self._buildPassManager(subset).run(circuits)
        scores = [log_success_probability(c, self.backend.target) for c in routed]
        return -math.inf if -math.inf in scores else statistics.mean(scores)

    def _vf2SearchLayout(self, scoring_circuits):
        """
        Fallback of `_selectTranspileLayout` when no connected candidate is
        usable. The workload is routed on a compact connected set of qubits
        (only its shape matters), and Qiskit's VF2Layout looks for the
        placement of that interaction graph, weighted by the number of
        operations on every qubit and coupling, with the lowest estimated
        error on the whole chip.

        Raises:
            RuntimeError: If no placement without instructions of error 1 is found.
        """
        target = self.backend.target
        seed = _find_any_connected_subset(_backend_to_coupling_map(self.backend), self.qubits)
        routed = self._buildPassManager(seed).run(scoring_circuits)

        # Workload on the virtual qubits: one gate per operation of the routed
        # circuits, so that VF2Layout weights qubits and couplings by usage
        index = {physical: virtual for virtual, physical in enumerate(seed)}
        workload = QuantumCircuit(self.qubits)
        for circuit in routed:
            for instruction in circuit.data:
                if instruction.operation.name in ("barrier", "delay"):
                    continue
                qubits = [index[circuit.find_bit(q).index] for q in instruction.qubits]
                if len(qubits) == 1:
                    workload.x(qubits[0])
                elif len(qubits) == 2:
                    workload.cx(qubits[0], qubits[1])

        vf2 = VF2Layout(target=target, strict_direction=False, seed=1234,
                        call_limit=int(3e7), max_trials=250000)
        pm = PassManager([vf2])
        pm.run(workload)
        if pm.property_set["VF2Layout_stop_reason"] != VF2LayoutStopReason.SOLUTION_FOUND:
            raise RuntimeError("VF2Layout did not find a placement for the layout selection workload.")
        layout = pm.property_set["layout"]
        subset = [int(layout[workload.qubits[i]]) for i in range(self.qubits)]

        score = self._scoreLayout(subset, scoring_circuits)
        if score == -math.inf:
            raise RuntimeError(
                f"The best placement found ({subset}) uses an instruction with error 1: "
                "no usable set of qubits was found.")

        self.layout_selection.update({
            "method": "vf2_search",
            "vf2_seed_shape": [int(q) for q in seed],
            "layout": subset,
            "log_success_probability": score,
        })
        return subset

    def _expectationsFromCounts(self, counts_list, paulis):
        """
        Expected value of the final Pauli of each circuit.

        Args:
            counts_list (list[dict[str, int]]): Counts of each circuit, in
                Qiskit bit order (clbit 0 rightmost)
            paulis (list[Pauli]): Final Pauli of each circuit

        Returns:
            list[float]: Mean eigenvalue of each circuit
        """
        evs = []
        for counts, pauli in zip(counts_list, paulis):
            mean = 0
            total_num_shots = 0
            for bitstring, count in counts.items():
                mean += self._getEigenvalue(bitstring.replace(" ", ""), pauli) * count
                total_num_shots += count

            if total_num_shots != self.shots_per_circuit:
                raise ValueError(f"A circuit returned {total_num_shots} shots instead of "
                                 f"{self.shots_per_circuit}")
            evs.append(mean / self.shots_per_circuit)
        return evs

    def prepareCircuits(self, file_prefix):

        """
        Creates, transpiles and saves all the circuits and paulis for all depths.

        Args:
            file_prefix (str): Folder where 'depth_X.pk' files are written.

        Returns:
            dict: Two-qubit gate metrics measured on the transpiled circuits
                  that are saved (i.e. the circuits that will be executed),
                  keyed by depth: {depth: {"2q_count_per_layer": float,
                  "2q_depth_per_layer": float}}.
        """

        # Reuse the layout if it was already selected (e.g. by a subclass that
        # needs it before generating the circuits); otherwise select it now.
        if self.subset is None:
            self.subset = self._selectTranspileLayout()
        subset = self.subset
        pm3 = self._buildPassManager(subset)

        measured_metrics = {}

        console = Console()
        console.print("")

        panel = Panel(
            Align.center("[bold]🚀 Preparing Clifford circuits for "
                         "different depths[/bold]"),
            title="PROCESSING",
            border_style="green",
        )
        console.print(Align.center(panel))

        with Progress(
            TextColumn("[bold green]{task.fields[title]}"),
            BarColumn(),
            TextColumn("({task.completed}/{task.total})"),
            TextColumn("{task.fields[result]}"),
            TimeElapsedColumn(),
            transient=False
        ) as progress:
            overall_task = progress.add_task("", 
                                             total=len(self.depths),
                                             title="Total depths", 
                                             result="")
            
            for depth in self.depths:

                initial_paulis, estabilizer_circuits, cliffords_lists, circuits, final_paulis = [], [], [], [], []
                for _ in range(self.circuits_per_depth):

                    initial_pauli, estabilizer_circuit, cliffords, final_circuit, final_pauli = self._generateCircuit(depth)
                    initial_paulis.append(initial_pauli)
                    estabilizer_circuits.append(estabilizer_circuit)
                    cliffords_lists.append(cliffords)
                    circuits.append(final_circuit)
                    final_paulis.append(final_pauli)

                transpiled_circuits = pm3.run(circuits)

                # The state preparation and the measurement basis change only
                # contain single-qubit gates, so all two-qubit gates belong to
                # the `depth` layers.
                measured_metrics[depth] = {
                    "2q_count_per_layer": statistics.mean(
                        count_2q_gates(c) for c in transpiled_circuits) / depth,
                    "2q_depth_per_layer": statistics.mean(
                        depth_2q_gates(c) for c in transpiled_circuits) / depth,
                }

                with open(file_prefix + f"/depth_{depth}.pk", "wb") as f:
                    pickle.dump((initial_paulis, estabilizer_circuits, cliffords_lists, transpiled_circuits, final_paulis), f)

                progress.update(overall_task, advance=1)

        return measured_metrics

    def _prepare_single_depth(self, depth, file_prefix, layout):
        """
        Work unit for a single depth: generate circuits, transpile and save.
        This is what we will run in parallel.
        """
        initial_paulis, estabilizer_circuits, cliffords_lists, circuits, final_paulis = [], [], [], [], []

        # 1) Generate circuits for this depth
        for _ in range(self.circuits_per_depth):
            initial_pauli, estabilizer_circuit, cliffords, final_circuit, final_pauli = self._generateCircuit(depth)
            initial_paulis.append(initial_pauli)
            estabilizer_circuits.append(estabilizer_circuit)
            cliffords_lists.append(cliffords)
            circuits.append(final_circuit)
            final_paulis.append(final_pauli)

        # 2) Same pass manager as the rest of the experiment
        pm3 = self._buildPassManager(layout)

        # 3) Transpile circuits
        transpiled_circuits = pm3.run(circuits)

        # 4) Save to pickle (same format as before)
        filename = file_prefix + f"_depth_{depth}.pk"
        with open(filename, "wb") as f:
            pickle.dump(
                (initial_paulis, estabilizer_circuits, cliffords_lists, transpiled_circuits, final_paulis),
                f,
            )

        # Optionally return something (e.g., depth or filename) for logging
        return depth, filename

    def prepareCircuits_depths_paralellized(self, file_prefix, max_workers=None):
        """
        Parallel version of prepareCircuits_old: one worker per depth.
        """
        layout = self._selectTranspileLayout()

        console = Console()
        console.print("")

        panel = Panel(
            Align.center("[bold]🚀 Preparing Clifford circuits for different depths[/bold]"),
            title="PROCESSING",
            border_style="green",
        )
        console.print(Align.center(panel))

        with Progress(
            TextColumn("[bold green]{task.fields[title]}"),
            BarColumn(),
            TextColumn("({task.completed}/{task.total})"),
            TextColumn("{task.fields[result]}"),
            TimeElapsedColumn(),
            transient=False,
        ) as progress:
            overall_task = progress.add_task(
                "",
                total=len(self.depths),
                title="Total depths",
                result="",
            )

            # 1) Submit all depths to the executor
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_depth = {
                    executor.submit(self._prepare_single_depth, depth, file_prefix, layout): depth
                    for depth in self.depths
                }

                # 2) As each depth finishes, update the progress bar
                for future in as_completed(future_to_depth):
                    depth = future_to_depth[future]
                    try:
                        finished_depth, filename = future.result()
                        progress.update(
                            overall_task,
                            advance=1,
                            result=f"Depth {finished_depth} done ({filename})",
                        )
                    except Exception as exc:
                        # You can choose how to surface errors here
                        progress.update(
                            overall_task,
                            advance=1,
                            result=f"Depth {depth} failed: {exc}",
                        )
                        # or re-raise if you want to stop everything:
                        # raise

    def prepareCircuits_circuits_paralellized(self, file_prefix):

        """
        Creates, transpiles and saves all the circuits and paulis for all depths.
        """

        layout = self._selectTranspileLayout()
            
        console = Console()
        console.print("")

        panel = Panel(
            Align.center("[bold]🚀 Preparing Clifford circuits for "
                        "different depths[/bold]"),
            title="PROCESSING",
            border_style="green",
        )
        console.print(Align.center(panel))

        with Progress(
            TextColumn("[bold green]{task.fields[title]}"),
            BarColumn(),
            TextColumn("({task.completed}/{task.total})"),
            TextColumn("{task.fields[result]}"),
            TimeElapsedColumn(),
            transient=False
        ) as progress:
            overall_task = progress.add_task("", 
                                            total=len(self.depths),
                                            title="Total depths", 
                                            result="")
            
            target = self.backend.target
            pm3 = generate_preset_pass_manager(
                optimization_level=3,
                backend=self.backend,
                initial_layout=layout,
                target=target
            )
            pm3.post_optimization = PassManager([
                OptimizeSwapBeforeMeasure(),
                RemoveBarriers(),
                BarrierBeforeFinalMeasurements(),
            ])

            # Create thread pool once and reuse it for all depths
            max_workers = getattr(self, "num_workers", None) or 8
            with ThreadPoolExecutor(max_workers=max_workers) as executor:

                for depth in self.depths:

                    # ---- PARALLELIZED PART ----
                    # Execute self._generateCircuit(depth) in parallel
                    futures = [
                        executor.submit(self._generateCircuit, depth)
                        for _ in range(self.circuits_per_depth)
                    ]
                    results = [f.result() for f in futures]
                    # ---------------------------

                    initial_paulis         = [r[0] for r in results]
                    estabilizer_circuits   = [r[1] for r in results]
                    cliffords_lists        = [r[2] for r in results]
                    circuits               = [r[3] for r in results]
                    final_paulis           = [r[4] for r in results]

                    transpiled_circuits = pm3.run(circuits)

                    with open(file_prefix + f"_depth_{depth}.pk", "wb") as f:
                        pickle.dump(
                            (initial_paulis,
                            estabilizer_circuits,
                            cliffords_lists,
                            transpiled_circuits,
                            final_paulis),
                            f
                        )

                    progress.update(overall_task, advance=1)

    def benchmark_generateCircuit(self, depth=5, n=20, max_workers=8):
        """
        Benchmark serial vs threads vs processes for self._generateCircuit(depth)
        """

        print(f"\nBenchmarking _generateCircuit(depth={depth}) for n={n} circuits\n")

        # -----------------------
        # Serial
        # -----------------------
        t0 = time.perf_counter()
        for _ in range(n):
            self._generateCircuit(depth)
        t_serial = time.perf_counter() - t0
        print(f"Serial time:             {t_serial:8.4f} s")

        # -----------------------
        # ThreadPoolExecutor
        # -----------------------
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futures = [ex.submit(self._generateCircuit, depth) for _ in range(n)]
            for f in futures:
                f.result()
        t_threads = time.perf_counter() - t0
        print(f"Threaded time:           {t_threads:8.4f} s "
            f"(speedup ×{t_serial / t_threads:.2f})")

        # -----------------------
        # ProcessPoolExecutor
        # -----------------------
        t0 = time.perf_counter()
        try:
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                #futures = [ex.submit(_worker_generate, (self, depth)) for _ in range(n)]
                futures = [ex.submit(self._generateCircuit, depth) for _ in range(n)]
                for f in futures:
                    f.result()
            t_process = time.perf_counter() - t0
            print(f"Process time:            {t_process:8.4f} s "
                f"(speedup ×{t_serial / t_process:.2f})")
        except Exception as e:
            print("\nProcess version FAILED due to pickling:\n", str(e))
            t_process = None

        # -----------------------
        # Recommendation
        # -----------------------
        print("\nRecommendation:")
        if t_process is None:
            print(" • Use THREADS (processes cannot serialize Qiskit objects).")
        else:
            if t_threads < t_process:
                print(" • Use THREADS (faster and avoids serialization issues).")
            else:
                print(" • Use PROCESSES (faster for this workload).")

        print("\nDone.\n")

    def _calibrationSnapshot(self):
        """
        Current calibration of the processor (see Platform.calibration_snapshot).
        """
        return self.platform.calibration_snapshot()

    @staticmethod
    def _loadDepthFile(filepath):
        """
        Load the circuits and the final Paulis stored for one depth.

        Accepts the current format (initial_paulis, stabilizer_circuits,
        cliffords_lists, transpiled_circuits, final_paulis) and the old
        (circuits, paulis) one.

        Returns:
            tuple: (circuits, paulis)
        """
        with open(filepath, "rb") as f:
            data = pickle.load(f)

        def is_circuit_list(obj):
            return isinstance(obj, list) and (len(obj) == 0 or isinstance(obj[0], QuantumCircuit))

        if isinstance(data, tuple) and len(data) == 2 and is_circuit_list(data[0]):
            circuits, paulis = data
        elif isinstance(data, tuple) and len(data) == 5:
            _, _, _, circuits, paulis = data
        else:
            raise ValueError(f"Unexpected pickle format in {filepath}: {type(data)}")
        return circuits, paulis

    def run(self, file_prefix=""):

        """
        Runs the test for every depth.

        Prepared circuits (real devices, and every QMIO mode) are executed
        with the depths interleaved round-robin (one circuit of each depth,
        then the next one of each depth...), with a pair of readout
        reference circuits (|0...0> and |1...1>) every self.reference_every
        circuits; see execution_plan.py. By default they are sent all at
        once (one job); a platform or the YAML may set a chunk size, and then
        they are sent in consecutive chunks, keeping the same order. The
        counts of each chunk are stored in <file_prefix>/execution_checkpoint.json
        as soon as they arrive, so an interrupted execution is resumed by
        running the same command again (see execution_checkpoint.py).

        The calibration is taken right before the first chunk and right after
        the last one (self.calibration_before / self.calibration_after), and
        self.execution_info records the jobs, their timestamps and whether the
        calibration changed. self.counts_per_depth keeps the counts of every
        circuit. Every depth is executed: there is no early stop for low
        results (points that cannot be resolved are excluded in the fit).

        Args:
            file_prefix (str): Folder containing the transpiled circuits.

        Returns:
            results_per_depth (list[list[float]]): A list where each element
                                                   contains the results for a
                                                   specific depth.

            valid_depths (list[int]): The depths that were executed (all).
        """

        results_per_depth = []
        valid_depths = []
        self.counts_per_depth = None
        self.checkpoint = None

        console = Console()
        console.print("")
        panel = Panel(
            Align.center("[bold]🚀 Running Clifford circuits for "
                         "different depths[/bold]"),
            title="PROCESSING",
            border_style="green",
        )
        console.print(Align.center(panel))

        import warnings
        warnings.filterwarnings(
            "ignore",
            message=".*has no output classical registers so the result will be empty.*",
            category=UserWarning,
        )

        if self.platform.runs_prepared_circuits:

            # Load every depth before sending anything
            all_circuits = []
            all_paulis = []
            offsets = {}
            depth_files = []
            for depth in self.depths:
                filepath = file_prefix + f"/depth_{depth}.pk"
                try:
                    circuits, paulis = self._loadDepthFile(filepath)
                except Exception as e:
                    print(f"Error loading file {filepath}: {e}")
                    sys.exit(1)
                if len(circuits) != len(paulis):
                    raise ValueError(f"{filepath}: {len(circuits)} circuits but {len(paulis)} Paulis")
                offsets[depth] = (len(all_circuits), len(all_circuits) + len(circuits))
                all_circuits.extend(circuits)
                all_paulis.extend(paulis)
                depth_files.append(filepath)

            # Execution order: interleaved depths plus readout references
            sizes = [offsets[d][1] - offsets[d][0] for d in self.depths]
            plan = execution_plan(sizes, self.reference_every)
            reference = {}
            if self.reference_every:
                ref0, ref1, reference_qubits = reference_circuits(all_circuits[0])
                reference = {0: ref0, 1: ref1}
            sequence = []
            positions_done = []
            done = 0
            for entry in plan:
                positions_done.append(done)
                if entry[0] == "circuit":
                    _, d, i = entry
                    sequence.append(all_circuits[offsets[self.depths[d]][0] + i])
                    done += 1
                else:
                    sequence.append(reference[entry[1]])

            total = len(sequence)
            metadata = {
                "circuits_fingerprint": files_fingerprint(depth_files),
                "platform": self.platform.name,
                "backend": self.backend_name,
                "sim_type": self.sim_type,
                "shots_per_circuit": self.shots_per_circuit,
                "depths": list(self.depths),
                "circuits_per_depth": sizes,
                "order": INTERLEAVED_ORDER,
                "reference_every": self.reference_every,
                "executions": total,
            }
            checkpoint = ExecutionCheckpoint(file_prefix)
            checkpoint.load_or_start(metadata)
            self.checkpoint = checkpoint

            if checkpoint.resumed:
                print(f"Resuming the execution in {checkpoint.path}: "
                      f"{checkpoint.done}/{total} circuits already done")
                self.calibration_before = checkpoint.load_calibration("before")
            else:
                self.calibration_before = self._calibrationSnapshot()
                checkpoint.save_calibration("before", self.calibration_before)

            chunk = self.chunk_size or total
            try:
                while checkpoint.done < total:
                    start = checkpoint.done
                    stop = min(start + chunk, total)
                    print(f"Sending circuits [{start}, {stop}) of {total} "
                          f"({len(self.depths)} depths interleaved, "
                          f"{self.shots_per_circuit} shots each)")
                    counts, job_record = self.platform.run(sequence[start:stop],
                                                           self.shots_per_circuit)
                    checkpoint.add_chunk(start, stop, counts, job_record)
            finally:
                self.platform.close()

            if checkpoint.state["status"] != "complete":
                self.calibration_after = self._calibrationSnapshot()
                checkpoint.save_calibration("after", self.calibration_after)
                checkpoint.mark_complete()
            else:
                self.calibration_after = checkpoint.load_calibration("after")

            # Back to depth order
            executed = checkpoint.all_counts()
            depth_counts = {d: [None] * n for d, n in zip(self.depths, sizes)}
            self.execution_positions = {d: [None] * n for d, n in zip(self.depths, sizes)}
            self.reference_counts = []
            for k, (entry, counts) in enumerate(zip(plan, executed)):
                if entry[0] == "circuit":
                    _, d, i = entry
                    depth_counts[self.depths[d]][i] = counts
                    self.execution_positions[self.depths[d]][i] = k
                else:
                    self.reference_counts.append({"position": k, "state": entry[1],
                                                  "counts": counts})

            self.counts_per_depth = {}
            for depth in self.depths:
                start, stop = offsets[depth]
                self.counts_per_depth[depth] = depth_counts[depth]
                depth_result = self._expectationsFromCounts(depth_counts[depth],
                                                            all_paulis[start:stop])
                results_per_depth.append(depth_result)
                valid_depths.append(depth)
                print(f"depth {depth}: mean {statistics.mean(depth_result):.4f}")

            readout = None
            if self.reference_every:
                readout = readout_summary(plan, executed, reference_qubits, positions_done)
                readout["every"] = self.reference_every
                for warning in readout["warnings"]:
                    print(f"[WARNING] {warning}")

            jobs = checkpoint.job_records()

        else:
            readout = None
            self.calibration_before = self._calibrationSnapshot()

            with Progress(
                TextColumn("[bold green]{task.fields[title]}"),
                BarColumn(),
                TextColumn("({task.completed}/{task.total})"),
                TextColumn("{task.fields[result]}"),
                TimeElapsedColumn(),
                transient=False
            ) as progress:

                overall_task = progress.add_task("",
                                                 total=len(self.depths),
                                                 title="Total depths",
                                                 result="")

                for depth in self.depths:

                    circuit_task = progress.add_task(f"{depth}",
                                                    total=self.circuits_per_depth,
                                                    title=f"Circuits of depth {depth}",
                                                    result="")

                    depth_result = []
                    for _ in range(self.circuits_per_depth):
                        result = self._runCircuit(depth)
                        depth_result.append(result)
                        progress.update(circuit_task,
                                        advance=1,
                                        result=f"[dim]Result:[/dim] {result:.4f}")

                    results_per_depth.append(depth_result)
                    valid_depths.append(depth)

                    progress.update(overall_task, advance=1)
                    progress.remove_task(circuit_task)

            self.calibration_after = self._calibrationSnapshot()
            jobs = []

        before = self.calibration_before
        after = self.calibration_after
        changed = (None if before is None or after is None
                   else before["last_update_date"] != after["last_update_date"])
        if changed:
            print(f"[WARNING] The calibration of the backend changed during the execution: "
                  f"{before['last_update_date']} -> {after['last_update_date']}")

        self.execution_info = {
            "platform": self.platform.name,
            "mode": ("prepared_circuits_interleaved" if self.platform.runs_prepared_circuits
                     else "simulation"),
            "depth_order": list(self.depths),
            "order": INTERLEAVED_ORDER if self.platform.runs_prepared_circuits else None,
            "chunk_size": self.chunk_size if self.platform.runs_prepared_circuits else None,
            "readout_references": readout,
            "resumed": None if self.checkpoint is None else self.checkpoint.resumed,
            "jobs": jobs,
            "calibration_before": None if before is None else
                {"time_utc": before["time"], "last_update_date": before["last_update_date"],
                 "source": before.get("source")},
            "calibration_after": None if after is None else
                {"time_utc": after["time"], "last_update_date": after["last_update_date"],
                 "source": after.get("source")},
            "calibration_changed": changed,
        }

        return results_per_depth, valid_depths

