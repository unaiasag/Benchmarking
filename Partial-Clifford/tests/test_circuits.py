"""
Construction of the benchmark circuits: stabilizer states, Pauli evolution,
measurement, mu-fractions of Clifford circuits, and the transpiled circuits
stored by 'transpile'.
"""

import itertools
import json
import os
import pickle
import tempfile
import unittest
from collections import Counter

from helpers import OfflineIBM, make_cp, quiet, seed, ideal_counts, pauli_eigenvalue

from qiskit import QuantumCircuit
from qiskit.converters import circuit_to_dag
from qiskit.quantum_info import Pauli, Statevector, random_clifford


class TestStabilizerStates(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        seed()
        with OfflineIBM():
            cls.t = make_cp(qubits=3)

    def test_state_is_stabilized(self):
        """P|psi> = |psi> for random signed Paulis."""
        for _ in range(200):
            pauli, circuit = self.t._prepareRandomPauli()
            circuit = circuit.remove_final_measurements(inplace=False)
            circuit.data = [i for i in circuit.data if i.operation.name != "barrier"]
            state = Statevector(circuit)
            self.assertAlmostEqual(state.expectation_value(pauli).real, 1.0, places=9)

    def test_negative_sign(self):
        for label in ["-XYZ", "-ZII", "-IXI"]:
            pauli = Pauli(label)
            for _ in range(20):
                circuit = self.t._randomStabilizerState(pauli)
                circuit.data = [i for i in circuit.data if i.operation.name != "barrier"]
                self.assertAlmostEqual(Statevector(circuit).expectation_value(pauli).real, 1.0, places=9)

    def test_rejects_imaginary_sign(self):
        with self.assertRaises(ValueError):
            self.t._randomStabilizerState(Pauli("iXYZ"))

    def test_uniform_over_valid_states(self):
        """
        For P = -XZ (2 qubits) the valid tensor-product stabilizer states are
        the 2 eigenvalue assignments with l0*l1 = -1; for P = ZI, qubit 1 is
        an eigenstate of Z with +1 and qubit 0 is any of the 6 states. All of
        them must appear with similar frequency (the old code missed some).
        """
        seed(5)
        with OfflineIBM():
            t2 = make_cp(qubits=2)
        for label, expected in [("-XZ", 2), ("ZI", 6)]:
            pauli = Pauli(label)
            states = Counter()
            for _ in range(3000):
                circuit = t2._randomStabilizerState(pauli)
                circuit.data = [i for i in circuit.data if i.operation.name != "barrier"]
                # identify the state by its amplitude vector (rounded)
                amps = tuple(round(complex(a).real, 3) + 1j * round(complex(a).imag, 3)
                             for a in Statevector(circuit).data)
                states[amps] += 1
            self.assertEqual(len(states), expected, f"{label}: {len(states)} distinct states")
            frequencies = [c / 3000 for c in states.values()]
            for f in frequencies:
                self.assertAlmostEqual(f, 1 / expected, delta=0.05)


class TestPauliMeasurement(unittest.TestCase):

    def test_full_circuit_gives_plus_one(self):
        """Ideal execution of complete circuits always measures eigenvalue +1."""
        seed(11)
        with OfflineIBM():
            t = make_cp(qubits=3, percent=0.5)
        for depth in (1, 3):
            for _ in range(10):
                _, _, _, circuit, final_pauli = t._generateCircuit(depth)
                counts = ideal_counts([circuit], 50)[0]
                for bitstring in counts:
                    self.assertEqual(pauli_eigenvalue(bitstring, final_pauli), 1)

    def test_eigenvalue_bit_order(self):
        with OfflineIBM():
            t = make_cp(qubits=3)
        # Qiskit order: the rightmost character is qubit 0
        self.assertEqual(t._getEigenvalue("001", Pauli("IIZ")), -1)
        self.assertEqual(t._getEigenvalue("001", Pauli("ZII")), 1)
        self.assertEqual(t._getEigenvalue("100", Pauli("-ZII")), 1)
        self.assertEqual(t._getEigenvalue("111", Pauli("XYZ")), -1)

    def test_expectations_from_counts(self):
        with OfflineIBM():
            t = make_cp(qubits=2, shots=10)
        evs = t._expectationsFromCounts([{"00": 7, "01": 3}, {"1 1": 10}],
                                        [Pauli("IZ"), Pauli("-ZZ")])
        self.assertAlmostEqual(evs[0], 0.4)
        self.assertAlmostEqual(evs[1], -1.0)
        with self.assertRaises(ValueError):
            t._expectationsFromCounts([{"00": 9}], [Pauli("IZ")])


class TestMuFractions(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        seed(2)
        with OfflineIBM():
            cls.floor = make_cp(qubits=4, percent=0.3)
            cls.ceil = make_cp(qubits=4, percent=0.3, layer_rounding="ceil")
        cls.circuits = [random_clifford(4).to_circuit() for _ in range(30)]

    def _layers(self, circuit):
        return len(list(circuit_to_dag(circuit).layers()))

    def test_number_of_layers(self):
        import math
        for c in self.circuits:
            d = self._layers(c)
            for p in (0.01, 0.1, 0.3, 0.77, 1.0):
                f = self.floor._getPercent(c, p)
                k = self.ceil._getPercent(c, p)
                self.assertEqual(self._layers(f), math.floor(p * d))
                self.assertEqual(self._layers(k), math.ceil(p * d))

    def test_floor_allows_empty_layers(self):
        c = self.circuits[0]
        d = self._layers(c)
        empty = self.floor._getPercent(c, 0.5 / d)
        self.assertEqual(len(empty.data), 0)
        self.assertEqual(empty.num_qubits, 4)

    def test_contiguous_slice_with_fixed_start(self):
        """With u fixed the slice starts at floor(u*(d-dp+1)) and is contiguous."""
        c = self.circuits[1]
        layers = list(circuit_to_dag(c).layers())
        d = len(layers)
        dp = int(0.3 * d)
        for u in (0.0, 0.42, 0.999):
            start = min(d - dp, int(u * (d - dp + 1)))
            portion = self.floor._getPercent(c, 0.3, u=u, layers=layers)
            expected = QuantumCircuit(4)
            for layer in layers[start:start + dp]:
                for node in layer["graph"].op_nodes():
                    expected.append(node.op, [c.find_bit(q).index for q in node.qargs])
            self.assertEqual(portion, expected)
            # same result twice (deterministic given u)
            self.assertEqual(portion, self.floor._getPercent(c, 0.3, u=u, layers=layers))

    def test_random_start_covers_range(self):
        c = self.circuits[2]
        d = self._layers(c)
        dp = int(0.3 * d)
        firsts = set()
        for _ in range(300):
            portion = self.floor._getPercent(c, 0.3)
            firsts.add(portion.data[0].operation.name if portion.data else None)
        self.assertGreater(len(firsts), 1)

    def test_invalid_rounding(self):
        with OfflineIBM(), self.assertRaises(ValueError):
            make_cp(qubits=2, layer_rounding="round")


class TestPreparedCircuits(unittest.TestCase):
    """'transpile' on a fake backend: stored circuits and config.json."""

    @classmethod
    def setUpClass(cls):
        seed(21)
        cls.folder = tempfile.mkdtemp()
        with OfflineIBM():
            cls.t = make_cp(qubits=3, depths=(1, 2, 4), percent=0.4, circuits_per_depth=8,
                            backend="fake_jakarta")
            with quiet():
                cls.t.prepareCircuits(cls.folder)
        with open(os.path.join(cls.folder, "config.json")) as f:
            cls.config = json.load(f)

    def _load(self, depth):
        with open(os.path.join(self.folder, f"depth_{depth}.pk"), "rb") as f:
            return pickle.load(f)

    def test_files_and_format(self):
        for depth in (1, 2, 4):
            initial, stabilizers, cliffords, circuits, finals = self._load(depth)
            self.assertEqual(len(circuits), 8)
            self.assertEqual(len(finals), 8)
            self.assertEqual(len(cliffords[0]), depth)

    def test_circuits_are_correct(self):
        """Ideal simulation of the stored transpiled circuits: eigenvalue +1."""
        for depth in (1, 2, 4):
            _, _, _, circuits, finals = self._load(depth)
            counts = ideal_counts(circuits, 30)
            for c, pauli in zip(counts, finals):
                for bitstring in c:
                    self.assertEqual(pauli_eigenvalue(bitstring, pauli), 1)

    def test_circuits_only_use_layout_qubits(self):
        layout = set(self.config["layout"])
        target = self.t.backend.target
        for depth in (1, 2, 4):
            _, _, _, circuits, _ = self._load(depth)
            for c in circuits:
                used = {c.find_bit(q).index for i in c.data if i.operation.name != "barrier"
                        for q in i.qubits}
                self.assertLessEqual(used, layout)
                for inst in c.data:
                    name = inst.operation.name
                    if name in ("barrier",):
                        continue
                    qargs = tuple(c.find_bit(q).index for q in inst.qubits)
                    self.assertIn(qargs, target[name], f"{name}{qargs} not native")

    def test_measured_metrics_match_circuits(self):
        from birb_test.birb_test import count_2q_gates
        measured = self.config["measured_2q_per_depth"]
        for depth in (1, 2, 4):
            _, _, _, circuits, _ = self._load(depth)
            mean = sum(count_2q_gates(c) for c in circuits) / len(circuits) / depth
            self.assertAlmostEqual(measured[str(depth)]["2q_count_per_layer"], mean, places=9)

    def test_config_contents(self):
        c = self.config
        self.assertEqual(c["format_version"], 2)
        self.assertEqual(c["percent"], 0.4)
        self.assertEqual(c["layer_rounding"], "floor")
        self.assertEqual(len(c["layout"]), 3)
        self.assertIn(c["layout_selection"]["method"], ("best_candidate", "vf2_search"))
        self.assertIn(c["binary_search"]["status"], ("within_tolerance", "closest_side_of_jump"))
        self.assertGreater(c["reference_2q_per_layer"]["2q_count_per_layer"], 0)


if __name__ == "__main__":
    unittest.main()
