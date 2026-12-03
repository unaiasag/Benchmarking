"""
Execution plan of the prepared circuits (core/execution_plan.py):
interleaved depths and readout reference circuits, and how run() uses them
(counts back in depth order, positions, references, drift warnings).
"""

import glob
import hashlib
import json
import os
import pickle
import unittest

from helpers import OfflineIBM, ideal_counts, quiet
from test_execution import ExecutionCase, TOTAL

from qiskit import QuantumCircuit, transpile


def circuit_key(circuit):
    """Identifier of a circuit from its instructions (same for a pickled copy)."""
    text = []
    for inst in circuit.data:
        text.append(inst.operation.name + str([circuit.find_bit(q).index for q in inst.qubits])
                    + str([float(p) for p in inst.operation.params]))
    return hashlib.sha256("|".join(text).encode()).hexdigest()


def fingerprint_counts(circuits, shots):
    """Counts that identify each circuit (to check that nothing is mixed up)."""
    out = []
    for c in circuits:
        if c.name.startswith("readout_reference"):
            out.append(ideal_counts([c], shots)[0])
            continue
        k = int(circuit_key(c)[:8], 16) % (shots + 1)
        n = c.num_clbits
        counts = {}
        if k:
            counts["0" * n] = k
        if shots - k:
            counts["1" * n] = shots - k
        out.append(counts)
    return out


class TestPlanUnits(unittest.TestCase):

    def test_round_robin(self):
        from core.execution_plan import interleaved_order
        self.assertEqual(interleaved_order([2, 2, 2]),
                         [(0, 0), (1, 0), (2, 0), (0, 1), (1, 1), (2, 1)])
        # a depth with fewer circuits drops out
        self.assertEqual(interleaved_order([3, 1]), [(0, 0), (1, 0), (0, 1), (0, 2)])
        self.assertEqual(interleaved_order([]), [])

    def test_every_stretch_is_balanced(self):
        from core.execution_plan import interleaved_order
        sizes = [1000] * 5
        order = interleaved_order(sizes)
        self.assertEqual(sorted(order), sorted((d, i) for d in range(5) for i in range(1000)))
        for start in range(0, 5000, 100):
            depths = [d for d, _ in order[start:start + 100]]
            self.assertEqual([depths.count(d) for d in range(5)], [20] * 5)

    def test_plan_with_references(self):
        from core.execution_plan import execution_plan
        plan = execution_plan([3, 3], reference_every=4)
        kinds = ["R" if e[0] == "reference" else "C" for e in plan]
        self.assertEqual("".join(kinds), "RRCCCCRRCCRR")
        self.assertEqual([e[1] for e in plan if e[0] == "reference"], [0, 1, 0, 1, 0, 1])
        self.assertEqual(execution_plan([2], 0), [("circuit", 0, 0), ("circuit", 0, 1)])
        self.assertEqual(len(execution_plan([1000] * 5, 100)), 5000 + 2 * 51)

    def test_reference_circuits(self):
        from core.execution_plan import reference_circuits, measured_qubits
        from qiskit_ibm_runtime.fake_provider import FakeJakartaV2
        backend = FakeJakartaV2()
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        qc.measure_all()
        tc = transpile(qc, backend, initial_layout=[5, 3], optimization_level=1, seed_transpiler=1)
        qubits = measured_qubits(tc)
        self.assertEqual(sorted(qubits), [3, 5])
        ref0, ref1, q = reference_circuits(tc)
        self.assertEqual(q, qubits)
        for ref in (ref0, ref1):
            self.assertEqual(ref.num_qubits, tc.num_qubits)
            self.assertEqual([r.name for r in ref.cregs], [r.name for r in tc.cregs])
            self.assertEqual(measured_qubits(ref), qubits)
            self.assertTrue(set(ref.count_ops()) <= set(backend.target.operation_names) | {"barrier"})
        self.assertNotIn("x", ref0.count_ops())
        self.assertEqual(ref1.count_ops()["x"], 2)
        self.assertEqual(ideal_counts([ref0], 10)[0], {"00": 10})
        self.assertEqual(ideal_counts([ref1], 10)[0], {"11": 10})

    def test_readout_probabilities_bit_order(self):
        from core.execution_plan import readout_probabilities
        # clbit 0 is the rightmost character: clbit 0 always reads 1, clbit 1 half of the time
        counts = {"01": 50, "11": 50}
        self.assertEqual(readout_probabilities(counts, 1, 2), [1.0, 0.5])
        self.assertEqual(readout_probabilities(counts, 0, 2), [0.0, 0.5])

    def test_readout_summary_and_drift_warning(self):
        from core.execution_plan import execution_plan, readout_summary
        plan = execution_plan([2, 2], reference_every=2)
        counts, done, n = [], [], 0
        drift = iter([{"0": 100}, {"1": 95, "0": 5}, {"0": 80, "1": 20}, {"1": 95, "0": 5},
                      {"0": 99, "1": 1}, {"1": 94, "0": 6}])
        for e in plan:
            done.append(n)
            if e[0] == "reference":
                counts.append(next(drift))
            else:
                counts.append({"0": 100})
                n += 1
        summary = readout_summary(plan, counts, [7], done)
        self.assertEqual(summary["qubits"], [7])
        self.assertEqual([b["circuits_done"] for b in summary["blocks"]], [0, 2, 4])
        self.assertEqual([b["p0_given_0"] for b in summary["blocks"]], [[1.0], [0.8], [0.99]])
        self.assertAlmostEqual(summary["range"]["p0_given_0"][0], 0.2)
        self.assertAlmostEqual(summary["range"]["p1_given_1"][0], 0.01)
        self.assertEqual(len(summary["warnings"]), 1)
        self.assertIn("p0_given_0 of qubit 7", summary["warnings"][0])
        self.assertEqual([b["shots"] for b in summary["blocks"]], [100, 100, 100])
        h = summary["homogeneity"]
        self.assertEqual(h["p0_given_0"][0]["dof"], 2)
        self.assertLess(h["p0_given_0"][0]["p_value"], 1e-6)
        self.assertGreater(h["p1_given_1"][0]["p_value"], 0.5)
        self.assertEqual(summary["alpha"]["tests"], 2)
        json.dumps(summary)

    def test_homogeneity_test(self):
        from core.execution_plan import homogeneity_test
        # 80/100 and 100/100: p = 0.9, chi2 = (10^2 + 10^2) / 9 = 22.2, 1 dof
        t = homogeneity_test([80, 100], [100, 100])
        self.assertAlmostEqual(t["chi2"], 200 / 9)
        self.assertEqual(t["dof"], 1)
        self.assertLess(t["p_value"], 1e-5)
        # identical blocks: chi2 = 0; a single block: no test
        self.assertEqual(homogeneity_test([90, 90, 90], [100, 100, 100])["chi2"], 0.0)
        self.assertIsNone(homogeneity_test([90], [100])["p_value"])
        # every shot correct: p = 1, no variance, compatible
        self.assertEqual(homogeneity_test([100, 100], [100, 100])["p_value"], 1.0)

    def summary_of(self, p0_per_block, p1=0.93, shots=100, qubits=3, rng=None):
        """Summary of reference blocks with the given P(0|0) per block (binomial noise)."""
        import numpy as np
        from core.execution_plan import execution_plan, readout_summary
        rng = rng or np.random.default_rng(0)
        blocks = len(p0_per_block)
        plan = execution_plan([blocks - 1], reference_every=1)
        counts, done, n, b = [], [], 0, 0
        for e in plan:
            done.append(n)
            if e[0] == "reference":
                p = p0_per_block[b] if e[1] == 0 else p1
                good = [int(rng.binomial(shots, p)) for _ in range(qubits)]
                # one bitstring per shot: bit j is correct for the first good[j] shots
                c = {}
                for s in range(shots):
                    bits = "".join(str(e[1]) if s < good[j] else str(1 - e[1])
                                   for j in reversed(range(qubits)))
                    c[bits] = c.get(bits, 0) + 1
                counts.append(c)
                if e[1] == 1:
                    b += 1
            else:
                counts.append({"0" * qubits: shots})
                n += 1
        return readout_summary(plan, counts, list(range(qubits)), done)

    def test_binomial_noise_alone_does_not_warn(self):
        """The old fixed range of 0.03 fired on pure binomial noise; the test does not."""
        import numpy as np
        false_warnings, old_rule = 0, 0
        for seed in range(50):
            summary = self.summary_of([0.9] * 30, rng=np.random.default_rng(seed))
            false_warnings += bool(summary["warnings"])
            old_rule += any(r > 0.03 for key in summary["range"] for r in summary["range"][key])
        self.assertEqual(old_rule, 50)          # the old threshold always fired
        self.assertLessEqual(false_warnings, 3)  # family-wise alpha 0.01 (Bonferroni)

    def test_real_drift_warns(self):
        # P(0|0) goes from 0.93 to 0.80 along the run (as qmio_1q on 26-11)
        summary = self.summary_of([0.93 - 0.13 * i / 29 for i in range(30)])
        self.assertTrue(summary["warnings"])
        self.assertTrue(all("p0_given_0" in w for w in summary["warnings"]))


class TestInterleavedRun(ExecutionCase):

    def test_counts_return_to_their_circuit(self):
        """Every counts dictionary is stored with the circuit that produced it."""
        self.run_experiment(OfflineIBM(counts_fn=fingerprint_counts), chunk_size=7)
        counts = self.load("counts_")
        for entry in counts["counts_per_percent"]:
            folder = os.path.join(self.circuits, f"mu_{entry['percent']!r}")
            for depth, stored in entry["counts_per_depth"].items():
                with open(os.path.join(folder, f"depth_{depth}.pk"), "rb") as f:
                    circuits = pickle.load(f)[3]
                self.assertEqual(stored, fingerprint_counts(circuits, 40))

    def test_positions_and_order(self):
        self.run_experiment()
        entry = self.load("counts_")["counts_per_percent"][0]
        positions = entry["execution_position_per_depth"]
        refs = entry["readout_reference_counts"]
        every = sorted(p for ps in positions.values() for p in ps) + [r["position"] for r in refs]
        self.assertEqual(sorted(every), list(range(TOTAL + 4)))
        # round robin: depth 1, 2, 4, depth 1, 2, 4, ... after the first pair of references
        sequence = sorted((p, d) for d, ps in positions.items() for p in ps)
        self.assertEqual([d for _, d in sequence][:6], ["1", "2", "4", "1", "2", "4"])
        self.assertEqual([r["position"] for r in refs], [0, 1, TOTAL + 2, TOTAL + 3])
        self.assertEqual([r["state"] for r in refs], [0, 1, 0, 1])
        self.assertEqual(refs[1]["counts"], {"11": 40})

    def test_readout_references_in_results(self):
        self.run_experiment()
        results = self.load("results_")
        layout = json.load(open(os.path.join(self.circuits, "mu_1.0", "config.json")))["layout"]
        readout = results["execution_per_percent"][0]["readout_references"]
        self.assertEqual(readout["every"], 100)
        self.assertEqual(sorted(readout["qubits"]), sorted(layout))
        self.assertEqual([b["circuits_done"] for b in readout["blocks"]], [0, TOTAL])
        for b in readout["blocks"]:
            self.assertEqual(b["p0_given_0"], [1.0, 1.0])
            self.assertEqual(b["p1_given_1"], [1.0, 1.0])
        self.assertEqual(readout["warnings"], [])

    def test_references_every_few_circuits(self):
        env = self.run_experiment(reference_every=5, percents=[1.0])
        # 18 circuits: references before circuits 0, 5, 10, 15 and at the end
        self.assertEqual(env.jobs, [TOTAL + 10])
        readout = self.load("results_")["execution_per_percent"][0]["readout_references"]
        self.assertEqual([b["circuits_done"] for b in readout["blocks"]], [0, 5, 10, 15, 18])

    def test_without_references(self):
        env = self.run_experiment(reference_every=0)
        self.assertEqual(env.jobs, [TOTAL, TOTAL])
        results = self.load("results_")
        self.assertIsNone(results["execution_per_percent"][0]["readout_references"])
        entry = self.load("counts_")["counts_per_percent"][0]
        self.assertEqual(entry["readout_reference_counts"], [])
        for percent, res, depths in results["results_saved"]:
            self.assertTrue(all(abs(v - 1.0) < 1e-12 for values in res for v in values))

    def test_readout_drift_is_reported(self):
        calls = {"n": 0}

        def drifting(circuits, shots):
            out = []
            for c in circuits:
                counts = ideal_counts([c], shots)[0]
                if c.name == "readout_reference_0":
                    calls["n"] += 1
                    if calls["n"] == 2:   # the second |00> reference reads 25 % wrong on clbit 0
                        counts = {"00": shots - 10, "01": 10}
                out.append(counts)
            return out

        self.run_experiment(OfflineIBM(counts_fn=drifting), percents=[1.0])
        readout = self.load("results_")["execution_per_percent"][0]["readout_references"]
        self.assertEqual(len(readout["warnings"]), 1)
        self.assertAlmostEqual(readout["range"]["p0_given_0"][0], 0.25)
        self.assertEqual(readout["range"]["p0_given_0"][1], 0.0)

    def test_old_checkpoint_order_is_not_resumed(self):
        """A checkpoint written with another order or references raises an error."""
        from core.execution_checkpoint import ExecutionCheckpoint
        with self.assertRaises(RuntimeError):
            self.run_experiment(OfflineIBM(fail_after_jobs=1), chunk_size=5, percents=[1.0])
        with self.assertRaisesRegex(RuntimeError, "different circuits or settings"):
            self.run_experiment(chunk_size=5, percents=[1.0], reference_every=3)
        state = json.load(open(os.path.join(self.circuits, "mu_1.0", ExecutionCheckpoint.FILENAME)))
        self.assertEqual(state["metadata"]["order"], "round_robin")
        self.assertEqual(state["metadata"]["reference_every"], 100)


if __name__ == "__main__":
    unittest.main()
