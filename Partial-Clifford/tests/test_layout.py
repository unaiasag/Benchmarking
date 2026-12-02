"""
Selection of the physical qubits: noise-aware choice among the candidates of
the free transpilation, broken couplers, VF2 fallback, fixed layouts, the
restricted Target and the layout shared by all the percents of an experiment.
"""

import json
import math
import os
import tempfile
import unittest

from helpers import OfflineIBM, make_cp, quiet, seed

from qiskit import QuantumCircuit
from qiskit.transpiler import InstructionProperties


def break_coupler(backend, a, b):
    """Set error 1 on both directions of a coupler of a fake backend."""
    name = "cx" if "cx" in backend.target.operation_names else "ecr"
    for qargs in ((a, b), (b, a)):
        if qargs in backend.target[name]:
            old = backend.target[name][qargs]
            backend.target.update_instruction_properties(
                name, qargs, InstructionProperties(duration=old.duration, error=1.0))
    return name


def scoring_circuits(t, n=10):
    circuits = []
    for c in t._layoutSelectionCircuits(n):
        c.measure_all()
        circuits.append(c)
    return circuits


class TestHelpers(unittest.TestCase):

    def test_restricted_target(self):
        from birb_test.birb_test import restricted_target
        with OfflineIBM():
            t = make_cp(qubits=3, backend="fake_jakarta")
        target = t.backend.target
        sub = restricted_target(target, [0, 1, 2])
        self.assertEqual(set(sub["cx"].keys()), {q for q in target["cx"] if set(q) <= {0, 1, 2}})
        for qargs, props in sub["cx"].items():
            self.assertEqual(props.error, target["cx"][qargs].error)
        self.assertNotIn((5,), sub["sx"])
        self.assertEqual(sub["sx"][(1,)].error, target["sx"][(1,)].error)

    def test_log_success_probability(self):
        from birb_test.birb_test import log_success_probability
        with OfflineIBM():
            t = make_cp(qubits=2, backend="fake_jakarta")
        target = t.backend.target
        qc = QuantumCircuit(7, 1)
        qc.sx(0)
        qc.cx(0, 1)
        qc.measure(1, 0)
        expected = (math.log1p(-target["sx"][(0,)].error) + math.log1p(-target["cx"][(0, 1)].error)
                    + math.log1p(-target["measure"][(1,)].error))
        self.assertAlmostEqual(log_success_probability(qc, target), expected)
        break_coupler(t.backend, 0, 1)
        self.assertEqual(log_success_probability(qc, t.backend.target), -math.inf)


class TestSelection(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        seed(31)
        with OfflineIBM():
            cls.t = make_cp(qubits=4, backend="fake_guadalupe")
        with quiet():
            cls.layout = cls.t._selectTranspileLayout(circuits=cls.t._layoutSelectionCircuits(60))
        cls.selection = cls.t.layout_selection

    def test_connected_and_best(self):
        from birb_test.birb_test import is_connected_subset
        self.assertEqual(len(self.layout), 4)
        self.assertTrue(is_connected_subset(self.t.backend, self.layout))
        self.assertEqual(self.selection["method"], "best_candidate")
        scores = [c["log_success_probability"] for c in self.selection["candidates"]]
        self.assertEqual(self.selection["log_success_probability"], max(scores))
        self.assertGreater(self.selection["log_success_probability"], -math.inf)

    def test_avoids_broken_coupler(self):
        seed(32)
        with OfflineIBM():
            t = make_cp(qubits=4, backend="fake_guadalupe")
        # break every coupler inside the previously best layout
        for a in self.layout:
            for b in self.layout:
                if a < b:
                    break_coupler(t.backend, a, b)
        with quiet():
            layout = t._selectTranspileLayout(circuits=t._layoutSelectionCircuits(60))
        self.assertGreater(t.layout_selection["log_success_probability"], -math.inf)
        self.assertNotEqual(sorted(layout), sorted(self.layout))

    def test_vf2_fallback(self):
        seed(33)
        with OfflineIBM():
            t = make_cp(qubits=4, backend="fake_guadalupe")
        t.layout_selection = {}   # normally filled by _selectTranspileLayout before the fallback
        with quiet():
            layout = t._vf2SearchLayout(scoring_circuits(t))
        from birb_test.birb_test import is_connected_subset
        self.assertTrue(is_connected_subset(t.backend, layout))
        self.assertEqual(t.layout_selection["method"], "vf2_search")
        self.assertGreater(t.layout_selection["log_success_probability"], -math.inf)

    def test_error_when_everything_is_broken(self):
        seed(34)
        with OfflineIBM():
            t = make_cp(qubits=3, backend="fake_jakarta")
        for (a, b) in list(t.backend.target["cx"].keys()):
            break_coupler(t.backend, a, b)
        with quiet(), self.assertRaises(RuntimeError):
            t._selectTranspileLayout(circuits=t._layoutSelectionCircuits(20))


class TestFixedLayout(unittest.TestCase):

    def setUp(self):
        seed(41)
        with OfflineIBM():
            self.t = make_cp(qubits=3, backend="fake_jakarta")

    def test_valid(self):
        with quiet():
            layout = self.t._useFixedLayout([0, 1, 2], "test")
        self.assertEqual(layout, [0, 1, 2])
        self.assertEqual(self.t.layout_selection["method"], "fixed")
        self.assertEqual(self.t.layout_selection["source"], "test")
        self.assertGreater(self.t.layout_selection["log_success_probability"], -math.inf)

    def test_invalid(self):
        for layout, message in [([0, 1], "distinct"), ([0, 0, 1], "distinct"),
                                ([0, 1, 9], "outside"), ([0, 2, 4], "not connected")]:
            with self.subTest(layout=layout), quiet(), self.assertRaisesRegex(ValueError, message):
                self.t._useFixedLayout(layout)

    def test_broken_coupler(self):
        break_coupler(self.t.backend, 0, 1)
        with quiet(), self.assertRaisesRegex(ValueError, "error 1"):
            self.t._useFixedLayout([0, 1, 2])


class TestSharedLayout(unittest.TestCase):
    """prepareExperiment: every percent of an experiment on the same qubits."""

    def prepare(self, folder=None, percents=(1.0, 0.4), **kwargs):
        from utils import utils as U
        folder = folder or tempfile.mkdtemp()
        with OfflineIBM(), quiet():
            U.prepareExperiment(user="x", sim_type="noiseless", execution_mode="job",
                                output_folder=folder, backend="fake_jakarta", qubits=3,
                                depths=[1, 2], circuits_per_depth=4, shots_per_circuit=20,
                                percents=list(percents), reference_tries=40, calibration_layers=40,
                                **kwargs)
        self.folder = folder
        configs = {}
        for name in os.listdir(folder):
            with open(os.path.join(folder, name, "config.json")) as f:
                configs[name] = json.load(f)
        return configs

    def test_same_layout(self):
        seed(51)
        c = self.prepare()
        self.assertEqual(c["mu_1.0"]["layout"], c["mu_0.4"]["layout"])
        self.assertNotEqual(c["mu_1.0"]["layout_selection"]["method"], "fixed")
        self.assertEqual(c["mu_0.4"]["layout_selection"]["method"], "fixed")
        self.assertIn("percent=1.0", c["mu_0.4"]["layout_selection"]["source"])

    def test_layout_from_definition(self):
        seed(52)
        c = self.prepare(layout=[4, 5, 6])
        for name in ("mu_1.0", "mu_0.4"):
            self.assertEqual(c[name]["layout"], [4, 5, 6])
            self.assertEqual(c[name]["layout_selection"]["source"], "given in the experiment definition")

    def test_resume_preparation(self):
        """A second 'transpile' skips the percents already prepared and reuses their qubits."""
        seed(54)
        first = self.prepare(percents=(1.0,))
        folder = self.folder
        stamp = os.path.getmtime(os.path.join(folder, "mu_1.0", "depth_1.pk"))
        c = self.prepare(folder=folder)
        self.assertEqual(os.path.getmtime(os.path.join(folder, "mu_1.0", "depth_1.pk")), stamp)
        self.assertEqual(c["mu_0.4"]["layout"], first["mu_1.0"]["layout"])
        self.assertIn("percent=1.0", c["mu_0.4"]["layout_selection"]["source"])
        # different settings: prepared again
        from utils.utils import preparedPercent
        self.assertIsNone(preparedPercent(os.path.join(folder, "mu_1.0"), 1.0, 3, [1, 2], 5))
        self.assertIsNone(preparedPercent(os.path.join(folder, "mu_1.0"), 1.0, 3, [1, 2, 4], 4))
        self.assertIsNotNone(preparedPercent(os.path.join(folder, "mu_1.0"), 1.0, 3, [1, 2], 4))

    def test_independent_layouts(self):
        seed(53)
        c = self.prepare(same_layout_for_all_percents=False)
        for name in ("mu_1.0", "mu_0.4"):
            self.assertNotEqual(c[name]["layout_selection"]["method"], "fixed")


if __name__ == "__main__":
    unittest.main()
