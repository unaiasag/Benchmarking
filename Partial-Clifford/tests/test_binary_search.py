"""
Binary search of the adapted percent (_findPercent): plateau bisection,
tolerance, jumps, errors, iteration cap and determinism.

Most tests replace the transpilation by a known metric (stub), so that every
outcome can be checked exactly; the last ones use the real transpilation.
"""

import math
import unittest

from helpers import OfflineIBM, make_cp, quiet, seed


def stub(t, reference, layer_metric):
    """Replace _getDepthCircuit: reference value and metric(percent) of a layer."""
    def fake(method, num_tries, percent, pool=None, seed_transpiler=None):
        if method == "transpile_slice":
            return reference, reference, 0.0, 0.0
        value = layer_metric(percent)
        return value, value, 0.0, 0.0
    t._getDepthCircuit = fake
    return t


class TestSearchLogic(unittest.TestCase):

    def setUp(self):
        seed(3)
        with OfflineIBM():
            self.t = make_cp(qubits=3, percent=0.2, calibration_layers=30)
        self.t.subset = [0, 1, 2]

    def search(self):
        with quiet():
            return self.t._findPercent("quantity", self.t.tolerance)

    def test_within_tolerance(self):
        stub(self.t, 3.0, lambda p: 10 * p)
        percent, reference, layer = self.search()
        self.assertEqual(self.t.search_info["status"], "within_tolerance")
        self.assertLessEqual(abs(10 * percent - 3.0), 0.02 * 3.0)
        self.assertAlmostEqual(layer["Gate quantity"], 10 * percent)
        self.assertEqual(reference["Gate quantity"], 3.0)

    def test_few_iterations(self):
        """Bisection over plateaus: about log2(number of plateaus) evaluations."""
        stub(self.t, 3.0, lambda p: 10 * p)
        self.search()
        info = self.t.search_info
        self.assertLessEqual(info["iterations"], math.ceil(math.log2(info["num_plateaus"])) + 1)

    def test_jump_closest_side(self):
        stub(self.t, 1.4, lambda p: 1.0 if p < 0.5 else 2.0)
        percent, _, layer = self.search()
        info = self.t.search_info
        self.assertEqual(info["status"], "closest_side_of_jump")
        self.assertEqual(layer["Gate quantity"], 1.0)
        self.assertLess(percent, 0.5)
        self.assertEqual(info["jump"]["low_metrics"]["Gate quantity"], 1.0)
        self.assertEqual(info["jump"]["up_metrics"]["Gate quantity"], 2.0)
        # the jump is at the first breakpoint k/d whose plateau lies above 0.5
        self.assertLessEqual(info["jump"]["low_percent"], 0.5)
        self.assertGreaterEqual(info["jump"]["up_percent"], 0.5)

        stub(self.t, 1.7, lambda p: 1.0 if p < 0.5 else 2.0)
        percent, _, layer = self.search()
        self.assertEqual(layer["Gate quantity"], 2.0)
        self.assertGreater(percent, 0.5)

    def test_reference_zero(self):
        stub(self.t, 0.0, lambda p: 10 * p)
        with self.assertRaisesRegex(ValueError, "too small"):
            self.search()

    def test_unreachable_above(self):
        stub(self.t, 50.0, lambda p: 10 * p)
        with self.assertRaisesRegex(ValueError, "above"):
            self.search()

    def test_unreachable_below(self):
        stub(self.t, 0.5, lambda p: 1.0 + p)
        with self.assertRaisesRegex(ValueError, "below"):
            self.search()

    def test_iteration_cap(self):
        self.t.max_search_iterations = 2
        stub(self.t, 3.0, lambda p: 10 * p)
        self.t.tolerance = 1e-9
        with self.assertRaisesRegex(RuntimeError, "did not reach the desired percent"):
            self.search()

    def test_ceil_guard(self):
        self.t.layer_rounding = "ceil"
        stub(self.t, 0.5, lambda p: 1.0 + 10 * p)
        with self.assertRaisesRegex(ValueError, "layer_rounding='ceil'"):
            self.search()

    def test_search_info(self):
        stub(self.t, 3.0, lambda p: 10 * p)
        self.search()
        info = self.t.search_info
        for key in ("metric", "status", "relative_tolerance", "iterations", "max_iterations",
                    "num_plateaus", "reference_tries", "calibration_layers", "reference_sem",
                    "layer_sem", "sem_above_half_tolerance", "relative_difference", "jump"):
            self.assertIn(key, info)
        self.assertEqual(info["relative_tolerance"], 0.02)
        self.assertEqual(info["max_iterations"], 60)


class TestSearchReal(unittest.TestCase):
    """Real transpilation on fake_jakarta, small sets."""

    def make(self):
        with OfflineIBM():
            t = make_cp(qubits=3, percent=0.3, reference_tries=60, calibration_layers=60)
        t.subset = [0, 1, 2]
        return t

    def test_common_random_numbers(self):
        """The same percent on the same fixed set gives identical metrics."""
        seed(4)
        t = self.make()
        from qiskit.quantum_info import random_clifford
        from qiskit.converters import circuit_to_dag
        import random
        pool = []
        for _ in range(40):
            c = random_clifford(3).to_circuit()
            pool.append((c, list(circuit_to_dag(c).layers()), random.random()))
        with quiet():
            a = t._getDepthCircuit("layer", 40, 0.3, pool=pool, seed_transpiler=1234)
            b = t._getDepthCircuit("layer", 40, 0.3, pool=pool, seed_transpiler=1234)
        self.assertEqual(a, b)

    def test_search_is_reproducible(self):
        """
        Given the same fixed set of circuits and the same reference, the
        search gives the same adapted percent (every step uses the same
        circuits, starting layers and transpiler seed). Each new run samples
        new random Cliffords (random_clifford is not seeded by the code), so
        the pool generator is seeded here and the reference is fixed.
        """
        from unittest import mock
        from qiskit.quantum_info import random_clifford as real_random_clifford
        import random as pyrandom
        import birb_test.birb_test_cp as cp

        results = []
        for _ in range(2):
            seed(9)
            rng = pyrandom.Random(5)
            t = self.make()
            real = t._getDepthCircuit

            def depth_circuit(method, num_tries, percent, pool=None, seed_transpiler=None):
                if method == "transpile_slice":
                    return 0.9, 0.9, 0.0, 0.0
                return real(method, num_tries, percent, pool=pool, seed_transpiler=seed_transpiler)

            t._getDepthCircuit = depth_circuit
            with mock.patch.object(cp, "random_clifford",
                                   lambda n, seed=None: real_random_clifford(n, seed=rng.randrange(2**31))), \
                    quiet():
                results.append((t._findPercent("quantity", t.tolerance)[0], t.search_info["iterations"]))
        self.assertEqual(results[0], results[1])

    def test_search_result_is_consistent(self):
        seed(10)
        t = self.make()
        with quiet():
            percent, reference, layer = t._findPercent("quantity", t.tolerance)
        info = t.search_info
        self.assertGreater(percent, 0)
        self.assertLess(percent, 1)
        diff = abs(layer["Gate quantity"] - reference["Gate quantity"])
        if info["status"] == "within_tolerance":
            self.assertLessEqual(diff, 0.02 * reference["Gate quantity"] + 1e-12)
        else:
            self.assertEqual(info["status"], "closest_side_of_jump")


if __name__ == "__main__":
    unittest.main()
