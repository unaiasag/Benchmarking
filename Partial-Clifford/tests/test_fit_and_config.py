"""
Fit (point selection by statistical resolution) and the experiment
definition (YAML) options.
"""

import io
import math
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

from helpers import quiet


def synthetic(means, sd=0.05, n=200, seed_value=0):
    rng = np.random.default_rng(seed_value)
    return [list(rng.normal(m, sd, n)) for m in means]


class TestFit(unittest.TestCase):

    def fit(self, results, depths, n=2):
        from core.experiment import fitModel
        with quiet():
            return fitModel(results, depths, n)

    def test_recovers_exponential(self):
        A, p = 0.9, 0.95
        depths = [1, 5, 10, 20]
        results = [[A * p ** m] * 50 for m in depths]   # exact values, SEM 0
        A_fit, p_fit, r, means, info = self.fit(results, depths)
        self.assertAlmostEqual(A_fit, A, places=9)
        self.assertAlmostEqual(p_fit, p, places=9)
        self.assertAlmostEqual(r, 15 / 16 * (1 - p), places=9)
        self.assertEqual(info["depths_used"], depths)
        self.assertTrue(info["reliable"])

    def test_truncates_at_first_unresolved(self):
        depths = [1, 2, 4, 8]
        results = synthetic([0.8, 0.6, 0.002, 0.3])
        _, _, _, _, info = self.fit(results, depths)
        self.assertEqual(info["depths_used"], [1, 2])
        self.assertEqual(info["depths_excluded"], [4, 8])
        self.assertEqual(info["resolved"], [True, True, False, True])
        self.assertFalse(info["reliable"])

    def test_resolution_threshold(self):
        # SEM = 0.05/sqrt(200) = 0.00354: 3*SEM = 0.0106
        results = [[0.5] * 200, [0.3] * 200, list(np.full(200, 0.012) + np.tile([0.05, -0.05], 100))]
        _, _, _, _, info = self.fit(results, [1, 2, 3])
        self.assertTrue(info["resolved"][2])
        results[2] = list(np.full(200, 0.009) + np.tile([0.05, -0.05], 100))
        _, _, _, _, info = self.fit(results, [1, 2, 3])
        self.assertFalse(info["resolved"][2])

    def test_unsorted_depths(self):
        results = synthetic([0.3, 0.8, 0.05, 0.5])
        _, _, _, means, info = self.fit(results, [8, 1, 16, 4])
        self.assertEqual(info["depths_used"], [1, 4, 8, 16])
        self.assertAlmostEqual(means[0], np.mean(results[0]))   # original order kept

    def test_fewer_than_two_points(self):
        A, p, r, _, info = self.fit(synthetic([0.5, 0.001, 0.3]), [1, 2, 4])
        self.assertTrue(math.isnan(p) and math.isnan(r))
        self.assertFalse(info["reliable"])
        self.assertTrue(any("no fit" in w for w in info["warnings"]))

    def test_negative_mean_is_unresolved(self):
        _, _, _, _, info = self.fit(synthetic([0.5, 0.3, -0.2]), [1, 2, 4])
        self.assertEqual(info["depths_used"], [1, 2])

    def test_decay_warning(self):
        _, _, _, _, info = self.fit(synthetic([0.9, 0.85, 0.8]), [1, 2, 4])
        self.assertTrue(info["reliable"])
        self.assertTrue(any("not sampled enough" in w for w in info["warnings"]))

    def test_needs_two_circuits(self):
        from core.experiment import fitModel
        with self.assertRaisesRegex(ValueError, "at least 2"):
            fitModel([[0.5], [0.4]], [1, 2], 2)

    def test_bounds(self):
        """A <= 1 and p <= 1 (log-linear fit with bounds)."""
        results = [[0.99] * 10, [0.995] * 10, [0.999] * 10]   # increasing: p would be > 1
        A, p, _, _, _ = self.fit(results, [1, 2, 4])
        self.assertLessEqual(p, 1.0)
        self.assertLessEqual(A, 1.0)

    def test_json_serialisable(self):
        import json
        _, _, _, _, info = self.fit(synthetic([0.8, 0.5, 0.2]), [1, 2, 4])
        json.dumps(info)


class TestConfig(unittest.TestCase):

    def test_platform_config(self):
        import main
        self.assertEqual(main.readPlatformConfig({}), ("ibm", {}, None))
        self.assertEqual(main.readPlatformConfig({"platform": "qmio", "qmio_calibrations_path": "/c",
                                                  "chunk_size": 50}),
                         ("qmio", {"calibrations_path": "/c"}, 50))
        with self.assertRaises(ValueError):
            main.readPlatformConfig({"platform": "aws"})
        with self.assertRaises(ValueError):
            main.readPlatformConfig({"chunk_size": 0})

    def test_reference_every_config(self):
        import main
        self.assertIsNone(main.readReferenceEvery({}))
        self.assertEqual(main.readReferenceEvery({"reference_every": 0}), 0)
        self.assertEqual(main.readReferenceEvery({"reference_every": 50}), 50)
        for bad in (-1, 2.5, "10", True):
            with self.assertRaises(ValueError):
                main.readReferenceEvery({"reference_every": bad})

    def write(self, config, params):
        folder = tempfile.mkdtemp()
        os.makedirs(os.path.join(folder, "out"))
        os.makedirs(os.path.join(folder, "circ"))
        config = dict({"simulation_type": "noiseless",
                       "output_path": os.path.join(folder, "out"),
                       "circuits_path": os.path.join(folder, "circ")}, **config)
        base = dict(backend="fake_jakarta", qubits=2, depths=[1, 2], circuits_per_depth=2,
                    shots_per_circuit=10, percents=[0.5])
        base.update(params)
        path = os.path.join(folder, "e.yml")
        with open(path, "w") as f:
            yaml.safe_dump({"config": config, "experiments": [{"name": "t", "params": base}]}, f)
        return path

    def assert_rejected(self, config, params, message):
        import main
        path = self.write(config, params)
        for loader in (main.loadAndPrepareExperiments, main.loadAndRunExperiments):
            with self.subTest(loader=loader.__name__), quiet(), \
                    self.assertRaisesRegex(ValueError, message):
                loader(path)

    def test_validation(self):
        self.assert_rejected({"user": "x"}, {"percents": [0.5, 0.5]}, "repeated")
        self.assert_rejected({"user": "x"}, {"layout": [1]}, "'layout'")
        self.assert_rejected({"user": "x"}, {"same_layout_for_all_percents": "yes"}, "true or false")
        self.assert_rejected({"user": "x"}, {"reference_tries": 1}, "greater than 1")
        self.assert_rejected({"user": "x"}, {"layer_rounding": "round"}, "layer_rounding")
        self.assert_rejected({"simulation_type": "real"}, {}, "config.user")
        self.assert_rejected({"simulation_type": "aer"}, {}, "simulation_type")
        self.assert_rejected({"user": "x", "platform": "other"}, {}, "config.platform")

    def test_options_are_passed(self):
        import main
        path = self.write({"platform": "qmio", "simulation_type": "fake",
                           "qmio_calibrations_path": "/cal", "chunk_size": 7},
                          {"layout": [3, 4], "same_layout_for_all_percents": False,
                           "reference_tries": 11, "calibration_layers": 12})
        with mock.patch.object(main, "prepareExperiment") as prepare, quiet():
            main.loadAndPrepareExperiments(path)
        kwargs = prepare.call_args.kwargs
        self.assertEqual(kwargs["platform"], "qmio")
        self.assertEqual(kwargs["platform_options"], {"calibrations_path": "/cal"})
        self.assertEqual(kwargs["layout"], [3, 4])
        self.assertFalse(kwargs["same_layout_for_all_percents"])
        self.assertEqual((kwargs["reference_tries"], kwargs["calibration_layers"]), (11, 12))
        with mock.patch.object(main, "runExperiment") as run, quiet():
            main.loadAndRunExperiments(path)
        kwargs = run.call_args.kwargs
        self.assertEqual((kwargs["platform"], kwargs["chunk_size"]), ("qmio", 7))


if __name__ == "__main__":
    unittest.main()
