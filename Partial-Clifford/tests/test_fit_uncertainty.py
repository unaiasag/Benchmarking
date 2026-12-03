"""
Fit of the decay and its uncertainty (core/fit.py, plan item 3.1): the
official fit is unchanged, the bounds A <= 1 and p <= 1 are kept and
reported, the goodness of fit is flagged, the bootstrap is reproducible and
scales with the number of circuits, the nonlinear fit is a sensitivity check,
and existing results are reanalyzed without being modified.
"""

import json
import os
import shutil
import statistics
import tempfile
import unittest

import numpy as np
from scipy.optimize import lsq_linear

import helpers  # noqa: F401  (puts Partial-Clifford on sys.path)
from helpers import quiet

DEPTHS = [1, 2, 4, 8, 12, 16]


def synthetic(rng, amplitude, p, circuits, spread=0.07, depths=DEPTHS, second=None):
    """Per-circuit values A p^d (+ an optional second exponential) plus noise."""
    out = []
    for d in depths:
        mean = amplitude * p**d + (0 if second is None else second[0] * second[1]**d)
        out.append(list(mean + spread * rng.standard_normal(circuits)))
    return out


def old_official_r(values, depths, n):
    """The official fit as written before core/fit.py (regression reference)."""
    means = [statistics.mean(v) for v in values]
    sems = [statistics.stdev(v) / np.sqrt(len(v)) for v in values]
    used = []
    for i in sorted(range(len(depths)), key=lambda i: depths[i]):
        if not (means[i] > 0 and means[i] >= 3 * sems[i]):
            break
        used.append(i)
    x = np.array([depths[i] for i in used], dtype=float)
    res = lsq_linear(np.vstack([x, np.ones_like(x)]).T, np.log([means[i] for i in used]),
                     bounds=([-np.inf, -np.inf], [0, 0]))
    return ((4**n - 1) / 4**n) * (1 - np.exp(res.x[0])), np.exp(res.x[1])


class TestOfficialFit(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_official_fit_is_unchanged(self):
        from core.fit import official_fit
        for amplitude, p in ((0.02, 0.92), (0.4, 0.97), (0.05, 0.8)):
            values = synthetic(self.rng, amplitude, p, 500, spread=0.05)
            fit = official_fit(values, DEPTHS, 3)
            r, A = old_official_r(values, DEPTHS, 3)
            self.assertAlmostEqual(fit["mean_infidelity"], r, places=12)
            self.assertAlmostEqual(fit["A_fit"], A, places=12)

    def test_fitModel_uses_it(self):
        from core.experiment import fitModel
        from core.fit import official_fit
        values = synthetic(self.rng, 0.3, 0.9, 300)
        with quiet():
            A, p, r, means, info = fitModel(values, DEPTHS, 2)
        self.assertEqual(r, official_fit(values, DEPTHS, 2)["mean_infidelity"])
        self.assertNotIn("bootstrap", info)
        with quiet():
            info = fitModel(values, DEPTHS, 2, uncertainty=True)[4]
        self.assertIn("sd", info["bootstrap"])
        self.assertIn("weighted", info["nonlinear_fit"])

    def test_bounds_are_kept_and_reported(self):
        from core.fit import official_fit
        # SPAM factor above 1 in the data: A is fixed at 1
        values = [list(1.3 * 0.9**d + 0.01 * self.rng.standard_normal(200)) for d in DEPTHS]
        fit = official_fit(values, DEPTHS, 2)
        self.assertEqual(fit["bounds_active"], ["A <= 1"])
        self.assertAlmostEqual(fit["A_fit"], 1.0)
        self.assertTrue(any("bound active" in w for w in fit["warnings"]))
        # growing means: p is fixed at 1 (r = 0)
        values = [list(0.2 * 1.02**d + 0.01 * self.rng.standard_normal(200)) for d in DEPTHS]
        fit = official_fit(values, DEPTHS, 2)
        self.assertIn("p <= 1", fit["bounds_active"])
        self.assertAlmostEqual(fit["mean_infidelity"], 0.0)
        # an ordinary decay: no bound active
        self.assertEqual(official_fit(synthetic(self.rng, 0.3, 0.9, 300), DEPTHS, 2)["bounds_active"], [])

    def test_goodness_of_fit_flags_a_non_exponential_decay(self):
        from core.fit import official_fit
        good = official_fit(synthetic(self.rng, 0.3, 0.9, 2000, spread=0.05), DEPTHS, 3)
        self.assertFalse(good["goodness_of_fit"]["rejected"])
        self.assertEqual(good["goodness_of_fit"]["dof"], len(DEPTHS) - 2)
        # fast + slow components: not one exponential
        values = synthetic(self.rng, 0.3, 0.6, 2000, spread=0.05, second=(0.3, 0.97))
        bad = official_fit(values, DEPTHS, 3)
        self.assertTrue(bad["goodness_of_fit"]["rejected"])
        self.assertTrue(any("rejected" in w for w in bad["warnings"]))
        # the rejection is only reported: r is still the official one
        self.assertAlmostEqual(bad["mean_infidelity"], old_official_r(values, DEPTHS, 3)[0], places=12)

    def test_two_depths_have_no_goodness_of_fit(self):
        from core.fit import official_fit
        fit = official_fit(synthetic(self.rng, 0.3, 0.9, 500, depths=[1, 2]), [1, 2], 2)
        self.assertIsNone(fit["goodness_of_fit"]["chi2"])


class TestUncertainty(unittest.TestCase):

    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_bootstrap_is_reproducible_and_scales(self):
        from core.fit import fit_with_uncertainty
        small = synthetic(self.rng, 0.3, 0.93, 250)
        large = synthetic(self.rng, 0.3, 0.93, 1000)
        a = fit_with_uncertainty(small, DEPTHS, 3, resamples=400)["bootstrap"]
        b = fit_with_uncertainty(small, DEPTHS, 3, resamples=400)["bootstrap"]
        self.assertEqual(a, b)
        c = fit_with_uncertainty(large, DEPTHS, 3, resamples=400)["bootstrap"]
        # four times the circuits: about half the error
        self.assertGreater(c["sd"] / a["sd"], 0.35)
        self.assertLess(c["sd"] / a["sd"], 0.7)
        self.assertEqual((a["resamples"], a["seed"]), (400, 5))
        self.assertLessEqual(a["interval_95"][0], a["interval_68"][0])

    def test_fraction_below_threshold(self):
        from core.fit import fit_with_uncertainty
        low = fit_with_uncertainty(synthetic(self.rng, 0.3, 0.95, 500), DEPTHS, 3,
                                   resamples=300)["bootstrap"]
        high = fit_with_uncertainty(synthetic(self.rng, 0.3, 0.8, 500), DEPTHS, 3,
                                    resamples=300)["bootstrap"]
        self.assertEqual(low["fraction_below_threshold"], 1.0)    # r ~ 0.05
        self.assertEqual(high["fraction_below_threshold"], 0.0)   # r ~ 0.2

    def test_nonlinear_fit_keeps_the_bounds(self):
        from core.fit import nonlinear_fit, means_sems
        values = [list(1.3 * 0.9**d + 0.01 * self.rng.standard_normal(200)) for d in DEPTHS]
        fit = nonlinear_fit(*means_sems(values), DEPTHS, 2)
        self.assertLessEqual(fit["A"], 1.0)
        self.assertLessEqual(fit["p"], 1.0)

    def test_method_dependence_warning(self):
        from core.fit import official_fit, add_uncertainty
        values = synthetic(self.rng, 0.3, 0.95, 500)
        fit = official_fit(values, DEPTHS, 3)
        fit["mean_infidelity"] = 0.15        # pretend the official r is above 0.1
        add_uncertainty(fit, [[v] for v in values], 3, resamples=50)
        self.assertTrue(any("fit-method dependence" in w for w in fit["warnings"]))


class TestReanalyze(unittest.TestCase):

    def setUp(self):
        from core.fit import official_fit
        self.work = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.work)
        rng = np.random.default_rng(3)
        self.values = synthetic(rng, 0.3, 0.92, 200)
        self.run = os.path.join(self.work, "exp_2026-01-01_00-00")
        os.makedirs(self.run)
        self.results = os.path.join(self.run, "results_x.json")
        with open(self.results, "w") as f:
            json.dump({"format_version": 2, "platform": "qmio", "backend_name": "qmio",
                       "qubits": 3, "results_saved": [[0.5, self.values, DEPTHS]],
                       "fit_per_percent": [official_fit(self.values, DEPTHS, 3)]}, f)
        self.out = os.path.join(self.work, "analysis")

    def test_writes_analysis_and_never_overwrites(self):
        from core.reanalyze import main
        with open(self.results, "rb") as f:
            before = f.read()
        with quiet():
            self.assertEqual(main([self.run, "--output", self.out, "--bootstrap", "100"]), 0)
        with open(os.path.join(self.out, "analysis_exp_2026-01-01_00-00.json")) as f:
            analysis = json.load(f)
        entry = analysis["per_percent"][0]
        self.assertTrue(entry["matches_stored"])
        self.assertIn("sd", entry["fit"]["bootstrap"])
        self.assertIn("goodness_of_fit", entry["fit"])
        with open(self.results, "rb") as f:
            self.assertEqual(f.read(), before)           # the result is untouched
        with quiet():
            self.assertEqual(main([self.run, "--output", self.out]), 1)   # exists: not overwritten

    def test_combined_result_is_resampled_within_batches(self):
        from core.reanalyze import analyze
        folder = os.path.join(self.work, "combined", "exp_ab")
        os.makedirs(folder)
        sizes = [120, 80]
        with open(os.path.join(folder, "results_exp_ab.json"), "w") as f:
            json.dump({"qubits": 3, "platform": "qmio", "backend_name": "qmio",
                       "combined_from": [{"name": "a", "circuits_per_depth": [sizes[0]] * 6},
                                         {"name": "b", "circuits_per_depth": [sizes[1]] * 6}],
                       "fit": {"mean_infidelity": None},
                       "results_saved": [[0.5, self.values, DEPTHS]]}, f)
        analysis = analyze(folder, resamples=50)
        fit = analysis["per_percent"][0]["fit"]
        self.assertIn("batch", fit["bootstrap"]["resampling"])
        self.assertIn("common_p_one_A_per_batch", fit["nonlinear_fit"])
        self.assertEqual(analysis["source"]["combined_from"], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
