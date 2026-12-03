"""
Combination of batches of the same experiment (core/combine_runs.py): the
combined fit is the official fit of the joined per-circuit values, the
batches must be compatible, nothing is overwritten.
"""

import hashlib
import json
import os
import shutil
import tempfile
import unittest

import numpy as np

import helpers  # noqa: F401  (puts Partial-Clifford on sys.path)
from helpers import quiet

DEPTHS = [1, 2, 4, 8]
LAYOUT = [3, 4, 5]


def synthetic_values(rng, amplitude, p, n_circuits, spread=0.05):
    return [list(amplitude * p**d + spread * rng.standard_normal(n_circuits)) for d in DEPTHS]


def write_run(folder, values, adapted=0.1234, layout=LAYOUT, fingerprint="f1",
              depths=DEPTHS, qubits=3, percent=0.05):
    os.makedirs(os.path.join(folder, "circuits", f"mu_{percent}"))
    results = {
        "format_version": 2, "platform": "qmio", "backend_name": "qmio", "qubits": qubits,
        "shots_per_circuit": 100, "adapted_percent_per_percent": [adapted],
        "measured_2q_per_depth_per_percent": [{str(d): {"2q_count_per_layer": 1.0} for d in depths}],
        "execution_per_percent": [{"readout_references": {"qubits": list(layout)}, "jobs": [
            {"submitted_utc": "2026-01-01T00:00:00", "finished_utc": "2026-01-01T01:00:00"}]}],
        "calibration_dates": None,
        "fit_per_percent": [{"mean_infidelity": 0.05, "A_fit": 0.5, "p_fit": 0.95,
                             "depths_used": depths, "reliable": True}],
        "results_saved": [[percent, values, depths]],
    }
    with open(os.path.join(folder, "results_x.json"), "w") as f:
        json.dump(results, f)
    with open(os.path.join(folder, "circuits", f"mu_{percent}", "config.json"), "w") as f:
        json.dump({"percent": percent, "layout": list(layout)}, f)
    with open(os.path.join(folder, "circuits_manifest.json"), "w") as f:
        json.dump({"percents": [{"percent": percent, "circuits_fingerprint": fingerprint}]}, f)


class TestCombineRuns(unittest.TestCase):

    def setUp(self):
        self.work = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.work)
        self.rng = np.random.default_rng(7)
        self.v1 = synthetic_values(self.rng, 0.5, 0.92, 300)
        self.v2 = synthetic_values(self.rng, 0.6, 0.92, 200)
        self.run1 = os.path.join(self.work, "exp_a")
        self.run2 = os.path.join(self.work, "exp_b")
        write_run(self.run1, self.v1, fingerprint="f1")
        write_run(self.run2, self.v2, fingerprint="f2")
        self.out = os.path.join(self.work, "combined", "exp_ab")

    def combine(self, *runs, **kw):
        from core.combine_runs import combine
        with quiet():
            return combine(list(runs), self.out, resamples=200, **kw)

    def test_combined_fit_is_the_official_fit_of_the_joined_values(self):
        from core.experiment import fitModel
        result = self.combine(self.run1, self.run2)
        joined = [a + b for a, b in zip(self.v1, self.v2)]
        with quiet():
            A, p, r, _, _ = fitModel(joined, DEPTHS, 3)
        self.assertAlmostEqual(result["fit"]["mean_infidelity"], r, places=12)
        self.assertAlmostEqual(result["fit"]["A_fit"], A, places=12)
        self.assertEqual(result["circuits_per_depth"], [500] * len(DEPTHS))
        self.assertEqual(result["results_saved"][0][1], joined)
        written = os.path.join(self.out, "results_exp_ab.json")
        with open(written) as f:
            self.assertEqual(json.load(f)["fit"]["mean_infidelity"], result["fit"]["mean_infidelity"])
        with open(os.path.join(self.run1, "results_x.json"), "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        self.assertEqual(result["combined_from"][0]["results_sha256"], sha)
        self.assertEqual(result["combined_from"][1]["circuits_per_depth"], [200] * len(DEPTHS))

    def test_rule_fit_matches_fitModel(self):
        from core.combine_runs import rule_fit, _means_sems
        from core.experiment import fitModel
        cases = [self.v1, synthetic_values(self.rng, 0.05, 0.6, 100)]   # second one truncates
        for values in cases:
            means, sems = _means_sems(values)
            r, A, used, reliable = rule_fit(means, sems, DEPTHS, 3)
            with quiet():
                A2, _, r2, _, info = fitModel(values, DEPTHS, 3)
            self.assertEqual(used, info["depths_used"])
            self.assertEqual(reliable, info["reliable"])
            if np.isnan(r2):
                self.assertTrue(np.isnan(r))
            else:
                self.assertAlmostEqual(r, r2, places=12)
                self.assertAlmostEqual(A, A2, places=12)

    def test_compatibility_of_two_batches(self):
        result = self.combine(self.run1, self.run2)
        comp = result["compatibility"]
        sigmas = [d["difference_in_sigma"] for d in comp["per_depth"]]
        self.assertAlmostEqual(comp["chi2"], sum(s**2 for s in sigmas), places=9)
        self.assertEqual(comp["dof"], len(DEPTHS))
        self.assertTrue(0 <= comp["p_value"] <= 1)
        # the batches differ in A, not in p: the common-p fit recovers p
        nl = result["nonlinear_fit"]["common_p_one_A_per_batch"]
        self.assertAlmostEqual(nl["r"], (63 / 64) * (1 - 0.92), delta=0.03)
        self.assertEqual(len(nl["A_per_batch"]), 2)

    def test_bootstrap_is_reproducible(self):
        from core.combine_runs import load_run, bootstrap
        runs = [load_run(self.run1), load_run(self.run2)]
        a = bootstrap(runs, 3, resamples=100, seed=3)
        b = bootstrap(runs, 3, resamples=100, seed=3)
        self.assertEqual(a, b)
        self.assertEqual(a["valid_fraction"], 1.0)

    def test_incompatible_batches_are_rejected(self):
        cases = [
            dict(adapted=0.2),                  # another plateau of the binary search
            dict(layout=[3, 4, 6]),             # other qubits
            dict(depths=[1, 2, 4, 16]),         # other depths
            dict(qubits=4),
            dict(fingerprint="f1"),             # the same circuits twice
        ]
        for i, kw in enumerate(cases):
            other = os.path.join(self.work, f"bad_{i}")
            write_run(other, self.v2, **{"fingerprint": "g", **kw})
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                self.combine(self.run1, other)
            self.assertFalse(os.path.exists(self.out))
        with self.assertRaises(ValueError):
            self.combine(self.run1)             # a single batch

    def test_never_overwrites(self):
        os.makedirs(self.out)
        with self.assertRaises(FileExistsError):
            self.combine(self.run1, self.run2)
        self.assertEqual(os.listdir(self.out), [])

    def test_command_line(self):
        from core.combine_runs import main
        with quiet():
            self.assertEqual(main([self.run1, "--output", self.out]), 1)   # needs two batches
            self.assertEqual(main([self.run1, self.run2, "--output", self.out,
                                   "--bootstrap", "50"]), 0)
        self.assertTrue(os.path.isfile(os.path.join(self.out, "results_exp_ab.json")))
        figures = sorted(f for f in os.listdir(self.out) if f.endswith(".png"))
        self.assertEqual(len(figures), 3)
        self.assertIn("Batches_exp_ab.png", figures)
        self.assertTrue(any(f.startswith("Fit_curve_") for f in figures))
        # redraw only the figures of an existing combined result
        for f in figures:
            os.remove(os.path.join(self.out, f))
        with quiet():
            self.assertEqual(main(["--plot", self.out]), 0)
        self.assertEqual(sorted(f for f in os.listdir(self.out) if f.endswith(".png")), figures)

    def test_no_plots(self):
        self.combine(self.run1, self.run2, plots=False)
        self.assertEqual(os.listdir(self.out), ["results_exp_ab.json"])


if __name__ == "__main__":
    unittest.main()
