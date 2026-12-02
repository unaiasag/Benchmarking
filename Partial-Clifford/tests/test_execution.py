"""
Execution of the prepared circuits ('run'), with the IBM platform in "real"
mode replaced by a mock sampler: one job per percent with the depths
interleaved and readout reference circuits, no early stop, calibration
before/after, counts, chunks, checkpoint and resume, and the folder of each
percent.
"""

import glob
import json
import os
import pickle
import shutil
import tempfile
import unittest

from helpers import OfflineIBM, quiet, seed, random_counts, pauli_eigenvalue

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

KW = dict(user="x", backend="fake_jakarta", qubits=2, depths=[1, 2, 4],
          circuits_per_depth=6, shots_per_circuit=40)
PERCENTS = [1.0, 0.5]
TOTAL = 18   # circuits per percent
EXEC = TOTAL + 4   # plus a pair of readout references at the start and at the end


def prepare_template():
    from core import experiment as U
    seed(61)
    folder = tempfile.mkdtemp()
    experiment = os.path.join(folder, "exp")
    with OfflineIBM(), quiet():
        U.prepareExperiment(sim_type="noiseless", execution_mode="job", output_folder=experiment,
                            percents=PERCENTS, reference_tries=40, calibration_layers=40, **KW)
    return experiment


class ExecutionCase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.template = prepare_template()

    def setUp(self):
        self.work = tempfile.mkdtemp()
        self.circuits = os.path.join(self.work, "exp")
        shutil.copytree(self.template, self.circuits)
        self.out = os.path.join(self.work, "out")
        os.makedirs(self.out)
        self.cwd = os.getcwd()
        os.chdir(self.work)
        os.makedirs("images_results")
        import matplotlib
        matplotlib.use("Agg")

    def tearDown(self):
        os.chdir(self.cwd)

    def run_experiment(self, env=None, execution_mode="job", chunk_size=None, percents=PERCENTS,
                       reference_every=None):
        from core import experiment as U
        env = env or OfflineIBM()
        with env, quiet():
            U.runExperiment(sim_type="real", execution_mode=execution_mode,
                            circuits_folder=self.circuits, output_folder=self.out,
                            percents=percents, chunk_size=chunk_size,
                            reference_every=reference_every, **KW)
        return env

    def load(self, prefix):
        files = sorted(glob.glob(os.path.join(self.out, "*", prefix + "*.json")))
        files = [f for f in files if not f.endswith("_before.json")]
        with open(files[-1]) as f:
            return json.load(f)


class TestSingleJob(ExecutionCase):

    def test_one_job_per_percent_interleaved(self):
        env = self.run_experiment()
        self.assertEqual(env.jobs, [EXEC, EXEC])
        results = self.load("results_")
        for percent, res, depths in results["results_saved"]:
            self.assertEqual(depths, [1, 2, 4])
            for values in res:
                self.assertEqual(len(values), 6)
                self.assertTrue(all(abs(v - 1.0) < 1e-12 for v in values))
        info = results["execution_per_percent"][0]
        self.assertEqual(info["mode"], "prepared_circuits_interleaved")
        self.assertEqual(info["order"], "round_robin")
        self.assertEqual(info["depth_order"], [1, 2, 4])
        self.assertEqual(info["jobs"][0]["start"], 0)
        self.assertEqual(info["jobs"][0]["stop"], EXEC)
        self.assertEqual(info["jobs"][0]["ibm_timestamps"]["finished"], "t2")

    def test_execution_folder(self):
        """Each execution writes its files in <output>/<experiment>_<date>/."""
        self.run_experiment()
        folders = os.listdir(self.out)
        self.assertEqual(len(folders), 1)
        self.assertRegex(folders[0], r"^exp_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}$")
        names = os.listdir(os.path.join(self.out, folders[0]))
        for prefix in ("results_", "counts_", "qubit_properties_", "Fit_curve_"):
            self.assertTrue(any(n.startswith(prefix) for n in names), prefix)
        from core.execution_checkpoint import ExecutionCheckpoint
        state = json.load(open(os.path.join(self.circuits, "mu_1.0", ExecutionCheckpoint.FILENAME)))
        self.assertTrue(state["saved_in"].startswith(folders[0] + os.sep + "results_"))

    def test_show_finds_results_in_execution_folder(self):
        import yaml
        from unittest import mock
        import main
        self.run_experiment()
        results = glob.glob(os.path.join(self.out, "*", "results_*.json"))[0]
        stamp = os.path.basename(results).split("q_")[-1][:-5]
        definition = os.path.join(self.work, "e.yml")
        yaml.safe_dump({"config": {"output_path": self.out},
                        "experiments": [{"params": {"backend": "fake_jakarta", "qubits": 2}}]},
                       open(definition, "w"))
        with mock.patch.object(main.plt if hasattr(main, "plt") else main, "show", create=True), \
                mock.patch("matplotlib.pyplot.show"), quiet():
            main.readAndPlotExperiment(definition, stamp)
        self.assertTrue(glob.glob(os.path.join("images_results", "Fit_curve_*.png")))

    def test_files_and_format_version(self):
        self.run_experiment()
        for prefix in ("results_", "counts_", "qubit_properties_"):
            data = self.load(prefix)
            self.assertEqual(data["format_version"], 2, prefix)
        before = glob.glob(os.path.join(self.out, "*", "qubit_properties_*_before.json"))
        self.assertEqual(len(before), 1)
        self.assertEqual(len(glob.glob(os.path.join(self.out, "*", "qubit_properties_*.pkl"))), 2)
        props = self.load("qubit_properties_")
        layout = json.load(open(os.path.join(self.circuits, "mu_1.0", "config.json")))["layout"]
        self.assertEqual(sorted(q["number"] for q in props["qubit_properties_list"]), sorted(layout))
        results = self.load("results_")
        self.assertEqual(results["platform"], "ibm")
        self.assertEqual(len(results["fit_per_percent"]), 2)

    def test_counts_reproduce_results(self):
        self.run_experiment()
        results = self.load("results_")
        counts = self.load("counts_")
        self.assertEqual(counts["results_file"].split("results_")[0], "")
        for (percent, res, depths), entry in zip(results["results_saved"], counts["counts_per_percent"]):
            self.assertEqual(entry["percent"], percent)
            folder = os.path.join(self.circuits, f"mu_{percent!r}")
            for depth, values in zip(depths, res):
                with open(os.path.join(folder, f"depth_{depth}.pk"), "rb") as f:
                    finals = pickle.load(f)[4]
                for c, pauli, value in zip(entry["counts_per_depth"][str(depth)], finals, values):
                    self.assertEqual(sum(c.values()), 40)
                    mean = sum(pauli_eigenvalue(b, pauli) * n for b, n in c.items()) / 40
                    self.assertAlmostEqual(mean, value)

    def test_no_early_stop(self):
        """A depolarised processor (mean ~ 0) still runs every depth."""
        env = self.run_experiment(OfflineIBM(counts_fn=random_counts))
        results = self.load("results_")
        for percent, res, depths in results["results_saved"]:
            self.assertEqual(depths, [1, 2, 4])
            self.assertEqual([len(v) for v in res], [6, 6, 6])
        fit = results["fit_per_percent"][0]
        self.assertFalse(fit["reliable"])

    def test_calibration_unchanged(self):
        env = self.run_experiment()
        results = self.load("results_")
        self.assertFalse(results["calibration_dates"]["changed"])
        self.assertEqual(env.refreshes, 4)   # before and after each percent

    def test_session_and_recalibration(self):
        # refreshes: 1 before 1.0, 2 after 1.0, 3 before 0.5, 4 after 0.5
        env = self.run_experiment(OfflineIBM(recalibrate_at_refresh=4), execution_mode="session")
        self.assertEqual(env.sessions_closed, 2)
        results = self.load("results_")
        changed = [e["calibration_changed"] for e in results["execution_per_percent"]]
        self.assertEqual(changed, [False, True])
        self.assertTrue(results["calibration_dates"]["changed"])


class TestCheckpoint(ExecutionCase):

    def test_chunks(self):
        env = self.run_experiment(chunk_size=5)
        self.assertEqual(env.jobs, [5, 5, 5, 5, 2] * 2)
        info = self.load("results_")["execution_per_percent"][0]
        self.assertEqual([(j["start"], j["stop"]) for j in info["jobs"]],
                         [(0, 5), (5, 10), (10, 15), (15, 20), (20, 22)])
        self.assertEqual(info["chunk_size"], 5)

    def test_resume_after_interruption(self):
        from core.execution_checkpoint import ExecutionCheckpoint
        with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
            self.run_experiment(OfflineIBM(fail_after_jobs=2), chunk_size=5)
        self.assertEqual(glob.glob(os.path.join(self.out, "*", "results_*")), [])
        path = os.path.join(self.circuits, "mu_1.0", ExecutionCheckpoint.FILENAME)
        state = json.load(open(path))
        self.assertEqual(len(state["chunks"]), 2)
        self.assertEqual(state["status"], "running")

        env = self.run_experiment(chunk_size=5)
        # only the missing chunks: 3 of the first percent and 5 of the second
        self.assertEqual(env.jobs, [5, 5, 2, 5, 5, 5, 5, 2])
        results = self.load("results_")
        self.assertTrue(results["execution_per_percent"][0]["resumed"])
        self.assertFalse(results["execution_per_percent"][1]["resumed"])
        for percent, res, depths in results["results_saved"]:
            self.assertEqual([len(v) for v in res], [6, 6, 6])

        # same counts as an uninterrupted execution
        resumed_counts = self.load("counts_")["counts_per_percent"]
        reference = tempfile.mkdtemp()
        shutil.copytree(self.template, os.path.join(reference, "exp"))
        self.circuits = os.path.join(reference, "exp")
        shutil.rmtree(self.out)
        os.makedirs(self.out)
        self.run_experiment(chunk_size=5)
        self.assertEqual(self.load("counts_")["counts_per_percent"], resumed_counts)

    def test_completed_percent_is_not_executed_again(self):
        with self.assertRaises(RuntimeError):
            # the first percent completes (5 chunks), the second fails at once
            self.run_experiment(OfflineIBM(fail_after_jobs=5), chunk_size=5)
        env = self.run_experiment(chunk_size=5)
        self.assertEqual(env.jobs, [5, 5, 5, 5, 2])

    def test_new_execution_after_saved_results(self):
        from core.execution_checkpoint import ExecutionCheckpoint
        self.run_experiment()
        state = json.load(open(os.path.join(self.circuits, "mu_1.0", ExecutionCheckpoint.FILENAME)))
        self.assertIn("results_", state["saved_in"])
        env = self.run_experiment()
        self.assertEqual(env.jobs, [EXEC, EXEC])
        archived = glob.glob(os.path.join(self.circuits, "mu_1.0", "execution_checkpoint_*.json"))
        self.assertEqual(len(archived), 1)

    def test_changed_circuits_are_not_resumed(self):
        with self.assertRaises(RuntimeError):
            self.run_experiment(OfflineIBM(fail_after_jobs=1), chunk_size=5)
        # modify the circuits of the interrupted percent
        path = os.path.join(self.circuits, "mu_1.0", "depth_1.pk")
        data = pickle.load(open(path, "rb"))
        pickle.dump(data[:3] + (data[3][::-1], data[4][::-1]), open(path, "wb"))
        with self.assertRaisesRegex(RuntimeError, "different circuits or settings"):
            self.run_experiment(chunk_size=5)

    def test_checkpoint_unit(self):
        from core.execution_checkpoint import ExecutionCheckpoint
        folder = tempfile.mkdtemp()
        cp = ExecutionCheckpoint(folder)
        cp.load_or_start({"a": 1})
        self.assertFalse(cp.resumed)
        cp.add_chunk(0, 2, [{"0": 1}, {"1": 1}], {"job_id": "j"})
        with self.assertRaises(RuntimeError):
            cp.add_chunk(5, 6, [{"0": 1}], {})
        with self.assertRaises(RuntimeError):
            cp.add_chunk(2, 4, [{"0": 1}], {})
        self.assertFalse(os.path.exists(cp.path + ".tmp"))
        cp2 = ExecutionCheckpoint(folder)
        cp2.load_or_start({"a": 1})
        self.assertTrue(cp2.resumed)
        self.assertEqual(cp2.done, 2)
        self.assertEqual(cp2.all_counts(), [{"0": 1}, {"1": 1}])
        with self.assertRaises(RuntimeError):
            ExecutionCheckpoint(folder).load_or_start({"a": 2})


class TestPercentFolders(ExecutionCase):

    def test_folder_names(self):
        from core.experiment import percentFolder
        self.assertEqual(sorted(os.listdir(self.circuits)), ["mu_0.5", "mu_1.0"])
        self.assertTrue(percentFolder("x", 0.015).endswith("mu_0.015"))
        self.assertNotEqual(percentFolder("x", 0.01), percentFolder("x", 0.015))

    def test_legacy_folder(self):
        from core.experiment import resolvePercentFolder
        legacy = os.path.join(self.work, "legacy")
        shutil.copytree(os.path.join(self.circuits, "mu_1.0"), legacy)
        with quiet():
            self.assertEqual(resolvePercentFolder(legacy, 1.0), legacy)
        self.circuits = legacy
        self.run_experiment(percents=[1.0])
        with self.assertRaisesRegex(ValueError, "prepared for percent=1.0"):
            self.run_experiment(percents=[0.5])

    def test_missing(self):
        from core.experiment import resolvePercentFolder
        with self.assertRaises(FileNotFoundError):
            resolvePercentFolder(os.path.join(self.work, "nothing"), 0.5)


if __name__ == "__main__":
    unittest.main()
