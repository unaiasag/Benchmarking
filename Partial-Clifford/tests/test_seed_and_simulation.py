"""
Seed of an experiment (reproducible circuits, stored in config.json,
independent streams), IBM simulation of the prepared circuits ("fake" and
"noiseless" with Aer, no IBM account; "aer" removed), gates that do not
change the measured probabilities are kept by the transpiler, and the error
messages of main.py.
"""

import glob
import json
import os
import pickle
import shutil
import tempfile
import unittest

import yaml

from helpers import quiet

KW = dict(user=None, backend="fake_jakarta", qubits=2, depths=[1, 2],
          circuits_per_depth=4, shots_per_circuit=50, reference_tries=40, calibration_layers=40)


def prepare(folder, percents=(0.5,), seed=None, sim_type="noiseless", **kw):
    from core import experiment as U
    args = dict(KW, **kw)
    with quiet():
        U.prepareExperiment(sim_type=sim_type, execution_mode="job", output_folder=folder,
                            percents=list(percents), seed=seed, **args)


def circuits_of(folder, percent=0.5, depth=2):
    from core.experiment import percentFolder
    with open(os.path.join(percentFolder(folder, percent), f"depth_{depth}.pk"), "rb") as f:
        initial, _, _, transpiled, final = pickle.load(f)
    return [str(p) for p in initial], [str(p) for p in final], [str(c) for c in transpiled]


def config_of(folder, percent=0.5):
    from core.experiment import percentFolder
    with open(os.path.join(percentFolder(folder, percent), "config.json")) as f:
        return json.load(f)


class TestSeed(unittest.TestCase):

    def setUp(self):
        self.work = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.work)

    def test_same_seed_same_circuits(self):
        a, b, c = (os.path.join(self.work, n) for n in "abc")
        prepare(a, seed=11)
        prepare(b, seed=11)
        prepare(c, seed=12)
        self.assertEqual(circuits_of(a), circuits_of(b))
        self.assertNotEqual(circuits_of(a), circuits_of(c))
        config = config_of(a)
        self.assertEqual((config["seed"], config["seed_source"]), (11, "given"))
        self.assertEqual(config["adapted_percent"], config_of(b)["adapted_percent"])
        self.assertEqual(config["transpiler_seed"], config_of(b)["transpiler_seed"])

    def test_generated_seed_is_stored_and_reproduces(self):
        a, b = os.path.join(self.work, "a"), os.path.join(self.work, "b")
        prepare(a)
        config = config_of(a)
        self.assertEqual(config["seed_source"], "generated")
        prepare(b, seed=config["seed"])
        self.assertEqual(circuits_of(a), circuits_of(b))

    def test_percents_and_fixed_layout_get_their_own_streams(self):
        a, b = os.path.join(self.work, "a"), os.path.join(self.work, "b")
        prepare(a, percents=(0.5, 1.0), seed=5)
        # the two percents of one experiment do not share their random draws
        self.assertNotEqual(circuits_of(a, 0.5, 1)[0], circuits_of(a, 1.0, 1)[0])
        # giving the selected layout by hand does not change the circuits
        prepare(b, seed=5, layout=config_of(a)["layout"])
        self.assertEqual(circuits_of(a), circuits_of(b))

    def test_prepared_folder_with_another_seed_is_not_reused(self):
        a = os.path.join(self.work, "a")
        prepare(a, seed=1)
        prepare(a, seed=1)                       # same seed: skipped, as before
        with self.assertRaisesRegex(ValueError, "seed 1, not with seed 2"):
            prepare(a, seed=2)

    def test_invalid_seed(self):
        from helpers import make_cp
        for bad in (-1, 1.5, "3", True):
            with self.subTest(seed=bad), self.assertRaises(ValueError):
                make_cp(seed=bad)


class TestSimulation(unittest.TestCase):

    def setUp(self):
        self.work = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.work)

    def run_experiment(self, sim_type):
        from core import experiment as U
        circuits = os.path.join(self.work, f"circ_{sim_type}", "exp")
        out = os.path.join(self.work, f"out_{sim_type}")
        os.makedirs(out)
        prepare(circuits, percents=(1.0,), seed=3, sim_type=sim_type)
        with quiet():
            U.runExperiment(None, sim_type, "job", circuits, out, "fake_jakarta", 2, [1, 2],
                            4, 50, [1.0], show=False)
        results = glob.glob(os.path.join(out, "*", "results_*.json"))
        self.assertEqual(len(results), 1)
        with open(results[0]) as f:
            return json.load(f)

    def test_noiseless_runs_the_prepared_circuits(self):
        data = self.run_experiment("noiseless")
        execution = data["execution_per_percent"][0]
        self.assertEqual(execution["mode"], "prepared_circuits_interleaved")
        self.assertIsNotNone(execution["readout_references"])
        # ideal simulation: every circuit has expected value 1
        for values in data["results_saved"][0][1]:
            self.assertEqual(values, [1.0] * len(values))

    def test_fake_has_noise(self):
        data = self.run_experiment("fake")
        means = data["fit_per_percent"][0]["mean_per_depth"]
        self.assertTrue(all(0 < m < 1 for m in means), means)

    def test_simulation_needs_no_account_and_aer_is_rejected(self):
        from platforms.ibm.platform import IBMPlatform
        p = IBMPlatform("fake_jakarta", "noiseless", "job", None)
        self.assertIsNone(p.sampler)
        with self.assertRaisesRegex(ValueError, "aer"):
            IBMPlatform("fake_jakarta", "aer", "job", None)


class TestNoGateRemoval(unittest.TestCase):

    def test_passes_before_measure_remove_nothing(self):
        """RemoveDiagonalGatesBeforeMeasure (level 3) must not remove gates."""
        from helpers import make_cp
        t = make_cp(qubits=3, percent=0.3, seed=9)
        with quiet():
            t.subset = t._selectTranspileLayout()
        pm = t._buildPassManager(t.subset)
        removed = []

        def callback(pass_, dag, **kw):
            ops = sum(dag.count_ops().values())
            if type(pass_).__name__ == "RemoveDiagonalGatesBeforeMeasure" and ops != state["ops"]:
                removed.append(state["ops"] - ops)
            state["ops"] = ops

        for depth in (1, 3):
            for _ in range(30):
                circuit = t._generateCircuit(depth)[3]
                state = {"ops": sum(circuit.count_ops().values())}
                pm.run(circuit, callback=callback)
        self.assertEqual(removed, [])


class TestMainErrors(unittest.TestCase):

    def setUp(self):
        self.work = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.work)

    def write(self, text):
        path = os.path.join(self.work, "e.yml")
        with open(path, "w") as f:
            f.write(text)
        return path

    def test_unreadable_definition_stops(self):
        import main
        for loader in (main.loadAndPrepareExperiments, main.loadAndRunExperiments):
            with self.subTest(loader=loader.__name__):
                with self.assertRaisesRegex(ValueError, "Could not read the experiment definition"):
                    loader(self.write("config: [unclosed\n"))
                with self.assertRaisesRegex(ValueError, "Could not read the experiment definition"):
                    loader(os.path.join(self.work, "missing.yml"))
                with self.assertRaisesRegex(ValueError, "'config' section"):
                    loader(self.write("experiments: []\n"))

    def test_missing_folder_names_the_right_key(self):
        import main
        out = os.path.join(self.work, "out")
        os.makedirs(out)
        path = self.write(yaml.safe_dump({"config": {
            "simulation_type": "noiseless", "output_path": out,
            "circuits_path": os.path.join(self.work, "nope")}, "experiments": []}))
        for loader in (main.loadAndPrepareExperiments, main.loadAndRunExperiments):
            with self.subTest(loader=loader.__name__), \
                    self.assertRaisesRegex(ValueError, "'config.circuits_path' = .*nope"):
                loader(path)

    def test_simulation_type_is_checked(self):
        import main
        with self.assertRaisesRegex(ValueError, "simulation_type"):
            main.readUserAndSimulation({"simulation_type": "aer"}, "ibm")
        with self.assertRaisesRegex(ValueError, "simulation_type"):
            main.readUserAndSimulation({"simulation_type": "noiseless"}, "qmio")
        with self.assertRaisesRegex(ValueError, "config.user"):
            main.readUserAndSimulation({"simulation_type": "real"}, "ibm")
        self.assertEqual(main.readUserAndSimulation({"simulation_type": "fake"}, "ibm"),
                         (None, "fake"))


if __name__ == "__main__":
    unittest.main()
