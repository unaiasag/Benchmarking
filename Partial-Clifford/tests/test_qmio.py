"""
QMIO platform with FakeQmio and synthetic calibration files (no QPU access).
Skipped if qmiotools is not installed.
"""

import glob
import json
import os
import shutil
import tempfile
import unittest

from helpers import (has_qmiotools, make_cp, qmio_couplers, quiet, seed,
                     write_qmio_calibration, pauli_eigenvalue)

from qiskit import QuantumCircuit


@unittest.skipUnless(has_qmiotools(), "qmiotools is not installed")
class TestCalibrationFiles(unittest.TestCase):

    def test_latest_and_date(self):
        from birb_test.backends_qmio import latest_calibration_file, calibration_date
        folder = tempfile.mkdtemp()
        write_qmio_calibration(folder, "2026_01_01__00_00_00")
        newest = write_qmio_calibration(folder, "2026_03_02__10_20_30")
        write_qmio_calibration(folder, "2025_12_31__23_59_59")
        open(os.path.join(folder, "notes.json"), "w").write("{}")
        self.assertEqual(latest_calibration_file(folder), newest)
        self.assertEqual(calibration_date(newest), "2026-03-02T10:20:30")
        self.assertIsNone(calibration_date("other.json"))

    def test_missing(self):
        from birb_test.backends_qmio import latest_calibration_file
        with self.assertRaises(FileNotFoundError):
            latest_calibration_file(tempfile.mkdtemp())
        with self.assertRaises(FileNotFoundError):
            latest_calibration_file(None)


@unittest.skipUnless(has_qmiotools(), "qmiotools is not installed")
class TestQmioPlatform(unittest.TestCase):

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.file = write_qmio_calibration(self.folder, "2026_01_01__00_00_00", readout_error=0.05)

    def platform(self, sim_type="fake"):
        from birb_test.backends import make_platform
        with quiet():
            return make_platform("qmio", "qmio", sim_type, "job", None,
                                 calibrations_path=self.folder)

    def test_target_from_calibration(self):
        p = self.platform()
        target = p.backend.target
        self.assertEqual(p.backend.num_qubits, 32)
        self.assertEqual(set(target["ecr"].keys()), set(qmio_couplers()))
        data = json.load(open(self.file))
        pair = data["Q2Gates(RB)"]["pair0"]["ECR"]
        self.assertAlmostEqual(target["ecr"][(pair["Control"], pair["Target"])].error,
                               1 - pair["Fidelity(RB)"])
        self.assertAlmostEqual(target["measure"][(0,)].error, 0.05)

    def test_invalid_sim_type(self):
        with self.assertRaises(ValueError):
            self.platform("noiseless")

    def test_bit_order(self):
        """X on qubit 0 must read '01' (Qiskit order: clbit 0 rightmost)."""
        p = self.platform()
        for flipped, expected in ((0, "01"), (1, "10")):
            qc = QuantumCircuit(32, 2)
            qc.x(flipped)
            qc.measure(0, 0)
            qc.measure(1, 1)
            counts, record = p.run([qc], 400)
            self.assertEqual(max(counts[0], key=counts[0].get), expected)
            self.assertEqual(sum(counts[0].values()), 400)
            self.assertEqual(record["calibration_file"], "2026_01_01__00_00_00.json")

    def test_snapshot_and_recalibration(self):
        p = self.platform()
        before = p.calibration_snapshot()
        self.assertEqual(before["source"], self.file)
        self.assertEqual(before["last_update_date"], "2026-01-01T00:00:00")
        self.assertEqual(len(before["qubit_properties"]), 32)
        self.assertAlmostEqual(before["qubit_properties"][3]["readout_error"], 0.05)
        self.assertIsNotNone(before["qubit_properties"][3]["T1"])
        self.assertIn("Qubits", before["raw_calibration"])
        # a new calibration appears during the execution, with a broken coupler
        a, b = qmio_couplers()[0]
        newer = write_qmio_calibration(self.folder, "2026_01_02__08_00_00", broken_couplers=[(a, b)])
        with quiet():
            after = p.calibration_snapshot()
        self.assertEqual(after["source"], newer)
        self.assertNotEqual(after["last_update_date"], before["last_update_date"])
        self.assertEqual(after["target"]["ecr"][(a, b)].error, 1.0)
        self.assertLess(before["target"]["ecr"][(a, b)].error, 1.0)


@unittest.skipUnless(has_qmiotools(), "qmiotools is not installed")
class TestMissingCalibrationData(unittest.TestCase):
    """SX fidelity 0 with working ECR = missing value; T2 = 1e-15 = missing (fake only)."""

    def setUp(self):
        self.folder = tempfile.mkdtemp()
        couplers = qmio_couplers()
        # 'dead': every coupler broken (stored as 1e-10 on the real QPU)
        self.dead = 9
        broken = [c for c in couplers if self.dead in c]
        path = write_qmio_calibration(self.folder, "2026_01_01__00_00_00", broken_couplers=broken)
        data = json.load(open(path))
        keys = list(data["Qubits"])
        self.missing = couplers[0][0]          # has working ECR
        for q in (self.missing, self.dead):
            data["Q1Gates"][keys[q]]["SX"]["Fidelity(RB)"] = 0.0
            data["Q1Gates"][keys[q]]["SX"]["Fidelity error"] = 0.0
        for pair in data["Q2Gates(RB)"].values():
            if pair["ECR"]["Fidelity(RB)"] == 0.0:
                pair["ECR"]["Fidelity(RB)"] = 1e-10
        self.no_t2 = 5
        data["Qubits"][keys[self.no_t2]]["T2 (s)"] = 1e-15
        json.dump(data, open(path, "w"))
        self.data = data

    def platform(self, sim_type):
        from birb_test.backends import make_platform
        with quiet():
            return make_platform("qmio", "qmio", sim_type, "job", None,
                                 calibrations_path=self.folder)

    def test_sx_filled_only_with_working_ecr(self):
        import statistics
        p = self.platform("real")
        target = p.backend.target
        measured = [1 - g["SX"]["Fidelity(RB)"] for g in self.data["Q1Gates"].values()
                    if g["SX"]["Fidelity(RB)"] > 0]
        for name in ("sx", "x"):
            self.assertAlmostEqual(target[name][(self.missing,)].error, statistics.median(measured))
            self.assertEqual(target[name][(self.dead,)].error, 1.0)
        info = p.calibration_info()
        self.assertEqual(info["file"], "2026_01_01__00_00_00.json")
        self.assertEqual(info["missing_data_filled"]["sx"]["qubits"], [self.missing])
        self.assertNotIn("t2_simulator", info["missing_data_filled"])
        snapshot = p.calibration_snapshot()
        self.assertEqual(snapshot["missing_data_filled"]["sx"]["qubits"], [self.missing])
        # the raw copy keeps the original value
        keys = list(snapshot["raw_calibration"]["Qubits"])
        self.assertEqual(snapshot["raw_calibration"]["Q1Gates"][keys[self.missing]]["SX"]["Fidelity(RB)"], 0.0)

    def test_t2_filled_in_simulator_only(self):
        p = self.platform("fake")
        self.assertLess(p.backend.target.qubit_properties[self.no_t2].t2, 1e-9)
        sim_t2 = p._executor.target.qubit_properties[self.no_t2].t2
        t1 = p.backend.target.qubit_properties[self.no_t2].t1
        self.assertGreater(sim_t2, 1e-6)
        self.assertLessEqual(sim_t2, 2 * t1)
        filled = p.calibration_info()["missing_data_filled"]
        self.assertEqual(filled["t2_simulator"]["qubits"], [self.no_t2])
        self.assertEqual(filled["sx"]["qubits"], [self.missing])
        # the simulator keeps |1> on the filled qubit (no full depolarization)
        qc = QuantumCircuit(32, 1)
        qc.x(self.missing)
        qc.measure(self.missing, 0)
        counts, _ = p.run([qc], 1000)
        self.assertGreater(counts[0].get("1", 0), 700)

    def test_nothing_missing(self):
        folder = tempfile.mkdtemp()
        write_qmio_calibration(folder, "2026_01_01__00_00_00")
        from birb_test.backends import make_platform
        with quiet():
            p = make_platform("qmio", "qmio", "real", "job", None, calibrations_path=folder)
        self.assertIsNone(p.calibration_info()["missing_data_filled"])


@unittest.skipUnless(has_qmiotools(), "qmiotools is not installed")
class TestQmioEndToEnd(unittest.TestCase):
    """transpile + run on FakeQmio through utils, as main.py does."""

    @classmethod
    def setUpClass(cls):
        import matplotlib
        matplotlib.use("Agg")
        from utils import utils as U
        seed(71)
        cls.work = tempfile.mkdtemp()
        cls.cal = os.path.join(cls.work, "calibrations")
        os.makedirs(cls.cal)
        a, b = qmio_couplers()[5]
        cls.broken = (a, b)
        write_qmio_calibration(cls.cal, "2026_01_01__00_00_00", broken_couplers=[cls.broken])
        cls.options = {"calibrations_path": cls.cal}
        cls.kw = dict(user=None, sim_type="fake", execution_mode="job", backend="qmio", qubits=3,
                      depths=[1, 2, 4], circuits_per_depth=6, shots_per_circuit=100,
                      platform="qmio", platform_options=cls.options)
        cls.circuits = os.path.join(cls.work, "circ", "exp")
        with quiet():
            U.prepareExperiment(output_folder=cls.circuits, percents=[1.0, 0.4],
                                reference_tries=40, calibration_layers=40, **cls.kw)
        cls.out = os.path.join(cls.work, "out")
        os.makedirs(cls.out)
        cwd = os.getcwd()
        os.chdir(cls.work)
        os.makedirs("images_results")
        try:
            with quiet():
                U.runExperiment(circuits_folder=cls.circuits, output_folder=cls.out,
                                percents=[1.0, 0.4], chunk_size=5, **cls.kw)
        finally:
            os.chdir(cwd)

    def load(self, prefix):
        files = [f for f in sorted(glob.glob(os.path.join(self.out, "*", prefix + "*.json")))
                 if not f.endswith("_before.json")]
        return json.load(open(files[-1]))

    def test_prepared_on_same_good_qubits(self):
        configs = [json.load(open(os.path.join(self.circuits, m, "config.json")))
                   for m in ("mu_1.0", "mu_0.4")]
        self.assertEqual(configs[0]["layout"], configs[1]["layout"])
        # a finite success probability means that the broken coupler is not used
        self.assertGreater(configs[0]["layout_selection"]["log_success_probability"], float("-inf"))
        self.assertEqual(configs[0]["calibration"]["file"], "2026_01_01__00_00_00.json")
        self.assertIn("missing_data_filled", configs[0]["calibration"])

    def test_results(self):
        results = self.load("results_")
        self.assertEqual(results["platform"], "qmio")
        info = results["execution_per_percent"][0]
        self.assertEqual(info["platform"], "qmio")
        self.assertEqual([(j["start"], j["stop"]) for j in info["jobs"]],
                         [(0, 5), (5, 10), (10, 15), (15, 20), (20, 22)])
        self.assertEqual(info["mode"], "prepared_circuits_interleaved")
        readout = info["readout_references"]
        self.assertEqual(len(readout["blocks"]), 2)
        self.assertEqual(len(readout["qubits"]), 3)
        self.assertEqual(info["calibration_before"]["last_update_date"], "2026-01-01T00:00:00")
        self.assertFalse(results["calibration_dates"]["changed"])
        for percent, res, depths in results["results_saved"]:
            self.assertEqual(depths, [1, 2, 4])
            means = [sum(v) / len(v) for v in res]
            # noisy but clearly positive at depth 1, and decaying overall
            self.assertGreater(means[0], 0.3)
            self.assertGreater(means[0], means[-1] - 0.15)

    def test_calibration_files(self):
        raw = glob.glob(os.path.join(self.out, "*", "calibration_*.json"))
        self.assertEqual(len(raw), 2)   # before and after
        data = json.load(open(raw[0]))
        self.assertEqual(data["format_version"], 2)
        self.assertIn("Q2Gates(RB)", data["calibration"])
        self.assertIn("missing_data_filled", data)
        props = self.load("qubit_properties_")
        self.assertTrue(props["source"].endswith("2026_01_01__00_00_00.json"))
        self.assertEqual(len(props["qubit_properties_list"]), 3)

    def test_counts(self):
        counts = self.load("counts_")
        self.assertEqual(counts["platform"], "qmio")
        for entry in counts["counts_per_percent"]:
            for depth in ("1", "2", "4"):
                self.assertEqual(len(entry["counts_per_depth"][depth]), 6)
                for c in entry["counts_per_depth"][depth]:
                    self.assertEqual(sum(c.values()), 100)

    def test_circuit_manifest_and_archive(self):
        import shutil, stat
        from utils.circuit_archive import MANIFEST, archive_run
        run = glob.glob(os.path.join(self.out, "*", MANIFEST))[0]
        manifest = json.load(open(run))
        self.assertEqual([e["subfolder"] for e in manifest["percents"]], ["mu_1.0", "mu_0.4"])
        # archive a copy, so that the other tests keep a writable folder
        work = tempfile.mkdtemp()
        run_copy = shutil.copytree(os.path.dirname(run), os.path.join(work, "run"))
        how = archive_run(run_copy, circuits_folder=self.circuits)
        self.assertEqual(len(how), 8)
        self.assertTrue(os.path.isfile(os.path.join(run_copy, "circuits", "mu_0.4", "depth_4.pk")))
        for root, dirs, names in os.walk(work):
            os.chmod(root, os.stat(root).st_mode | stat.S_IWUSR)
        shutil.rmtree(work)


if __name__ == "__main__":
    unittest.main()
