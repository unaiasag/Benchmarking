"""
Archive of the executed circuits: manifest written by 'run' (SHA-256 of the
circuits, no copy, circuit files read-only) and archive of the run where the
circuits were transpiled (check against the manifest, hard links, SHA256SUMS,
read-only run folder), with the IBM platform in "real" mode replaced by a
mock sampler.
"""

import glob
import json
import os
import pickle
import shutil
import stat
import subprocess
import unittest
from unittest import mock

from helpers import quiet
from test_execution import ExecutionCase


def writable(path):
    return bool(os.stat(path).st_mode & stat.S_IWUSR)


def make_writable(folder):
    for root, dirs, names in os.walk(folder):
        os.chmod(root, os.stat(root).st_mode | stat.S_IWUSR)
        for name in names:
            path = os.path.join(root, name)
            os.chmod(path, os.stat(path).st_mode | stat.S_IWUSR)


class TestCircuitArchive(ExecutionCase):

    def setUp(self):
        super().setUp()
        # read-only folders: give write permission back so they can be removed
        self.addCleanup(lambda: (make_writable(self.work), shutil.rmtree(self.work)))

    def run_folder(self):
        folders = glob.glob(os.path.join(self.out, "*"))
        self.assertEqual(len(folders), 1)
        return folders[0]

    def test_manifest_written_by_run(self):
        from utils.circuit_archive import MANIFEST, file_sha256
        self.run_experiment()
        run = self.run_folder()
        manifest = json.load(open(os.path.join(run, MANIFEST)))
        self.assertEqual(manifest["experiment"], "exp")
        self.assertEqual([e["percent"] for e in manifest["percents"]], [1.0, 0.5])
        for entry in manifest["percents"]:
            folder = os.path.join(self.circuits, entry["subfolder"])
            self.assertEqual(entry["depth_files"], ["depth_1.pk", "depth_2.pk", "depth_4.pk"])
            for name, digest in entry["files"].items():
                path = os.path.join(folder, name)
                self.assertEqual(file_sha256(path), digest)
                self.assertFalse(writable(path), path)
            checkpoint = json.load(open(os.path.join(run, entry["checkpoint_copy"])))
            self.assertEqual(checkpoint["metadata"]["circuits_fingerprint"],
                             entry["circuits_fingerprint"])
            self.assertIn("results_", checkpoint["saved_in"])
        # the circuits are not copied on the machine that executes them
        self.assertFalse(glob.glob(os.path.join(run, "**", "*.pk"), recursive=True))

    def test_same_fingerprint_as_checkpoint(self):
        from utils.circuit_archive import files_fingerprint
        from birb_test.execution_checkpoint import files_fingerprint as reference
        paths = sorted(glob.glob(os.path.join(self.circuits, "mu_1.0", "depth_*.pk")))
        self.assertEqual(files_fingerprint(paths), reference(paths))

    def test_archive_run(self):
        from utils.circuit_archive import archive_run, CHECKSUMS
        self.run_experiment()
        run = self.run_folder()
        how = archive_run(run, circuits_folder=self.circuits)
        self.assertEqual(how, ["link"] * 8)
        for sub in ("mu_1.0", "mu_0.5"):
            for name in ("config.json", "depth_1.pk", "depth_2.pk", "depth_4.pk"):
                archived = os.path.join(run, "circuits", sub, name)
                original = os.path.join(self.circuits, sub, name)
                self.assertTrue(os.path.samefile(archived, original))
        # SHA256SUMS in the format of 'sha256sum -c'
        if shutil.which("sha256sum"):
            check = subprocess.run(["sha256sum", "-c", "--quiet", CHECKSUMS], cwd=run,
                                   capture_output=True, text=True)
            self.assertEqual(check.returncode, 0, check.stdout + check.stderr)
        sums = open(os.path.join(run, CHECKSUMS)).read()
        self.assertIn("./circuits/mu_1.0/depth_4.pk", sums)
        self.assertIn("./circuits_manifest.json", sums)
        for root, dirs, names in os.walk(run):
            self.assertFalse(writable(root), root)
            for name in names:
                self.assertFalse(writable(os.path.join(root, name)), name)
        with self.assertRaises(FileExistsError):
            archive_run(run, circuits_folder=self.circuits)

    def test_copy_when_link_not_possible(self):
        from utils import circuit_archive as A
        self.run_experiment()
        run = self.run_folder()
        with mock.patch("utils.circuit_archive.os.link", side_effect=OSError("cross-device")):
            how = A.archive_run(run, circuits_folder=self.circuits)
        self.assertEqual(how, ["copy"] * 8)
        archived = os.path.join(run, "circuits", "mu_1.0", "depth_2.pk")
        self.assertFalse(os.path.samefile(archived, os.path.join(self.circuits, "mu_1.0", "depth_2.pk")))
        self.assertEqual(A.file_sha256(archived),
                         A.file_sha256(os.path.join(self.circuits, "mu_1.0", "depth_2.pk")))

    def test_different_circuits_are_not_archived(self):
        from utils.circuit_archive import archive_run
        self.run_experiment()
        run = self.run_folder()
        # circuits transpiled again with the same name: not the executed ones
        path = os.path.join(self.circuits, "mu_0.5", "depth_2.pk")
        os.chmod(path, 0o644)
        data = pickle.load(open(path, "rb"))
        pickle.dump(data[:3] + (data[3][::-1], data[4][::-1]), open(path, "wb"))
        with self.assertRaisesRegex(ValueError, "not the executed file"):
            archive_run(run, circuits_folder=self.circuits)
        self.assertFalse(os.path.exists(os.path.join(run, "circuits")))
        self.assertTrue(writable(run))

    def test_default_folder_and_command_line(self):
        from utils import circuit_archive as A
        self.run_experiment()
        run = self.run_folder()
        # default: <circuits_root>/<experiment>, relative to the current folder
        os.chdir(self.work)
        with quiet():
            self.assertEqual(A.main([run]), 1)   # no transpiled_circuits/exp here
            os.makedirs("transpiled_circuits")
            os.rename(self.circuits, os.path.join("transpiled_circuits", "exp"))
            self.assertEqual(A.main([run]), 0)
            self.assertEqual(A.main([run]), 1)   # already archived
            self.assertEqual(A.main([os.path.join(self.work, "nothing")]), 1)
        self.assertTrue(os.path.isdir(os.path.join(run, "circuits", "mu_1.0")))

    def test_manifest_failure_keeps_results(self):
        with mock.patch("utils.utils.write_manifest", side_effect=OSError("disk full")):
            self.run_experiment()
        run = self.run_folder()
        names = os.listdir(run)
        self.assertTrue(any(n.startswith("results_") for n in names))
        self.assertTrue(any(n.startswith("counts_") for n in names))
        self.assertNotIn("circuits_manifest.json", names)


if __name__ == "__main__":
    unittest.main()
