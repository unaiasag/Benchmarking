"""
Archive of the circuits executed in each run, so that they can be reported
and are never lost or overwritten.

Two steps, so that the circuits are not stored twice on the machine that
executes them (QMIO):

1. At the end of 'run' (where the circuits are executed), write_manifest()
   writes into the folder of the execution a small file circuits_manifest.json
   with the SHA-256 of config.json and of every depth_*.pk of each percent and
   the fingerprint stored in the execution checkpoint, plus a copy of each
   checkpoint (raw counts in execution order, jobs, times). The circuit files
   themselves are made read-only where they are, but not copied.

2. Where the circuits were transpiled (the local computer), archive_run()
   checks the local circuits against the manifest and, only if every file is
   identical to the executed one, puts them into <run folder>/circuits/
   (hard links when possible, so no disk space is duplicated; a copy
   otherwise), writes SHA256SUMS of the whole run folder and makes it
   read-only.

Command line, from Partial-Clifford (only the standard library is needed, so
any python3 works):

    python3 -m core.circuit_archive <results folder>/<run> [--circuits-root <circuits folder>]
                                                           [--circuits <experiment folder>]

--circuits-root is the folder with the transpiled experiments (circuits_path
of the YAML, for example platforms/qmio/circuits; default
transpiled_circuits). --circuits is the folder of the experiment itself (the
one with mu_<percent>/ subfolders) when it is not
<circuits root>/<experiment>, for example after renaming it.
"""

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
from datetime import datetime, timezone

MANIFEST = "circuits_manifest.json"
CHECKSUMS = "SHA256SUMS"
CIRCUITS_DIR = "circuits"
CHECKPOINT_COPY = "execution_checkpoint_{}.json"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def files_fingerprint(paths):
    """Same as core.execution_checkpoint.files_fingerprint (kept here so
    that this module needs only the standard library)."""
    digest = hashlib.sha256()
    for path in paths:
        digest.update(os.path.basename(path).encode())
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def _read_only(path):
    mode = os.stat(path).st_mode
    os.chmod(path, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def write_manifest(run_folder, run_name, results_file, circuits_folder, percents, format_version):
    """
    Write circuits_manifest.json in the folder of an execution and make the
    executed circuit files read-only (they are not copied).

    Args:
        run_folder (str): Folder of the execution (<output>/<experiment>_<date>)
        run_name (str): Its name
        results_file (str): Name of the results JSON
        circuits_folder (str): Folder of the experiment (with mu_<percent>/)
        percents (list[tuple]): (percent, folder of its circuits, depths,
            ExecutionCheckpoint) of every executed percent
        format_version (int): FORMAT_VERSION of the code

    Returns:
        str: Path of the manifest
    """
    entries = []
    for percent, folder, depths, checkpoint in percents:
        depth_files = [f"depth_{d}.pk" for d in depths]
        names = ["config.json"] + depth_files
        files = {name: file_sha256(os.path.join(folder, name)) for name in names}
        fingerprint = checkpoint.state["metadata"]["circuits_fingerprint"]
        if files_fingerprint([os.path.join(folder, n) for n in depth_files]) != fingerprint:
            raise RuntimeError(f"The circuits in {folder} changed during the execution")
        copy_name = CHECKPOINT_COPY.format(os.path.basename(os.path.normpath(folder)))
        shutil.copy2(checkpoint.path, os.path.join(run_folder, copy_name))
        for name in names:
            _read_only(os.path.join(folder, name))
        subfolder = os.path.relpath(folder, circuits_folder)
        entries.append({"percent": percent,
                        "subfolder": subfolder,
                        "depth_files": depth_files,
                        "files": files,
                        "circuits_fingerprint": fingerprint,
                        "checkpoint_copy": copy_name})
    manifest = {"format_version": format_version,
                "run": run_name,
                "results_file": results_file,
                "experiment": os.path.basename(os.path.normpath(circuits_folder)),
                "circuits_folder": circuits_folder,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "percents": entries}
    path = os.path.join(run_folder, MANIFEST)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return path


def _place(src, dst):
    """Hard link src at dst (same file, no extra space); copy if not possible."""
    try:
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def write_checksums(folder):
    """SHA256SUMS of every file below folder (format of 'sha256sum -c')."""
    lines = []
    for root, _, names in os.walk(folder):
        for name in names:
            path = os.path.join(root, name)
            rel = os.path.relpath(path, folder)
            if rel == CHECKSUMS:
                continue
            lines.append((rel, file_sha256(path)))
    with open(os.path.join(folder, CHECKSUMS), "w", encoding="utf-8") as f:
        for rel, digest in sorted(lines):
            f.write(f"{digest}  ./{rel}\n")


def make_read_only(folder):
    for root, dirs, names in os.walk(folder, topdown=False):
        for name in names:
            _read_only(os.path.join(root, name))
        _read_only(root)


def archive_run(run_folder, circuits_folder=None, circuits_root="transpiled_circuits"):
    """
    Put the executed circuits of a run into <run folder>/circuits/, after
    checking that they are identical to the executed ones, then write
    SHA256SUMS and make the run folder read-only.

    Args:
        run_folder (str): Folder of the execution, with circuits_manifest.json
        circuits_folder (str): Local folder of the experiment; by default
            <circuits_root>/<experiment of the manifest>
        circuits_root (str): Folder with the transpiled experiments

    Returns:
        list[str]: How each file was placed ("link" or "copy")
    """
    manifest_path = os.path.join(run_folder, MANIFEST)
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"{manifest_path} does not exist (run made before the "
                                f"manifest existed, or not a real execution)")
    destination = os.path.join(run_folder, CIRCUITS_DIR)
    if os.path.exists(destination):
        raise FileExistsError(f"{destination} already exists: the run is already archived")
    with open(manifest_path, encoding="utf-8") as f:
        manifest = json.load(f)
    if circuits_folder is None:
        circuits_folder = os.path.join(circuits_root, manifest["experiment"])

    # Check everything before touching the run folder
    plan = []
    for entry in manifest["percents"]:
        source = os.path.normpath(os.path.join(circuits_folder, entry["subfolder"]))
        for name, expected in entry["files"].items():
            path = os.path.join(source, name)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{path} does not exist: give the folder of the "
                                        f"experiment with --circuits")
            if file_sha256(path) != expected:
                raise ValueError(f"{path} is not the executed file (SHA-256 differs): "
                                 f"nothing archived")
        depth_paths = [os.path.join(source, n) for n in entry["depth_files"]]
        if files_fingerprint(depth_paths) != entry["circuits_fingerprint"]:
            raise ValueError(f"The circuits in {source} do not match the execution fingerprint")
        target = os.path.normpath(os.path.join(destination, entry["subfolder"]))
        if not target.startswith(os.path.normpath(destination)):
            raise ValueError(f"Invalid subfolder in the manifest: {entry['subfolder']}")
        plan.append((source, target, list(entry["files"])))

    how = []
    for source, target, names in plan:
        os.makedirs(target, exist_ok=True)
        for name in names:
            how.append(_place(os.path.join(source, name), os.path.join(target, name)))
            _read_only(os.path.join(source, name))
    write_checksums(run_folder)
    make_read_only(run_folder)
    return how


def main(argv=None):
    parser = argparse.ArgumentParser(description="Archive the executed circuits of a run "
                                                 "in its results folder (see the module docstring)")
    parser.add_argument("run_folder", help="<results folder>/<experiment>_<date>")
    parser.add_argument("--circuits-root", default="transpiled_circuits",
                        help="folder with the transpiled experiments (default transpiled_circuits)")
    parser.add_argument("--circuits", default=None,
                        help="folder of the experiment, if it is not <circuits root>/<experiment>")
    args = parser.parse_args(argv)
    try:
        how = archive_run(args.run_folder, args.circuits, args.circuits_root)
    except (OSError, ValueError) as error:
        print(f"Circuits not archived: {error}", file=sys.stderr)
        return 1
    print(f"Archived {len(how)} files in {os.path.join(args.run_folder, CIRCUITS_DIR)} "
          f"({how.count('link')} hard links, {how.count('copy')} copies); "
          f"{CHECKSUMS} written; the run folder is now read-only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
