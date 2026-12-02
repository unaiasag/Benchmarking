"""
Checkpoint of the execution of the prepared circuits of one percent.

The circuits are executed in chunks, following the execution plan
(interleaved depths plus readout references, see execution_plan.py); the
"start"/"stop" of each chunk are positions in that plan. The counts of every
chunk are written to <percent folder>/execution_checkpoint.json as soon as
they arrive, so an execution interrupted by a time limit (for example the 2 h
of a SLURM job on QMIO) can be resumed by running the same command again:
the chunks already done are not executed again.

Life cycle of the checkpoint file:
    - created when the execution of a percent starts (it stores the
      calibration taken before the execution in a separate pickle);
    - updated after every chunk;
    - "status": "complete" when every circuit has been executed;
    - "saved_in": name of the results file once the results are saved.
      A later execution of the same circuits archives it (renaming it with
      the date) and starts a new one.
"""

import hashlib
import json
import os
import pickle
from datetime import datetime, timezone


def _now():
    return datetime.now(timezone.utc).isoformat()


def files_fingerprint(paths):
    """
    SHA-256 of the contents of some files (the depth_*.pk of a percent), so
    a checkpoint is never resumed with different circuits.
    """
    digest = hashlib.sha256()
    for path in paths:
        digest.update(os.path.basename(path).encode())
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


class ExecutionCheckpoint:

    FILENAME = "execution_checkpoint.json"
    CALIBRATION_BEFORE = "execution_checkpoint_calibration_before.pkl"
    CALIBRATION_AFTER = "execution_checkpoint_calibration_after.pkl"

    def __init__(self, folder):
        self.folder = folder
        self.path = os.path.join(folder, self.FILENAME)
        self.state = None
        self.resumed = False

    def _calibration_path(self, which):
        name = self.CALIBRATION_BEFORE if which == "before" else self.CALIBRATION_AFTER
        return os.path.join(self.folder, name)

    def _archive(self):
        """Rename the checkpoint files of an execution whose results are saved."""
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        for path in (self.path, self._calibration_path("before"), self._calibration_path("after")):
            if os.path.exists(path):
                root, ext = os.path.splitext(path)
                os.replace(path, f"{root}_{stamp}{ext}")

    def load_or_start(self, metadata):
        """
        Resume the checkpoint of these circuits or start a new one.

        Args:
            metadata (dict): Description of the execution (fingerprint of the
                circuits, platform, backend, shots, depths, circuits per
                depth). A checkpoint is resumed only if it matches exactly.

        Returns:
            dict: State of the checkpoint ("chunks" holds what is done)
        """
        if os.path.exists(self.path):
            with open(self.path, "r", encoding="utf-8") as f:
                state = json.load(f)

            if state.get("saved_in"):
                self._archive()
            elif state.get("metadata") != metadata:
                raise RuntimeError(
                    f"{self.path} belongs to an unfinished execution with different "
                    f"circuits or settings (stored: {state.get('metadata')}; now: {metadata}). "
                    f"Move or delete it to start a new execution.")
            else:
                self.state = state
                self.resumed = True
                return self.state

        self.state = {
            "metadata": metadata,
            "status": "running",
            "started_utc": _now(),
            "chunks": [],
            "saved_in": None,
        }
        self.resumed = False
        self.save()
        return self.state

    def save(self):
        """Write the state atomically (a crash never leaves a broken file)."""
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.state, f)
        os.replace(tmp, self.path)

    @property
    def done(self):
        """Number of circuits already executed."""
        return self.state["chunks"][-1]["stop"] if self.state["chunks"] else 0

    def add_chunk(self, start, stop, counts, job_record):
        if start != self.done:
            raise RuntimeError(f"Chunk starts at {start} but {self.done} circuits are done")
        if len(counts) != stop - start:
            raise RuntimeError(f"Chunk [{start}, {stop}) returned {len(counts)} results")
        self.state["chunks"].append({"start": start, "stop": stop,
                                     "counts": counts, "job": job_record})
        self.save()

    def mark_complete(self):
        self.state["status"] = "complete"
        self.state["finished_utc"] = _now()
        self.save()

    def mark_saved(self, results_file):
        self.state["saved_in"] = results_file
        self.save()

    def all_counts(self):
        counts = []
        for chunk in self.state["chunks"]:
            counts.extend(chunk["counts"])
        return counts

    def job_records(self):
        return [dict(chunk["job"], start=chunk["start"], stop=chunk["stop"])
                for chunk in self.state["chunks"]]

    def save_calibration(self, which, snapshot):
        with open(self._calibration_path(which), "wb") as f:
            pickle.dump(snapshot, f)

    def load_calibration(self, which):
        path = self._calibration_path(which)
        if not os.path.exists(path):
            return None
        with open(path, "rb") as f:
            return pickle.load(f)
