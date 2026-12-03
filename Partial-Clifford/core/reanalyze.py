"""
Official fit and its uncertainty (core/fit.py) for results that already
exist, without touching them and without any new execution: the measured
value of every circuit is in "results_saved" of each results file.

Command line, from Partial-Clifford (only numpy and scipy are needed):

    python -m core.reanalyze <results folder or file> [...] --output <folder>
                             [--bootstrap 2000] [--seed 5]

A results folder is an execution folder (results_*.json) or a combined
result (core/combine_runs.py; its bootstrap is done within each batch).
For every input, <output>/analysis_<name>.json is written with, for every
percent, the official fit, the bounds, the goodness of fit, the bootstrap,
the nonlinear fit and the warnings, plus the r stored in the results file and
whether the recomputed official r matches it. An existing analysis file is
never overwritten.
"""

import argparse
import glob
import hashlib
import json
import math
import os
import sys

from core.fit import fit_with_uncertainty, summary_line, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def results_file(path):
    """The results JSON of a folder (execution or combined), or the file itself."""
    if os.path.isfile(path):
        return path
    files = sorted(glob.glob(os.path.join(path, "results_*.json")))
    if len(files) != 1:
        raise ValueError(f"{path}: expected one results_*.json, found {len(files)}")
    return files[0]


def _split(values, sizes):
    out, start = [], 0
    for size in sizes:
        out.append(values[start:start + size])
        start += size
    if start != len(values):
        raise ValueError("the batch sizes do not add up to the combined circuits")
    return out


def analyze(path, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """
    Official fit with uncertainty of every percent of one result.

    Returns:
        dict: the content of analysis_<name>.json
    """
    file = results_file(path)
    with open(file, encoding="utf-8") as f:
        data = json.load(f)
    if not data.get("results_saved"):
        raise ValueError(f"{file} has no results_saved (per-circuit values)")
    n = data["qubits"]
    combined = data.get("combined_from")
    stored = data.get("fit_per_percent") or []
    if combined:
        stored = [data.get("fit")]
    percents = []
    for i, (percent, values, depths) in enumerate(data["results_saved"]):
        batches = None
        if combined:
            sizes = [s["circuits_per_depth"] for s in combined]
            batches = [_split(values[d], [s[d] for s in sizes]) for d in range(len(depths))]
        fit = fit_with_uncertainty(values, list(depths), n, batches, resamples, seed)
        old = stored[i].get("mean_infidelity") if i < len(stored) and stored[i] else None
        matches = None
        if old is not None:
            new = fit["mean_infidelity"]
            matches = ((math.isnan(old) and math.isnan(new))
                       or math.isclose(old, new, rel_tol=1e-9, abs_tol=1e-12))
        percents.append({"percent": percent, "stored_mean_infidelity": old,
                         "matches_stored": matches, "fit": fit})
    name = os.path.basename(os.path.normpath(path if os.path.isdir(path) else os.path.dirname(file)))
    return {
        "source": {"name": name, "results_file": os.path.normpath(file),
                   "results_sha256": _sha256(file),
                   "format_version": data.get("format_version"),
                   "combined_from": [c["name"] for c in combined] if combined else None},
        "platform": data.get("platform"),
        "backend_name": data.get("backend_name"),
        "qubits": n,
        "per_percent": percents,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Official fit and its uncertainty for existing "
                                                 "results (see the module docstring)")
    parser.add_argument("results", nargs="+", help="execution or combined folders, or results files")
    parser.add_argument("--output", required=True, help="folder for the analysis files")
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    args = parser.parse_args(argv)
    os.makedirs(args.output, exist_ok=True)
    failed = 0
    for path in args.results:
        try:
            analysis = analyze(path, args.bootstrap, args.seed)
            target = os.path.join(args.output, f"analysis_{analysis['source']['name']}.json")
            if os.path.exists(target):
                raise FileExistsError(f"{target} already exists: not overwritten")
            with open(target, "w", encoding="utf-8") as f:
                json.dump(analysis, f, indent=2)
        except (OSError, ValueError, KeyError) as error:
            print(f"{path}: not analyzed: {error}", file=sys.stderr)
            failed += 1
            continue
        for entry in analysis["per_percent"]:
            flag = "" if entry["matches_stored"] in (True, None) else "  (differs from the stored r)"
            print(f"{analysis['source']['name']} mu={entry['percent']}: "
                  f"{summary_line(entry['fit'])}{flag}")
            for w in entry["fit"]["warnings"]:
                print(f"    WARNING: {w}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
