"""
Combine several executions (batches) of the same PCRB experiment into one
result, without touching the executions.

A batch is an execution folder written by 'run' (<output_path>/<name>_<date>/).
Batches can be combined when they measure the same thing: same platform,
backend, number of qubits, shots, percent, adapted percent (the same plateau
of the binary search), depths and layout, but with different random circuits.
Each results_*.json already stores the expected value of every circuit
("results_saved", computed by the benchmark code), so combining is joining
those lists depth by depth and applying the official fit (fitModel: the same
point-selection rule as any execution).

Also reported, to judge the combination:
    - the fit of each batch (as stored in its results file);
    - compatibility of the batches: at every depth, chi2 of the batch means
      around their weighted mean (for two batches, the sum of the squared
      differences in sigma), with its p-value;
    - bootstrap of the official rule, resampling circuits with replacement
      within each batch and depth (so every batch keeps its size);
    - weighted nonlinear fit A*p^d over all depths, and the same with a
      common p and one A per batch (the batches may differ in SPAM, e.g. a
      readout calibrated on another day, without differing in p).

Command line, from Partial-Clifford:

    python -m core.combine_runs <run folder> <run folder> [...] --output <new folder>
                                [--percent P] [--bootstrap 4000] [--seed 5] [--no-plots]
    python -m core.combine_runs --plot <combined folder>     # redraw the figures

The output folder must not exist (nothing is overwritten). It receives
results_<folder name>.json with the combined per-circuit values (same
"results_saved" format as an execution), the fit and the checks above, and
the list of source executions with the SHA-256 of their results files; and
the figures (see plot()).
"""

import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np
from scipy.optimize import curve_fit, lsq_linear
from scipy.stats import chi2 as chi2_distribution

from core.benchmark import FORMAT_VERSION

# Reference values of QuSquare for the probabilities reported by the bootstrap
R_THRESHOLD = 0.1
R_WINDOW = 0.01


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _infidelity(p, n):
    return ((4**n - 1) / 4**n) * (1 - p)


def load_run(run_folder, percent=None):
    """
    Read one execution folder.

    Args:
        run_folder (str): Execution folder with exactly one results_*.json
        percent (float | None): Percent to take; None if the run has one

    Returns:
        dict: metadata of the run and its per-circuit values for that percent
    """
    files = sorted(glob.glob(os.path.join(run_folder, "results_*.json")))
    if len(files) != 1:
        raise ValueError(f"{run_folder}: expected one results_*.json, found {len(files)}")
    results_file = files[0]
    with open(results_file, encoding="utf-8") as f:
        data = json.load(f)
    saved = data.get("results_saved") or []
    percents = [item[0] for item in saved]
    if percent is None:
        if len(percents) != 1:
            raise ValueError(f"{run_folder}: it has percents {percents}: choose one with --percent")
        index = 0
    else:
        matches = [i for i, p in enumerate(percents) if np.isclose(p, percent)]
        if not matches:
            raise ValueError(f"{run_folder}: percent {percent} not found (it has {percents})")
        index = matches[0]
    pct, values, depths = saved[index]

    def per_percent(key):
        value = data.get(key)
        return value[index] if isinstance(value, list) and len(value) > index else None

    # Layout: config.json of the archived circuits; otherwise the measured
    # qubits of the readout references (same qubits, maybe another order)
    layout = None
    configs = sorted(glob.glob(os.path.join(run_folder, "circuits", "*", "config.json")))
    for config_file in configs:
        with open(config_file, encoding="utf-8") as f:
            config = json.load(f)
        if np.isclose(config.get("percent", np.nan), pct):
            layout = config.get("layout")
    execution = per_percent("execution_per_percent") or {}
    references = execution.get("readout_references") or {}
    measured = references.get("qubits")

    fingerprint = None
    manifest_file = os.path.join(run_folder, "circuits_manifest.json")
    if os.path.isfile(manifest_file):
        with open(manifest_file, encoding="utf-8") as f:
            manifest = json.load(f)
        for entry in manifest.get("percents", []):
            if np.isclose(entry.get("percent", np.nan), pct):
                fingerprint = entry.get("circuits_fingerprint")

    fit = per_percent("fit_per_percent") or {}
    jobs = execution.get("jobs") or []
    return {
        "folder": os.path.normpath(run_folder),
        "name": os.path.basename(os.path.normpath(run_folder)),
        "results_file": os.path.basename(results_file),
        "results_sha256": _sha256(results_file),
        "platform": data.get("platform"),
        "backend_name": data.get("backend_name"),
        "qubits": data.get("qubits"),
        "shots_per_circuit": data.get("shots_per_circuit"),
        "percent": pct,
        "adapted_percent": per_percent("adapted_percent_per_percent"),
        "measured_2q_per_depth": per_percent("measured_2q_per_depth_per_percent"),
        "depths": list(depths),
        "values": [list(v) for v in values],
        "layout": layout,
        "measured_qubits": measured,
        "circuits_fingerprint": fingerprint,
        "calibration_dates": data.get("calibration_dates"),
        "first_job_utc": jobs[0].get("submitted_utc") if jobs else None,
        "last_job_utc": jobs[-1].get("finished_utc") if jobs else None,
        "fit": {k: fit.get(k) for k in ("mean_infidelity", "A_fit", "p_fit", "depths_used", "reliable")},
    }


def check_compatible(runs):
    """Raise ValueError if the runs do not measure the same thing."""
    if len(runs) < 2:
        raise ValueError("give at least two executions to combine")
    first = runs[0]
    for key in ("platform", "backend_name", "qubits", "shots_per_circuit", "depths"):
        for run in runs[1:]:
            if run[key] != first[key]:
                raise ValueError(f"{run['name']} has {key} = {run[key]}, {first['name']} has {first[key]}")
    for run in runs[1:]:
        if not np.isclose(run["percent"], first["percent"]):
            raise ValueError(f"{run['name']} has percent {run['percent']}, {first['name']} has {first['percent']}")
        a, b = run["adapted_percent"], first["adapted_percent"]
        if a is None or b is None or not np.isclose(a, b, rtol=1e-9, atol=0):
            raise ValueError(f"{run['name']} has adapted percent {a}, {first['name']} has {b}: "
                             f"not the same plateau")
        if run["layout"] is not None and first["layout"] is not None:
            if list(run["layout"]) != list(first["layout"]):
                raise ValueError(f"{run['name']} has layout {run['layout']}, {first['name']} has {first['layout']}")
        elif run["measured_qubits"] and first["measured_qubits"]:
            if sorted(run["measured_qubits"]) != sorted(first["measured_qubits"]):
                raise ValueError(f"{run['name']} and {first['name']} measure different qubits")
        else:
            raise ValueError(f"the layout of {run['name']} or {first['name']} is unknown")
    prints = [r["circuits_fingerprint"] for r in runs if r["circuits_fingerprint"]]
    if len(prints) != len(set(prints)):
        raise ValueError("two executions ran the same circuits: they are not independent batches")


def rule_fit(means, sems, depths, n, sem_factor=3.0, min_resolved_depths=3):
    """
    The point-selection rule and fit of fitModel (core/experiment.py) on
    precomputed means and SEMs (fast, for the bootstrap). Checked against
    fitModel in the tests.

    Returns:
        tuple: (r, A, depths used, reliable); r = NaN with fewer than 2 points
    """
    order = sorted(range(len(depths)), key=lambda i: depths[i])
    used = []
    for i in order:
        if not (means[i] > 0 and means[i] >= sem_factor * sems[i]):
            break
        used.append(i)
    if len(used) < 2:
        return float("nan"), float("nan"), [depths[i] for i in used], False
    x = np.array([depths[i] for i in used], dtype=float)
    y = np.log([means[i] for i in used])
    res = lsq_linear(np.vstack([x, np.ones_like(x)]).T, y, bounds=([-np.inf, -np.inf], [0, 0]))
    log_p, log_a = res.x
    return (float(_infidelity(np.exp(log_p), n)), float(np.exp(log_a)),
            [depths[i] for i in used], len(used) >= min_resolved_depths)


def _means_sems(values_per_depth):
    means = np.array([np.mean(v) for v in values_per_depth])
    sems = np.array([np.std(v, ddof=1) / np.sqrt(len(v)) for v in values_per_depth])
    return means, sems


def compatibility(runs):
    """Chi2 of the batch means around their weighted mean, depth by depth."""
    per_depth = []
    total = 0.0
    for d_index, depth in enumerate(runs[0]["depths"]):
        m = np.array([np.mean(r["values"][d_index]) for r in runs])
        s = np.array([np.std(r["values"][d_index], ddof=1) / np.sqrt(len(r["values"][d_index]))
                      for r in runs])
        w = 1 / s**2
        mean = float(np.sum(w * m) / np.sum(w))
        chi2 = float(np.sum(((m - mean) / s) ** 2))
        total += chi2
        entry = {"depth": depth, "means": m.tolist(), "sems": s.tolist(), "chi2": chi2}
        if len(runs) == 2:
            entry["difference_in_sigma"] = float((m[0] - m[1]) / np.hypot(s[0], s[1]))
        per_depth.append(entry)
    dof = (len(runs) - 1) * len(runs[0]["depths"])
    return {"per_depth": per_depth, "chi2": total, "dof": dof,
            "p_value": float(chi2_distribution.sf(total, dof))}


def bootstrap(runs, n, resamples=4000, seed=5):
    """Official rule on resamples of the circuits within each batch and depth."""
    rng = np.random.default_rng(seed)
    depths = runs[0]["depths"]
    arrays = [[np.asarray(r["values"][d]) for r in runs] for d in range(len(depths))]
    rs = []
    for _ in range(resamples):
        sample = [np.concatenate([a[rng.integers(0, len(a), len(a))] for a in per_run])
                  for per_run in arrays]
        means, sems = _means_sems(sample)
        rs.append(rule_fit(means, sems, depths, n)[0])
    rs = np.array(rs)
    valid = rs[~np.isnan(rs)]
    out = {"resamples": resamples, "seed": seed, "resampling": "circuits within each batch and depth",
           "valid_fraction": float(len(valid) / len(rs))}
    if len(valid):
        p16, p84, p2, p97 = np.percentile(valid, [16, 84, 2.5, 97.5])
        out.update({"sd": float(valid.std()), "interval_68": [float(p16), float(p84)],
                    "interval_95": [float(p2), float(p97)],
                    f"P(r<={R_THRESHOLD})": float(np.mean(valid <= R_THRESHOLD)),
                    f"P({R_THRESHOLD - R_WINDOW:g}<=r<={R_THRESHOLD})":
                        float(np.mean((valid >= R_THRESHOLD - R_WINDOW) & (valid <= R_THRESHOLD)))})
    return out


def nonlinear_fits(runs, values_per_depth, n):
    """Weighted A*p^d over all depths; and a common p with one A per batch."""
    depths = np.array(runs[0]["depths"], dtype=float)
    means, sems = _means_sems(values_per_depth)
    out = {}
    try:
        (a, p), cov = curve_fit(lambda d, a, p: a * p**d, depths, means, p0=[means[0], 0.9],
                                sigma=sems, absolute_sigma=True, maxfev=10000)
        out["combined"] = {"r": float(_infidelity(p, n)),
                           "r_error": float((4**n - 1) / 4**n * np.sqrt(cov[1, 1])),
                           "A": float(a)}
    except RuntimeError as error:
        out["combined"] = {"error": str(error)}

    k, nd = len(runs), len(depths)
    x = np.tile(depths, k)
    batch = np.repeat(np.arange(k), nd)
    y, s = [], []
    for r in runs:
        m, e = _means_sems(r["values"])
        y.extend(m)
        s.extend(e)
    y, s = np.array(y), np.array(s)

    def model(_, *params):
        amplitudes, p = np.array(params[:k]), params[k]
        return amplitudes[batch] * p**x

    try:
        params, cov = curve_fit(model, x, y, p0=[*([y[0]] * k), 0.9], sigma=s,
                                absolute_sigma=True, maxfev=10000)
        residuals = (y - model(x, *params)) / s
        out["common_p_one_A_per_batch"] = {
            "r": float(_infidelity(params[k], n)),
            "r_error": float((4**n - 1) / 4**n * np.sqrt(cov[k, k])),
            "A_per_batch": [float(a) for a in params[:k]],
            "chi2_per_dof": float(np.sum(residuals**2) / (len(y) - k - 1)),
        }
    except RuntimeError as error:
        out["common_p_one_A_per_batch"] = {"error": str(error)}
    return out


def combine(run_folders, output_folder, percent=None, resamples=4000, seed=5, plots=True):
    """
    Combine executions and write the result (and, with plots, its figures;
    see plot()) in a new folder.

    Returns:
        dict: the content written to results_<output folder name>.json
    """
    from core.experiment import fitModel   # imports Qiskit; only needed here

    if os.path.exists(output_folder):
        raise FileExistsError(f"{output_folder} already exists: nothing written")
    runs = [load_run(folder, percent) for folder in run_folders]
    check_compatible(runs)

    n = runs[0]["qubits"]
    depths = runs[0]["depths"]
    combined = [sum((r["values"][d] for r in runs), []) for d in range(len(depths))]
    A_fit, p_fit, r_fit, _, fit_info = fitModel(combined, depths, n)

    means, sems = _means_sems(combined)
    r_check = rule_fit(means, sems, depths, n)[0]
    if not np.isclose(r_check, r_fit, rtol=1e-9, atol=1e-12, equal_nan=True):
        raise RuntimeError(f"rule_fit ({r_check}) differs from fitModel ({r_fit})")
    used = [depths.index(d) for d in fit_info["depths_used"]]
    if len(used) > 2:
        x = np.array([depths[i] for i in used], dtype=float)
        residuals = (np.log(means[used]) - (np.log(A_fit) + x * np.log(p_fit))) / (sems[used] / means[used])
        fit_info["chi2_per_dof_log"] = float(np.sum(residuals**2) / (len(used) - 2))

    name = os.path.basename(os.path.normpath(output_folder))
    result = {
        "format_version": FORMAT_VERSION,
        "combined_from": [{k: r[k] for k in ("name", "folder", "results_file", "results_sha256",
                                              "first_job_utc", "last_job_utc", "calibration_dates",
                                              "circuits_fingerprint", "measured_2q_per_depth", "fit")}
                          | {"circuits_per_depth": [len(v) for v in r["values"]]} for r in runs],
        "platform": runs[0]["platform"],
        "backend_name": runs[0]["backend_name"],
        "qubits": n,
        "layout": runs[0]["layout"],
        "shots_per_circuit": runs[0]["shots_per_circuit"],
        "percent": runs[0]["percent"],
        "adapted_percent": runs[0]["adapted_percent"],
        "circuits_per_depth": [len(v) for v in combined],
        "fit": fit_info,
        "compatibility": compatibility(runs),
        "bootstrap": bootstrap(runs, n, resamples, seed),
        "nonlinear_fit": nonlinear_fits(runs, combined, n),
        "results_saved": [[runs[0]["percent"], combined, depths]],
    }
    os.makedirs(output_folder)
    path = os.path.join(output_folder, f"results_{name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    if plots:
        plot(result, output_folder)
    return result


def load_combined(folder):
    """Read results_<folder name>.json of a combined result."""
    name = os.path.basename(os.path.normpath(folder))
    with open(os.path.join(folder, f"results_{name}.json"), encoding="utf-8") as f:
        return json.load(f)


def plot(result, folder):
    """
    Figures of a combined result in its folder: the same three figures as an
    execution (fit curve, Clifford volume, infidelity per percent), drawn by
    the same functions of core/experiment.py, plus Batches_<name>.png with the
    mean of every batch at every depth and the fits.

    Returns:
        list[str]: files written
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from core.experiment import plotMultipleBiRBTests, plotEvolutionPercent, plotCliffordVolume

    fit = result["fit"]
    percent, values, depths = result["results_saved"][0]
    backend, n = result["backend_name"], result["qubits"]
    data = [(percent, values, depths, fit["A_fit"], fit["p_fit"], fit["mean_infidelity"],
             fit["mean_per_depth"])]
    before = set(os.listdir(folder))
    plotMultipleBiRBTests(data, backend, n, None, False, folder=folder)
    plotEvolutionPercent(data, backend, None, n, False, folder=folder)
    plotCliffordVolume(data, backend, n, None, False, folder=folder)
    plt.close("all")

    # Batches: means and SEMs of each batch, common-p fit per batch, official fit
    name = os.path.basename(os.path.normpath(folder))
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.array(depths, dtype=float)
    shared = result["nonlinear_fit"].get("common_p_one_A_per_batch", {})
    p_shared = 1 - shared["r"] * 4**n / (4**n - 1) if "r" in shared else None
    grid = np.linspace(x.min(), x.max(), 200)
    cmap = plt.get_cmap("tab10")
    for i, (source, comp) in enumerate(zip(result["combined_from"],
                                           zip(*[d["means"] for d in result["compatibility"]["per_depth"]]))):
        sems = [d["sems"][i] for d in result["compatibility"]["per_depth"]]
        offset = 1 + 0.03 * (i - (len(result["combined_from"]) - 1) / 2)
        ax.errorbar(x * offset, comp, yerr=sems, fmt="o", ms=4, capsize=3, color=cmap(i),
                    label=f"{source['name']} (r = {source['fit']['mean_infidelity']:.4f})")
        if p_shared is not None:
            ax.plot(grid, shared["A_per_batch"][i] * p_shared**grid, color=cmap(i), lw=1, ls=":")
    ax.plot(grid, fit["A_fit"] * fit["p_fit"]**grid, color="black", lw=1.5,
            label=f"combined, official rule (r = {fit['mean_infidelity']:.4f})")
    if p_shared is not None:
        ax.plot([], [], color="gray", lw=1, ls=":",
                label=f"common p, one A per batch (r = {shared['r']:.4f})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Benchmark Depth")
    ax.set_ylabel("Polarization (mean ± SEM)")
    comp = result["compatibility"]
    ax.set_title(f"Batches of {name}: chi2 = {comp['chi2']:.1f}/{comp['dof']}, p = {comp['p_value']:.3f}")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, f"Batches_{name}.png"), dpi=150)
    plt.close(fig)
    return sorted(set(os.listdir(folder)) - before)


def summary(result):
    """Short text summary of a combined result."""
    fit, boot, comp = result["fit"], result["bootstrap"], result["compatibility"]
    nl = result["nonlinear_fit"]
    lines = [f"{len(result['combined_from'])} batches, {result['circuits_per_depth']} circuits per depth"]
    for r in result["combined_from"]:
        lines.append(f"  {r['name']}: r = {r['fit']['mean_infidelity']:.4f}, A = {r['fit']['A_fit']:.4f}")
    lines.append(f"Compatibility: chi2 = {comp['chi2']:.2f} ({comp['dof']} dof), p = {comp['p_value']:.3f}")
    lines.append(f"Official rule: r = {fit['mean_infidelity']:.4f}, A = {fit['A_fit']:.4f}, "
                 f"depths {fit['depths_used']}" + ("" if fit["reliable"] else " (NOT reliable)"))
    if "sd" in boot:
        lines.append(f"Bootstrap: sd {boot['sd']:.4f}, 68% [{boot['interval_68'][0]:.4f}, "
                     f"{boot['interval_68'][1]:.4f}], 95% [{boot['interval_95'][0]:.4f}, "
                     f"{boot['interval_95'][1]:.4f}]")
        for key, value in boot.items():
            if key.startswith("P("):
                lines.append(f"  {key} = {value:.3f}")
    for key, value in nl.items():
        if "r" in value:
            lines.append(f"Nonlinear ({key}): r = {value['r']:.4f} +- {value['r_error']:.4f}")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Combine batches of the same PCRB experiment "
                                                 "(see the module docstring)")
    parser.add_argument("runs", nargs="*", help="execution folders")
    parser.add_argument("--output", help="new folder for the combined result")
    parser.add_argument("--percent", type=float, default=None)
    parser.add_argument("--bootstrap", type=int, default=4000, help="resamples (default 4000)")
    parser.add_argument("--seed", type=int, default=5)
    parser.add_argument("--no-plots", action="store_true", help="do not draw the figures")
    parser.add_argument("--plot", metavar="FOLDER",
                        help="only draw the figures of an existing combined result")
    args = parser.parse_args(argv)
    if args.plot:
        try:
            written = plot(load_combined(args.plot), args.plot)
        except (OSError, ValueError, KeyError) as error:
            print(f"Not plotted: {error}", file=sys.stderr)
            return 1
        print(f"Figures written in {args.plot}: {', '.join(written) or 'none new (redrawn)'}")
        return 0
    if not args.output:
        parser.error("--output is required to combine")
    try:
        result = combine(args.runs, args.output, args.percent, args.bootstrap, args.seed,
                         plots=not args.no_plots)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Not combined: {error}", file=sys.stderr)
        return 1
    print(summary(result))
    print(f"Written in {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
