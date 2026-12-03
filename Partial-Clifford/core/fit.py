"""
Fit of the PCRB decay and its uncertainty (plan item 3.1).

Official fit (unchanged, the one of every result): the depths are selected
by resolution (mean > 0 and mean >= 3*SEM, truncated at the first unresolved
depth) and log(mean) is fitted with a straight line in the depth, without
weights, with the bounds A <= 1 and p <= 1 (a polarization and a SPAM factor
cannot exceed 1). r = (4^n - 1) / 4^n * (1 - p).

Added to it (they never change r):
    - bounds_active: which bound (A <= 1, p <= 1) is active in the fit.
    - goodness_of_fit: chi2 of the exponential model on the depths used,
      with the residuals of log(mean) in units of SEM/mean, (points - 2)
      degrees of freedom, and its p-value. A p-value below GOF_ALPHA is only
      flagged and reported (the decay is not a single exponential).
    - bootstrap: the official rule applied to resamples of the circuits (with
      replacement, within each depth, and within each batch for combined
      results), BOOTSTRAP_RESAMPLES times with the fixed seed BOOTSTRAP_SEED:
      sd of r, 68 % and 95 % percentile intervals, fraction of resamples with
      r <= R_THRESHOLD and inside the window [R_THRESHOLD - R_WINDOW,
      R_THRESHOLD], and the fraction of resamples that could be fitted. It
      needs no new execution: it reuses the measured value of every circuit.
    - nonlinear_fit: weighted fit of A*p^d over all the depths (sigma = SEM),
      with the same bounds, as a check of sensitivity to the fit method.
      A warning is given if it and the official r fall on different sides of
      R_THRESHOLD. For combined results, also a common p with one A per batch.

The bootstrap gives the statistical error. It does not include systematic
effects (a decay that is not exponential, the choice of the fit method, a
drift of the processor during the run): those are what goodness_of_fit and
nonlinear_fit report.
"""

import numpy as np
from scipy.optimize import curve_fit, lsq_linear
from scipy.stats import chi2 as chi2_distribution

R_THRESHOLD = 0.1
R_WINDOW = 0.01
GOF_ALPHA = 0.01
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 5
SEM_FACTOR = 3.0
MIN_RESOLVED_DEPTHS = 3
RULE = "mean > 0 and mean >= sem_factor*SEM; truncated at the first unresolved depth"


def infidelity(p, n):
    """r = (4^n - 1) / 4^n * (1 - p)."""
    return float(((4**n - 1) / 4**n) * (1 - p))


def means_sems(values_per_depth):
    """Mean and SEM (std with ddof=1 / sqrt(circuits)) of every depth."""
    means, sems = [], []
    for values in values_per_depth:
        v = np.asarray(values, dtype=float)
        if len(v) < 2:
            raise ValueError(f"a depth has {len(v)} circuit(s): at least 2 are needed for its SEM")
        means.append(float(v.mean()))
        sems.append(float(v.std(ddof=1) / np.sqrt(len(v))))
    return means, sems


def rule_fit(means, sems, depths, n, sem_factor=SEM_FACTOR, min_resolved_depths=MIN_RESOLVED_DEPTHS):
    """
    Official point selection and fit on given means and SEMs.

    Returns:
        dict: resolved, depths_used, depths_excluded, reliable, A_fit, p_fit,
        mean_infidelity (NaN with fewer than 2 resolved depths) and
        bounds_active (list of "A <= 1" / "p <= 1")
    """
    resolved = [bool(m > 0 and m >= sem_factor * e) for m, e in zip(means, sems)]
    order = sorted(range(len(depths)), key=lambda i: depths[i])
    used = []
    for i in order:
        if not resolved[i]:
            break
        used.append(i)
    out = {"resolved": resolved,
           "depths_used": [depths[i] for i in used],
           "depths_excluded": [depths[i] for i in order if i not in used],
           "reliable": len(used) >= min_resolved_depths,
           "bounds_active": []}
    if len(used) < 2:
        out.update(A_fit=float("nan"), p_fit=float("nan"), mean_infidelity=float("nan"))
        return out
    x = np.array([depths[i] for i in used], dtype=float)
    y = np.log([means[i] for i in used])
    res = lsq_linear(np.vstack([x, np.ones_like(x)]).T, y, bounds=([-np.inf, -np.inf], [0, 0]))
    log_p, log_a = res.x
    out["bounds_active"] = [name for name, active in zip(("p <= 1", "A <= 1"), res.active_mask)
                            if active != 0]
    out.update(A_fit=float(np.exp(log_a)), p_fit=float(np.exp(log_p)),
               mean_infidelity=infidelity(np.exp(log_p), n))
    return out


def goodness_of_fit(means, sems, depths, depths_used, A, p, alpha=GOF_ALPHA):
    """
    Chi2 of the exponential model on the depths used: residuals of log(mean)
    in units of SEM/mean, (points - 2) degrees of freedom.
    """
    idx = [depths.index(d) for d in depths_used]
    dof = len(idx) - 2
    if dof < 1 or not np.isfinite(A) or not np.isfinite(p):
        return {"chi2": None, "dof": max(dof, 0), "chi2_per_dof": None, "p_value": None,
                "rejected": None, "alpha": alpha,
                "note": "needs at least 3 depths in the fit"}
    m = np.array([means[i] for i in idx])
    s = np.array([sems[i] for i in idx])
    x = np.array(depths_used, dtype=float)
    residuals = (np.log(m) - (np.log(A) + x * np.log(p))) / (s / m)
    chi2 = float(np.sum(residuals**2))
    p_value = float(chi2_distribution.sf(chi2, dof))
    return {"chi2": chi2, "dof": dof, "chi2_per_dof": chi2 / dof, "p_value": p_value,
            "rejected": p_value < alpha, "alpha": alpha,
            "residuals_in_sigma": [float(r) for r in residuals]}


def bootstrap(batches_per_depth, depths, n, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
              sem_factor=SEM_FACTOR, min_resolved_depths=MIN_RESOLVED_DEPTHS):
    """
    Official rule on resamples of the circuits, with replacement, within each
    depth and each batch (every batch keeps its size).

    Args:
        batches_per_depth (list[list[array]]): for every depth, the values of
            its circuits split by batch (one batch for a single execution)
    """
    rng = np.random.default_rng(seed)
    arrays = [[np.asarray(b, dtype=float) for b in batches] for batches in batches_per_depth]
    rs = np.empty(resamples)
    for k in range(resamples):
        means, sems = [], []
        for batches in arrays:
            sample = np.concatenate([b[rng.integers(0, len(b), len(b))] for b in batches])
            means.append(sample.mean())
            sems.append(sample.std(ddof=1) / np.sqrt(len(sample)))
        rs[k] = rule_fit(means, sems, depths, n, sem_factor, min_resolved_depths)["mean_infidelity"]
    valid = rs[np.isfinite(rs)]
    out = {"resamples": resamples, "seed": seed,
           "resampling": "circuits with replacement within each depth"
                         + (" and batch" if any(len(b) > 1 for b in arrays) else ""),
           "valid_fraction": float(len(valid) / resamples)}
    if len(valid):
        p16, p84, p2, p97 = np.percentile(valid, [16, 84, 2.5, 97.5])
        out.update({
            "sd": float(valid.std(ddof=1)) if len(valid) > 1 else 0.0,
            "interval_68": [float(p16), float(p84)],
            "interval_95": [float(p2), float(p97)],
            "fraction_below_threshold": float(np.mean(valid <= R_THRESHOLD)),
            "fraction_in_window": float(np.mean((valid >= R_THRESHOLD - R_WINDOW)
                                                & (valid <= R_THRESHOLD))),
            "threshold": R_THRESHOLD,
            "window": [R_THRESHOLD - R_WINDOW, R_THRESHOLD],
        })
    return out


def nonlinear_fit(means, sems, depths, n):
    """Weighted A*p^d over all the depths (sigma = SEM), with A <= 1 and p <= 1."""
    x = np.array(depths, dtype=float)
    y, s = np.array(means), np.array(sems)
    a0 = float(np.clip(y[np.argmin(x)], 1e-6, 1.0))
    try:
        (a, p), cov = curve_fit(lambda d, a, p: a * p**d, x, y, p0=[a0, 0.9], sigma=s,
                                absolute_sigma=True, bounds=([0, 0], [1, 1]), maxfev=20000)
    except (RuntimeError, ValueError) as error:
        return {"error": str(error)}
    residuals = (y - a * p**x) / s
    dof = len(x) - 2
    return {"depths": list(depths), "A": float(a), "p": float(p), "r": infidelity(p, n),
            "r_error": float((4**n - 1) / 4**n * np.sqrt(cov[1, 1])),
            "chi2_per_dof": float(np.sum(residuals**2) / dof) if dof > 0 else None}


def common_p_fit(batch_means, batch_sems, depths, n):
    """
    Weighted fit of A_b * p^d with a common p and one A per batch, over all
    the depths, with A_b <= 1 and p <= 1 (batches that differ in SPAM only).
    """
    k, nd = len(batch_means), len(depths)
    x = np.tile(np.array(depths, dtype=float), k)
    batch = np.repeat(np.arange(k), nd)
    y = np.concatenate([np.asarray(m, dtype=float) for m in batch_means])
    s = np.concatenate([np.asarray(e, dtype=float) for e in batch_sems])

    def model(_, *params):
        return np.asarray(params[:k])[batch] * params[k] ** x

    a0 = [float(np.clip(np.asarray(m)[0], 1e-6, 1.0)) for m in batch_means]
    try:
        params, cov = curve_fit(model, x, y, p0=[*a0, 0.9], sigma=s, absolute_sigma=True,
                                bounds=([0] * (k + 1), [1] * (k + 1)), maxfev=20000)
    except (RuntimeError, ValueError) as error:
        return {"error": str(error)}
    residuals = (y - model(x, *params)) / s
    return {"r": infidelity(params[k], n),
            "r_error": float((4**n - 1) / 4**n * np.sqrt(cov[k, k])),
            "A_per_batch": [float(a) for a in params[:k]], "p": float(params[k]),
            "chi2_per_dof": float(np.sum(residuals**2) / (len(y) - k - 1))}


def official_fit(values_per_depth, depths, n, sem_factor=SEM_FACTOR,
                 min_resolved_depths=MIN_RESOLVED_DEPTHS, decay_check=0.5):
    """
    The official fit of one result, with its goodness of fit and warnings.

    Args:
        values_per_depth (list[list[float]]): measured value of every circuit
        depths (list[int]): depth of each list
        n (int): number of qubits

    Returns:
        dict: the fit_info of the results files (rule, means, SEMs, depths
        used, A_fit, p_fit, mean_infidelity, reliable, bounds_active,
        goodness_of_fit, warnings)
    """
    depths = list(depths)
    means, sems = means_sems(values_per_depth)
    fit = rule_fit(means, sems, depths, n, sem_factor, min_resolved_depths)
    warnings = []
    if not fit["reliable"]:
        warnings.append(f"only {len(fit['depths_used'])} resolved depth(s) {fit['depths_used']} "
                        f"(minimum {min_resolved_depths}): the fit is not reliable")
    if depths and means[max(range(len(depths)), key=lambda i: depths[i])] > decay_check:
        largest = max(depths)
        warnings.append(f"the mean at the largest depth ({largest}) is "
                        f"{means[depths.index(largest)]:.3f} > {decay_check}: the decay is not "
                        f"sampled enough, add larger depths")
    if len(fit["depths_used"]) < 2:
        warnings.append("fewer than 2 resolved depths: no fit")
    if fit["bounds_active"]:
        warnings.append(f"bound active in the fit: {', '.join(fit['bounds_active'])}")
    gof = goodness_of_fit(means, sems, depths, fit["depths_used"], fit["A_fit"], fit["p_fit"])
    if gof["rejected"]:
        warnings.append(f"the exponential model is rejected on the depths used: chi2/dof = "
                        f"{gof['chi2_per_dof']:.2f} ({gof['dof']} dof), p = {gof['p_value']:.1e}")
    return {
        "rule": RULE,
        "sem_factor": sem_factor,
        "min_resolved_depths": min_resolved_depths,
        "depths": depths,
        "mean_per_depth": means,
        "sem_per_depth": sems,
        "resolved": fit["resolved"],
        "depths_used": fit["depths_used"],
        "depths_excluded": fit["depths_excluded"],
        "reliable": fit["reliable"],
        "warnings": warnings,
        "A_fit": fit["A_fit"],
        "p_fit": fit["p_fit"],
        "mean_infidelity": fit["mean_infidelity"],
        "bounds": ["A <= 1", "p <= 1"],
        "bounds_active": fit["bounds_active"],
        "goodness_of_fit": gof,
    }


def add_uncertainty(fit_info, batches_per_depth, n, resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED):
    """
    Add the bootstrap and the nonlinear fits to an official fit_info (in place)
    and the warnings they raise. The official r is not changed.

    Args:
        fit_info (dict): output of official_fit
        batches_per_depth (list[list[list[float]]]): values of every circuit
            by depth and batch (one batch for a single execution)
    """
    depths = fit_info["depths"]
    boot = bootstrap(batches_per_depth, depths, n, resamples, seed,
                     fit_info["sem_factor"], fit_info["min_resolved_depths"])
    fit_info["bootstrap"] = boot
    nonlinear = {"weighted": nonlinear_fit(fit_info["mean_per_depth"], fit_info["sem_per_depth"],
                                           depths, n)}
    if len(batches_per_depth[0]) > 1:
        stats = [means_sems([batches[b] for batches in batches_per_depth])
                 for b in range(len(batches_per_depth[0]))]
        nonlinear["common_p_one_A_per_batch"] = common_p_fit([m for m, _ in stats],
                                                             [s for _, s in stats], depths, n)
    fit_info["nonlinear_fit"] = nonlinear

    r = fit_info["mean_infidelity"]
    if boot["valid_fraction"] < 0.95:
        fit_info["warnings"].append(f"only {boot['valid_fraction']:.0%} of the bootstrap "
                                    f"resamples can be fitted: the error of r is uncertain")
    for name, alt in nonlinear.items():
        if "r" in alt and np.isfinite(r) and (alt["r"] <= R_THRESHOLD) != (r <= R_THRESHOLD):
            fit_info["warnings"].append(
                f"fit-method dependence: the official r = {r:.4f} and the nonlinear fit "
                f"({name}) r = {alt['r']:.4f} fall on different sides of {R_THRESHOLD}")
    return fit_info


def fit_with_uncertainty(values_per_depth, depths, n, batches_per_depth=None,
                         resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """
    Official fit plus its uncertainty. values_per_depth are all the circuits
    of each depth; batches_per_depth splits them by batch (combined results).
    """
    fit_info = official_fit(values_per_depth, depths, n)
    if batches_per_depth is None:
        batches_per_depth = [[list(v)] for v in values_per_depth]
    return add_uncertainty(fit_info, batches_per_depth, n, resamples, seed)


def summary_line(fit_info):
    """One line: r, its bootstrap error and interval, and the flags."""
    r = fit_info["mean_infidelity"]
    boot = fit_info.get("bootstrap", {})
    if not np.isfinite(r):
        text = "no official fit (fewer than 2 resolved depths)"
        if boot:
            text += f"; {boot['valid_fraction']:.0%} of the bootstrap resamples can be fitted"
        return text
    text = f"r = {r:.4f}"
    if "sd" in boot:
        text += (f" ± {boot['sd']:.4f} (bootstrap; 95 % [{boot['interval_95'][0]:.4f}, "
                 f"{boot['interval_95'][1]:.4f}], r <= {R_THRESHOLD} in "
                 f"{boot['fraction_below_threshold']:.0%} of resamples)")
    gof = fit_info.get("goodness_of_fit") or {}
    if gof.get("chi2_per_dof") is not None:
        text += f"; chi2/dof = {gof['chi2_per_dof']:.2f}" + (" REJECTED" if gof["rejected"] else "")
    return text
