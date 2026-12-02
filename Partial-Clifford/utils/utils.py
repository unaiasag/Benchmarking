import os
import json
import pickle
import numpy as np
import matplotlib.pyplot as plt
import statistics
from scipy.optimize import lsq_linear
from rich import print
from rich.panel import Panel
from rich.console import Console
from rich.align import Align

from datetime import datetime

from birb_test import BiRBTestCP
from birb_test.birb_test import FORMAT_VERSION
from utils.circuit_archive import write_manifest, MANIFEST

# seaborn is only used for the style and colours of the plots; it is optional
# (it may not be available on every cluster, e.g. QMIO)
try:
    import seaborn as sns
except ImportError:
    sns = None


def _setPlotStyle():
    if sns is not None:
        sns.set(style="whitegrid")
    else:
        plt.grid(True)


def _palette(n):
    if sns is not None:
        return sns.color_palette("pastel", n)
    cmap = plt.get_cmap("tab10")
    return [cmap(i % 10) for i in range(n)]


def percentFolder(experiment_folder, percent):
    """
        Folder of the circuits of one percent inside the folder of an experiment.

        Every percent of an experiment gets its own subfolder, so that several
        percents in the same YAML do not overwrite each other's config.json and
        depth_*.pk files. The name uses repr(percent) so that it is exact.

        Args:
            experiment_folder (string): Folder of the experiment

            percent (float): Percent of the circuit

        Returns:
            string: Path of the subfolder of this percent
    """
    return os.path.join(experiment_folder, f"mu_{percent!r}")


def resolvePercentFolder(experiment_folder, percent):
    """
        Folder with the circuits of one percent, for running an experiment.

        Experiments prepared before percents had their own subfolder keep
        config.json and depth_*.pk directly in the experiment folder. They are
        still accepted when the subfolder does not exist; BiRBTestCP.run then
        checks that the stored percent is the requested one (with several
        percents, only the last one prepared survived in that folder).

        Args:
            experiment_folder (string): Folder of the experiment

            percent (float): Percent of the circuit

        Returns:
            string: Path of the folder with config.json and depth_*.pk
    """
    folder = percentFolder(experiment_folder, percent)
    if os.path.isfile(os.path.join(folder, "config.json")):
        return folder

    if os.path.isfile(os.path.join(experiment_folder, "config.json")):
        print(f"[yellow]No folder {folder}: using the circuits stored directly in "
              f"{experiment_folder} (experiment prepared with the old folder layout)[/yellow]")
        return experiment_folder

    raise FileNotFoundError(f"No prepared circuits for percent={percent!r}: neither "
                            f"{folder}/config.json nor {experiment_folder}/config.json exists. "
                            f"Run 'python main.py transpile' first.")

def plotMultipleBiRBTests(results_per_percent, 
                          backend_name, 
                          qubits, 
                          file_name, 
                          show=False,
                          folder="images_results"):
    """
    Plot the results from multiple BiRB test

    Args:
        results_per_percent (list[tuple]): List that contains tuples of the form
                                           (percent, results, valid_depths, A_fit,
                                           p_fit, mean_infidelity, mean_per_depth))

        backend_name (str): Name of the quantum processor (real or simulated)

        qubits (int): Number of qubits of the processor

        file_name (string): Name of the file for saving figure
        
        show (bool): If true show the plots
    """
    
    _setPlotStyle()
    plt.figure(figsize=(7, 4))

    num_graphics = len(results_per_percent)
    colors = _palette(num_graphics)

    for i, data  in enumerate(results_per_percent): 

        # Extract all the data
        percent, results_per_depth, valid_depths, A_fit, p_fit,\
        mean_infidelity, mean_per_depth = data

        # Scale in logarithmic way
        widths = np.log2(valid_depths)
        widths = widths / np.max(widths) 
        widths = widths * 2.0 + 0.1

        # Plot the exact points and scatter 
        parts = plt.violinplot(results_per_depth, positions=valid_depths, widths=widths,
                               showmeans=True, showextrema=False, showmedians=False)

        for pc in parts['bodies']:
            pc.set_facecolor(colors[i])
            pc.set_alpha(0.3)
            pc.set_edgecolor("none")

        plt.scatter(valid_depths, mean_per_depth, color=colors[i], s=40, zorder=4)

        # Draw the curve that fit the data
        m_fit = np.linspace(min(valid_depths), max(valid_depths), 200)
        f_fit = [A_fit * p_fit ** m for m in m_fit]
        plt.plot(m_fit, f_fit, label='Percent: ' + str(percent) 
                 + ', infidelity: '+str(mean_infidelity), color=colors[i])

    plt.xlabel("Benchmark Depth")
    plt.ylabel("Polarization")

    ax = plt.gca()

    # Background
    ax.set_facecolor((0.95, 0.95, 1, 0.2)) 
    ax.set_title("Fit curve for " + backend_name + " with " 
                 + str(qubits) + " qubits")

    ax.set_xscale('log')
    ax.set_xlim(xmin=1)

    plt.legend(loc="upper right") 
    plt.tight_layout()

    # Save figure
    filename = f"Fit_curve_for_{backend_name}_with_{qubits}_qubits.png"
    os.makedirs(folder, exist_ok=True)
    filepath = os.path.join(folder, filename)

    plt.savefig(filepath)

    if show:
        plt.show()

def plotEvolutionPercent(results_per_percent,
                         backend_name,
                         file_name, 
                         qubits, 
                         show=False,
                         folder="images_results"):
    """
    Plot the mean infidelities per percent of depth of a clifford circuit 

    Args:
        results_per_percent (list[tuple]): List that contains tuples of the form
                                           (percent, results, valid_depths, A_fit,
                                           p_fit, mean_infidelity, mean_per_depth))

        backend_name (string): For title

        file_name (string): Name of the file for saving figure

        show (bool): If true show the plots
    """

    _setPlotStyle()
    plt.figure(figsize=(7, 4))

    color = _palette(1)[0]

    percents = [item[0] for item in results_per_percent]
    infidelities_per_percent = [item[5] for item in results_per_percent]

    plt.plot(percents, infidelities_per_percent, label='Ideal infidelity curve', color=color, marker='o')


    plt.xlabel("Percent of a Clifford")
    plt.ylabel("Mean infidelity")

    ax = plt.gca()

    # Background
    ax.set_facecolor((0.95, 0.95, 1, 0.2)) 
    ax.set_title("Mean infidelity evolution with the percent of the clifford")

    plt.legend(loc="upper left") 
    plt.tight_layout()
    # Construir el nombre del archivo
    filename = f"Mean_infidelity_evolution_with_the_percent_of_the_clifford_{backend_name}_{qubits}q.png"
    os.makedirs(folder, exist_ok=True)
    filepath = os.path.join(folder, filename)

    plt.savefig(filepath)

    if show:
        plt.show()

def fitModel(results_per_depth, valid_depths, n, sem_factor=3.0, min_resolved_depths=3,
             decay_check=0.5, show=False):

    """
    Given the results of a test, fits an exponential model to the data.

    Point selection (the same rule for every experiment, old or new):
        1. A depth is resolved if its mean is positive and at least
           sem_factor times its standard error of the mean (SEM). The SEM is
           the standard deviation over circuits divided by sqrt(number of
           circuits), so it includes both circuit-to-circuit and shot noise.
        2. The fit uses the depths, in increasing order, up to the first one
           that is not resolved: that depth and all larger ones are excluded.
        3. With fewer than min_resolved_depths resolved depths the fit is done
           anyway (if there are at least 2) but it is flagged as not reliable.
           With fewer than 2 there is no fit (NaN).
        4. A warning is given if the mean of the largest depth is above
           decay_check: the decay is not sampled enough (add larger depths).
    Whether the decay is exponential is not used to select points.

    Args:
        results_per_depth (list[list[float]]): List of results for each
                                               executed depth.

        valid_depths (list[int]): List of depths corresponding to each set
                                  of results.

        n (int): Number of qubits.

        sem_factor (float): A depth is resolved if mean >= sem_factor * SEM

        min_resolved_depths (int): Minimum number of resolved depths for a
                                   reliable fit

        decay_check (float): Warn if the mean of the largest depth is above
                             this value

        show (bool): If true, plot the regression

    Returns:
        A_fit (float): Estimated SPAM (State Preparation and Measurement)
                       error of the model.

        p_fit (float): Estimated polarization per layer.

        mean_infidelity (float): Estimated average infidelity per layer.

        mean_per_depth (list[float]): Mean of the results for each depth.

        fit_info (dict): Means, SEMs, resolved depths, depths used and
                         excluded, reliability flag and warnings.
    """

    mean_per_depth = []
    sem_per_depth = []
    for depth, depth_results in zip(valid_depths, results_per_depth):
        if len(depth_results) < 2:
            raise ValueError(f"Depth {depth} has {len(depth_results)} circuit(s): "
                             f"at least 2 are needed to compute its SEM")
        mean_per_depth.append(float(statistics.mean(depth_results)))
        sem_per_depth.append(float(statistics.stdev(depth_results) / np.sqrt(len(depth_results))))

    resolved = [bool(m > 0 and m >= sem_factor * e) for m, e in zip(mean_per_depth, sem_per_depth)]

    # Increasing depth; stop at the first depth that is not resolved
    order = sorted(range(len(valid_depths)), key=lambda i: valid_depths[i])
    used = []
    for i in order:
        if not resolved[i]:
            break
        used.append(i)
    depths_used = [valid_depths[i] for i in used]
    depths_excluded = [valid_depths[i] for i in order if i not in used]

    warnings_list = []
    reliable = len(used) >= min_resolved_depths
    if not reliable:
        warnings_list.append(f"only {len(used)} resolved depth(s) {depths_used} "
                             f"(minimum {min_resolved_depths}): the fit is not reliable")
    largest = order[-1] if order else None
    if largest is not None and mean_per_depth[largest] > decay_check:
        warnings_list.append(f"the mean at the largest depth ({valid_depths[largest]}) is "
                             f"{mean_per_depth[largest]:.3f} > {decay_check}: the decay is not "
                             f"sampled enough, add larger depths")

    if len(used) >= 2:
        x = np.array(depths_used, dtype=float)
        y = np.log([mean_per_depth[i] for i in used])
        A = np.vstack([x, np.ones_like(x)]).T
        res = lsq_linear(A, y, bounds=([-np.inf, -np.inf], [0, 0]))
        logP_fit, logA_fit = res.x
        A_fit = float(np.exp(logA_fit))
        p_fit = float(np.exp(logP_fit))
    else:
        warnings_list.append("fewer than 2 resolved depths: no fit")
        logP_fit = logA_fit = A_fit = p_fit = float("nan")

    for w in warnings_list:
        print(f"[yellow][WARNING] fit: {w}[/yellow]")

    # Plot linear
    if show and len(used) >= 2:
        m_fit = np.linspace(min(depths_used), max(depths_used), 200)
        f_fit = [logA_fit + logP_fit * m for m in m_fit]
        plt.plot(m_fit, f_fit)
        plt.scatter(depths_used, np.log([mean_per_depth[i] for i in used]), color='red', s=40, zorder=4)
        plt.show()

    mean_infidelity = float(((4**n- 1) / 4**n) * (1 - p_fit))

    fit_info = {
        "rule": "mean > 0 and mean >= sem_factor*SEM; truncated at the first unresolved depth",
        "sem_factor": sem_factor,
        "min_resolved_depths": min_resolved_depths,
        "depths": list(valid_depths),
        "mean_per_depth": mean_per_depth,
        "sem_per_depth": sem_per_depth,
        "resolved": resolved,
        "depths_used": depths_used,
        "depths_excluded": depths_excluded,
        "reliable": reliable,
        "warnings": warnings_list,
        "A_fit": A_fit,
        "p_fit": p_fit,
        "mean_infidelity": mean_infidelity,
    }

    return A_fit, p_fit, mean_infidelity, mean_per_depth, fit_info

def runExperiment(user, sim_type, execution_mode, circuits_folder, output_folder, backend, qubits,
                  depths, circuits_per_depth, shots_per_circuit, percents, show=False,
                  platform="ibm", platform_options=None, chunk_size=None, reference_every=None):
    """
        Run an experiment and save the results in a file 

        Args:
            user (string): IBM user

            sim_type (string): Simulation type. Accepted values are:
                - "fake": fake backends
                - "aer": Aer simulations
                - "real" Real device

            execution_mode (string): Execution mode for the sampler. Accepted values
                - "job": One job per depth
                - "session": One job per depth and one session per percent
            
            circuits_folder (string): Path to the folder of the experiment, with
                one subfolder of transpiled circuits per percent (see
                resolvePercentFolder for experiments prepared before that)

            output_folder (string): Path to the folder to store the data; each
                execution writes its files (results, counts, calibrations,
                plots) in its own subfolder <experiment name>_<date>

            backend (string): Name of the IBM quantum backend (real or simulated) to run the tests on.

            qubits (int): Number of qubits available on the target quantum processor.

            depths (list[int]): List of circuit depths to be tested

            circuits_per_depth (int): Number of random circuits to generate and test for each depth

            shots_per_circuit (int): Number of shots we make for each circuit

            percents (list[float]): List of the percents of the circuit

            show (bool): If true, show the plot for each experiment

            platform (string): "ibm" (default) or "qmio"

            platform_options (dict | None): Platform-specific options (QMIO:
                calibrations_path)

            chunk_size (int | None): Circuits per execution call (None: the
                default of the platform; IBM sends all the circuits of a
                percent in one job). The progress is saved after every chunk,
                so an interrupted execution is resumed by running again.

            reference_every (int | None): Benchmark circuits between two pairs
                of readout reference circuits (None: the default, 100; 0: no
                references). See birb_test/execution_plan.py
    """

    start_date_str = datetime.today().strftime('%Y-%m-%d_%H-%M')

    results_per_percent = []

    infidelities_per_percent = []

    layouts = []

    # Depth of two qubit gates for each percent
    depth_2q_gates_per_percent = []

    # Number of two qubit gates for each percent
    quantity_2q_gates_per_percent = []

    # Real percent applied for each percent
    adapted_percent_per_percent = []

    # Two-qubit gate metrics per layer measured on the executed circuits,
    # per depth, for each percent (None for circuits prepared with older code)
    measured_2q_per_depth_per_percent = []

    # Points used in the fit, SEMs and warnings of each percent
    fit_per_percent = []

    # Jobs, timestamps and calibration dates of the execution of each percent
    execution_per_percent = []
    # Calibration right before the first execution and right after the last one
    calibration_start = None
    calibration_end = None
    # Counts of every circuit, per depth, for each percent
    counts_per_percent = []
    # Position of every circuit in the execution sequence, and counts of the
    # readout reference circuits, for each percent
    positions_per_percent = []
    references_per_percent = []
    # Execution checkpoints, marked as saved once the results are written
    checkpoints = []
    # (percent, circuits folder, depths, checkpoint) of the executed percents,
    # for the manifest of the executed circuits
    executed_circuits = []

    for percent in percents:

        console = Console()
        panel = Panel(
            Align.center(f"[bold yellow]Circuit percent: {percent*100}%[/bold yellow]"),
            title="",
            border_style="bright_yellow"
        )

        console.print(panel)

        t = BiRBTestCP(qubits, 
                       depths, 
                       sim_type,
                       execution_mode, 
                       backend, 
                       user, 
                       circuits_per_depth, 
                       shots_per_circuit, 
                       percent,
                       platform=platform,
                       platform_options=platform_options)
        if chunk_size is not None:
            t.chunk_size = chunk_size
        if reference_every is not None:
            t.reference_every = reference_every

        # Each percent has its own subfolder (old experiments: the experiment folder)
        file_prefix = resolvePercentFolder(circuits_folder, percent)

        results, valid_depths = t.run(file_prefix=file_prefix)

        depth_2q_gates_per_percent.append(t.get2qDepth())
        quantity_2q_gates_per_percent.append(t.get2qQuantity())
        adapted_percent_per_percent.append(t.getAdaptedPercent())
        measured_2q_per_depth_per_percent.append(t.getMeasured2qPerDepth())
        execution_per_percent.append(t.execution_info)
        counts_per_percent.append(None if t.counts_per_depth is None else
                                  {str(d): c for d, c in t.counts_per_depth.items()})
        positions_per_percent.append(None if t.execution_positions is None else
                                     {str(d): p for d, p in t.execution_positions.items()})
        references_per_percent.append(t.reference_counts)
        if t.checkpoint is not None:
            checkpoints.append(t.checkpoint)
            executed_circuits.append((percent, file_prefix, list(t.depths), t.checkpoint))
        if calibration_start is None:
            calibration_start = t.calibration_before
        calibration_end = t.calibration_after

        (
            A_fit,
            p_fit,
            mean_infidelity,
            mean_per_depth,
            fit_info
        ) = fitModel(results, valid_depths, qubits)
        fit_per_percent.append(fit_info)

        infidelities_per_percent.append(mean_infidelity)
        results_per_percent.append((percent,
                                    results,
                                    valid_depths,
                                    A_fit, 
                                    p_fit, 
                                    mean_infidelity, 
                                    mean_per_depth))
        
        for filename in os.listdir(file_prefix):
            if filename.startswith("depth") and filename.endswith(".pk"):
                filepath = os.path.join(file_prefix, filename)
                with open(filepath, "rb") as f:
                    _, _, _, circuits, _ = pickle.load(f)
                layouts.append(circuits[0].layout.final_index_layout())
                break

        print()
    
    layout_qubits = sorted(list(set(elem for sublist in layouts for elem in sublist)))

    # Save the data of the experiment
    file_name_results = f"results_{backend}_{qubits}q_{start_date_str}.json"
    file_name_qubit_properties = f"qubit_properties_{backend}_{qubits}q_{start_date_str}.json"
    file_name_target = f"qubit_properties_{backend}_{qubits}q_{start_date_str}.pkl"
    # Calibration right before the execution (the files above keep the
    # calibration at the end, as in older experiments)
    file_name_qubit_properties_before = f"qubit_properties_{backend}_{qubits}q_{start_date_str}_before.json"
    file_name_target_before = f"qubit_properties_{backend}_{qubits}q_{start_date_str}_before.pkl"
    # Every execution gets its own folder: <output_path>/<experiment>_<date>/
    run_name = f"{os.path.basename(os.path.normpath(circuits_folder))}_{start_date_str}"
    output_folder = os.path.join(output_folder, run_name)
    os.makedirs(output_folder, exist_ok=True)
    print(f"Results of this execution in {output_folder}")
    filepath_results = os.path.join(output_folder, file_name_results)

    calibration_dates = {
        "start": None if calibration_start is None else
            {"time_utc": calibration_start["time"], "last_update_date": calibration_start["last_update_date"]},
        "end": None if calibration_end is None else
            {"time_utc": calibration_end["time"], "last_update_date": calibration_end["last_update_date"]},
    }
    calibration_dates["changed"] = (None if calibration_start is None or calibration_end is None else
        calibration_start["last_update_date"] != calibration_end["last_update_date"])
    if calibration_dates["changed"]:
        print(f"[bold red]WARNING: the calibration changed during the experiment: "
              f"{calibration_dates['start']['last_update_date']} -> "
              f"{calibration_dates['end']['last_update_date']}[/bold red]")

    saveData(results_per_percent,
             backend,
             qubits,
             circuits_per_depth,
             shots_per_circuit,
             depth_2q_gates_per_percent,
             quantity_2q_gates_per_percent,
             adapted_percent_per_percent,
             filepath_results,
             measured_2q_per_depth_per_percent,
             execution_per_percent,
             calibration_dates,
             fit_per_percent,
             platform)

    # Counts of every circuit (raw data: they allow, for example, readout
    # error mitigation or other estimators later)
    file_name_counts = f"counts_{backend}_{qubits}q_{start_date_str}.json"
    with open(os.path.join(output_folder, file_name_counts), "w") as f:
        json.dump({"format_version": FORMAT_VERSION,
                   "platform": platform,
                   "backend_name": backend,
                   "qubits": qubits,
                   "shots_per_circuit": shots_per_circuit,
                   "bit_order": "qiskit (clbit 0 is the rightmost character)",
                   "results_file": file_name_results,
                   "counts_per_percent": [{"percent": p, "counts_per_depth": c,
                                           "execution_position_per_depth": pos,
                                           "readout_reference_counts": ref}
                                          for p, c, pos, ref in zip(percents, counts_per_percent,
                                                                    positions_per_percent,
                                                                    references_per_percent)]}, f)
    print("Counts saved in file: " + os.path.join(output_folder, file_name_counts))

    for snapshot, name_json, name_pkl in ((calibration_end, file_name_qubit_properties, file_name_target),
                                          (calibration_start, file_name_qubit_properties_before, file_name_target_before)):
        if snapshot is None:
            continue
        saveCalibration(backend,
                        qubits,
                        [q for q in snapshot["qubit_properties"] if q["number"] in layout_qubits],
                        snapshot["target"],
                        os.path.join(output_folder, name_json),
                        os.path.join(output_folder, name_pkl),
                        time_utc=snapshot["time"],
                        last_update_date=snapshot["last_update_date"],
                        source=snapshot.get("source"))
        # QMIO: copy of the calibration file used
        if snapshot.get("raw_calibration") is not None:
            name_raw = name_json.replace("qubit_properties_", "calibration_", 1)
            with open(os.path.join(output_folder, name_raw), "w") as f:
                json.dump({"format_version": FORMAT_VERSION,
                           "source": snapshot.get("source"),
                           "calibration": snapshot["raw_calibration"],
                           # values of the raw calibration replaced in the Target
                           "missing_data_filled": snapshot.get("missing_data_filled")}, f)

    # The checkpoints of these executions are now saved: a new execution of
    # the same circuits starts from scratch (the old checkpoint is archived)
    for checkpoint in checkpoints:
        checkpoint.mark_saved(os.path.join(run_name, file_name_results))

    # Manifest of the executed circuits (SHA-256 of every file, not a copy, so
    # nothing is stored twice) and copy of the checkpoints; the circuit files
    # become read-only. 'python3 -m utils.circuit_archive <run folder>' puts
    # the circuits into the run folder where they were transpiled.
    if executed_circuits:
        try:
            write_manifest(output_folder, run_name, file_name_results, circuits_folder,
                           executed_circuits, FORMAT_VERSION)
            print(f"Manifest of the executed circuits: {os.path.join(output_folder, MANIFEST)}")
        except (OSError, RuntimeError) as error:
            print(f"[bold red]WARNING: manifest of the executed circuits not written "
                  f"({error}); the results are saved[/bold red]")

    plotMultipleBiRBTests(results_per_percent,
                          backend,
                          qubits,
                          file_name_results,
                          show,
                          folder=output_folder)

    plotEvolutionPercent(results_per_percent,
                         backend,
                         file_name_results, 
                         qubits,
                         show,
                         folder=output_folder)

    plotCliffordVolume(results_per_percent, 
                       backend,
                       qubits,
                       file_name_results,
                       show,
                       folder=output_folder)
    
def preparedPercent(folder, percent, qubits, depths, circuits_per_depth):
    """
        config.json of a percent whose circuits are already prepared with the
        same settings, or None.

        The folder counts as prepared if its config.json was written by this
        version of the code for the same percent and number of qubits, and
        every depth file exists with circuits_per_depth circuits.
    """
    config_path = os.path.join(folder, "config.json")
    if not os.path.isfile(config_path):
        return None
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    if (config.get("format_version") != FORMAT_VERSION or config.get("percent") != percent
            or len(config.get("layout", [])) != qubits):
        return None
    for depth in depths:
        path = os.path.join(folder, f"depth_{depth}.pk")
        if not os.path.isfile(path):
            return None
        with open(path, "rb") as f:
            data = pickle.load(f)
        if len(data[3]) != circuits_per_depth:
            return None
    return config

def prepareExperiment(user, sim_type, execution_mode, output_folder, backend, qubits, depths,
                      circuits_per_depth, shots_per_circuit, percents, layer_rounding="floor",
                      reference_tries=5000, calibration_layers=5000, layout=None,
                      same_layout_for_all_percents=True, platform="ibm", platform_options=None):
    """
        Prepare an experiment and save the circuits in a file 

        Args:
            user (string): IBM user

            sim_type (string): Simulation type. Accepted values are:
                - "fake": fake backends
                - "aer": Aer simulations
                - "real" Real device
            
            execution_mode (string): Execution mode for the sampler. Accepted values
                - "job": One job per depth
                - "session": One job per depth and one session per percent

            output_folder (string): Path to the folder of the experiment; the
                circuits of each percent are stored in its subfolder
                percentFolder(output_folder, percent)

            backend (string): Name of the IBM quantum backend (real or simulated) to run the tests on.

            qubits (int): Number of qubits available on the target quantum processor.

            depths (list[int]): List of circuit depths to be tested

            circuits_per_depth (int): Number of random circuits to generate and test for each depth

            shots_per_circuit (int): Number of shots we make for each circuit

            percents (list[float]): List of the percents of the circuit

            reference_tries (int): Random Clifford unitaries used for the
                reference of the binary search (default 5000)

            calibration_layers (int): Size of the fixed set of circuits used
                at every step of the binary search (default 5000)

            layer_rounding (string): "floor" (default) or "ceil": number of
                DAG layers kept for a fraction p of a circuit of depth d

            layout (list[int] | None): Physical qubits to use for every
                percent instead of selecting them

            same_layout_for_all_percents (bool): If True (default), the qubits
                are selected for the first percent and reused for the others,
                so that the percents of an experiment are measured on the same
                qubits (needed to interpolate mu_max between them)

            platform (string): "ibm" (default) or "qmio"

            platform_options (dict | None): Platform-specific options

            name (string): Name of the experiment

    """
    
    fixed_layout = None if layout is None else [int(q) for q in layout]
    fixed_layout_source = None if layout is None else "given in the experiment definition"

    for percent in percents:

        # Each percent has its own subfolder, so that percents do not overwrite
        # each other's config.json and depth_*.pk
        file_prefix = percentFolder(output_folder, percent)
        os.makedirs(file_prefix, exist_ok=True)

        # Percents already prepared (e.g. by a job that reached its time
        # limit) are not prepared again; their qubits are reused
        existing = preparedPercent(file_prefix, percent, qubits, depths, circuits_per_depth)
        if existing is not None:
            print(f"[yellow]percent={percent!r} is already prepared in {file_prefix}; "
                  f"skipping it (delete the folder to prepare it again)[/yellow]")
            if same_layout_for_all_percents and fixed_layout is None:
                fixed_layout = list(existing["layout"])
                fixed_layout_source = f"selected for percent={percent!r} of the same experiment"
            continue

        console = Console()
        panel = Panel(
            Align.center(f"[bold yellow]Circuit percent: {percent*100}%[/bold yellow]"),
            title="",
            border_style="bright_yellow"
        )

        console.print(panel)

        t = BiRBTestCP(qubits, 
                       depths, 
                       sim_type,
                       execution_mode, 
                       backend, 
                       user, 
                       circuits_per_depth, 
                       shots_per_circuit, 
                       percent,
                       layer_rounding=layer_rounding,
                       reference_tries=reference_tries,
                       calibration_layers=calibration_layers,
                       fixed_layout=fixed_layout,
                       fixed_layout_source=fixed_layout_source,
                       platform=platform,
                       platform_options=platform_options)
        
        t.prepareCircuits(file_prefix=file_prefix)

        if same_layout_for_all_percents and fixed_layout is None:
            fixed_layout = list(t.subset)
            fixed_layout_source = f"selected for percent={percent!r} of the same experiment"
        #t.prepareCircuits_depths_paralellized(file_prefix=file_prefix)
        #t.prepareCircuits_circuits_paralellized(file_prefix=file_prefix)
        #t.benchmark_generateCircuit(depth=5, n=20, max_workers=8)

        print()

def plotCliffordVolume(results_per_percent, backend_name, qubits, file_name,
                       show=False, folder="images_results"):

    """
    Plot the mean infidelities of a Clifford, counting the measurement effect,
    per percent

    Args:
        results_per_percent (list[tuple]): List that contains tuples of the form
                                           (percent, results, valid_depths, A_fit,
                                           p_fit, mean_infidelity, mean_per_depth))

        backend_name (string): For title

        qubits (int): Number of qubits 

        file_name (string): Name of the file for saving figure

        show (bool): If true show the plots
    """

    clifford_volume_per_percent_results = []
    mean_clifford_volume_per_percent = []
    percents = []

    for data in results_per_percent: 

        # Extract all the data
        (
            percent,
            results_per_depth,
            valid_depths,
            _,
            _,
            _,
            mean_per_depth
        ) = data


        if(valid_depths[0] != 1):
            print("Could not calculate Clifford Volume because the test does "
                "not include just 1 Clifford depth")
            return
        else:

            percents.append(percent) 
            
            # Translate all the results to infidelities
            clifford_volume_per_percent_results.append(
                [((4**qubits - 1) / 4**qubits) * (1 - q)  for q in results_per_depth[0]]
            ) 

            # Translate the mean to infidelity
            mean_clifford_volume_per_percent.append(
                ((4**qubits - 1) / 4**qubits) * (1 - mean_per_depth[0])
            )


    violin_widht = 0.1
    if(len(percents) > 1):
        violin_widht = (percents[1] - percents[0])/4

    # Plot the exact points and scatter 
    parts = plt.violinplot(clifford_volume_per_percent_results,
                           positions=percents,
                           widths=violin_widht,
                           showmeans=True,
                           showextrema=False,
                           showmedians=False)


    color = _palette(1)[0]

    for pc in parts['bodies']:
        pc.set_facecolor(color)
        pc.set_alpha(0.3)
        pc.set_edgecolor("none")

    plt.scatter(percents,
                mean_clifford_volume_per_percent,
                color=color,
                s=40,
                zorder=4)

    # Draw a line between the points
    plt.plot(percents,
             mean_clifford_volume_per_percent,
             label='Clifford volume',
             color=color)

    plt.xlabel("Percents")
    plt.ylabel("Entanglement infidelity")

    ax = plt.gca()

    # Background
    ax.set_facecolor((0.95, 0.95, 1, 0.2)) 
    ax.set_title("Entanglement infidelity of a clifford in " + backend_name + " with " 
                 + str(qubits) + " qubits")

    plt.legend(loc="upper right") 
    plt.tight_layout()

    # Save figure
    filename = f"Clifford_volume_{backend_name}_with_{qubits}_qubits.png"
    os.makedirs(folder, exist_ok=True)
    filepath = os.path.join(folder, filename)

    plt.savefig(filepath)

    if(show):
        plt.show()

def saveData(results_per_percent, 
             backend_name, 
             qubits, 
             circuits_per_depth,
             shots_per_circuit, 
             depth_2q_gates_per_percent,
             quantity_2q_gates_per_percent,
             adapted_percent_per_percent,
             file_name,
             measured_2q_per_depth_per_percent=None,
             execution_per_percent=None,
             calibration_dates=None,
             fit_per_percent=None,
             platform="ibm"):
    """
    Save the data of an experiment in a json file

    Args: 
        results_per_percent (list[tuples]): Contains all the information of an eperiment.

        backend_name (str): Name of the processor who runned the experiment.

        qubits (int): Number of qubits used in the experiment.

        circuits_per_depth (int): Number of circuits in each depth

        shots_per_circuit (int): Number of shot in each circuit

        file_name (str): Name of the json file to save the data

        depth_2q_gates_per_percent (list[float]): Depth of two qubit gates for each percent

        quantity_2q_gates_per_percent (list[float]): Number of two qubit gates for each percent

        adapted_percent_per_percent (list[float]): Real percent applied for each percent

        measured_2q_per_depth_per_percent (list[dict | None]): For each
            percent, two-qubit gate count and depth per layer measured on the
            executed circuits, keyed by depth (None if not available)

        execution_per_percent (list[dict | None]): For each percent, the job
            ids, timestamps and calibration dates of its execution

        calibration_dates (dict | None): Calibration dates right before the
            first execution and right after the last one, and whether they
            differ

        fit_per_percent (list[dict] | None): For each percent, the points
            used in the fit, their SEMs, the fit and its warnings (see fitModel)

        platform (str): Provider of the processor ("ibm" or "qmio")

    """

    # We just need to store percent, results, and valid_depths
    results_to_save = [(item[0], item[1], item[2]) for item in results_per_percent]

    data = {
        "format_version": FORMAT_VERSION,
        "platform": platform,
        "backend_name": backend_name,
        "qubits": qubits,
        "circuits_per_depth": circuits_per_depth,
        "shots_per_circuit": shots_per_circuit,
        "depth_2q_gates_per_percent": depth_2q_gates_per_percent,
        "quantity_2q_gates_per_percent": quantity_2q_gates_per_percent,
        "adapted_percent_per_percent": adapted_percent_per_percent,
        "measured_2q_per_depth_per_percent": measured_2q_per_depth_per_percent,
        "execution_per_percent": execution_per_percent,
        "calibration_dates": calibration_dates,
        "fit_per_percent": fit_per_percent,
        "results_saved": results_to_save,
    }


    with open(file_name, "w") as f:
        json.dump(data, f, indent=4)

    print("Data saved in file: " + file_name)

def saveCalibration(backend_name, 
                    qubits, 
                    qubit_properties_list,
                    target,
                    filename_qubit_properties,
                    filename_target,
                    time_utc=None,
                    last_update_date=None,
                    source=None):
    """
    Save the data of an experiment in a json file

    Args: 
        backend_name (str): Name of the processor who runned the experiment.

        qubits (int): Number of qubits used in the experiment.

        qubit_properties_list (list): List of dictionaries containing the calibration of each qubit.

        target (object): qiskit object containing the calibration of connections among qubits.

        time_utc (str | None): When the calibration was taken (UTC, ISO format)

        last_update_date (str | None): Date of the calibration reported by the backend

        source (str | None): Where the calibration was read from (QMIO: calibration file)

    """

    
    data = {
        "format_version": FORMAT_VERSION,
        "backend_name": backend_name,
        "qubits": qubits,
        "time_utc": time_utc,
        "last_update_date": last_update_date,
        "source": source,
        "qubit_properties_list": qubit_properties_list,
    }


    with open(filename_qubit_properties, "w") as f1:
        json.dump(data, f1, indent=4)

    with open(filename_target, "wb") as f2:
        pickle.dump(target, f2)

    print("Calibration data saved in files: " + filename_qubit_properties + " and " + filename_target)
