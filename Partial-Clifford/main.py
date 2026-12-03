import glob
import os
import yaml
import argparse
import json
from pathlib import Path
from rich.console import Console
from rich.table import Table
from datetime import datetime

from core.experiment import *
from core.fit import summary_line

# Simulation types of each platform ("real": the device; the others simulate
# the prepared circuits)
SIM_TYPES = {"ibm": ("real", "fake", "noiseless"), "qmio": ("real", "fake")}


def readDefinition(file):
    """
    Read an experiment definition (YAML) and stop with a clear message if it
    cannot be read or lacks the 'config' or 'experiments' sections.
    """
    try:
        with open(file, "r") as f:
            data = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"Could not read the experiment definition {file}: {error}") from None
    if not isinstance(data, dict) or not isinstance(data.get("config"), dict) \
            or "experiments" not in data:
        raise ValueError(f"{file}: the experiment definition needs a 'config' section and an "
                         f"'experiments' list")
    return data


def existingFolder(config, key):
    """Folder of config[key]; error naming the key if it is missing or not a folder."""
    folder = config.get(key)
    if folder is None:
        raise ValueError(f"'config.{key}' is required")
    if not Path(folder).is_dir():
        raise ValueError(f"'config.{key}' = {folder!r} is not an existing folder "
                         f"(create it first)")
    return folder


def readUserAndSimulation(config, platform):
    """
    'config.simulation_type' (checked for the platform) and 'config.user'
    (IBM account name; required only to run on an IBM device).
    """
    simulation_type = config.get("simulation_type")
    if simulation_type not in SIM_TYPES[platform]:
        raise ValueError(f"'config.simulation_type' must be one of {list(SIM_TYPES[platform])} "
                         f"for platform {platform!r}, got {simulation_type!r}")
    user = config.get("user")
    if platform == "ibm" and simulation_type == "real" and user is None:
        raise ValueError("'config.user' (IBM account name) is required to run on an IBM device")
    return user, simulation_type


def readPlatformConfig(config):
    """
    Platform settings of the 'config' section of an experiment definition.

    Keys:
        platform (str): "ibm" (default) or "qmio"
        qmio_calibrations_path (str): QMIO only, folder of the calibration
            files (default: the one of qmiotools)
        chunk_size (int): Circuits per execution call; the progress is saved
            after every chunk (default: the platform default; IBM sends all
            the circuits of a percent in one job)

    Returns:
        tuple: (platform, platform_options, chunk_size)
    """
    platform = config.get("platform", "ibm")
    if platform not in ("ibm", "qmio"):
        raise ValueError(f"'config.platform' must be 'ibm' or 'qmio', got {platform!r}")

    platform_options = {}
    if platform == "qmio" and config.get("qmio_calibrations_path") is not None:
        platform_options["calibrations_path"] = config["qmio_calibrations_path"]

    chunk_size = config.get("chunk_size")
    if chunk_size is not None and not (isinstance(chunk_size, int) and chunk_size > 0):
        raise ValueError("'config.chunk_size' must be a positive integer")

    return platform, platform_options, chunk_size

def readReferenceEvery(config):
    """
    'config.reference_every': benchmark circuits between two pairs of
    readout reference circuits (default 100; 0 disables them). See
    core/execution_plan.py.
    """
    value = config.get("reference_every")
    if value is not None and not (isinstance(value, int) and not isinstance(value, bool) and value >= 0):
        raise ValueError("'config.reference_every' must be a non-negative integer")
    return value

def loadAndRunExperiments(file):
    """
    Open a file with some experiments definition and execute each of the experiments  

    Args:
        file_name (str): Name of the file where the experiments definitions are

        circuits_folder (str): Name of the folder containing the transpiled circuits
                               for 'real' execution
    """

    data = readDefinition(file)


    # Validate all the parameters of one experiment
    def validateExperimentParams(params, name="(sin nombre)"):
        if not isinstance(params.get("backend"), str):
            raise ValueError(f"[{name}] 'backend' must be an string")
        
        if not isinstance(params.get("qubits"), int):
            raise ValueError(f"[{name}] 'qubits' must be an integer")
        
        depths = params.get("depths")
        if not (isinstance(depths, list) and all(isinstance(d, int) for d in depths)):
            raise ValueError(f"[{name}] 'depths' must be a list of integers")
        
        if not isinstance(params.get("circuits_per_depth"), int):
            raise ValueError(f"[{name}] 'circuits_per_depth' must be an integer")

        if not isinstance(params.get("shots_per_circuit"), int):
            raise ValueError(f"[{name}] 'shots_per_circuit' must be an integer")
        
        percents = params.get("percents")
        if not (isinstance(percents, list) and all(isinstance(p, float) for p in percents)):
            raise ValueError(f"[{name}] 'percents' must be a list of floats")

        if len(set(percents)) != len(percents):
            raise ValueError(f"[{name}] 'percents' must not contain repeated values")

        if params.get("layer_rounding", "floor") not in ("ceil", "floor"):
            raise ValueError(f"[{name}] 'layer_rounding' must be 'ceil' or 'floor'")

        for key in ("reference_tries", "calibration_layers"):
            if key in params and not (isinstance(params[key], int) and params[key] > 1):
                raise ValueError(f"[{name}] '{key}' must be an integer greater than 1")

        layout = params.get("layout")
        if layout is not None and not (isinstance(layout, list) and len(layout) == params.get("qubits")
                                       and all(isinstance(q, int) for q in layout)):
            raise ValueError(f"[{name}] 'layout' must be a list of {params.get('qubits')} integers")

        if not isinstance(params.get("same_layout_for_all_percents", True), bool):
            raise ValueError(f"[{name}] 'same_layout_for_all_percents' must be true or false")

        seed = params.get("seed")
        if seed is not None and not (isinstance(seed, int) and not isinstance(seed, bool)
                                     and seed >= 0):
            raise ValueError(f"[{name}] 'seed' must be a non-negative integer")


    # General config 
    config = data["config"]
    platform, platform_options, chunk_size = readPlatformConfig(config)
    reference_every = readReferenceEvery(config)
    # IBM account name (not used on QMIO)
    user, simulation_type = readUserAndSimulation(config, platform)

    #if simulation_type == "real":
    #    if not circuits_folder:
    #        raise ValueError("[ERROR] For 'real' executions, you must specify --circuits")
    #    circuits_path = Path(circuits_folder)
    #    if not circuits_path.exists():
    #        raise FileNotFoundError(f"[ERROR] Provided circuits folder '{circuits_folder}' does not exist.")
    #else:
    #    circuits_path = None


    execution_mode = config.get("execution_mode")
    if execution_mode == None:
        execution_mode = "job"
        print(f"Default execution mode: 'job'")

    output_folder = existingFolder(config, "output_path")
    circuits_folder = existingFolder(config, "circuits_path")

    # All the experiments
    experiments = data["experiments"]

    # Validate all experiments
    for exp in experiments:
        name = exp.get("name", "(no name)")
        params = exp.get("params", {})
        validateExperimentParams(params, name)

    # Run the experiments
    count = 1
    for exp in experiments:
        name = exp.get("name")
        if not name:
            name = f"unnamed_{count}"
            count += 1
        params = exp.get("params", {})


        console = Console()

        table = Table(title=f"🧪 Expermient {name} detalis", border_style="magenta")
        table.add_column("Parameter", style="bold cyan")
        table.add_column("Value", style="white")

        table.add_row("Backend", params['backend'])
        table.add_row("Qubits", str(params['qubits']))
        table.add_row("Depths", str(params['depths']))
        table.add_row("Circuits per depth", str(params['circuits_per_depth']))
        table.add_row("Shots per circuit", str(params['shots_per_circuit']))
        table.add_row("Percents", str(params['percents']))

        console.print(table)

        experiment_path = os.path.join(circuits_folder, name)


        runExperiment(user=user,
                      sim_type=simulation_type,
                      execution_mode=execution_mode,
                      circuits_folder=experiment_path,
                      output_folder=output_folder,
                      backend=params['backend'],
                      qubits=params['qubits'],
                      depths=params['depths'],
                      circuits_per_depth=params['circuits_per_depth'],
                      shots_per_circuit=params['shots_per_circuit'],
                      percents=params['percents'],
                      show=False,
                      platform=platform,
                      platform_options=platform_options,
                      chunk_size=chunk_size,
                      reference_every=reference_every)

def loadAndPrepareExperiments(file):
    """
    Open a file with some experiments definition and transpile the corresponding circuits  

    Args:
        file_name (str): Name of the file where the experiments definitions are
    """

    data = readDefinition(file)


    # Validate all the parameters of one experiment
    def validateExperimentParams(params, name="(sin nombre)"):
        if not isinstance(params.get("backend"), str):
            raise ValueError(f"[{name}] 'backend' must be an string")
        
        if not isinstance(params.get("qubits"), int):
            raise ValueError(f"[{name}] 'qubits' must be an integer")
        
        depths = params.get("depths")
        if not (isinstance(depths, list) and all(isinstance(d, int) for d in depths)):
            raise ValueError(f"[{name}] 'depths' must be a list of integers")
        
        if not isinstance(params.get("circuits_per_depth"), int):
            raise ValueError(f"[{name}] 'circuits_per_depth' must be an integer")

        if not isinstance(params.get("shots_per_circuit"), int):
            raise ValueError(f"[{name}] 'shots_per_circuit' must be an integer")
        
        percents = params.get("percents")
        if not (isinstance(percents, list) and all(isinstance(p, float) for p in percents)):
            raise ValueError(f"[{name}] 'percents' must be a list of floats")

        if len(set(percents)) != len(percents):
            raise ValueError(f"[{name}] 'percents' must not contain repeated values")

        if params.get("layer_rounding", "floor") not in ("ceil", "floor"):
            raise ValueError(f"[{name}] 'layer_rounding' must be 'ceil' or 'floor'")

        for key in ("reference_tries", "calibration_layers"):
            if key in params and not (isinstance(params[key], int) and params[key] > 1):
                raise ValueError(f"[{name}] '{key}' must be an integer greater than 1")

        layout = params.get("layout")
        if layout is not None and not (isinstance(layout, list) and len(layout) == params.get("qubits")
                                       and all(isinstance(q, int) for q in layout)):
            raise ValueError(f"[{name}] 'layout' must be a list of {params.get('qubits')} integers")

        if not isinstance(params.get("same_layout_for_all_percents", True), bool):
            raise ValueError(f"[{name}] 'same_layout_for_all_percents' must be true or false")

        seed = params.get("seed")
        if seed is not None and not (isinstance(seed, int) and not isinstance(seed, bool)
                                     and seed >= 0):
            raise ValueError(f"[{name}] 'seed' must be a non-negative integer")


    # General config 
    config = data["config"]
    platform, platform_options, chunk_size = readPlatformConfig(config)
    # IBM account name (not used on QMIO)
    user, simulation_type = readUserAndSimulation(config, platform)

    execution_mode = config.get("execution_mode")
    if execution_mode == None:
        execution_mode = "job"
        print(f"Default execution mode: 'job'")

    output_folder = existingFolder(config, "output_path")
    circuits_folder = existingFolder(config, "circuits_path")

    # All the experiments
    experiments = data["experiments"]

    # Validate all experiments
    for exp in experiments:
        name = exp.get("name", "(no name)")
        params = exp.get("params", {})
        validateExperimentParams(params, name)

    #filename = os.path.basename(file)
    #folder_name = os.path.splitext(filename)[0] + datetime.today().strftime('_%Y-%m-%d_%H-%M')
    #circuits_folder = os.path.join("transpiled_circuits", folder_name)

    # Prepare the experiments
    count = 1
    for exp in experiments:
        name = exp.get("name")
        if not name:
            name = f"unnamed_{count}"
            count += 1
        params = exp.get("params", {})


        console = Console()

        table = Table(title=f"🧪 Expermient {name} detalis", border_style="magenta")
        table.add_column("Parameter", style="bold cyan")
        table.add_column("Value", style="white")

        table.add_row("Backend", params['backend'])
        table.add_row("Qubits", str(params['qubits']))
        table.add_row("Depths", str(params['depths']))
        table.add_row("Circuits per depth", str(params['circuits_per_depth']))
        table.add_row("Shots per circuit", str(params['shots_per_circuit']))
        table.add_row("Percents", str(params['percents']))

        console.print(table)

        experiment_path = os.path.join(circuits_folder, name)
        os.makedirs(experiment_path, exist_ok=True)

        prepareExperiment(user=user,
                          sim_type=simulation_type,
                          execution_mode=execution_mode,
                          output_folder=experiment_path,
                          backend=params['backend'],
                          qubits=params['qubits'],
                          depths=params['depths'],
                          circuits_per_depth=params['circuits_per_depth'],
                          shots_per_circuit=params['shots_per_circuit'],
                          percents=params['percents'],
                          layer_rounding=params.get('layer_rounding', 'floor'),
                          reference_tries=params.get('reference_tries', 5000),
                          calibration_layers=params.get('calibration_layers', 5000),
                          layout=params.get('layout'),
                          same_layout_for_all_percents=params.get('same_layout_for_all_percents', True),
                          platform=platform,
                          platform_options=platform_options,
                          seed=params.get('seed'))

def readAndPlotExperiment(file, datetime):
    """
    Read all the data of a experiment from a file and plot the results

    Args:
        file_name (str): Name of the file to import the experiment
    """
    #file = None
    #try:
    #    file = open(file_name,'r')
    #except Exception:
    #    print(f"[ERROR] Could not read the file: {file_name}")

    data = readDefinition(file)

    backend = data['experiments'][0]['params']['backend']#['backend_name']
    qubits = data['experiments'][0]['params']['qubits']#data['qubits']
    # The results file may be in the folder of its execution
    # (<output_path>/<experiment>_<date>/) or directly in output_path (older runs)
    name = 'results_' + backend + '_' + str(qubits) + 'q_' + datetime + '.json'
    matches = sorted(glob.glob(os.path.join(data['config']['output_path'], '**', name), recursive=True))
    results_file_name = matches[0] if matches else os.path.join(data['config']['output_path'], name)

    try:
        with open(results_file_name, "r") as f:
            results_object = json.load(f)
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Could not read the results file {results_file_name}: {error}") from None

    results_per_percent = []
    results_saved = results_object['results_saved']

    # Find all the parameters for the results
    for percent_results in results_saved:
        A_fit, p_fit, mean_infidelity, mean_per_depth, fit_info = fitModel(percent_results[1],
                                                                           percent_results[2],
                                                                           qubits,
                                                                           show=False,
                                                                           uncertainty=True)
        print(f"percent {percent_results[0]}: {summary_line(fit_info)}")
        results_per_percent.append((
            percent_results[0],
            percent_results[1],
            percent_results[2],
            A_fit,
            p_fit,
            mean_infidelity,
            mean_per_depth
        ))

    plotMultipleBiRBTests(results_per_percent,
                          backend,
                          qubits,
                          file,
                          show=True)

    plotEvolutionPercent(results_per_percent,
                         backend,
                         file,
                         qubits,
                         show=True)

def main():

    parser = argparse.ArgumentParser(description="Run a BiRB experiment,\
                                                  or show the data from \
                                                  a previous experiment")

    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run an experiment")
    run_parser.add_argument("filepath", 
                            type=str, 
                            help="Path to the experiment definition file (.yaml)")

    show_parser = subparsers.add_parser("show", help="Show the data from a file")
    show_parser.add_argument("filepath", 
                             type=str, 
                             help="Path to the result of an experiment (.json)")
    show_parser.add_argument("datetime", 
                             type=str, 
                             help="Date and time of the execution")
    

    transpile_parser = subparsers.add_parser("transpile", help="Transpile circuits of an experiment")
    transpile_parser.add_argument("filepath", 
                                  type=str, 
                                  help="Path to the experiment definition file (.yaml)")

    args = parser.parse_args()

    if args.command == "run":
        loadAndRunExperiments(args.filepath)

    elif args.command == "show":
        readAndPlotExperiment(args.filepath, args.datetime)
    
    elif args.command == "transpile":
        loadAndPrepareExperiments(args.filepath)


if __name__ == '__main__':
    main()
