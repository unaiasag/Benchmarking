# Benchmarking

Test suite for quantum devices accessed via the cloud.


## BiRB and Clifford Volume Benchmarks

These two benchmarks are closely related and therefore share common code.


### Usage

The main script used to run benchmarks and visualize results is `main.py`. This
file provides two primary functionalities:

- **Run an experiment**:
  To execute an experiment, all relevant parameters must be defined in a YAML (`.yml`) file. These configuration files are stored in the `experiments_definition` directory. The structure of these files is explained later. To run an experiment, use the following command:

  ```bash
  python main.py run 'path/to/experiment_definition.yml'
  ```

  This command will run the experiment and store all resulting data in a file.

- **Show results**: 
    This option is used to generate and display plots from a
    file containing experiment data. To visualize the results of an experiment, use
    the following command:

    ```bash
      python main.py show 'path/to/experiment_result'
    ```


### Experiment definitions
To run the BiRB or Clifford Volume benchmarks, specific parameters must be
defined in a `.yml` file. This configuration file should follow the structure
outlined below:

```yml
config:
  user: string
  simulation_type: string
  output_path: string

experiments:
  - name: experiment_name 
    params:
      backend: string
      qubits: integer
      depths: list of integers
      circuits_per_depth: integer
      shots_per_circuit: integer
      percents: list of floats

```

First, we begin with the general configuration shared by all experiments. This
section includes the following parameters:

- **user**: A string specifying the IBM Quantum account username. The
corresponding credentials must be available in the environment where the
command is executed.
- **simulation_type**: Specifies the type of device used to run the
experiments. The available options are:
  - `"fake"`: Uses simulators that emulate the noise of a real quantum device.
  - `"aer"`: Uses Qiskit Aer simulators.
  - `"noiseless"`: Similar to `"fake"` but without noise.
  - `"real"`: *(To be implemented)*.
- **output_path**: The path to a directory where the experiment results will be stored.

After the general configuration, any number of experiments can be defined. Each
experiment will generate a separate output file containing its results. The
following parameters must be specified for each experiment:

- **name**: A name or identifier for the experiment.
- **backend**: The name of the IBM Quantum backend (real or simulated) on which
the experiment will run.
- **qubits**: The number of qubits to be used in the experiment.
- **depths**: A sorted list (in increasing order) specifying the circuit depths
(i.e., the number of layers) to test.
- **circuits_per_depth**: The number of random Clifford circuits to run for
each specified depth.
- **shots_per_circuit**: The number of measurement shots for each circuit
execution.
- **percents**: A list of percentages used to configure the layers within
circuits. For each value in the list, circuits will be run at various depths
with layers configured to that percentage.

An example of this definition file is:

```yml
config:
  user: "david"
  simulation_type: "fake"
  output_path: "experiments_results"

experiments:
  - name: ibm_fake_torino_3q
    params:
      backend: "fake_torino"
      qubits: 3
      depths: [1, 2, 4, 6, 17, 36, 65, 100, 150, 220]
      circuits_per_depth: 100
      shots_per_circuit: 10000
      percents: [0.5, 0.7, 1.0]

  - name: ibm_fake_torino_4q
    params:
      backend: "fake_torino"
      qubits: 4
      depths: [1, 2, 4, 6, 17, 36, 65, 100, 150, 220]
      circuits_per_depth: 100
      shots_per_circuit: 10000
      percents: [0.5, 0.7, 1.0]
```

#### Clifford Volume

To define a Clifford Volume experiment, configure all the required parameters
as desired. However, the `depths` list must be set to `[1]`, as the Clifford
Volume metric is computed using only depth-1 circuits.

#### BiRB

To define a BiRB experiment, set all the parameters as previously described,
without any specific restrictions. However, if the data from the BiRB
experiment is also intended to be used for computing Clifford Volume, the
`depths` list must include the value `1`.



### Obtained data
After running one experiment definition `yml` file there will be one `json`
file for each experiment definition in the `yml` file that contains for each
percent all the polarization of the channel for each circuit. With this data
one can calculate the following things:

- The entanglement infidelity of the channel of a circuit that is the percent
of a clifford unitary free of SPAM errors. This is the main propuse of the BiRB
benchmark. 

- The entanglement infidelity of the channel of a circuit that is the percent
of a clifford unitary including SPAM errors. This is the main propuse of the
Clifford Volume benchmark. 

### Obtained Data

After executing an experiment defined in a `.yml` file, a separate `.json` file
is generated for each experiment entry. Each of these files contains, for every
specified percentage, the polarization values of the quantum channel at the
time each circuit is executed.

This data can be used to compute the following metrics:

- **Entanglement infidelity excluding SPAM errors**: This represents the
fraction of Clifford unitaries that are free from state preparation and
measurement (SPAM) errors. It is the primary objective of the BiRB benchmark.

- **Entanglement infidelity including SPAM errors**: This represents the
fraction of Clifford unitaries affected by SPAM errors. It is the primary focus
of the Clifford Volume benchmark.
 


### Workflow, platforms and options (PCRB)

An experiment has two steps, both driven by the same YAML file:

```bash
python main.py transpile experiments_definition/<file>.yml   # binary search, qubit selection, circuits
python main.py run experiments_definition/<file>.yml         # execution, fit and results
```

`transpile` writes, for every percent, `<circuits_path>/<name>/mu_<percent>/config.json`
and `depth_<d>.pk`. Percents already prepared with the same settings are skipped,
so an interrupted `transpile` can simply be run again. `run` executes the stored
circuits; the counts are saved after every chunk of circuits in
`mu_<percent>/execution_checkpoint.json`, so an interrupted `run` resumes where it
stopped when the same command is run again. Each execution writes its files in
its own folder `<output_path>/<name>_<date>/`: `results_*.json`, `counts_*.json` (counts of every circuit) and the calibration
right before (`*_before.*`) and right after the execution. Every JSON file has a
`format_version`. The `output_path` and `circuits_path` folders must exist.

The executed circuits are kept for reporting and are never overwritten. On a
real execution, `run` writes `circuits_manifest.json` in the execution folder
(SHA-256 of `config.json` and every `depth_*.pk`, without copying them) and a
copy of each checkpoint (`execution_checkpoint_mu_<percent>.json`: raw counts in
execution order, jobs, times), and makes the circuit files read-only. Where the
circuits were transpiled, `python3 -m utils.circuit_archive <output_path>/<name>_<date>`
checks them against the manifest and places them in `<name>_<date>/circuits/`
(hard links, so they take no extra space), writes `SHA256SUMS` and makes the
execution folder read-only (`--circuits <folder>` if the experiment folder was
renamed). For QMIO, `qmio/sync_qmio.sh results` does this automatically.

Keys of `config`:

| Key | Meaning |
|---|---|
| `platform` | `ibm` (default) or `qmio` |
| `user` | IBM account name (IBM only) |
| `simulation_type` | IBM: `real`, `fake`, `noiseless`, `aer`; QMIO: `real` (QPU) or `fake` (FakeQmio) |
| `execution_mode` | IBM only: `job` or `session` |
| `output_path`, `circuits_path` | results and prepared circuits |
| `chunk_size` | circuits per execution call (default: all at once on IBM, 100 on QMIO) |
| `qmio_calibrations_path` | QMIO calibration folder (default `$QMIO_CALIBRATIONS`) |

Optional keys of `params`: `layer_rounding` (`floor`, default, or `ceil`),
`reference_tries` and `calibration_layers` (sizes of the binary search, 5000),
`same_layout_for_all_percents` (default `true`: every percent of an experiment
runs on the qubits selected for the first one) and `layout` (list of physical
qubits to use instead of selecting them).

#### QMIO (CESGA)

The QMIO platform uses `qmiotools` (`QmioBackend` for the QPU, `FakeQmio` for a
noisy simulation with the same calibration). From `CV_and_birb_benchmark`:

```bash
sbatch qmio/submit_check.sh                        # environment, calibration, bit order on the QPU
sbatch qmio/submit_transpile.sh experiments_definition/qmio_example.yml
sbatch qmio/submit_check.sh transpiled_circuits/qmio_7q/mu_0.01   # optional: a few prepared circuits
sbatch qmio/submit_run.sh experiments_definition/qmio_example.yml # repeat if it reaches the time limit
```

Transpile and run with the same Qiskit version (pickled circuits are not
portable across versions), i.e. both inside the QMIO modules (`qmio/modules.sh`),
or transpile on another computer with the same versions and upload the circuits.
The `qpu` partition has a single node, so transpiling there occupies the QPU.

Transpiling on another computer:

```bash
# once: environment with the same versions as QMIO
conda create -n qiskit-qmio python=3.11
conda activate qiskit-qmio
pip install qiskit==2.2.3 qiskit-aer==0.17.2 numpy==1.26.4 scipy==1.13.0 \
            matplotlib networkx rich pyyaml qmio==0.1.3
pip install --no-deps git+https://github.com/gomeztato/qmiotools.git@88c30d9   # 0.2.1
conda env config vars set ZMQ_SERVER=none QMIO_CALIBRATIONS=$HOME/qmio_calibrations
# access data (user, host) in qmio/qmio_access.local, ignored by git

# every day (calibrations change at 12:00)
qmio/sync_qmio.sh calibrations                       # latest calibration file
python main.py transpile experiments_definition/<file>.yml
qmio/sync_qmio.sh circuits <name> experiments_definition/<file>.yml
# on QMIO: sbatch qmio/submit_run.sh experiments_definition/<file>.yml
qmio/sync_qmio.sh results [<name>_<date>]            # bring the results back (all, or one execution)
                                                     # and archive the executed circuits with them
```

`sync_qmio.sh` never overwrites: `circuits` stops if the experiment already exists
on QMIO, `get-circuits` and `results <folder>` stop if the folder exists here, and
`results` without a folder only adds missing files.

### Tests

The tests run offline (fake IBM backends with a mock sampler; FakeQmio with
synthetic calibration files when `qmiotools` is installed) and use only the
standard library `unittest`. From `CV_and_birb_benchmark`:

```bash
python -W ignore -m unittest discover -s tests
```

### Structure 
The code and the results of this benchmark is inside the folder `CV_and_birb_bechmark`
.This folder contains a project designed to execute the BiRB and Clifford
Volume over varying percentages of Clifford circuits. The project is organized
as follows:

- `birb_test`: Directory containing the implementation of the classes.

- `utils`: Directory containing utility functions used by the main script.

- `main.py`: Primary script with two executable functions:
    - run: Executes a set of experiments based on the parameters defined in a
            `yml` configuration file.

    - show: Loads the results of an experiment from a `json` file, generates the
    corresponding graphical outputs, and saves them.

- `experiment_results`: Directory that stores data generated from executed
experiments.

- `experiments_definition`: Directory containing the parameter configurations
for each experiment, stored in `yml` format.

- `images_results`: Directory containing graphical outputs generated from the
experiments.

- `requirements.txt`: Specifies the versions of the packages required to run
the code.
