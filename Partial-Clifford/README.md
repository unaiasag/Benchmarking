# Partial Clifford Randomized Benchmark (PCRB)

Implementation of the Partial Clifford Randomized Benchmark of the QuSquare
suite: random signed Paulis and stabilizer states, layers made of a fraction μ
of random Cliffords, a decay over several depths and its fit (the "BiRB"
protocol); depth 1 alone gives the Clifford Volume. The same code runs on every
platform; what depends on the provider of the quantum processor is isolated in
`platforms/<name>/`.


## Structure

```
Partial-Clifford/
├── main.py                 # command line: transpile, run, show
├── requirements.txt
├── core/                   # benchmark shared by every platform
│   ├── benchmark.py        # BiRBTest: Paulis, stabilizer states, layers, layout, transpilation, execution
│   ├── benchmark_cp.py     # BiRBTestCP: μ-fraction layers and binary search of the adapted percent
│   ├── execution_plan.py   # interleaved order of the depths and readout reference circuits
│   ├── execution_checkpoint.py  # chunked execution that resumes after an interruption
│   ├── experiment.py       # workflow: prepare, run, fit, plots and saved files
│   ├── circuit_archive.py  # manifest and archive of the executed circuits
│   ├── fit.py              # official fit, goodness of fit, bootstrap error, nonlinear check
│   ├── reanalyze.py        # fit and uncertainty of existing results (no new execution)
│   ├── combine_runs.py     # combination of batches of the same experiment
│   └── platform.py         # Platform interface and make_platform()
├── platforms/
│   ├── ibm/
│   │   ├── platform.py     # IBMPlatform (qiskit-ibm-runtime; real, and Aer simulation: fake, noiseless)
│   │   └── experiments/    # YAML definitions (simulation/: fake backends)
│   └── qmio/
│       ├── platform.py     # QmioPlatform (qmiotools; QPU and FakeQmio)
│       ├── experiments/    # YAML definitions
│       └── scripts/        # SLURM scripts, sync_qmio.sh, check_qmio.py
└── tests/                  # offline tests (unittest)
```

Each platform folder also holds, ignored by git, its data: `results/` (one
folder per execution), `circuits/` (transpiled circuits) and `figures/`. The
results and circuits are archived in Zenodo; the last version with results in
git is the tag `results-in-git`.

### Adding a platform

A platform implements the interface `Platform` of `core/platform.py`: create
the backend whose `Target` is used for transpilation, execute a list of
transpiled circuits and return their counts, and take a snapshot of the
calibration. Write it in `platforms/<name>/platform.py`, add it to
`make_platform()` and put its YAML files in `platforms/<name>/experiments/`
(with `config.platform: "<name>"`). If a platform needs a different
workflow, its folder can have its own entry point and reuse only parts of
`core` (for example the fit or the execution plan).

Note: the platform folders are subpackages of `platforms` on purpose. A
top-level package called `qmio` would hide the installed `qmio` package that
`qmiotools` imports.


## Usage

Run every command from `Partial-Clifford`. An experiment has two steps, both
driven by the same YAML file:

```bash
python main.py transpile platforms/<platform>/experiments/<file>.yml   # binary search, qubit selection, circuits
python main.py run platforms/<platform>/experiments/<file>.yml         # execution, fit and results
python main.py show platforms/<platform>/experiments/<file>.yml <date> # re-fit and re-plot a results file
```

Every mode, also the simulations, executes the circuits prepared by
`transpile`, so a simulation runs exactly the circuits that would run on the
device.

`transpile` writes, for every percent, `<circuits_path>/<name>/mu_<percent>/config.json`
and `depth_<d>.pk`. Percents already prepared with the same settings are skipped,
so an interrupted `transpile` can simply be run again. `run` executes the stored
circuits; the counts are saved after every chunk of circuits in
`mu_<percent>/execution_checkpoint.json`, so an interrupted `run` resumes where it
stopped when the same command is run again. Each execution writes its files in
its own folder `<output_path>/<name>_<date>/`: `results_*.json`, `counts_*.json`
(counts of every circuit), the calibration right before (`*_before.*`) and right
after the execution, and the plots. Every JSON file has a `format_version`. The
`output_path` and `circuits_path` folders must exist.

The circuits of all depths are executed interleaved (round-robin), with a pair
of readout reference circuits (|0...0⟩ and |1...1⟩) every `reference_every`
circuits (see `core/execution_plan.py`), so a slow drift of the readout during
the execution affects every depth equally. The references also measure that drift:
`readout_references` in the results stores P(0|0) and P(1|1) of every qubit
for each block, and a χ² test of homogeneity per qubit and state (are the
blocks compatible with one probability, given the binomial noise of their
shots?). A warning is printed when its p-value is below 0.01 divided by the
number of tests (Bonferroni), and the warning gives χ²/dof as the size of the
drift.

The executed circuits are kept for reporting and are never overwritten. On a
real execution, `run` writes `circuits_manifest.json` in the execution folder
(SHA-256 of `config.json` and every `depth_*.pk`, without copying them) and a
copy of each checkpoint (`execution_checkpoint_mu_<percent>.json`: raw counts in
execution order, jobs, times), and makes the circuit files read-only. Where the
circuits were transpiled,

```bash
python3 -m core.circuit_archive <output_path>/<name>_<date> --circuits-root <circuits_path>
```

checks them against the manifest and places them in `<name>_<date>/circuits/`
(hard links, so they take no extra space), writes `SHA256SUMS` and makes the
execution folder read-only (`--circuits <folder>` if the experiment folder was
renamed). For QMIO, `sync_qmio.sh results` does this automatically.


### Fit and its uncertainty

The official fit is the same for every result: the depths with mean ≥ 3·SEM
(truncated at the first unresolved one) and a straight line fitted to
log(mean) without weights, with the bounds A ≤ 1 and p ≤ 1;
r = (4^N − 1)/4^N · (1 − p). `fit_per_percent` in the results stores, besides
r, A and p (see `core/fit.py`):

- `bounds_active`: which bound is active in the fit (with a warning).
- `goodness_of_fit`: χ² of the exponential model on the depths used and its
  p-value; a rejection (p < 0.01) is only flagged and reported, r is not
  changed.
- `bootstrap`: the official rule applied to 2000 resamples of the circuits
  (with replacement, within each depth; seed 5, stored): standard deviation of
  r, 68 % and 95 % intervals, and the fraction of resamples with r ≤ 0.1 and in
  the window [0.09, 0.1]. It reuses the measured value of every circuit (no new
  execution) and gives the statistical error only.
- `nonlinear_fit`: weighted fit of A·p^d over all the depths, with the same
  bounds, as a check of the sensitivity to the fit method; a warning is given
  when it and the official r fall on different sides of 0.1.

For results that already exist (nothing is modified):

```bash
python -m core.reanalyze <results>/<run> [<results>/combined/<name> ...] --output platforms/<platform>/analysis
```

writes `analysis_<name>.json` per result, with the recomputed official fit (and
whether it matches the stored r), its uncertainty and the warnings.


### Combining batches

An experiment executed in several batches (same percent, adapted percent,
depths, layout and shots, different random circuits) is combined with

```bash
python -m core.combine_runs <results>/<run 1> <results>/<run 2> --output <results>/combined/<name>
```

The executions are not modified. The new folder receives `results_<name>.json`
with the joined per-circuit values (same `results_saved` format as an
execution), the official fit of the combination (`fitModel`), the fit of each
batch, a compatibility test of the batches (χ² of their means at every depth),
a bootstrap of the official rule (resampling within each batch) and weighted
nonlinear fits, one of them with a common p and one A per batch. It refuses to
combine batches that are not comparable (another plateau of the binary search,
other qubits or depths, or the same circuits twice) and never overwrites.
It also draws the figures of an execution (fit curve, infidelity per
percent) and `Batches_<name>.png`, with the mean of every batch
at every depth and the fits (`--no-plots` to skip them; `--plot <combined
folder>` redraws them).


## Experiment definitions

```yml
config:
  platform: "ibm"
  user: "david"
  simulation_type: "fake"
  output_path: "platforms/ibm/results"
  circuits_path: "platforms/ibm/circuits"

experiments:
  - name: ibm_fake_torino_3q
    params:
      backend: "fake_torino"
      qubits: 3
      depths: [1, 2, 4, 6, 17, 36, 65, 100, 150, 220]
      circuits_per_depth: 100
      shots_per_circuit: 10000
      percents: [0.5, 0.7, 1.0]
```

Keys of `config`:

| Key | Meaning |
|---|---|
| `platform` | `ibm` (default) or `qmio` |
| `user` | IBM account name, only to run on an IBM device (`simulation_type: real`); its credentials must be available |
| `simulation_type` | `real` (the device) or a simulation of the prepared circuits. IBM: `fake` (Aer with the noise stored in the fake backend; reproducible, no account) or `noiseless` (ideal Aer: every circuit should give 1); QMIO: `fake` (FakeQmio) |
| `execution_mode` | IBM only: `job` or `session` |
| `output_path`, `circuits_path` | results and prepared circuits (`platforms/<platform>/results` and `.../circuits`) |
| `chunk_size` | circuits per execution call (default: all at once on IBM, 100 on QMIO) |
| `reference_every` | benchmark circuits between two pairs of readout references (default 100; 0: none) |
| `qmio_calibrations_path` | QMIO calibration folder (default `$QMIO_CALIBRATIONS`) |

Keys of each experiment (`params`):

- **backend**: IBM backend (real or fake) or `qmio`.
- **qubits**: number of qubits.
- **depths**: increasing list of depths (numbers of layers). The Clifford
  Volume uses only depth 1, so include `1` if the data will also be used for it.
- **circuits_per_depth**, **shots_per_circuit**.
- **percents**: fractions μ of a random Clifford in each layer; each percent is
  prepared in its own folder `mu_<percent>`.
- Optional: `layer_rounding` (`floor`, default, or `ceil`), `reference_tries`
  and `calibration_layers` (sizes of the binary search, 5000),
  `same_layout_for_all_percents` (default `true`: every percent of an
  experiment runs on the qubits selected for the first one), `layout` (list
  of physical qubits to use instead of selecting them) and `seed`
  (non-negative integer).
- **seed**: every random choice of `transpile` (layout-selection circuits,
  binary-search pool, Paulis, stabilizer states, Cliffords, starting layers,
  transpiler) comes from it, through independent streams per percent (so
  fixing the layout by hand does not change the circuits). Without `seed` a
  random one is generated. It is always stored in `config.json` (`seed`,
  `seed_source`, `transpiler_seed`), so the circuits can be regenerated with
  the same versions of Qiskit and numpy. A new batch of an experiment needs a
  different seed (or none), otherwise it repeats the circuits.


## QMIO (CESGA)

The QMIO platform uses `qmiotools` (`QmioBackend` for the QPU, `FakeQmio` for a
noisy simulation with the same calibration). The scripts are in
`platforms/qmio/scripts` (below, `S=platforms/qmio/scripts`):

```bash
sbatch $S/submit_check.sh                        # environment, calibration, bit order on the QPU
sbatch $S/submit_transpile.sh platforms/qmio/experiments/qmio_example.yml
sbatch $S/submit_check.sh platforms/qmio/circuits/qmio_7q/mu_0.01   # optional: a few prepared circuits
sbatch $S/submit_run.sh platforms/qmio/experiments/qmio_example.yml # repeat if it reaches the time limit
```

Transpile and run with the same Qiskit version (pickled circuits are not
portable across versions), i.e. both inside the QMIO modules (`$S/modules.sh`),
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
# access data (user, host, QMIO_DIR) in $S/qmio_access.local, ignored by git

# every day (calibrations change at 12:00)
$S/sync_qmio.sh calibrations                       # latest calibration file
python main.py transpile platforms/qmio/experiments/<file>.yml
$S/sync_qmio.sh circuits <name> platforms/qmio/experiments/<file>.yml
# on QMIO: sbatch $S/submit_run.sh platforms/qmio/experiments/<file>.yml
$S/sync_qmio.sh results [<name>_<date>]            # bring the results back (all, or one execution)
                                                   # and archive the executed circuits with them
```

`sync_qmio.sh` uses the same folders (`platforms/qmio/circuits`,
`platforms/qmio/results`) here and on QMIO, inside `QMIO_DIR` (the
`Partial-Clifford` folder there). It never overwrites: `circuits` stops if the
experiment already exists on QMIO, `get-circuits` and `results <folder>` stop if
the folder exists here, and `results` without a folder only adds missing files.


## Tests

The tests run offline (fake IBM backends with a mock sampler; FakeQmio with
synthetic calibration files when `qmiotools` is installed) and use only the
standard library `unittest`. From `Partial-Clifford`:

```bash
python -W ignore -m unittest discover -s tests
```
