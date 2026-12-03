import math
#from typing import override
try:
    from typing import override              # Python >= 3.12
except ImportError:
    try:
        from typing_extensions import override
    except ImportError:                      # only a marker: no behaviour
        def override(func):
            return func
import numpy as np
import json
import statistics
import sys

from qiskit import QuantumCircuit
from qiskit.quantum_info import random_clifford
from qiskit.converters import circuit_to_dag
from rich.console import Console
from rich.panel import Panel
from rich.align import Align
from rich.table import Table

from core.benchmark import BiRBTest
from core.benchmark import count_2q_gates, depth_2q_gates, FORMAT_VERSION, is_connected_subset

class BiRBTestCP(BiRBTest):
    """
    Class for testing BiRB on circuits composed of layers where only a
    percentage of each layer consists of a Clifford circuit.

    The protocol defines a mu-fraction layer as a contiguous portion of the
    *native* (transpiled) circuit of a random Clifford unitary. Since a portion
    of the native circuit is in general not a Clifford operation, the layers
    are instead taken from the abstract Clifford circuit
    (`Clifford.to_circuit()`) with an *adapted percent* mu~. mu~ is found by a
    binary search so that a single layer (a mu~-portion of the abstract circuit,
    transpiled on its own) contains, on average, the same number of two-qubit
    gates as a single mu-portion of the native circuit.

    Both quantities are computed on the same physical qubits and with the same
    pass manager used for the executed circuits (fixed layout and coupling map
    restricted to the selected qubits), so that the routing overhead is
    included consistently on both sides. Comparing single layers makes mu~
    independent of the depths chosen for the experiment.

    The benchmark circuits themselves are transpiled as a whole, with barriers
    between layers (no gate optimization across layers, but routing is shared
    by all layers). Hence the two-qubit gates per layer of the executed
    circuits can differ from the single-layer value and depend on the depth;
    they are measured on the stored circuits and saved per depth.

    Args:
        Same as BiRBTest, except for `percent`, which specifies the percentage
        of the Clifford layer used in each test circuit.
    """

    def __init__(self, qubits, depths, sim_type, execution_mode, backend_name, account_name,
                 circuits_per_depth=int(1e5), shots_per_circuit=int(1e5),
                 percent=0.5, layer_rounding="floor", reference_tries=5000,
                 calibration_layers=5000, fixed_layout=None, fixed_layout_source=None,
                 platform="ibm", platform_options=None, seed=None):

        """
            Before constructing any layer, we call a function to compute the
            appropriate circuit percentage to use.

            Args:
                layer_rounding (str): Number of DAG layers kept from a circuit
                    of depth d for a fraction p:
                        - "floor" (default): floor(p * d), as in the QuSquare
                          protocol box and the original code. It gives empty
                          (identity) layers when p * d < 1, so small fractions
                          are reached on average: the result is interpreted as
                          the error of a layer with the mean two-qubit gate
                          content (measured on the executed circuits).
                        - "ceil": ceil(p * d), as in the definition of
                          mu-fraction circuits in QuSquare. Never empty for
                          p > 0, but the smallest layer is one DAG layer of
                          `Clifford.to_circuit()`, so fractions below that
                          cost cannot be reached (an error is raised).
                reference_tries (int): Random Clifford unitaries used to
                    estimate the reference metric (mu-fraction of the native
                    circuit).
                calibration_layers (int): Size of the fixed set of random
                    Clifford circuits used at every step of the binary search.
                fixed_layout (list[int] | None): Physical qubits to use instead
                    of selecting them (for example, the qubits selected for
                    another percent of the same experiment). They must be
                    connected and have a non-zero estimated success
                    probability on the current calibration.
                fixed_layout_source (str | None): Where the fixed layout comes
                    from (stored in config.json).
                platform (str): "ibm" (default) or "qmio".
                platform_options (dict | None): Platform-specific options.
                seed (int | None): Seed of the experiment (see BiRBTest);
                    each percent gets its own random streams from it.
        """

        super().__init__(qubits, depths, sim_type, execution_mode, backend_name, account_name,
                         circuits_per_depth, shots_per_circuit,
                         platform=platform, platform_options=platform_options, seed=seed)

        self.fixed_layout = None if fixed_layout is None else [int(q) for q in fixed_layout]
        self.fixed_layout_source = fixed_layout_source

        if layer_rounding not in ("ceil", "floor"):
            raise ValueError(f"layer_rounding must be 'ceil' or 'floor', got {layer_rounding}")
        self.layer_rounding = layer_rounding

        self.percent = percent
        # The random streams depend on the percent: restart them with it
        self._startRandomStreams()

        # Relative tolerance of the binary search: |layer - reference| must be
        # below tolerance * reference.
        self.tolerance = 0.02

        # Number of random Clifford unitaries used to estimate the reference
        # metric (mu-fraction of the native circuit).
        self.reference_tries = reference_tries

        # Size of the fixed set of random Clifford circuits (common random
        # numbers) used to evaluate every candidate of the binary search.
        self.calibration_layers = calibration_layers

        # Iteration cap of the binary search. The search halves a list of
        # plateaus, so 60 iterations would cover 2^60 of them: reaching the
        # cap never means slow convergence.
        self.max_search_iterations = 60

        # Transpiler seed used during the search, so that the metric is a
        # deterministic function of the percent on the fixed set of circuits.
        self.search_seed = 1234

        # Details of the binary search (stored in config.json)
        self.search_info = None

        self.adapted_percent = -1
        self.depth_2q_gate = -1
        self.quantity_2q_gate = -1
        self.measured_2q_per_depth = None

    def get2qDepth(self):
        assert(self.depth_2q_gate >= 0)
        return self.depth_2q_gate

    def get2qQuantity(self):
        assert(self.quantity_2q_gate >= 0)
        return self.quantity_2q_gate

    def getAdaptedPercent(self):
        assert(self.adapted_percent >= 0)
        return self.adapted_percent

    def getMeasured2qPerDepth(self):
        """
        Two-qubit gate metrics per layer measured on the executed circuits,
        keyed by depth, or None for experiments prepared with older versions.
        """
        return self.measured_2q_per_depth

    def _findPercent(self, type, tolerance):

        """
            Determine the adapted percentage such that a single layer (a
            portion of `Clifford.to_circuit()` transpiled on its own) has
            similar two-qubit gate metrics to a single `self.percent` portion
            of the native circuit of a Clifford unitary. Both metrics are
            computed on `self.subset` with the experiment pass manager.

            Every candidate percent is evaluated on the same fixed set of
            `self.calibration_layers` random Clifford circuits, with fixed
            random starting points and a fixed transpiler seed (common random
            numbers). The metric is then a deterministic step function of the
            percent: all the circuits of depth d gain one layer when p crosses
            k / d. The search is a bisection over these plateaus, and the
            adapted percent is the midpoint of the chosen plateau.

            Outcomes:
                - "within_tolerance": a candidate is within the relative
                  tolerance of the reference.
                - "closest_side_of_jump": the reference lies inside a jump of
                  the step function, so no percent can reach it; the plateau on
                  the side of the jump closest to the reference is returned and
                  a warning is printed.
                - An error is raised if the reference is 0, if it is above the
                  metric of the whole circuit, or if the iteration cap is
                  reached without collapsing the interval.

            Args:
                type (str): Specifies the metric used for comparison. Accepted values are:
                    - "depth": Compares the depth of two-qubit gates.
                    - "quantity": Compares the number of two-qubit gates.
                tolerance (float): Relative tolerance: the search stops when
                    |layer - reference| <= tolerance * reference.

            Return:
                adapted_percent (float): the adapted percent.
                metrics_reference (dict): metrics per layer of the
                    mu-fraction of the native circuit (the goal).
                metrics_layer (dict): metrics of a single layer at the
                    adapted percent, on the fixed set of circuits.
        """

        if(type == "depth"):
            metric_name = "Gate depth"
        elif(type == "quantity"):
            metric_name = "Gate quantity"
        else:
            raise Exception (f"Parameter {type} not valid")

        console = Console()

        # Reference: mu-fraction of the native circuit (transpile the
        # unitary, then take the percent)
        ref = self._getDepthCircuit("transpile_slice", self.reference_tries, self.percent,
                                    seed_transpiler=self.search_seed)
        metrics_reference = {"Gate depth": ref[0], "Gate quantity": ref[1]}
        reference_sem = {"Gate depth": ref[2], "Gate quantity": ref[3]}
        target = metrics_reference[metric_name]

        if target <= 0:
            raise ValueError(
                f"percent={self.percent} is too small: the reference portions of the "
                f"native circuit contain no two-qubit gates, so there is nothing to match.")

        abs_tolerance = tolerance * target

        # Fixed set of circuits (common random numbers): Clifford circuit,
        # its DAG layers and a random number that fixes the starting layer.
        pool = []
        for _ in range(self.calibration_layers):
            circuit = random_clifford(self.qubits, seed=self.rng).to_circuit()
            pool.append((circuit, list(circuit_to_dag(circuit).layers()), float(self.rng.random())))

        evaluations = {}

        def evaluate(percent):
            if percent not in evaluations:
                d, q, sd, sq = self._getDepthCircuit(
                    "layer", len(pool), percent, pool=pool,
                    seed_transpiler=self.search_seed)
                evaluations[percent] = {"Gate depth": d, "Gate quantity": q,
                                        "Gate depth SEM": sd, "Gate quantity SEM": sq}
            return evaluations[percent]

        # With ceil the smallest portion is one DAG layer, so the search can
        # only reach goals above the cost of a single layer.
        if self.layer_rounding == "ceil":
            min_metric = evaluate(1e-12)[metric_name]
            if target < min_metric - abs_tolerance:
                raise ValueError(
                    f"percent={self.percent} is too small for layer_rounding='ceil': "
                    f"the goal ({target:.3f} two-qubit gates per "
                    f"layer) is below the cost of a single DAG layer of "
                    f"Clifford.to_circuit() ({min_metric:.3f}). Use a larger percent or "
                    f"layer_rounding='floor'.")

        # With floor (and ceil) the number of layers of a circuit of depth d
        # only changes when the percent crosses k / d, so the metric on the
        # fixed set is constant between consecutive breakpoints k / d. The
        # binary search runs over these plateaus (represented by their
        # midpoints), which gives the same result as halving [0, 1] until the
        # interval collapses, with far fewer evaluations.
        pool_depths = {len(dag_layers) for _, dag_layers, _ in pool}
        breakpoints = sorted({0.0, 1.0} | {k / d for d in pool_depths for k in range(1, d)})
        plateaus = list(zip(breakpoints[:-1], breakpoints[1:]))

        def midpoint(index):
            start, end = plateaus[index]
            return (start + end) / 2

        lo, hi = 0, len(plateaus) - 1
        status = None
        iterations = 0
        adapted_percent = None

        # Binary search over the plateaus
        while lo <= hi:
            iterations += 1
            if iterations > self.max_search_iterations:
                raise RuntimeError(
                    f"The binary search did not reach the desired percent: no candidate "
                    f"within {tolerance:.2%} of the reference ({target:.4f}) after "
                    f"{self.max_search_iterations} iterations.")

            index = (lo + hi) // 2
            mid_percent = midpoint(index)
            metrics = evaluate(mid_percent)
            difference = metrics[metric_name] - target

            table = Table(title=f"🔎 Binary search step {iterations} "
                                f"(percent {mid_percent:.8f}, plateau {index + 1}/{len(plateaus)})",
                          border_style="green")
            table.add_column("Metric", justify="left", style="cyan", no_wrap=True)
            table.add_column("Goal", justify="center")
            table.add_column("Obtained", justify="center")
            for name in ("Gate quantity", "Gate depth"):
                table.add_row(name, f"{metrics_reference[name]:.4f}", f"{metrics[name]:.4f}")
            table.add_row("Relative difference", f"{tolerance:.2%} allowed",
                          f"{difference / target:+.2%}")
            console.print(table)

            if abs(difference) <= abs_tolerance:
                status = "within_tolerance"
                adapted_percent = mid_percent
                break

            if difference < 0:
                lo = index + 1
            else:
                hi = index - 1

        jump = None
        if status is None:
            # The reference lies between plateau `hi` and plateau `lo` = hi + 1
            if lo >= len(plateaus):
                raise ValueError(
                    f"percent={self.percent} cannot be reached: the reference "
                    f"({target:.4f}) is above the metric of the largest portions of "
                    f"Clifford.to_circuit() ({evaluate(midpoint(len(plateaus) - 1))[metric_name]:.4f}).")
            if hi < 0:
                raise ValueError(
                    f"percent={self.percent} cannot be reached: the reference "
                    f"({target:.4f}) is below the metric of the smallest portions "
                    f"({evaluate(midpoint(0))[metric_name]:.4f}).")
            status = "closest_side_of_jump"
            low_percent, up_percent = midpoint(hi), midpoint(lo)
            low_metrics, up_metrics = evaluate(low_percent), evaluate(up_percent)
            jump = {
                "breakpoint": plateaus[lo][0],
                "low_percent": low_percent,
                "low_metrics": low_metrics,
                "up_percent": up_percent,
                "up_metrics": up_metrics,
            }
            if abs(low_metrics[metric_name] - target) <= abs(up_metrics[metric_name] - target):
                adapted_percent = low_percent
            else:
                adapted_percent = up_percent
            console.print(
                f"[bold yellow]⚠️  The reference ({target:.4f}) lies inside a jump of the "
                f"metric ({low_metrics[metric_name]:.4f} → {up_metrics[metric_name]:.4f} at "
                f"percent {plateaus[lo][0]:.8f}); no percent reaches it within "
                f"{tolerance:.2%}. Using the closest side: percent {adapted_percent:.8f} "
                f"({evaluations[adapted_percent][metric_name]:.4f}).[/]")

        metrics_layer = evaluations[adapted_percent]
        layer_sem = {"Gate depth": metrics_layer["Gate depth SEM"],
                     "Gate quantity": metrics_layer["Gate quantity SEM"]}

        noisy = max(reference_sem[metric_name], layer_sem[metric_name]) > abs_tolerance / 2
        if noisy:
            console.print(
                f"[bold yellow]⚠️  Statistical error of the metrics (reference "
                f"{reference_sem[metric_name]:.4f}, layer {layer_sem[metric_name]:.4f}) is "
                f"above half the tolerance ({abs_tolerance / 2:.4f}); consider increasing "
                f"reference_tries / calibration_layers.[/]")

        self.search_info = {
            "metric": metric_name,
            "status": status,
            "relative_tolerance": tolerance,
            "iterations": iterations,
            "max_iterations": self.max_search_iterations,
            "num_plateaus": len(plateaus),
            "reference_tries": self.reference_tries,
            "calibration_layers": self.calibration_layers,
            "reference_sem": reference_sem,
            "layer_sem": layer_sem,
            "sem_above_half_tolerance": noisy,
            "relative_difference": (metrics_layer[metric_name] - target) / target,
            "jump": jump,
        }

        return adapted_percent, metrics_reference, {
            "Gate depth": metrics_layer["Gate depth"],
            "Gate quantity": metrics_layer["Gate quantity"]}

    def _getDepthCircuit(self, method, num_tries, percent, pool=None, seed_transpiler=None):
        """
            Compute the mean two-qubit gate depth and number of two-qubit gates
            *per layer*, transpiling with the experiment pass manager (fixed
            layout on `self.subset`, routing restricted to it).

            Args:
                method (str): Strategy used to build the circuits.
                    Accepted values are:
                        - "transpile_slice": (reference) construct a random
                          Clifford unitary, transpile it, and extract a
                          `percent` portion of the resulting native circuit.
                          One portion is one layer.
                        - "layer": build single layers as in the benchmark
                          (a `percent` portion of `Clifford.to_circuit()`,
                          starting at a random position) and transpile each
                          one on its own.

                num_tries (int): Number of random circuits used to estimate the metrics.

                percent (float): Fraction of the circuit used for each layer.

                pool (list | None): For "layer": fixed set of
                    (circuit, DAG layers, random number) used instead of new
                    random circuits (common random numbers).

                seed_transpiler (int | None): Transpiler seed.

            Returns:
                - The average depth of the two-qubit gates per layer.
                - The average number of two-qubit gates per layer.
                - The standard error of the mean of the depth.
                - The standard error of the mean of the number of gates.
        """

        console = Console()
        console.print(f"[bold magenta]⚙️  Computing {method} "
                      f"circuit metrics ({num_tries} circuits)...[/bold magenta]")

        pm = self._buildPassManager(self.subset, seed_transpiler=seed_transpiler)

        # Circuits are transpiled in batches and only their metrics are kept:
        # the transpiled circuits span the whole device, so keeping thousands
        # of them at once can exhaust the memory.
        batch_size = 250
        depths, gates = [], []

        if(method == "transpile_slice"):
            for start in range(0, num_tries, batch_size):
                circuits = []
                for _ in range(min(batch_size, num_tries - start)):
                    qc = QuantumCircuit(self.qubits)
                    qc.append(random_clifford(self.qubits, seed=self.rng), range(self.qubits))
                    circuits.append(qc)

                for tc in pm.run(circuits):
                    portion = self._getPercent(tc, percent)
                    depths.append(depth_2q_gates(portion))
                    gates.append(count_2q_gates(portion))

        elif(method == "layer"):
            total = len(pool) if pool is not None else num_tries
            for start in range(0, total, batch_size):
                if pool is not None:
                    # Fixed set of circuits and starting points
                    layers = [self._getPercent(circuit, percent, u=u, layers=dag_layers)
                              for circuit, dag_layers, u in pool[start:start + batch_size]]
                else:
                    # The layers are generated with the candidate percent
                    previous_percent = self.adapted_percent
                    self.adapted_percent = percent
                    try:
                        layers = [self._generateRandomLayer()[1]
                                  for _ in range(min(batch_size, total - start))]
                    finally:
                        self.adapted_percent = previous_percent

                for tc in pm.run(layers):
                    depths.append(depth_2q_gates(tc))
                    gates.append(count_2q_gates(tc))

        else:
            raise Exception(f"Method {method} not valid")

        def sem(values):
            return statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0

        return statistics.mean(depths), statistics.mean(gates), sem(depths), sem(gates)

    def _layoutSelectionCircuits(self, num_circuits=200):
        """
        Circuits used to select the physical qubits of the experiment: full
        random Clifford unitaries, i.e. the operations whose fractions define
        the benchmark layers. The layout has to be fixed before computing the
        adapted percent, since the routing overhead depends on it.
        """
        return [random_clifford(self.qubits, seed=self.rng).to_circuit() for _ in range(num_circuits)]

    def _useFixedLayout(self, layout, source=None):
        """
        Use given physical qubits instead of selecting them. They are checked
        on the current calibration: the right number of distinct qubits of the
        backend, connected, and with a non-zero estimated success probability
        for the layout-scoring circuits (no instruction with error 1).

        Returns:
            list[int]: The layout, stored in self.layout_selection with
                       method "fixed".
        """
        layout = [int(q) for q in layout]
        if len(layout) != self.qubits or len(set(layout)) != len(layout):
            raise ValueError(f"The fixed layout {layout} must have {self.qubits} distinct qubits")
        if any(q < 0 or q >= self.backend.num_qubits for q in layout):
            raise ValueError(f"The fixed layout {layout} has qubits outside the backend "
                             f"(0..{self.backend.num_qubits - 1})")
        if not is_connected_subset(self.backend, layout):
            raise ValueError(f"The fixed layout {layout} is not connected on {self.backend_name}")

        scoring_circuits = []
        for circuit in self._layoutSelectionCircuits(self.layout_scoring_circuits):
            circuit.measure_all()
            scoring_circuits.append(circuit)
        score = self._scoreLayout(sorted(layout), scoring_circuits)
        if score == -math.inf:
            raise ValueError(f"The fixed layout {layout} uses an instruction with error 1 "
                             f"on the current calibration of {self.backend_name}")

        self.layout_selection = {
            "method": "fixed",
            "source": source,
            "layout": layout,
            "num_scoring_circuits": len(scoring_circuits),
            "log_success_probability": score,
        }
        return layout

    def _getPercent(self, qc, percent, u=None, layers=None):

        """
        Takes a circuit and selects a contiguous portion of d_p DAG layers,
        where d is its total depth (number of DAG layers) and
        d_p = ceil(percent * d) or floor(percent * d) depending on
        `self.layer_rounding`. The starting layer s is chosen uniformly at
        random in [0, d - d_p] (QuSquare, definition of mu-fraction circuits).

        Args:
            qc (QuantumCircuit): Circuit to take the percent.
            percent (float): Percent of the circuit to take.
            u (float | None): If given, a number in [0, 1) that fixes the
                starting layer (s = floor(u * (d - d_p + 1))) instead of a new
                random one. Used for common random numbers.
            layers (list | None): Precomputed `circuit_to_dag(qc).layers()`.

        Returns:
            qc (QuantumCircuit): The selected portion of `qc`.
        """

        if percent == 1.0:
            return qc.copy()

        if layers is None:
            layers = list(circuit_to_dag(qc).layers())
        total = len(layers)
        if getattr(self, "layer_rounding", "floor") == "floor":
            num = int(np.floor(total * percent))
        else:
            num = min(total, int(np.ceil(total * percent)))
        if u is None:
            start = int(self.rng.integers(0, total - num + 1))
        else:
            start = min(total - num, int(u * (total - num + 1)))
        end = start + num

        qc2 = QuantumCircuit(*qc.qregs, *qc.cregs, name=f"{qc.name}_sub")
        for i in range(start, end):
            for node in layers[i]['graph'].op_nodes():
                qc2.append(node.op, node.qargs, node.cargs)
        return qc2

    @override
    def _generateRandomLayer(self):

        """
        Takes a Clifford operator, decomposes it into a specific circuit, and selects
        a portion of it corresponding to `self.adapted_percent` of its total depth.
        The starting point for extracting this subcircuit is chosen randomly.

        Returns:
            qc (QuantumCircuit): A circuit composed of `self.adapted_percent` percent of the
            depth of a Clifford circuit on `self.n` qubits.
        """

        clifford = random_clifford(self.qubits, seed=self.rng)
        clifford_circuit = clifford.to_circuit()

        if(self.percent == 1.0):
            return clifford, clifford_circuit

        return clifford, self._getPercent(clifford_circuit, self.adapted_percent)

    @override
    def prepareCircuits(self, file_prefix):

        """
        Override the parent function to:
            1. select the physical qubits of the experiment,
            2. compute the adapted percent on those qubits,
            3. call the parent function to generate, transpile and store the
               circuits,
            4. store in config.json the two-qubit gate metrics *measured on
               the stored circuits*, together with the reference metrics.
        """

        console = Console()

        # 1. Layout first: the two-qubit gate metrics depend on it.
        if self.fixed_layout is not None:
            with self._usingStream("layout"):
                self.subset = self._useFixedLayout(self.fixed_layout, self.fixed_layout_source)
        else:
            with self._usingStream("layout"):
                self.subset = self._selectTranspileLayout(
                    circuits=self._layoutSelectionCircuits())
        console.print(f"[bold green]Selected physical qubits:[/] {self.subset}")

        # 2. Adapted percent
        if(self.percent == 1.0):
            self.adapted_percent = 1.0
            with self._usingStream("search"):
                ref_depth, ref_quantity, _, _ = self._getDepthCircuit(
                    "transpile_slice", self.reference_tries, self.percent,
                    seed_transpiler=self.search_seed)
            metrics_reference = {"Gate depth": ref_depth, "Gate quantity": ref_quantity}
            metrics_search = None

        else:
            panel = Panel(
                Align.center("Computing adapted percent for the circuit"),
                title="PREPROCESSING",
                border_style="green",
            )
            console.print(Align.center(panel))

            with self._usingStream("search"):
                (
                    self.adapted_percent,
                    metrics_reference,
                    metrics_search
                ) = self._findPercent("quantity", self.tolerance)

            panel = Panel.fit(
                f"[bold yellow]ADAPTED PERCENT:[/] [bold magenta]{self.adapted_percent:.3f}[/]",
                title="[bold green]✅ Result",
                border_style="bright_blue",
            )

            console.print(panel)

        # 3. Generate, transpile and store the circuits (on self.subset)
        self.measured_2q_per_depth = super().prepareCircuits(file_prefix)

        # 4. Metrics of the executed circuits
        self.quantity_2q_gate = statistics.mean(
            m["2q_count_per_layer"] for m in self.measured_2q_per_depth.values())
        self.depth_2q_gate = statistics.mean(
            m["2q_depth_per_layer"] for m in self.measured_2q_per_depth.values())

        datos = {
            "format_version": FORMAT_VERSION,
            "percent": self.percent,
            "adapted_percent": self.adapted_percent,
            # Number of DAG layers per portion: ceil(p*d) or floor(p*d)
            "layer_rounding": self.layer_rounding,
            # Seed of every random choice (the circuits can be regenerated
            # with it and the same versions of Qiskit and numpy)
            "seed": self.seed,
            "seed_source": self.seed_source,
            "transpiler_seed": self.transpiler_seed,
            "layout": [int(q) for q in self.subset],
            # Calibration used for transpilation (QMIO: file and missing data filled)
            "calibration": self.platform.calibration_info(),
            # How the layout was chosen: candidates from the free transpilation
            # scored by estimated success probability, or VF2 search
            "layout_selection": self.layout_selection,
            # Measured on the stored circuits, per layer, averaged over depths
            "depth_2q_gate": self.depth_2q_gate,
            "quantity_2q_gate": self.quantity_2q_gate,
            "measured_2q_per_depth": {str(d): m for d, m in self.measured_2q_per_depth.items()},
            # Per layer, mu-fraction of the native circuit on the same qubits
            "reference_2q_per_layer": {
                "2q_count_per_layer": metrics_reference["Gate quantity"],
                "2q_depth_per_layer": metrics_reference["Gate depth"],
            },
            # Estimate of the binary search at the adapted percent: a single
            # layer transpiled on its own (it may differ from the measured
            # values because routing is shared by the layers of a circuit)
            # Binary search details: status, tolerance, jump, statistical errors
            "binary_search": self.search_info,
            "search_estimate_2q_per_layer": None if metrics_search is None else {
                "2q_count_per_layer": metrics_search["Gate quantity"],
                "2q_depth_per_layer": metrics_search["Gate depth"],
            },
        }

        with open(file_prefix + f"/config.json", "w", encoding="utf-8") as f:
            json.dump(datos, f, indent=4, ensure_ascii=False)

    @override
    def run(self, file_prefix=""):

        config_path = file_prefix + f"/config.json"

        try:
            #with open("config.json", "r", encoding="utf-8") as f:
            with open(config_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                self.adapted_percent = data["adapted_percent"]
                self.depth_2q_gate = data["depth_2q_gate"]
                self.quantity_2q_gate = data["quantity_2q_gate"]
                # Only present in experiments prepared with the corrected
                # metrics (older config.json files store the binary-search
                # estimate in depth_2q_gate / quantity_2q_gate).
                self.measured_2q_per_depth = data.get("measured_2q_per_depth")
                # Circuits prepared before this option existed used floor.
                self.layer_rounding = data.get("layer_rounding", "floor")

        except Exception as e:
            print(f"Error loading file {config_path}: {e}")
            sys.exit(1)

        # The circuits must have been prepared for the requested percent (in
        # the old folder layout, several percents overwrote the same folder)
        stored_percent = data.get("percent")
        if stored_percent is not None and not math.isclose(stored_percent, self.percent,
                                                           rel_tol=1e-12, abs_tol=0.0):
            raise ValueError(f"The circuits in {file_prefix} were prepared for "
                             f"percent={stored_percent!r}, not for percent={self.percent!r}.")
        return super().run(file_prefix)

