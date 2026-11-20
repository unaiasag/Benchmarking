import random
#from typing import override
from typing_extensions import override # With older python version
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

from birb_test import BiRBTest
from birb_test.birb_test import count_2q_gates, depth_2q_gates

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
                 percent=0.5, layer_rounding="floor"):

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
        """

        super().__init__(qubits, depths, sim_type, execution_mode, backend_name, account_name,
                         circuits_per_depth, shots_per_circuit)

        if layer_rounding not in ("ceil", "floor"):
            raise ValueError(f"layer_rounding must be 'ceil' or 'floor', got {layer_rounding}")
        self.layer_rounding = layer_rounding

        self.percent = percent
        self.tolerance = 0.005

        # Number of random Clifford unitaries used to estimate the reference
        # metric (mu-fraction of the native circuit).
        self.reference_tries = 1000

        # Number of random single layers used to estimate the candidate metric
        # at each step of the binary search.
        self.calibration_layers = 1000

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

            Args:
                type (str): Specifies the metric used for comparison. Accepted values are:
                    - "depth": Compares the depth of two-qubit gates.
                    - "quantity": Compares the number of two-qubit gates.
                tolerance (float): Acceptable error margin for the metric comparison.

            Return:
                mid_percent (float): the adapted percent.
                metrics_reference (dict): metrics per layer of the
                    mu-fraction of the native circuit (the goal).
                metrics_layer (dict): metrics of a single layer at the
                    adapted percent (search estimate).
        """

        low_percent, mid_percent, up_percent = 0, 0.5, 1

        # Two-qubit gate depth and number per layer of the mu-fraction of the
        # native circuit (transpile the unitary, then take the percent)
        metrics_reference = {"Gate depth": 0.0, "Gate quantity": 0.0}

        # Two-qubit gate depth and number of a single layer (take the percent
        # of the abstract circuit, then transpile it on its own)
        metrics_layer = {"Gate depth": 0.0, "Gate quantity": 0.0}

        if(type == "depth"):
            metric_name = "Gate depth"
        elif(type == "quantity"):
            metric_name = "Gate quantity"
        else:
            raise Exception (f"Parameter {type} not valid")

        (
            metrics_reference["Gate depth"],
            metrics_reference["Gate quantity"]
        ) = self._getDepthCircuit("transpile_slice", self.reference_tries, self.percent)

        console = Console()

        # With ceil the smallest portion is one DAG layer, so the search can
        # only reach goals above the cost of a single layer. Check it first
        # to avoid an endless search.
        if self.layer_rounding == "ceil":
            min_depth, min_quantity = self._getDepthCircuit(
                "layer", self.calibration_layers, 1e-12)
            min_metric = min_depth if metric_name == "Gate depth" else min_quantity
            if metrics_reference[metric_name] < min_metric - tolerance:
                raise ValueError(
                    f"percent={self.percent} is too small for layer_rounding='ceil': "
                    f"the goal ({metrics_reference[metric_name]:.3f} two-qubit gates per "
                    f"layer) is below the cost of a single DAG layer of "
                    f"Clifford.to_circuit() ({min_metric:.3f}). Use a larger percent or "
                    f"layer_rounding='floor'.")

        # Binary search
        while(abs(metrics_reference[metric_name] -
            metrics_layer[metric_name]) >= tolerance):

            mid_percent = (low_percent + up_percent)/2

            console.print(Panel.fit(
                f"[bold blue]🔎 Binary search step[/bold blue]\nLow:"
                f"{low_percent}   Mid: {mid_percent}   Up: {up_percent}",
                border_style="cyan",
                title="Binary Search"
            ))

            (
                metrics_layer["Gate depth"],
                metrics_layer["Gate quantity"]
            ) = self._getDepthCircuit("layer", self.calibration_layers, mid_percent)


            table = Table(title="📈 Metric results (per layer)", border_style="green")
            table.add_column("Metric", justify="left", style="cyan", no_wrap=True)
            table.add_column("Goal", justify="center")
            table.add_column("Obtained", justify="center")

            table.add_row("▶ "+metric_name,
                          str(metrics_reference[metric_name]),
                          str(metrics_layer[metric_name]))

            table.add_row("Difference", str(tolerance),
                          str(abs(metrics_reference[metric_name] -
                          metrics_layer[metric_name])))

            if(metric_name == "Gate depth"): other_metric = "Gate quantity"
            else: other_metric = "Gate depth"
            table.add_row(other_metric,
                          str(metrics_reference[other_metric]),
                          str(metrics_layer[other_metric]))

            console.print(table)


            if(metrics_layer[metric_name] <
                   metrics_reference[metric_name]):

                low_percent = mid_percent
            else:

                up_percent = mid_percent

        return mid_percent, metrics_reference, metrics_layer

    def _getDepthCircuit(self, method, num_tries, percent):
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

            Returns:
                - The average depth of the two-qubit gates per layer.
                - The average number of two-qubit gates per layer.
        """

        console = Console()
        console.print(f"[bold magenta]⚙️  Computing {method} "
                      f"circuit metrics ({num_tries} circuits)...[/bold magenta]")

        pm = self._buildPassManager(self.subset)

        if(method == "transpile_slice"):
            circuits = []
            for _ in range(num_tries):
                qc = QuantumCircuit(self.qubits)
                qc.append(random_clifford(self.qubits), range(self.qubits))
                circuits.append(qc)

            transpiled = pm.run(circuits)
            portions = [self._getPercent(tc, percent) for tc in transpiled]

            mean_depth = statistics.mean(depth_2q_gates(c) for c in portions)
            mean_gates = statistics.mean(count_2q_gates(c) for c in portions)

        elif(method == "layer"):
            # The layers are generated with the candidate percent
            previous_percent = self.adapted_percent
            self.adapted_percent = percent
            try:
                layers = [self._generateRandomLayer()[1] for _ in range(num_tries)]
            finally:
                self.adapted_percent = previous_percent

            transpiled = pm.run(layers)

            mean_depth = statistics.mean(depth_2q_gates(c) for c in transpiled)
            mean_gates = statistics.mean(count_2q_gates(c) for c in transpiled)

        else:
            raise Exception(f"Method {method} not valid")

        return mean_depth, mean_gates

    def _layoutSelectionCircuits(self, num_circuits=200):
        """
        Circuits used to select the physical qubits of the experiment: full
        random Clifford unitaries, i.e. the operations whose fractions define
        the benchmark layers. The layout has to be fixed before computing the
        adapted percent, since the routing overhead depends on it.
        """
        return [random_clifford(self.qubits).to_circuit() for _ in range(num_circuits)]

    def _getPercent(self, qc, percent):

        """
        Takes a circuit and selects a contiguous portion of d_p DAG layers,
        where d is its total depth (number of DAG layers) and
        d_p = ceil(percent * d) or floor(percent * d) depending on
        `self.layer_rounding`. The starting layer s is chosen uniformly at
        random in [0, d - d_p] (QuSquare, definition of mu-fraction circuits).

        Args:
            qc (QuantumCircuit): Circuit to take the percent.
            percent (float): Percent of the circuit to take.

        Returns:
            qc (QuantumCircuit): The selected portion of `qc`.
        """

        if percent == 1.0:
            return qc.copy()

        dag = circuit_to_dag(qc)
        layers = list(dag.layers())
        total = len(layers)
        if getattr(self, "layer_rounding", "floor") == "floor":
            num = int(np.floor(total * percent))
        else:
            num = min(total, int(np.ceil(total * percent)))
        start = random.randint(0, total - num)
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

        clifford = random_clifford(self.qubits)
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
        self.subset = self._selectTranspileLayout(
            circuits=self._layoutSelectionCircuits())
        console.print(f"[bold green]Selected physical qubits:[/] {self.subset}")

        # 2. Adapted percent
        if(self.percent == 1.0):
            self.adapted_percent = 1.0
            ref_depth, ref_quantity = self._getDepthCircuit(
                "transpile_slice", self.reference_tries, self.percent)
            metrics_reference = {"Gate depth": ref_depth, "Gate quantity": ref_quantity}
            metrics_search = None

        else:
            panel = Panel(
                Align.center("Computing adapted percent for the circuit"),
                title="PREPROCESSING",
                border_style="green",
            )
            console.print(Align.center(panel))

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
            "percent": self.percent,
            "adapted_percent": self.adapted_percent,
            # Number of DAG layers per portion: ceil(p*d) or floor(p*d)
            "layer_rounding": self.layer_rounding,
            "layout": [int(q) for q in self.subset],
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
            "search_estimate_2q_per_layer": None if metrics_search is None else {
                "2q_count_per_layer": metrics_search["Gate quantity"],
                "2q_depth_per_layer": metrics_search["Gate depth"],
            },
        }

        with open(file_prefix + f"/config.json", "w", encoding="utf-8") as f:
            json.dump(datos, f, indent=4, ensure_ascii=False)

    @override
    def run(self, eps=1e-4, file_prefix=""):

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
        return super().run(eps,file_prefix)

