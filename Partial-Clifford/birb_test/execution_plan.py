"""
Order in which the prepared circuits of one percent are executed.

Interleaved depths
    The circuits of all depths are interleaved round-robin: first circuit of
    every depth, then the second circuit of every depth, and so on (a depth
    with fewer circuits simply drops out). Any stretch of the execution
    therefore contains the same share of every depth, so a slow drift of the
    processor during the execution (for example of the readout) affects all
    depths equally and is absorbed into the SPAM constant A of the fit,
    instead of being confused with the decay. The order is deterministic.

    Executing the depths one after the other (the order used before) gave a
    flat, unphysical curve on QMIO (2026-11-25): the readout of |0> drifted
    by ~10 % during the 27 min of execution and compensated the decay.

Readout reference circuits
    Every `reference_every` benchmark circuits (and at the start and at the
    end) two extra circuits are executed on the measured qubits: prepare
    |0...0> and measure, and prepare |1...1> (X on every measured qubit) and
    measure. They give P(read 0 | 0) and P(read 1 | 1) of every qubit along
    the execution, so the readout drift is measured directly. They do not
    enter the benchmark estimate.

The plan is a list of entries, each one either
    ("circuit", depth_index, circuit_index) or ("reference", state)
with state 0 or 1.
"""

from qiskit import QuantumCircuit

INTERLEAVED_ORDER = "round_robin"
DEFAULT_REFERENCE_EVERY = 100
# A change of the reference readout larger than this along the execution is reported
READOUT_DRIFT_WARNING = 0.03


def interleaved_order(sizes):
    """
    Round-robin order of the circuits of several depths.

    Args:
        sizes (list[int]): Number of circuits of each depth

    Returns:
        list[tuple[int, int]]: (depth index, circuit index) in execution order
    """
    order = []
    for i in range(max(sizes, default=0)):
        for d, size in enumerate(sizes):
            if i < size:
                order.append((d, i))
    return order


def execution_plan(sizes, reference_every=DEFAULT_REFERENCE_EVERY):
    """
    Full execution sequence: interleaved circuits plus readout references.

    Args:
        sizes (list[int]): Number of circuits of each depth
        reference_every (int): Benchmark circuits between two pairs of
            readout references (0 or None: no references)

    Returns:
        list[tuple]: ("circuit", depth_index, circuit_index) or ("reference", state)
    """
    order = interleaved_order(sizes)
    if not reference_every:
        return [("circuit", d, i) for d, i in order]
    plan = []
    for k, (d, i) in enumerate(order):
        if k % reference_every == 0:
            plan += [("reference", 0), ("reference", 1)]
        plan.append(("circuit", d, i))
    plan += [("reference", 0), ("reference", 1)]
    return plan


def measured_qubits(circuit):
    """
    Physical qubit measured into each classical bit of a transpiled circuit.

    Returns:
        list[int]: element j is the qubit measured into clbit j
    """
    qubits = [None] * circuit.num_clbits
    for instruction in circuit.data:
        if instruction.operation.name == "measure":
            q = circuit.find_bit(instruction.qubits[0]).index
            c = circuit.find_bit(instruction.clbits[0]).index
            qubits[c] = q
    if any(q is None for q in qubits):
        raise ValueError("Not every classical bit of the circuit is measured")
    return qubits


def reference_circuits(template):
    """
    Readout reference circuits with the same registers and measurements as a
    transpiled benchmark circuit: |0...0> and |1...1> on the measured qubits.
    Only native operations are used (x, barrier, measure), so they are run
    as they are, like the benchmark circuits.

    Args:
        template (QuantumCircuit): One transpiled benchmark circuit

    Returns:
        tuple: (circuit for |0...0>, circuit for |1...1>, measured qubits)
    """
    qubits = measured_qubits(template)
    circuits = []
    for state in (0, 1):
        qc = QuantumCircuit(*template.qregs, *template.cregs, name=f"readout_reference_{state}")
        if state == 1:
            for q in qubits:
                qc.x(q)
        qc.barrier(qubits)
        for c, q in enumerate(qubits):
            qc.measure(q, c)
        circuits.append(qc)
    return circuits[0], circuits[1], qubits


def readout_probabilities(counts, state, num_clbits):
    """
    Probability of reading the prepared bit on each classical bit.

    Args:
        counts (dict[str, int]): Counts in Qiskit bit order (clbit 0 rightmost)
        state (int): Prepared state of every qubit (0 or 1)
        num_clbits (int): Number of classical bits

    Returns:
        list[float]: element j is P(read `state` on clbit j | prepared `state`)
    """
    total = sum(counts.values())
    good = [0] * num_clbits
    for bitstring, n in counts.items():
        bits = bitstring.replace(" ", "")
        for j in range(num_clbits):
            if bits[-1 - j] == str(state):
                good[j] += n
    return [g / total for g in good]


def readout_summary(plan, counts, qubits, positions_done):
    """
    Readout of the reference pairs along the execution.

    Args:
        plan (list): Execution plan (see execution_plan)
        counts (list[dict]): Counts of every entry of the plan, in order
        qubits (list[int]): Physical qubit of each classical bit
        positions_done (list[int]): For each entry, number of benchmark
            circuits executed before it

    Returns:
        dict: "qubits", "blocks" (position, benchmark circuits done,
        p0_given_0 and p1_given_1 per qubit), "range" (max - min of each
        probability per qubit along the execution) and "warnings"
    """
    n = len(qubits)
    blocks = []
    current = {}
    for k, (entry, c) in enumerate(zip(plan, counts)):
        if entry[0] != "reference":
            continue
        current[entry[1]] = (k, c)
        if 0 in current and 1 in current:
            (k0, c0), (k1, c1) = current[0], current[1]
            blocks.append({"position": k0,
                           "circuits_done": positions_done[k0],
                           "p0_given_0": readout_probabilities(c0, 0, n),
                           "p1_given_1": readout_probabilities(c1, 1, n)})
            current = {}

    ranges = {}
    warnings = []
    for key in ("p0_given_0", "p1_given_1"):
        per_qubit = []
        for j, q in enumerate(qubits):
            values = [b[key][j] for b in blocks]
            spread = (max(values) - min(values)) if values else None
            per_qubit.append(spread)
            if spread is not None and spread > READOUT_DRIFT_WARNING:
                warnings.append(f"readout {key} of qubit {q} changed by {spread:.3f} during the "
                                f"execution (min {min(values):.3f}, max {max(values):.3f})")
        ranges[key] = per_qubit
    return {"qubits": list(qubits), "blocks": blocks, "range": ranges, "warnings": warnings}
