"""
Checks to run on QMIO before a PCRB experiment.

Run it from the folder Partial-Clifford, inside the QMIO module
environment (see platforms/qmio/scripts/submit_check.sh):

    python platforms/qmio/scripts/check_qmio.py                      # environment + calibration + FakeQmio
    python platforms/qmio/scripts/check_qmio.py --qpu                # also on the QPU (SLURM partition qpu)
    python platforms/qmio/scripts/check_qmio.py --qpu --circuits <circuits_path>/<name>/mu_<percent>

It checks:
    1. Python/Qiskit versions and the packages used by the code.
    2. The latest calibration file and the error rates in the Target (they are
       needed by the noise-aware layout selection), including broken couplers.
    2b. Offline: whether qmiotools writes the qubit indices of the QASM
       correctly ('q[22]' must not become 'q[2]2' when the circuit also
       uses qubit 2, as happens with a barrier on every qubit).
    3. Bit order of the counts: with X on the qubit measured into clbit 0,
       the rightmost character (Qiskit order) must read 1; otherwise every
       result would be wrong. The two qubits with the best readout and X
       errors are used (or --qubits). A barrier before the measurements is
       included, as in the benchmark circuits. On the QPU the check gives up
       after --qpu-timeout seconds instead of using the whole SLURM job.
    3b. On the processor: X on a qubit a, barrier on every qubit, measure a
       qubit b whose index starts with the digit of a (e.g. 2 and 22). It
       must read 0; if it reads 1, the circuits run on the wrong qubit.
    4. Optionally, a few prepared benchmark circuits (depth_<d>.pk of the
       smallest depth): their mean eigenvalue must be clearly positive.

Exit code 0 if every check passes, 1 otherwise.
"""

import argparse
import importlib
import os
import pickle
import platform
import signal
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, ROOT)

FAILURES = []
CALIBRATION_FILE = None


def report(ok, message):
    print(("  [OK]   " if ok else "  [FAIL] ") + message)
    if not ok:
        FAILURES.append(message)


def check_environment():
    print("1. Environment")
    print(f"  Python {platform.python_version()}")
    for name, required in [("qiskit", True), ("qiskit_aer", True), ("numpy", True),
                           ("scipy", True), ("matplotlib", True), ("networkx", True),
                           ("rich", True), ("yaml", True), ("qmiotools", True),
                           ("seaborn", False), ("typing_extensions", False)]:
        try:
            module = importlib.import_module(name)
            print(f"  [OK]   {name} {getattr(module, '__version__', '')}")
        except Exception as e:
            if required:
                report(False, f"{name} cannot be imported ({e}); install it with "
                              f"'pip install --user {name if name != 'yaml' else 'pyyaml'}'")
            else:
                print(f"  [--]   {name} not available (optional)")
    try:
        import core.benchmark_cp   # noqa: F401
        from core import experiment   # noqa: F401
        report(True, "benchmark code imports")
    except Exception as e:
        report(False, f"benchmark code does not import: {e}")


def check_calibration(calibrations_path):
    print("2. Calibration")
    from platforms.qmio.platform import latest_calibration_file, calibration_date
    from qmiotools.integrations.qiskitqmio import QmioBackend
    try:
        path = latest_calibration_file(calibrations_path or os.getenv("QMIO_CALIBRATIONS"))
    except FileNotFoundError as e:
        report(False, str(e))
        return None
    print(f"  latest file: {path} (date {calibration_date(path)})")
    global CALIBRATION_FILE
    CALIBRATION_FILE = path
    backend = QmioBackend(calibration_file=path)
    target = backend.target
    for name in ("ecr", "sx", "x", "measure"):
        errors = [p.error for p in target[name].values() if p is not None]
        report(len(errors) == len(target[name]) and all(e is not None for e in errors),
               f"{name}: {len(target[name])} entries with error rates "
               f"(min {min(errors):.4g}, max {max(errors):.6g})" if errors else f"{name}: no error rates")
    # Elements that are unusable in practice (the layout selection avoids
    # them through the estimated success probability; error 1 is excluded)
    for name, limit in (("ecr", 0.5), ("sx", 0.5), ("x", 0.5), ("measure", 0.4)):
        bad = {q: round(p.error, 4) for q, p in target[name].items()
               if p is not None and p.error is not None and p.error >= limit}
        print(f"  {name} with error >= {limit}: {bad or 'none'}")
    return target


def best_qubits(target, count=2):
    """Qubits with the lowest readout + X error (for the bit-order check)."""
    score = {}
    for (q,), props in target["measure"].items():
        x = target["x"].get((q,))
        score[q] = (props.error or 0) + ((x.error or 0) if x is not None else 0)
    return sorted(score, key=score.get)[:count]


def bit_order_circuits(qa, qb):
    """X on qa (first circuit) or on qb (second); qa -> clbit 0, qb -> clbit 1."""
    from qiskit import QuantumCircuit
    circuits = []
    for flipped in (qa, qb):
        qc = QuantumCircuit(32, 2)
        qc.x(flipped)
        qc.barrier()
        qc.measure(qa, 0)
        qc.measure(qb, 1)
        circuits.append(qc)
    return circuits


def check_bit_order(platform_obj, label, qa, qb, shots=1000):
    """
    In Qiskit order clbit 0 is the rightmost character. With X on qa, the
    probability of reading 1 must be high for clbit 0 (rightmost) and low for
    clbit 1; with X on qb, the other way round. If both are swapped, the
    order is reversed.
    """
    print(f"3. Bit order on {label} (qubits {qa} -> clbit 0, {qb} -> clbit 1)", flush=True)
    start = time.time()
    counts, record = platform_obj.run(bit_order_circuits(qa, qb), shots)
    print(f"  executed in {time.time() - start:.1f} s", flush=True)
    for c, flipped in zip(counts, ("first", "second")):
        total = sum(c.values())
        p0 = sum(n for b, n in c.items() if b.replace(" ", "")[-1] == "1") / total   # clbit 0
        p1 = sum(n for b, n in c.items() if b.replace(" ", "")[-2] == "1") / total   # clbit 1
        if flipped == "first":
            ok, reversed_ = p0 > 0.5 > p1, p1 > 0.5 > p0
        else:
            ok, reversed_ = p1 > 0.5 > p0, p0 > 0.5 > p1
        verdict = "" if ok else (" -> ORDER REVERSED" if reversed_ else " -> inconclusive (noisy qubits?)")
        report(ok and total == shots,
               f"X on {flipped} qubit: P(clbit0=1) = {p0:.3f}, P(clbit1=1) = {p1:.3f}, "
               f"counts {dict(sorted(c.items()))}{verdict}")


def mapping_qubits(target):
    """
    A good one-digit qubit a (1, 2 or 3) and a good qubit b whose index starts
    with the same digit (10a..10a+9), for the qubit-index check.
    """
    score = {}
    for (q,), props in target["measure"].items():
        x = target["x"].get((q,))
        score[q] = (props.error or 0) + ((x.error or 0) if x is not None else 0)
    best = None
    for a in (1, 2, 3):
        for b in range(10 * a, min(10 * a + 10, len(score))):
            pair_score = score.get(a, 9) + score.get(b, 9)
            if best is None or pair_score < best[0]:
                best = (pair_score, a, b)
    return best[1], best[2]


def mapping_circuits(qa, qb):
    """
    X only on qa, a barrier on every qubit (like the final barrier of the
    benchmark circuits) and a measurement of qb (first circuit); X on qb and
    a measurement of qb (second circuit).
    """
    from qiskit import QuantumCircuit
    circuits = []
    for flipped in (qa, qb):
        qc = QuantumCircuit(32, 1)
        qc.x(flipped)
        qc.barrier()
        qc.measure(qb, 0)
        circuits.append(qc)
    return circuits


def check_qasm_indices(target, calibration_file):
    """
    Offline: does qmiotools write the qubit indices of the QASM correctly?
    Its _to_qasm2 replaces 'q[a]' textually, which also changes the start of
    'q[ab]' when both are in the circuit (the full barrier makes that always
    true): 'q[22]' becomes 'q[2]2'.
    """
    import re
    from qmiotools.integrations.qiskitqmio import QmioBackend
    qa, qb = mapping_qubits(target)
    backend = QmioBackend(calibration_file=calibration_file)
    qasm = backend._to_qasm2(mapping_circuits(qa, qb)[0])
    malformed = re.findall(r"q\[\d+\]\d+", qasm)
    measure = re.search(r"measure ([^ ]+) ->", qasm).group(1)
    print(f"  QASM of 'X on {qa}, barrier, measure {qb}': x {re.search(r'x ([^;]+);', qasm).group(1)}; "
          f"measure {measure}")
    report(not malformed, "qmiotools writes the qubit indices correctly" if not malformed else
           f"qmiotools writes malformed qubit indices ({sorted(set(malformed))[:5]}...): "
           f"qubit {qb} is sent as {measure}")
    return qa, qb


def check_qubit_mapping(platform_obj, label, qa, qb, shots=1000):
    """
    On the processor: X on qa, full barrier, measure qb. If qb is really
    measured it reads 0; if it reads 1, the circuit was executed on qa
    (the malformed index 'q[a]b' is read as 'q[a]').
    """
    print(f"3b. Qubit indices on {label} (X on {qa}, barrier on every qubit, measure {qb})", flush=True)
    try:
        counts, _ = platform_obj.run(mapping_circuits(qa, qb), shots)
    except Exception as e:
        report(False, f"the processor rejected the circuits: {e}")
        return
    p_other = counts[0].get("1", 0) / sum(counts[0].values())
    p_same = counts[1].get("1", 0) / sum(counts[1].values())
    if p_other < 0.5 < p_same:
        verdict = f"qubit {qb} is measured, as requested"
    elif p_other > 0.5:
        verdict = f"WRONG QUBIT: measuring {qb} reads the X applied to {qa}"
    else:
        verdict = "inconclusive (noisy qubits?)"
    report(p_other < 0.5 < p_same,
           f"X on {qa}: P(read 1 on {qb}) = {p_other:.3f}; X on {qb}: P(read 1 on {qb}) = {p_same:.3f} "
           f"-> {verdict}")


def check_circuits(platform_obj, folder, label, num=5):
    print(f"4. Prepared circuits on {label}: {folder}", flush=True)
    import json
    with open(os.path.join(folder, "config.json")) as f:
        config = json.load(f)
    depths = sorted(int(n[6:-3]) for n in os.listdir(folder) if n.startswith("depth_") and n.endswith(".pk"))
    with open(os.path.join(folder, f"depth_{depths[0]}.pk"), "rb") as f:
        data = pickle.load(f)
    circuits, paulis = data[3][:num], data[4][:num]
    counts, _ = platform_obj.run(circuits, 1000)
    means = []
    for c, pauli in zip(counts, paulis):
        label_p = str(pauli)
        sign = -1 if label_p.startswith("-") else 1
        label_p = label_p.lstrip("-")
        total = 0
        for bits, n in c.items():
            value = sign
            for j, p in enumerate(label_p):
                if p != "I" and bits.replace(" ", "")[j] == "1":
                    value *= -1
            total += value * n
        means.append(total / sum(c.values()))
    mean = sum(means) / len(means)
    report(mean > 0.2, f"depth {depths[0]}, {len(means)} circuits, layout {config['layout']}: "
                       f"mean eigenvalue {mean:.3f} (each: {[round(m, 3) for m in means]})")


class QPUTimeout(Exception):
    pass


def main():
    sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qpu", action="store_true", help="also run the checks on the QPU")
    parser.add_argument("--circuits", help="folder of one percent (mu_<percent>) with depth_*.pk")
    parser.add_argument("--calibrations", help="calibration folder (default $QMIO_CALIBRATIONS)")
    parser.add_argument("--qubits", type=int, nargs=2, help="qubits of the bit-order check "
                        "(default: the two with the lowest readout + X error)")
    parser.add_argument("--qpu-timeout", type=int, default=900,
                        help="seconds to wait for the QPU before giving up (default 900)")
    args = parser.parse_args()

    check_environment()
    if FAILURES:
        print("\nFix the environment first.")
        sys.exit(1)

    target = check_calibration(args.calibrations)
    qa, qb = args.qubits if args.qubits else best_qubits(target)
    print("2b. Qubit indices in the QASM sent by qmiotools")
    ma, mb = check_qasm_indices(target, CALIBRATION_FILE)

    from core.platform import make_platform
    options = {"calibrations_path": args.calibrations} if args.calibrations else {}
    modes = [("fake", "FakeQmio")] + ([("real", "the QPU")] if args.qpu else [])
    for sim_type, label in modes:
        print(f"[{time.strftime('%H:%M:%S')}] creating the platform for {label}", flush=True)
        platform_obj = make_platform("qmio", "qmio", sim_type, "job", None, **options)

        def on_timeout(signum, frame):
            raise QPUTimeout()

        if sim_type == "real":
            signal.signal(signal.SIGALRM, on_timeout)
            signal.alarm(args.qpu_timeout)
        try:
            check_bit_order(platform_obj, label, qa, qb)
            check_qubit_mapping(platform_obj, label, ma, mb)
            if args.circuits:
                check_circuits(platform_obj, args.circuits, label)
        except QPUTimeout:
            report(False, f"the QPU did not answer in {args.qpu_timeout} s (busy QPU, "
                          f"reservation, or connection problem)")
        finally:
            signal.alarm(0)
            platform_obj.close()

    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed:")
        for f in FAILURES:
            print("  - " + f)
        sys.exit(1)
    print("All checks passed.")


if __name__ == "__main__":
    main()
