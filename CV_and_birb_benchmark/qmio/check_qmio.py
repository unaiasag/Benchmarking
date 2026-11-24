"""
Checks to run on QMIO before a PCRB experiment.

Run it from the folder CV_and_birb_benchmark, inside the QMIO module
environment (see qmio/submit_check.sh):

    python qmio/check_qmio.py                      # environment + calibration + FakeQmio
    python qmio/check_qmio.py --qpu                # also on the QPU (SLURM partition qpu)
    python qmio/check_qmio.py --qpu --circuits <circuits_path>/<name>/mu_<percent>

It checks:
    1. Python/Qiskit versions and the packages used by the code.
    2. The latest calibration file and the error rates in the Target (they are
       needed by the noise-aware layout selection), including broken couplers.
    3. Bit order of the counts: X on one qubit must read '...01' in Qiskit
       order (clbit 0 rightmost); otherwise every result would be wrong.
       A barrier before the measurements is included, as in the benchmark
       circuits.
    4. Optionally, a few prepared benchmark circuits (depth_<d>.pk of the
       smallest depth): their mean eigenvalue must be clearly positive.

Exit code 0 if every check passes, 1 otherwise.
"""

import argparse
import importlib
import os
import pickle
import platform
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FAILURES = []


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
        import birb_test   # noqa: F401
        from utils import utils   # noqa: F401
        report(True, "benchmark code imports")
    except Exception as e:
        report(False, f"benchmark code does not import: {e}")


def check_calibration(calibrations_path):
    print("2. Calibration")
    from birb_test.backends_qmio import latest_calibration_file, calibration_date
    from qmiotools.integrations.qiskitqmio import QmioBackend
    try:
        path = latest_calibration_file(calibrations_path or os.getenv("QMIO_CALIBRATIONS"))
    except FileNotFoundError as e:
        report(False, str(e))
        return None
    print(f"  latest file: {path} (date {calibration_date(path)})")
    backend = QmioBackend(calibration_file=path)
    target = backend.target
    for name in ("ecr", "sx", "x", "measure"):
        errors = [p.error for p in target[name].values() if p is not None]
        report(len(errors) == len(target[name]) and all(e is not None for e in errors),
               f"{name}: {len(target[name])} entries with error rates "
               f"(min {min(errors):.4g}, max {max(errors):.4g})" if errors else f"{name}: no error rates")
    broken = [q for q, p in target["ecr"].items() if p is not None and p.error is not None and p.error >= 1]
    print(f"  couplers with error 1 (never used by the layout selection): {broken or 'none'}")
    return path


def bit_order_circuits(qubit):
    from qiskit import QuantumCircuit
    circuits = []
    for flipped in (qubit, qubit + 1):
        qc = QuantumCircuit(32, 2)
        qc.x(flipped)
        qc.barrier()
        qc.measure(qubit, 0)
        qc.measure(qubit + 1, 1)
        circuits.append(qc)
    return circuits


def check_bit_order(platform_obj, label, qubit):
    print(f"3. Bit order on {label} (qubits {qubit}, {qubit + 1})")
    counts, record = platform_obj.run(bit_order_circuits(qubit), 1000)
    for c, expected in zip(counts, ("01", "10")):
        top = max(c, key=c.get)
        report(top == expected and sum(c.values()) == 1000,
               f"X on {'first' if expected == '01' else 'second'} qubit -> most frequent '{top}' "
               f"(expected '{expected}', {c.get(expected, 0)}/1000)")


def check_circuits(platform_obj, folder, label, num=5):
    print(f"4. Prepared circuits on {label}: {folder}")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qpu", action="store_true", help="also run the checks on the QPU")
    parser.add_argument("--circuits", help="folder of one percent (mu_<percent>) with depth_*.pk")
    parser.add_argument("--calibrations", help="calibration folder (default $QMIO_CALIBRATIONS)")
    parser.add_argument("--qubit", type=int, default=0, help="first qubit of the bit-order check")
    args = parser.parse_args()

    check_environment()
    if FAILURES:
        print("\nFix the environment first.")
        sys.exit(1)

    check_calibration(args.calibrations)

    from birb_test.backends import make_platform
    options = {"calibrations_path": args.calibrations} if args.calibrations else {}
    modes = [("fake", "FakeQmio")] + ([("real", "the QPU")] if args.qpu else [])
    for sim_type, label in modes:
        platform_obj = make_platform("qmio", "qmio", sim_type, "job", None, **options)
        try:
            check_bit_order(platform_obj, label, args.qubit)
            if args.circuits:
                check_circuits(platform_obj, args.circuits, label)
        finally:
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
