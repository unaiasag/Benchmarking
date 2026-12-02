"""
Core of the PCRB benchmark, shared by every platform: circuit generation and
transpilation (benchmark.py, benchmark_cp.py), execution order
(execution_plan.py, execution_checkpoint.py), the experiment workflow, fit and
plots (experiment.py), the archive of executed circuits (circuit_archive.py)
and the platform interface (platform.py).

Nothing is imported here, so modules that need only the standard library
(circuit_archive) run with any python3.
"""
