# Benchmarking

Benchmarks of the QuSquare suite for quantum processors accessed through the
cloud.

| Folder | Benchmark | Platforms |
|---|---|---|
| [`GHZ-State-Generation/`](GHZ-State-Generation) | GHZ state generation | IBM (`ibm_GHZ`), QMIO (`qmio_GHZ`), AWS (`aws_GHZ`); one code per platform |
| [`Partial-Clifford/`](Partial-Clifford) | Partial Clifford Randomized Benchmark (PCRB) | IBM and QMIO with one shared code (`core/`) and a folder per platform (`platforms/`); see its [README](Partial-Clifford/README.md) |

Experiment results and circuits are archived in Zenodo, not in git. The last
version of the repository with the results in git is the tag `results-in-git`.
