#!/usr/bin/env sh
# Binary search, layout selection and transpilation ('transpile'). It does not
# use the QPU, but it must run with the same Qiskit version as 'run' (pickles
# are not portable across versions) and with access to the calibration files.
# Usage, from CV_and_birb_benchmark:
#   sbatch qmio/submit_transpile.sh experiments_definition/<file>.yml
#SBATCH -p qpu
#SBATCH --mem 32G
#SBATCH -c 8
#SBATCH -t 02:00:00
#SBATCH -J pcrb_transpile

. qmio/modules.sh

python main.py transpile "$1"
