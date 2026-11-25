#!/usr/bin/env sh
# Binary search, layout selection and transpilation ('transpile'). It does not
# use the QPU, so it runs on the classical partition (ilk) and does not use
# QPU time. It must run with the same Qiskit version as 'run' (pickles are
# not portable across versions), i.e. with the QMIO modules, and with access
# to the calibration files.
# Usage, from CV_and_birb_benchmark:
#   sbatch qmio/submit_transpile.sh experiments_definition/<file>.yml
#SBATCH -p ilk
#SBATCH --mem 32G
#SBATCH -c 16
#SBATCH -t 02:00:00
#SBATCH -J pcrb_transpile

. qmio/modules.sh

# The qmio package reads ZMQ_SERVER when it is imported; transpile never
# connects to the QPU, so any value works if the modules do not set it
export ZMQ_SERVER="${ZMQ_SERVER:-none}"

python main.py transpile "$1"
