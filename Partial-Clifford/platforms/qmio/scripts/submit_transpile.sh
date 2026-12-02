#!/usr/bin/env sh
# Binary search, layout selection and transpilation ('transpile'). It does not
# use the QPU, but the qpu partition has a single node (the QPU's), so a job
# there occupies the QPU while it runs. If your account can use the classical
# partition, submit it there instead: sbatch -p ilk -c 16 --mem 32G ...
# Alternatively, transpile on another computer with the same versions as QMIO
# (Python 3.11, Qiskit 2.2.3, numpy 1.26.4, qmiotools 0.2.1) and the calibration
# of the day (platforms/qmio/scripts/sync_qmio.sh calibrations), and upload the circuits
# (platforms/qmio/scripts/sync_qmio.sh circuits <name>). Pickles are not portable across versions.
# Usage, from Partial-Clifford:
#   sbatch platforms/qmio/scripts/submit_transpile.sh platforms/qmio/experiments/<file>.yml
#SBATCH -p qpu
#SBATCH --mem 16G
#SBATCH -c 8
#SBATCH -t 02:00:00
#SBATCH -J pcrb_transpile
# E-mail notifications: not set here (CESGA rejects jobs that ask for them
# without an address, and the code is public). To receive them, set once on
# QMIO (e.g. in ~/.bash_profile):
#   export SBATCH_MAIL_TYPE=BEGIN,END,FAIL,TIME_LIMIT_80
#   export SBATCH_MAIL_USER=<address>

. platforms/qmio/scripts/modules.sh

# The qmio package reads ZMQ_SERVER when it is imported; transpile never
# connects to the QPU, so any value works if the modules do not set it
export ZMQ_SERVER="${ZMQ_SERVER:-none}"

python -u main.py transpile "$1"
