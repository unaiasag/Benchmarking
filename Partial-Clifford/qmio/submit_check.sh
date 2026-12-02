#!/usr/bin/env sh
# Checks before the experiment (environment, calibration, bit order on the QPU).
# Usage, from CV_and_birb_benchmark:
#   sbatch qmio/submit_check.sh [<circuits_path>/<name>/mu_<percent>]
#SBATCH -p qpu
#SBATCH --mem 16G
#SBATCH -t 00:45:00
#SBATCH -J pcrb_check
# E-mail notifications: not set here (CESGA rejects jobs that ask for them
# without an address, and the code is public). To receive them, set once on
# QMIO (e.g. in ~/.bash_profile):
#   export SBATCH_MAIL_TYPE=BEGIN,END,FAIL,TIME_LIMIT_80
#   export SBATCH_MAIL_USER=<address>

. qmio/modules.sh

if [ -n "$1" ]; then
    python -u qmio/check_qmio.py --qpu --circuits "$1"
else
    python -u qmio/check_qmio.py --qpu
fi
