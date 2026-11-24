#!/usr/bin/env sh
# Checks before the experiment (environment, calibration, bit order on the QPU).
# Usage, from CV_and_birb_benchmark:
#   sbatch qmio/submit_check.sh [<circuits_path>/<name>/mu_<percent>]
#SBATCH -p qpu
#SBATCH --mem 16G
#SBATCH -t 00:20:00
#SBATCH -J pcrb_check

. qmio/modules.sh

if [ -n "$1" ]; then
    python qmio/check_qmio.py --qpu --circuits "$1"
else
    python qmio/check_qmio.py --qpu
fi
