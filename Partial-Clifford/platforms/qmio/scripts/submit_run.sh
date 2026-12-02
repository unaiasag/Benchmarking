#!/usr/bin/env sh
# Execution on the QPU ('run'). The counts are saved after every chunk
# (config.chunk_size, 100 circuits by default on QMIO) in
# <circuits_path>/<name>/mu_<percent>/execution_checkpoint.json. If the job
# reaches the time limit, submit the same command again: it resumes from the
# last chunk saved, and percents already finished are not executed again.
# Usage, from Partial-Clifford:
#   sbatch platforms/qmio/scripts/submit_run.sh platforms/qmio/experiments/<file>.yml
#SBATCH -p qpu
#SBATCH --mem 16G
#SBATCH -t 02:00:00
#SBATCH -J pcrb_run
# E-mail notifications: not set here (CESGA rejects jobs that ask for them
# without an address, and the code is public). To receive them, set once on
# QMIO (e.g. in ~/.bash_profile):
#   export SBATCH_MAIL_TYPE=BEGIN,END,FAIL,TIME_LIMIT_80
#   export SBATCH_MAIL_USER=<address>

. platforms/qmio/scripts/modules.sh

python -u main.py run "$1"
